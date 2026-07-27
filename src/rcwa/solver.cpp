#include "rcwa/solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "rcwa/fourier.hpp"
#include "rcwa/layer.hpp"

namespace rcwa {

namespace {

Real clampThermalDeficit(Real value) {
    if (value < Real{0.0} && value > Real{-1e-10}) {
        return Real{0.0};
    }
    if (value > Real{1.0} && value < Real{1.0 + 1e-10}) {
        return Real{1.0};
    }
    return value;
}

void assignFourierOptions(UniformLayer&, const FourierConvergenceOptions&) {}

void assignFourierOptions(GratingLayer& layer,
                          const FourierConvergenceOptions& options) {
    layer.fourierOptions = options;
}

void assignFourierOptions(PeriodicLayer2D& layer,
                          const FourierConvergenceOptions& options) {
    layer.fourierOptions = options;
}

void assignFourierOptions(PatternedLayer2D& layer,
                          const FourierConvergenceOptions& options) {
    layer.fourierOptions = options;
}

void assignFourierOptions(PrecomputedPeriodicLayer2DPtr&,
                          const FourierConvergenceOptions&) {}

void assignFourierOptions(LayerSpec& layer,
                           const FourierConvergenceOptions& options) {
    std::visit(
        [&](auto& concrete) { assignFourierOptions(concrete, options); },
        layer);
}

template <typename Result, typename SolveFn>
std::vector<Result> runPreparedWavelengthBatch(
    const SolverState& state,
    const std::vector<Real>& wavelengthsUm,
    int workers,
    SolveFn&& solveFn) {
    if (wavelengthsUm.empty()) {
        return {};
    }

    const StackBuilder builder = makeStackBuilder(state);
    const PeriodicTensorCache staticCache = builder.hasPeriodicLayers()
        ? builder.makeStaticPeriodicCache(wavelengthsUm.front())
        : PeriodicTensorCache{};
    const PeriodicTensorCache* staticCachePtr = staticCache.empty()
        ? nullptr
        : &staticCache;
    const bool hasDynamicPeriodicLayers = builder.hasDynamicPeriodicLayers();

    std::vector<Result> out(wavelengthsUm.size());
    runIndexedJobs(wavelengthsUm.size(), workers, [&](std::size_t index) {
        const Real wavelengthUm = wavelengthsUm[index];
        PeriodicTensorCache dynamicCache = hasDynamicPeriodicLayers
            ? builder.makePeriodicTensorCache(wavelengthUm, staticCachePtr)
            : PeriodicTensorCache{};
        const PeriodicTensorCache* cache = hasDynamicPeriodicLayers
            ? (dynamicCache.empty() ? nullptr : &dynamicCache)
            : staticCachePtr;
        PreparedStack stack = prepareStackFromState(
            state,
            builder,
            wavelengthUm,
            state.thetaDeg,
            state.phiDeg,
            cache);
        out[index] = solveFn(stack, wavelengthUm);
    });
    return out;
}

SParameterResult makeSParameterResult(
    const SolverState& state,
    PreparedStack stack,
    Real thetaDeg,
    Real phiDeg) {
    SMatrix smatrix = computeStackSmatrix(stack.media, state.stackingAlgorithm);
    SParameterResult result;
    result.S11 = std::move(smatrix.S11);
    result.S12 = std::move(smatrix.S12);
    result.S21 = std::move(smatrix.S21);
    result.S22 = std::move(smatrix.S22);
    result.orders = stack.basis.orders;
    result.centerIdx = stack.centerIdx;
    result.wavelengthUm = state.wavelengthUm;
    result.thetaDeg = thetaDeg;
    result.phiDeg = phiDeg;
    result.N = stack.totalHarmonics;
    return result;
}

Real absorptivity(const SpectrumResult& result) {
    return Real{1.0} - result.rTotal - result.tTotal;
}

} // namespace

DirectionalThermalChannelResult makeDirectionalThermalChannelResult(
    const TopDirectionalThermalChannels& channel,
    const PreparedStack& stack,
    Real wavelengthUm,
    Real thetaDeg,
    Real phiDeg) {
    const std::size_t N = static_cast<std::size_t>(stack.totalHarmonics);
    const std::size_t te0 = static_cast<std::size_t>(stack.centerIdx);
    const std::size_t tm0 = N + te0;
    if (tm0 >= channel.absorptivity.size() ||
        channel.absorptivity.size() != channel.emissivity.size() ||
        channel.emissivity.size() != channel.incidentScattering.size() ||
        channel.emissivity.size() != channel.outgoingScattering.size() ||
        channel.teTmAbsorptivityCoherence.size() != N ||
        channel.teTmEmissivityCoherence.size() != N) {
        throw std::logic_error(
            "directional thermal-channel result does not match the retained harmonic basis");
    }

    const auto circularProjection = [](Real te,
                                       Real tm,
                                       Complex teTm,
                                       bool lcp) {
        const Real helicityTerm = std::imag(teTm);
        return clampThermalDeficit(
            Real{0.5} * (te + tm) + (lcp ? -helicityTerm : helicityTerm));
    };
    const Real lcpAbsorptivity = circularProjection(
        channel.absorptivity[te0],
        channel.absorptivity[tm0],
        channel.teTmAbsorptivityCoherence[te0],
        true);
    const Real rcpAbsorptivity = circularProjection(
        channel.absorptivity[te0],
        channel.absorptivity[tm0],
        channel.teTmAbsorptivityCoherence[te0],
        false);
    const Real lcpEmissivity = circularProjection(
        channel.emissivity[te0],
        channel.emissivity[tm0],
        channel.teTmEmissivityCoherence[te0],
        true);
    const Real rcpEmissivity = circularProjection(
        channel.emissivity[te0],
        channel.emissivity[tm0],
        channel.teTmEmissivityCoherence[te0],
        false);

    return {
        channel.absorptivity[te0],
        channel.absorptivity[tm0],
        channel.emissivity[te0],
        channel.emissivity[tm0],
        channel.incidentScattering[te0],
        channel.incidentScattering[tm0],
        channel.outgoingScattering[te0],
        channel.outgoingScattering[tm0],
        lcpAbsorptivity,
        rcpAbsorptivity,
        lcpEmissivity,
        rcpEmissivity,
        Real{1.0} - lcpAbsorptivity,
        Real{1.0} - rcpAbsorptivity,
        Real{1.0} - lcpEmissivity,
        Real{1.0} - rcpEmissivity,
        stack.centerIdx,
        wavelengthUm,
        thetaDeg,
        phiDeg,
        stack.totalHarmonics,
    };
}

void RcwaSolver::setWavelength(Real lambdaUm) {
    mState.wavelengthUm = lambdaUm;
}

void RcwaSolver::setIncidence(Real thetaDeg, Real phiDeg) {
    SolverState& s = mState;
    s.thetaDeg = thetaDeg;
    s.phiDeg = phiDeg;
}

void RcwaSolver::setHarmonicCount(int harmonicCount, LatticeTruncation truncation) {
    SolverState& s = mState;
    s.harmonicCount = harmonicCount;
    s.orderX = 0;
    s.orderY = 0;
    s.harmonicCountMode = true;
    s.truncation = truncation;
}

void RcwaSolver::setHarmonicOrders(int orderX,
                                     int orderY,
                                     LatticeTruncation truncation) {
    SolverState& s = mState;
    s.harmonicCount = 0;
    s.orderX = orderX;
    s.orderY = orderY;
    s.harmonicCountMode = false;
    s.truncation = truncation;
}

void RcwaSolver::setPolarization(Polarization pol) {
    mState.pol = pol;
}

void RcwaSolver::setStackingAlgorithm(StackingAlgorithm algorithm) {
    switch (algorithm) {
    case StackingAlgorithm::ScatteringMatrix:
    case StackingAlgorithm::EnhancedTransmittanceMatrix:
        mState.stackingAlgorithm = algorithm;
        return;
    }
    throw std::invalid_argument("unsupported RCWA stacking algorithm");
}

StackingAlgorithm RcwaSolver::stackingAlgorithm() const noexcept {
    return mState.stackingAlgorithm;
}

void RcwaSolver::setFourierConvergenceOptions(FourierConvergenceOptions options) {
    validateFourierConvergenceOptions(options);
    SolverState& s = mState;
    s.fourierOptions = options;
    for (LayerSpec& layer : s.layers) {
        assignFourierOptions(layer, options);
    }
}

const FourierConvergenceOptions& RcwaSolver::fourierConvergenceOptions() const {
    return mState.fourierOptions;
}

void RcwaSolver::setSuperstrate(Material m) {
    mState.superstrate = std::move(m);
}

void RcwaSolver::setSubstrate(Material m) {
    mState.substrate = std::move(m);
}

void RcwaSolver::addLayer(LayerSpec layer) {
    assignFourierOptions(layer, mState.fourierOptions);
    mState.layers.push_back(std::move(layer));
}

void RcwaSolver::addUniformLayer(Material mat, Real thicknessUm) {
    mState.layers.push_back(UniformLayer{std::move(mat), thicknessUm});
}

void RcwaSolver::addGratingLayer(GratingLayer g) {
    g.fourierOptions = mState.fourierOptions;
    mState.layers.push_back(std::move(g));
}

void RcwaSolver::addAdaptiveTaperedGratingLayer(AdaptiveTaperedGratingLayer layer) {
    for (auto& slice : expandAdaptiveTaperedGratingLayer(layer)) {
        slice.fourierOptions = mState.fourierOptions;
        mState.layers.push_back(std::move(slice));
    }
}

void RcwaSolver::addAdaptiveProfiledGratingLayer(AdaptiveProfiledGratingLayer layer) {
    for (auto& slice : expandAdaptiveProfiledGratingLayer(layer)) {
        slice.fourierOptions = mState.fourierOptions;
        mState.layers.push_back(std::move(slice));
    }
}

void RcwaSolver::addPeriodicLayer2d(PeriodicLayer2D layer) {
    layer.fourierOptions = mState.fourierOptions;
    mState.layers.push_back(std::move(layer));
}

void RcwaSolver::addPatternedLayer2d(PatternedLayer2D layer) {
    layer.fourierOptions = mState.fourierOptions;
    mState.layers.push_back(std::move(layer));
}

void RcwaSolver::addPrecomputedPeriodicLayer2d(PrecomputedPeriodicLayer2D layer) {
    PrecomputedPeriodicLayer2DPtr immutableLayer =
        std::make_shared<const PrecomputedPeriodicLayer2D>(std::move(layer));
    mState.layers.emplace_back(std::move(immutableLayer));
}

void RcwaSolver::addPrecomputedPeriodicLayer2d(PrecomputedPeriodicLayer2DPtr layer) {
    mState.layers.emplace_back(std::move(layer));
}

void RcwaSolver::clearLayers() {
    mState.layers.clear();
}

SpectrumResult RcwaSolver::solve() const {
    return solveSpectrumOnly();
}

SpectrumResult RcwaSolver::solveSpectrumOnly() const {
    const SolverState& s = mState;
    PreparedStack stack = prepareStackFromState(s);
    auto results = computeStackEfficienciesForPolarizations(
        stack.media,
        stack.totalHarmonics,
        stack.centerIdx,
        {s.pol},
        s.stackingAlgorithm);
    return makeSpectrumResult(
        stack,
        std::move(results.front()),
        s.wavelengthUm,
        s.thetaDeg,
        s.phiDeg);
}

std::vector<SpectrumResult> RcwaSolver::solveSpectrumOnlyForPolarizations(
    const std::vector<Polarization>& polarizations) const {
    if (polarizations.empty()) {
        return {};
    }
    const SolverState& s = mState;
    PreparedStack stack = prepareStackFromState(s);
    auto diffraction = computeStackEfficienciesForPolarizations(
        stack.media,
        stack.totalHarmonics,
        stack.centerIdx,
        polarizations,
        s.stackingAlgorithm);

    std::vector<SpectrumResult> results;
    results.reserve(polarizations.size());
    for (auto& d : diffraction) {
        results.push_back(
            makeSpectrumResult(stack, std::move(d), s.wavelengthUm, s.thetaDeg, s.phiDeg));
    }
    return results;
}

SParameterResult RcwaSolver::solveSParameters() const {
    const SolverState& s = mState;
    return makeSParameterResult(
        s,
        prepareStackFromState(s),
        s.thetaDeg,
        s.phiDeg);
}

SParameterResult RcwaSolver::solveSParametersAnalyticContinuationAtGamma() const {
    const SolverState& s = mState;
    const StackBuilder builder = makeStackBuilder(s);
    return makeSParameterResult(
        s,
        prepareStackFromState(
            s,
            builder,
            s.wavelengthUm,
            Real{0},
            Real{0},
            nullptr,
            true),
        Real{0},
        Real{0});
}

SpectrumResult RcwaSolver::findAbsorptivityPeak(
    Real wavelengthMinUm,
    Real wavelengthMaxUm,
    Polarization polarization,
    int gridPoints,
    int refinements,
    int workers) const {
    if (!std::isfinite(wavelengthMinUm) || !std::isfinite(wavelengthMaxUm) ||
        wavelengthMinUm <= Real{0.0} || wavelengthMaxUm <= wavelengthMinUm) {
        throw std::invalid_argument(
            "absorptivity peak wavelength bracket must be finite, positive, and increasing");
    }
    if (polarization != Polarization::TE && polarization != Polarization::TM) {
        throw std::invalid_argument(
            "absorptivity peak search requires TE or TM polarization");
    }
    if (gridPoints < 5 || gridPoints > 1001) {
        throw std::invalid_argument(
            "absorptivity peak grid points must lie in [5, 1001]");
    }
    if (refinements < 1 || refinements > 10) {
        throw std::invalid_argument(
            "absorptivity peak refinements must lie in [1, 10]");
    }

    Real lower = wavelengthMinUm;
    Real upper = wavelengthMaxUm;
    std::vector<Real> wavelengths;
    std::vector<SpectrumResult> spectra;
    std::size_t peakIndex{};
    for (int refinement = 0; refinement < refinements; ++refinement) {
        wavelengths.resize(static_cast<std::size_t>(gridPoints));
        const Real step = (upper - lower) / static_cast<Real>(gridPoints - 1);
        for (int point = 0; point < gridPoints; ++point) {
            wavelengths[static_cast<std::size_t>(point)] =
                lower + static_cast<Real>(point) * step;
        }
        spectra = solveSpectrumBatchOnly(
            wavelengths,
            std::vector<Polarization>{polarization},
            workers);
        peakIndex = 0;
        Real peakValue = -std::numeric_limits<Real>::infinity();
        for (std::size_t index = 0; index < spectra.size(); ++index) {
            const Real value = absorptivity(spectra[index]);
            if (value > peakValue) {
                peakValue = value;
                peakIndex = index;
            }
        }
        if (peakIndex == 0 || peakIndex + 1 == spectra.size()) {
            throw std::runtime_error(
                "absorptivity maximum lies on the wavelength bracket boundary");
        }
        lower = wavelengths[peakIndex - 1];
        upper = wavelengths[peakIndex + 1];
    }

    const Real yMinus = absorptivity(spectra[peakIndex - 1]);
    const Real yZero = absorptivity(spectra[peakIndex]);
    const Real yPlus = absorptivity(spectra[peakIndex + 1]);
    const Real denominator = yMinus - Real{2.0} * yZero + yPlus;
    Real offset{};
    if (denominator != Real{0.0}) {
        offset = Real{0.5} * (yMinus - yPlus) / denominator;
        offset = std::clamp(offset, Real{-1.0}, Real{1.0});
    }
    const Real step = wavelengths[1] - wavelengths[0];
    const Real peakWavelength = wavelengths[peakIndex] + offset * step;
    RcwaSolver peakSolver = *this;
    peakSolver.setWavelength(peakWavelength);
    peakSolver.setPolarization(polarization);
    return peakSolver.solveSpectrumOnly();
}

ZeroOrderAmplitudeResult RcwaSolver::solveZeroOrderAmplitudes() const {
    const SolverState& s = mState;
    PreparedStack stack = prepareStackFromState(s);
    return makeZeroOrderAmplitudeResult(
        stack,
        computeZeroOrderAmplitudes(
            stack.media,
            stack.totalHarmonics,
            stack.centerIdx,
            s.stackingAlgorithm),
        s.wavelengthUm,
        s.thetaDeg,
        s.phiDeg);
}

std::vector<ZeroOrderAmplitudeResult> RcwaSolver::solveZeroOrderAmplitudesBatchOnly(
    const std::vector<Real>& wavelengthsUm) const {
    return solveZeroOrderAmplitudesBatchOnly(wavelengthsUm, 1);
}

std::vector<ZeroOrderAmplitudeResult> RcwaSolver::solveZeroOrderAmplitudesBatchOnly(
    const std::vector<Real>& wavelengthsUm,
    int workers) const {
    const SolverState& s = mState;
    return runPreparedWavelengthBatch<ZeroOrderAmplitudeResult>(
        s,
        wavelengthsUm,
        workers,
        [&](const PreparedStack& stack, Real wavelengthUm) {
            return makeZeroOrderAmplitudeResult(
                stack,
                computeZeroOrderAmplitudes(
                    stack.media,
                    stack.totalHarmonics,
                    stack.centerIdx,
                    s.stackingAlgorithm),
                wavelengthUm,
                s.thetaDeg,
                s.phiDeg);
        });
}

DirectionalThermalChannelResult RcwaSolver::solveDirectionalThermalChannels() const {
    const SolverState& s = mState;
    const StackBuilder builder = makeStackBuilder(s);
    builder.validateThermalPassivity(
        s.wavelengthUm, s.superstrate, s.substrate);
    PreparedStack stack = prepareStackFromState(
        s,
        builder,
        s.wavelengthUm,
        s.thetaDeg,
        s.phiDeg);
    TopDirectionalThermalChannels channel =
        computeStackTotalsAndTopDirectionalThermalChannels(
            stack.media,
            stack.totalHarmonics,
            stack.centerIdx,
            {},
            s.stackingAlgorithm).thermal;
    return makeDirectionalThermalChannelResult(
        channel,
        stack,
        s.wavelengthUm,
        s.thetaDeg,
        s.phiDeg);
}

std::vector<DirectionalThermalChannelResult>
RcwaSolver::solveDirectionalThermalChannelsBatchOnly(
    const std::vector<Real>& wavelengthsUm) const {
    return solveDirectionalThermalChannelsBatchOnly(wavelengthsUm, 1);
}

std::vector<DirectionalThermalChannelResult>
RcwaSolver::solveDirectionalThermalChannelsBatchOnly(
    const std::vector<Real>& wavelengthsUm,
    int workers) const {
    const SolverState& s = mState;
    const StackBuilder passivityBuilder = makeStackBuilder(s);
    for (const Real wavelengthUm : wavelengthsUm) {
        passivityBuilder.validateThermalPassivity(
            wavelengthUm, s.superstrate, s.substrate);
    }
    return runPreparedWavelengthBatch<DirectionalThermalChannelResult>(
        s,
        wavelengthsUm,
        workers,
        [&](const PreparedStack& stack, Real wavelengthUm) {
            TopDirectionalThermalChannels channel =
                computeStackTotalsAndTopDirectionalThermalChannels(
                    stack.media,
                    stack.totalHarmonics,
                    stack.centerIdx,
                    {},
                    s.stackingAlgorithm).thermal;
            return makeDirectionalThermalChannelResult(
                channel,
                stack,
                wavelengthUm,
                s.thetaDeg,
                s.phiDeg);
        });
}

} // namespace rcwa
