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

template <typename Result>
struct SpectrumBatchDispatch;

template <>
struct SpectrumBatchDispatch<SpectrumResult> {
    [[nodiscard]] static std::vector<SpectrumResult> runAngles(
        const StackBuilder& builder,
        const Material& superstrate,
        const Material& substrate,
        const std::vector<Real>& thetaDegs,
        Real phiDeg,
        const std::vector<Real>& wavelengthsUm,
        std::vector<Polarization> polarizations,
        int workers) {
        return runSpectrumBatch(
            builder,
            superstrate,
            substrate,
            thetaDegs,
            phiDeg,
            wavelengthsUm,
            std::move(polarizations),
            workers);
    }

    [[nodiscard]] static std::vector<SpectrumResult> runAnglePolarizations(
        const StackBuilder& builder,
        const Material& superstrate,
        const Material& substrate,
        const std::vector<SpectrumAnglePolarization>& requests,
        Real phiDeg,
        const std::vector<Real>& wavelengthsUm,
        int workers) {
        return runAnglePolBatch(
            builder,
            superstrate,
            substrate,
            requests,
            phiDeg,
            wavelengthsUm,
            workers);
    }
};

template <>
struct SpectrumBatchDispatch<SpectrumTotalsResult> {
    [[nodiscard]] static std::vector<SpectrumTotalsResult> runAngles(
        const StackBuilder& builder,
        const Material& superstrate,
        const Material& substrate,
        const std::vector<Real>& thetaDegs,
        Real phiDeg,
        const std::vector<Real>& wavelengthsUm,
        std::vector<Polarization> polarizations,
        int workers) {
        return runSpectrumTotalsBatch(
            builder,
            superstrate,
            substrate,
            thetaDegs,
            phiDeg,
            wavelengthsUm,
            std::move(polarizations),
            workers);
    }

    [[nodiscard]] static std::vector<SpectrumTotalsResult> runAnglePolarizations(
        const StackBuilder& builder,
        const Material& superstrate,
        const Material& substrate,
        const std::vector<SpectrumAnglePolarization>& requests,
        Real phiDeg,
        const std::vector<Real>& wavelengthsUm,
        int workers) {
        return runAnglePolTotalsBatch(
            builder,
            superstrate,
            substrate,
            requests,
            phiDeg,
            wavelengthsUm,
            workers);
    }
};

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
    SMatrix smatrix = computeStackSmatrix(stack.media);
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

RcwaSolver::RcwaSolver()
    : mState(std::make_unique<SolverState>()) {}

RcwaSolver::RcwaSolver(const RcwaSolver& other)
    : mState(std::make_unique<SolverState>(
          other.mState ? *other.mState : SolverState{})) {}

RcwaSolver& RcwaSolver::operator=(const RcwaSolver& other) {
    if (this == &other) {
        return *this;
    }
    if (!mState) {
        mState = std::make_unique<SolverState>(
            other.mState ? *other.mState : SolverState{});
    } else if (other.mState) {
        *mState = *other.mState;
    } else {
        *mState = SolverState{};
    }
    return *this;
}

RcwaSolver::RcwaSolver(RcwaSolver&& other) noexcept
    : mState(std::move(other.mState)) {
    if (!mState) {
        mState = std::make_unique<SolverState>();
    }
    if (!other.mState) {
        other.mState = std::make_unique<SolverState>();
    }
}

RcwaSolver& RcwaSolver::operator=(RcwaSolver&& other) noexcept {
    if (this != &other) {
        mState = std::move(other.mState);
        if (!mState) {
            mState = std::make_unique<SolverState>();
        }
        if (!other.mState) {
            other.mState = std::make_unique<SolverState>();
        }
    }
    return *this;
}

RcwaSolver::~RcwaSolver() = default;

SolverState& RcwaSolver::state() {
    if (!mState) {
        mState = std::make_unique<SolverState>();
    }
    return *mState;
}

const SolverState& RcwaSolver::state() const {
    return *mState;
}

void RcwaSolver::setWavelength(Real lambdaUm) {
    state().wavelengthUm = lambdaUm;
}

void RcwaSolver::setIncidence(Real thetaDeg, Real phiDeg) {
    SolverState& s = state();
    s.thetaDeg = thetaDeg;
    s.phiDeg = phiDeg;
}

void RcwaSolver::setHarmonicCount(int harmonicCount, LatticeTruncation truncation) {
    SolverState& s = state();
    s.harmonicCount = harmonicCount;
    s.orderX = 0;
    s.orderY = 0;
    s.harmonicCountMode = true;
    s.truncation = truncation;
}

void RcwaSolver::setHarmonicOrders(int orderX,
                                     int orderY,
                                     LatticeTruncation truncation) {
    SolverState& s = state();
    s.harmonicCount = 0;
    s.orderX = orderX;
    s.orderY = orderY;
    s.harmonicCountMode = false;
    s.truncation = truncation;
}

void RcwaSolver::setPolarization(Polarization pol) {
    state().pol = pol;
}

void RcwaSolver::setFourierConvergenceOptions(FourierConvergenceOptions options) {
    validateFourierConvergenceOptions(options);
    SolverState& s = state();
    s.fourierOptions = options;
    for (LayerSpec& layer : s.layers) {
        assignFourierOptions(layer, options);
    }
}

const FourierConvergenceOptions& RcwaSolver::fourierConvergenceOptions() const {
    return state().fourierOptions;
}

void RcwaSolver::setSuperstrate(Material m) {
    state().superstrate = std::move(m);
}

void RcwaSolver::setSubstrate(Material m) {
    state().substrate = std::move(m);
}

void RcwaSolver::addLayer(LayerSpec layer) {
    assignFourierOptions(layer, state().fourierOptions);
    state().layers.push_back(std::move(layer));
}

void RcwaSolver::addUniformLayer(Material mat, Real thicknessUm) {
    state().layers.push_back(UniformLayer{std::move(mat), thicknessUm});
}

void RcwaSolver::addGratingLayer(GratingLayer g) {
    g.fourierOptions = state().fourierOptions;
    state().layers.push_back(std::move(g));
}

void RcwaSolver::addAdaptiveTaperedGratingLayer(AdaptiveTaperedGratingLayer layer) {
    for (auto& slice : expandAdaptiveTaperedGratingLayer(layer)) {
        slice.fourierOptions = state().fourierOptions;
        state().layers.push_back(std::move(slice));
    }
}

void RcwaSolver::addAdaptiveProfiledGratingLayer(AdaptiveProfiledGratingLayer layer) {
    for (auto& slice : expandAdaptiveProfiledGratingLayer(layer)) {
        slice.fourierOptions = state().fourierOptions;
        state().layers.push_back(std::move(slice));
    }
}

void RcwaSolver::addPeriodicLayer2d(PeriodicLayer2D layer) {
    layer.fourierOptions = state().fourierOptions;
    state().layers.push_back(std::move(layer));
}

void RcwaSolver::addPatternedLayer2d(PatternedLayer2D layer) {
    layer.fourierOptions = state().fourierOptions;
    state().layers.push_back(std::move(layer));
}

void RcwaSolver::addPrecomputedPeriodicLayer2d(PrecomputedPeriodicLayer2D layer) {
    PrecomputedPeriodicLayer2DPtr immutableLayer =
        std::make_shared<const PrecomputedPeriodicLayer2D>(std::move(layer));
    state().layers.emplace_back(std::move(immutableLayer));
}

void RcwaSolver::addPrecomputedPeriodicLayer2d(PrecomputedPeriodicLayer2DPtr layer) {
    state().layers.emplace_back(std::move(layer));
}

void RcwaSolver::clearLayers() {
    state().layers.clear();
}

SpectrumResult RcwaSolver::solve() const {
    return solveSpectrumOnly();
}

SpectrumResult RcwaSolver::solveSpectrumOnly() const {
    const SolverState& s = state();
    PreparedStack stack = prepareStackFromState(s);
    auto results = computeStackEfficienciesForPolarizations(
        stack.media,
        stack.totalHarmonics,
        stack.centerIdx,
        {s.pol});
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
    const SolverState& s = state();
    PreparedStack stack = prepareStackFromState(s);
    auto diffraction = computeStackEfficienciesForPolarizations(
        stack.media,
        stack.totalHarmonics,
        stack.centerIdx,
        polarizations);

    std::vector<SpectrumResult> results;
    results.reserve(polarizations.size());
    for (auto& d : diffraction) {
        results.push_back(
            makeSpectrumResult(stack, std::move(d), s.wavelengthUm, s.thetaDeg, s.phiDeg));
    }
    return results;
}

template <typename Result>
std::vector<Result> RcwaSolver::solveSpectrumBatchOnlyWith(
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    const SolverState& s = state();
    return solveSpectrumBatchForAnglesWith<Result>(
        std::vector<Real>{s.thetaDeg},
        s.phiDeg,
        wavelengthsUm,
        polarizations,
        workers);
}

template <typename Result>
std::vector<Result> RcwaSolver::solveSpectrumBatchForAnglesWith(
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    if (thetaDegs.empty() || wavelengthsUm.empty()) {
        return {};
    }
    const SolverState& s = state();
    std::vector<Polarization> pols =
        polarizations.empty() ? std::vector<Polarization>{s.pol} : polarizations;
    const StackBuilder builder(
        s.harmonicCount,
        s.orderX,
        s.orderY,
        s.harmonicCountMode,
        s.truncation,
        s.layers);
    return SpectrumBatchDispatch<Result>::runAngles(
        builder,
        s.superstrate,
        s.substrate,
        thetaDegs,
        phiDeg,
        wavelengthsUm,
        std::move(pols),
        workers);
}

template <typename Result>
std::vector<Result> RcwaSolver::solveSpectrumBatchForAnglePolarizationsWith(
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    int workers) const {
    if (requests.empty() || wavelengthsUm.empty()) {
        return {};
    }
    const SolverState& s = state();
    const StackBuilder builder = makeStackBuilder(s);
    return SpectrumBatchDispatch<Result>::runAnglePolarizations(
        builder,
        s.superstrate,
        s.substrate,
        requests,
        phiDeg,
        wavelengthsUm,
        workers);
}

std::vector<SpectrumResult> RcwaSolver::solveSpectrumBatchOnly(
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations) const {
    return solveSpectrumBatchOnly(wavelengthsUm, polarizations, 1);
}

std::vector<SpectrumResult> RcwaSolver::solveSpectrumBatchOnly(
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    return solveSpectrumBatchOnlyWith<SpectrumResult>(
        wavelengthsUm,
        polarizations,
        workers);
}

std::vector<SpectrumResult> RcwaSolver::solveSpectrumBatchForAngles(
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations) const {
    return solveSpectrumBatchForAngles(thetaDegs, phiDeg, wavelengthsUm, polarizations, 1);
}

std::vector<SpectrumResult> RcwaSolver::solveSpectrumBatchForAngles(
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    return solveSpectrumBatchForAnglesWith<SpectrumResult>(
        thetaDegs,
        phiDeg,
        wavelengthsUm,
        polarizations,
        workers);
}

std::vector<SpectrumResult> RcwaSolver::solveSpectrumBatchForAnglePolarizations(
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm) const {
    return solveSpectrumBatchForAnglePolarizations(requests, phiDeg, wavelengthsUm, 1);
}

std::vector<SpectrumResult> RcwaSolver::solveSpectrumBatchForAnglePolarizations(
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    int workers) const {
    return solveSpectrumBatchForAnglePolarizationsWith<SpectrumResult>(
        requests,
        phiDeg,
        wavelengthsUm,
        workers);
}

std::vector<SpectrumTotalsResult> RcwaSolver::solveSpectrumBatchTotalsOnly(
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations) const {
    return solveSpectrumBatchTotalsOnly(wavelengthsUm, polarizations, 1);
}

std::vector<SpectrumTotalsResult> RcwaSolver::solveSpectrumBatchTotalsOnly(
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    return solveSpectrumBatchOnlyWith<SpectrumTotalsResult>(
        wavelengthsUm,
        polarizations,
        workers);
}

std::vector<SpectrumTotalsResult> RcwaSolver::solveSpectrumBatchTotalsForAngles(
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations) const {
    return solveSpectrumBatchTotalsForAngles(
        thetaDegs,
        phiDeg,
        wavelengthsUm,
        polarizations,
        1);
}

std::vector<SpectrumTotalsResult> RcwaSolver::solveSpectrumBatchTotalsForAngles(
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    return solveSpectrumBatchForAnglesWith<SpectrumTotalsResult>(
        thetaDegs,
        phiDeg,
        wavelengthsUm,
        polarizations,
        workers);
}

std::vector<SpectrumTotalsResult>
RcwaSolver::solveSpectrumBatchTotalsForAnglePolarizations(
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm) const {
    return solveSpectrumBatchTotalsForAnglePolarizations(
        requests,
        phiDeg,
        wavelengthsUm,
        1);
}

std::vector<SpectrumTotalsResult>
RcwaSolver::solveSpectrumBatchTotalsForAnglePolarizations(
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    int workers) const {
    return solveSpectrumBatchForAnglePolarizationsWith<SpectrumTotalsResult>(
        requests,
        phiDeg,
        wavelengthsUm,
        workers);
}

SParameterResult RcwaSolver::solveSParameters() const {
    const SolverState& s = state();
    return makeSParameterResult(
        s,
        prepareStackFromState(s),
        s.thetaDeg,
        s.phiDeg);
}

SParameterResult RcwaSolver::solveSParametersAnalyticContinuationAtGamma() const {
    const SolverState& s = state();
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

ZeroOrderAmplitudeResult RcwaSolver::solveZeroOrderAmplitudes() const {
    const SolverState& s = state();
    PreparedStack stack = prepareStackFromState(s);
    return makeZeroOrderAmplitudeResult(
        stack,
        computeZeroOrderAmplitudes(stack.media, stack.totalHarmonics, stack.centerIdx),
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
    const SolverState& s = state();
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
                    stack.centerIdx),
                wavelengthUm,
                s.thetaDeg,
                s.phiDeg);
        });
}

DirectionalThermalChannelResult RcwaSolver::solveDirectionalThermalChannels() const {
    const SolverState& s = state();
    PreparedStack stack = prepareStackFromState(s);
    TopDirectionalThermalChannels channel =
        computeStackTotalsAndTopDirectionalThermalChannels(
            stack.media,
            stack.totalHarmonics,
            stack.centerIdx,
            {}).thermal;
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
    const SolverState& s = state();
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
                    {}).thermal;
            return makeDirectionalThermalChannelResult(
                channel,
                stack,
                wavelengthUm,
                s.thetaDeg,
                s.phiDeg);
        });
}

SpectrumThermalBatchResult RcwaSolver::solveSpectrumThermalBatchForAngles(
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    if (thetaDegs.empty() || wavelengthsUm.empty()) {
        return {};
    }
    const SolverState& s = state();
    std::vector<Polarization> pols = polarizations.empty()
        ? std::vector<Polarization>{s.pol}
        : polarizations;
    return runSpectrumThermalBatch(
        makeStackBuilder(s),
        s.superstrate,
        s.substrate,
        thetaDegs,
        phiDeg,
        wavelengthsUm,
        std::move(pols),
        workers);
}

} // namespace rcwa
