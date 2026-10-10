#include "rcwa/solver.hpp"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>

#include "rcwa/fourier.hpp"
#include "rcwa/engine.hpp"

namespace rcwa {
void RcwaSolver::setPeriod(Vec2 periodUm) {
    requirePositive(periodUm.x,"period_x");
    requirePositive(periodUm.y,"period_y");
    mState.periodUm=periodUm;
}

void RcwaSolver::setHarmonicRanges(HarmonicRanges ranges) {
    (void)makeHarmonicBasisRanges(ranges);
    mState.harmonicRanges=ranges;
}

void RcwaSolver::setComputationOptions(ComputationOptions options) {
    if(options.symmetry.xUm) requireFinite(*options.symmetry.xUm,"x mirror");
    if(options.symmetry.yUm) requireFinite(*options.symmetry.yUm,"y mirror");
    if ((options.scatteringMemory.budgetBytes && options.scatteringMemory.budgetBytes<4096) ||
        !options.scatteringMemory.blockSize)
        throw std::invalid_argument("scattering workspace budget must be zero or >=4096; block size must be positive");
    if ((options.fieldMemory.budgetBytes && options.fieldMemory.budgetBytes<4096) || !options.fieldMemory.blockSize)
        throw std::invalid_argument("field workspace budget must be zero or >=4096; block size must be positive");
    mState.computation=std::move(options);
}

namespace {

void assignFourierOptions(LayerSpec& layer,
                           const FourierConvergenceOptions& options) {
    std::visit(
        [&](auto& concrete) {
            if constexpr (requires { concrete.fourierOptions; }) {
                concrete.fourierOptions = options;
            }
        },
        layer);
}

void appendLayer(SolverState& state, LayerSpec layer) {
    assignFourierOptions(layer, state.fourierOptions);
    state.layers.push_back(std::move(layer));
}

SMatrix makePerfectBoundarySmatrix(const PreparedStack& stack,
                                    PerfectBoundary boundary) {
    const SMatrix complete = computeStackSmatrix(stack.media);
    Matrix reflection = terminateSMatrixAtBottom(
        complete,
        computePerfectBoundaryReflection(stack.media.back(), boundary));
    const std::size_t block = reflection.rows();
    return {
        std::move(reflection),
        Matrix::zeros(block, block),
        Matrix::zeros(block, block),
        Matrix::zeros(block, block),
    };
}

} // namespace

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
    s.harmonicRanges.reset();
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
    s.harmonicRanges.reset();
    s.harmonicCountMode = false;
    s.truncation = truncation;
}

void RcwaSolver::setPolarization(Polarization pol) {
    mState.pol = pol;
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
    appendLayer(mState, std::move(layer));
}

void RcwaSolver::addUniformLayer(Material mat, Real thicknessUm) {
    appendLayer(mState, UniformLayer{std::move(mat), thicknessUm});
}

void RcwaSolver::addGratingLayer(GratingLayer g) {
    appendLayer(mState, std::move(g));
}

void RcwaSolver::addAdaptiveTaperedGratingLayer(AdaptiveTaperedGratingLayer layer) {
    for (auto& slice : expandAdaptiveTaperedGratingLayer(layer)) {
        appendLayer(mState, std::move(slice));
    }
}

void RcwaSolver::addAdaptiveProfiledGratingLayer(AdaptiveProfiledGratingLayer layer) {
    for (auto& slice : expandAdaptiveProfiledGratingLayer(layer)) {
        appendLayer(mState, std::move(slice));
    }
}

void RcwaSolver::addPeriodicLayer2d(PeriodicLayer2D layer) {
    appendLayer(mState, std::move(layer));
}

void RcwaSolver::addPatternedLayer2d(PatternedLayer2D layer) {
    appendLayer(mState, std::move(layer));
}

void RcwaSolver::addConductorLayer(ConductorLayer layer) {
    validateConductorLayer(layer);
    appendLayer(mState, std::move(layer));
}

void RcwaSolver::addPrecomputedPeriodicLayer2d(PrecomputedPeriodicLayer2D layer) {
    PrecomputedPeriodicLayer2DPtr immutableLayer =
        std::make_shared<const PrecomputedPeriodicLayer2D>(std::move(layer));
    appendLayer(mState, std::move(immutableLayer));
}

void RcwaSolver::addPrecomputedPeriodicLayer2d(PrecomputedPeriodicLayer2DPtr layer) {
    appendLayer(mState, std::move(layer));
}

void RcwaSolver::clearLayers() {
    mState.layers.clear();
}

SpectrumResult RcwaSolver::solveSpectrumWithPerfectBoundary(
    PerfectBoundary boundary) const {
    const ComputationScope scope(mState.computation);
    const SolverState& s = mState;
    const StackEngine engine(s);
    PreparedStack stack = engine.prepare();
    const SMatrix terminated = makePerfectBoundarySmatrix(stack, boundary);
    auto diffraction = computeStackEfficienciesForPolarizations(
        stack.media,
        stack.totalHarmonics,
        stack.centerIdx,
        std::vector<Polarization>{s.pol},
        terminated);
    return makeSpectrumResult(
        stack,
        std::move(diffraction.front()),
        s.wavelengthUm,
        s.thetaDeg,
        s.phiDeg);
}

SParameterResult RcwaSolver::solveSParameters() const {
    const SolverState& s = mState;
    const StackEngine engine(s);
    return makeSParameterResult(
        engine.scattering(engine.prepare()),
        engine.builder().geometry(),
        s.wavelengthUm,
        s.thetaDeg,
        s.phiDeg);
}

SParameterResult RcwaSolver::solveRepeatedSParameters(std::uint64_t repetitions) const {
    const auto [topEps, topMu] = mState.superstrate.tensors(mState.wavelengthUm);
    const auto [bottomEps, bottomMu] = mState.substrate.tensors(mState.wavelengthUm);
    for (std::size_t r=0; r<3; ++r) for (std::size_t c=0; c<3; ++c) {
        if (topEps(r,c) != bottomEps(r,c) || topMu(r,c) != bottomMu(r,c))
            throw std::invalid_argument("repeated S parameters require identical exterior material tensors");
    }
    auto result = solveSParameters();
    auto repeated = repeatSMatrix({std::move(result.S11), std::move(result.S12),
                                  std::move(result.S21), std::move(result.S22)}, repetitions);
    result.S11 = std::move(repeated.S11); result.S12 = std::move(repeated.S12);
    result.S21 = std::move(repeated.S21); result.S22 = std::move(repeated.S22);
    return result;
}

SParameterResult RcwaSolver::solveSParametersWithPerfectBoundary(
    PerfectBoundary boundary) const {
    const ComputationScope scope(mState.computation);
    const SolverState& s = mState;
    const StackEngine engine(s);
    PreparedStack stack = engine.prepare();
    // The terminated lower port has zero transmission and only S11 is nonzero.
    return makeSParameterResult(makePerfectBoundarySmatrix(stack, boundary),
                                engine.builder().geometry(), s.wavelengthUm,
                                s.thetaDeg, s.phiDeg);
}

SParameterResult RcwaSolver::solveSParametersAnalyticContinuationAtGamma() const {
    return solveSParametersAnalyticContinuation(Real{0}, Real{0});
}

SParameterResult RcwaSolver::solveSParametersAnalyticContinuation(
    Complex blochKxReduced,
    Complex blochKyReduced,
    std::optional<Vec2> periodUm) const {
    const ComputationScope scope(mState.computation);
    const SolverState& s = mState;
    const StackBuilder builder = makeStackBuilder(s, periodUm);
    const PreparedStack stack = prepareStackFromState(
        s, builder, s.wavelengthUm, Real{0}, Real{0}, nullptr, true,
        blochKxReduced, blochKyReduced);
    return makeSParameterResult(computeStackSmatrix(stack.media), builder.geometry(),
                                s.wavelengthUm, Real{0}, Real{0});
}

} // namespace rcwa
