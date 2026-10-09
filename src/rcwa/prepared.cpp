#include "rcwa/computation.hpp"
#include "rcwa/prepared.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "rcwa/solver.hpp"

namespace rcwa {

namespace {
Material freezeMaterial(const Material& material, Real wavelength) {
    const auto [eps, mu] = material.tensors(wavelength);
    return Material::anisotropic(material.name(), eps, mu);
}

SolverState freezeState(SolverState state) {
    const auto freeze = [&](Material& material) { material = freezeMaterial(material, state.wavelengthUm); };
    freeze(state.superstrate); freeze(state.substrate);
    for (auto& spec : state.layers) std::visit([&](auto& layer) {
        using T = std::decay_t<decltype(layer)>;
        if constexpr (std::is_same_v<T, UniformLayer>) freeze(layer.material);
        else if constexpr (std::is_same_v<T, GratingLayer>) { freeze(layer.materialRidge); freeze(layer.materialGroove); }
        else if constexpr (std::is_same_v<T, PatternedLayer2D>) {
            freeze(layer.background);
            for (auto& region : layer.regions) freeze(region.material);
        } else if constexpr (std::is_same_v<T, PeriodicLayer2D>) {
            for (auto& material : layer.cells) freeze(material);
        }
    }, spec);
    return state;
}

void validateModules(const std::vector<ProfileModule>& modules, std::size_t textureCount) {
    for (const auto& module : modules) {
        if (module.textures.size() != module.thicknessesUm.size())
            throw std::invalid_argument("module counts must match");
        for (std::size_t i = 0; i < module.textures.size(); ++i) {
            if (module.textures[i] >= textureCount)
                throw std::out_of_range("module texture out of range");
            if (!std::isfinite(module.thicknessesUm[i]) || module.thicknessesUm[i] < 0)
                throw std::invalid_argument("invalid module thickness");
        }
    }
}
}

struct PreparedStackSolver::Data {
    Real wavelengthUm, thetaDeg, phiDeg;
    ComputationOptions computation;
    StackGeometry geometry;
    std::vector<Real> thicknesses;
    std::size_t modalBasisBuilds;
    ThicknessScatteringPlan plan;
    std::vector<LayerModes> media;
    SolverState state;
    DiagonalOperator kx, ky;
    PeriodicTensorCache cache;

    Data(const SolverState& source, PreparedStack stack, PeriodicTensorCache tensors)
        : wavelengthUm(source.wavelengthUm), thetaDeg(source.thetaDeg), phiDeg(source.phiDeg),
          computation(source.computation),
          geometry{std::move(stack.basis), stack.lattice, stack.totalHarmonics, stack.centerIdx},
          thicknesses(finiteLayerThicknesses(source.layers)),
          modalBasisBuilds(stack.finiteLayerModalBasisBuilds),
          plan(stack.media, wavelengthUm), media(std::move(stack.media)), state(source),
          kx(std::move(stack.Kx)), ky(std::move(stack.Ky)), cache(std::move(tensors)) {}

    PreparedStack stackFor(const std::vector<Real>& heights) const {
        if (heights.size() != thicknesses.size()) throw std::invalid_argument("profile thickness count mismatch");
        PreparedStack stack;
        stack.Kx = kx; stack.Ky = ky; stack.basis = geometry.basis;
        stack.lattice = geometry.lattice; stack.totalHarmonics = geometry.totalHarmonics;
        stack.centerIdx = geometry.centerIdx; stack.media = media;
        for (std::size_t i = 0; i < heights.size(); ++i)
            updateLayerPropagation(stack.media[i+1], heights[i], wavelengthUm);
        return stack;
    }
};

PreparedStackSolver::PreparedStackSolver(const SolverState& state) {
    for (const auto& layer : state.layers) {
        if (std::holds_alternative<ConductorLayer>(layer)) {
            throw std::invalid_argument(
                "prepared thickness solves do not support ideal-conductor aperture layers");
        }
    }
    const ComputationScope scope(state.computation);
    const auto frozen = freezeState(state);
    const StackBuilder builder(frozen.harmonicCount, frozen.orderX, frozen.orderY,
        frozen.harmonicCountMode, frozen.truncation, frozen.layers, frozen.periodUm,
        frozen.computation, frozen.harmonicRanges);
    auto cache = builder.makePeriodicTensorCache(frozen.wavelengthUm);
    auto stack = builder.prepare(frozen.wavelengthUm, frozen.thetaDeg, frozen.phiDeg,
        frozen.superstrate, frozen.substrate, &cache);
    mData = std::make_shared<Data>(frozen, std::move(stack), std::move(cache));
}

const std::vector<Real>& PreparedStackSolver::thicknesses() const noexcept {
    return mData->thicknesses;
}

const StackGeometry& PreparedStackSolver::geometry() const noexcept {
    return mData->geometry;
}

std::size_t PreparedStackSolver::modalBasisBuilds() const noexcept {
    return mData->modalBasisBuilds;
}

PreparedStackSolver PreparedStackSolver::withProfile(const std::vector<std::size_t>& textures,
    const std::vector<Real>& heights) const {
    if (textures.size() != heights.size()) throw std::invalid_argument("texture and thickness counts must match");
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    auto state = data.state; state.layers.clear();
    PreparedStack stack;
    stack.Kx = data.kx; stack.Ky = data.ky; stack.basis = data.geometry.basis;
    stack.lattice = data.geometry.lattice; stack.totalHarmonics = data.geometry.totalHarmonics;
    stack.centerIdx = data.geometry.centerIdx;
    PeriodicTensorCache cache;
    state.layers.reserve(textures.size());
    stack.media.reserve(textures.size() + 2);
    cache.reserve(textures.size());
    stack.media.push_back(data.media.front());
    for (std::size_t i = 0; i < textures.size(); ++i) {
        const auto texture = textures[i];
        if (texture >= data.thicknesses.size()) throw std::out_of_range("profile texture index out of range");
        state.layers.push_back(layerWithThickness(data.state.layers[texture], heights[i]));
        stack.media.push_back(layerModesWithThickness(data.media[texture+1], heights[i], data.wavelengthUm));
        cache.push_back(data.cache.at(texture));
    }
    stack.media.push_back(data.media.back());
    return PreparedStackSolver(std::make_shared<Data>(state, std::move(stack), std::move(cache)));
}

PreparedStackSolver PreparedStackSolver::withModules(const std::vector<ProfileModule>& modules) const {
    validateModules(modules, mData->thicknesses.size());
    std::vector<std::size_t> textures;
    std::vector<Real> heights;
    std::size_t total = 0;
    for (const auto& module : modules) {
        if (module.textures.empty()) continue;
        const auto count = checkedProduct(module.textures.size(), module.repetitions, "expanded profile");
        if (count > std::min(textures.max_size(), heights.max_size()) - total)
            throw std::length_error("expanded profile too large");
        total += count;
    }
    textures.reserve(total);
    heights.reserve(total);
    for (const auto& module : modules) {
        if (module.textures.empty()) continue;
        for (std::uint64_t r = 0; r < module.repetitions; ++r) {
            textures.insert(textures.end(), module.textures.begin(), module.textures.end());
            heights.insert(heights.end(), module.thicknessesUm.begin(), module.thicknessesUm.end());
        }
    }
    return withProfile(textures, heights);
}

SParameterResult PreparedStackSolver::solveModules(const std::vector<ProfileModule>& modules) const {
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    validateModules(modules, data.thicknesses.size());
    const auto empty = ThicknessScatteringPlan({data.media.front(), data.media.front()}, data.wavelengthUm).evaluate({});
    auto result = empty;
    for (const auto& module : modules) {
        if (module.repetitions==0 || module.textures.empty()) continue;
        std::vector<LayerModes> media{data.media.front()};
        media.reserve(module.textures.size() + 2);
        for (const auto index : module.textures) {
            media.push_back(data.media[index+1]);
        }
        media.push_back(data.media.front());
        const auto cell = ThicknessScatteringPlan(media, data.wavelengthUm).evaluate(module.thicknessesUm);
        result = cascadeSMatrix(result, repeatSMatrix(cell, module.repetitions));
    }
    const auto boundary = ThicknessScatteringPlan({data.media.front(), data.media.back()}, data.wavelengthUm).evaluate({});
    return makeSParameterResult(cascadeSMatrix(result, boundary), data.geometry,
                                data.wavelengthUm, data.thetaDeg, data.phiDeg);
}

FieldGridResult PreparedStackSolver::solveFieldGrid(const std::vector<Real>& heights,
    const FieldPlaneRequest& request, const PlaneWaveExcitation& excitation) const {
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    const auto stack = data.stackFor(heights);
    auto state = data.state;
    for (std::size_t i = 0; i < heights.size(); ++i) state.layers[i] = layerWithThickness(state.layers[i], heights[i]);
    return samplePreparedFieldGrid(state, stack, data.cache, request, excitation);
}

SParameterResult PreparedStackSolver::solveSParameters(const std::vector<Real>& thicknessesUm) const {
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    return makeSParameterResult(data.plan.evaluate(thicknessesUm), data.geometry,
                                data.wavelengthUm, data.thetaDeg, data.phiDeg);
}

SParameterResult PreparedStackSolver::solveComplexThickness(const std::vector<Complex>& heights) const {
    const ComputationScope scope(mData->computation);
    return makeSParameterResult(mData->plan.evaluateComplex(heights), mData->geometry,
                                mData->wavelengthUm, mData->thetaDeg, mData->phiDeg);
}

TruncatedScattering PreparedStackSolver::solveTruncated(const std::vector<Real>& heights, Real cutoff) const {
    const ComputationScope scope(mData->computation);
    return mData->plan.evaluateTruncated(heights, cutoff);
}

std::vector<SpectrumResult> PreparedStackSolver::solveSpectrum(
    const std::vector<Real>& thicknessesUm, const std::vector<Polarization>& polarizations) const {
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    const auto s = data.plan.evaluate(thicknessesUm);
    // Preserve the existing conditioning fallback. Only that exceptional
    // branch needs a copy of interior eigenvectors with updated phases.
    std::vector<LayerModes> fallback;
    if (requiresStackAmplitudeSolve(s)) {
        fallback = data.media;
        for (std::size_t i = 0; i < thicknessesUm.size(); ++i) {
            updateLayerPropagation(fallback[i + 1], thicknessesUm[i], data.wavelengthUm);
        }
    }
    auto diffraction = computeStackEfficienciesForPolarizations(
        fallback.empty() ? data.media : fallback,
        data.geometry.totalHarmonics, data.geometry.centerIdx, polarizations, s);
    std::vector<SpectrumResult> results;
    results.reserve(diffraction.size());
    for (auto& item : diffraction) {
        results.push_back(makeSpectrumResult(data.geometry, std::move(item),
            data.wavelengthUm, data.thetaDeg, data.phiDeg));
    }
    return results;
}

std::vector<SpectrumResult> PreparedStackSolver::solveSpectrumBatch(
    const std::vector<std::vector<Real>>& thicknessesUm,
    const std::vector<Polarization>& polarizations, int workers) const {
    std::vector<SpectrumResult> results(checkedProduct(
        thicknessesUm.size(), polarizations.size(), "prepared thickness spectrum"));
    runIndexedJobs(thicknessesUm.size(), workers, [&](std::size_t i) {
        auto rows = solveSpectrum(thicknessesUm[i], polarizations);
        std::move(rows.begin(), rows.end(), results.begin() + i * polarizations.size());
    });
    return results;
}

PreparedStackSolver RcwaSolver::prepareStackSolver() const {
    return PreparedStackSolver(mState);
}

} // namespace rcwa
