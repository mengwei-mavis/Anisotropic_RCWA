#pragma once

#include "rcwa/computation.hpp"
#include "rcwa/geometry.hpp"
#include "rcwa/results.hpp"
#include "rcwa/field.hpp"
#include "rcwa/excitation.hpp"

namespace rcwa {

struct SolverState;

struct ProfileModule {
    std::vector<std::size_t> textures;
    std::vector<Real> thicknessesUm;
    std::uint64_t repetitions{1};
};

// Shared sampler for ordinary and prepared states; no material eigensolve.
[[nodiscard]] FieldGridResult samplePreparedFieldGrid(const SolverState& state,
    const PreparedStack& stack, const PeriodicTensorCache& cache,
    const FieldPlaneRequest& request, const PlaneWaveExcitation& excitation);

// V10 res1/res2 separation: freeze wavelength, incidence and material textures,
// then compose profiles and evaluate thicknesses, modules and fields. Owns its
// data independently of the originating solver and supports concurrent reads.
// Ideal-conductor apertures are not supported here.
class PreparedStackSolver {
public:
    explicit PreparedStackSolver(const SolverState& state);
    [[nodiscard]] const std::vector<Real>& thicknesses() const noexcept;
    [[nodiscard]] const StackGeometry& geometry() const noexcept;
    [[nodiscard]] std::size_t modalBasisBuilds() const noexcept;
    [[nodiscard]] PreparedStackSolver withProfile(const std::vector<std::size_t>& textures,
        const std::vector<Real>& thicknessesUm) const;
    [[nodiscard]] PreparedStackSolver withModules(const std::vector<ProfileModule>& modules) const;
    [[nodiscard]] SParameterResult solveModules(const std::vector<ProfileModule>& modules) const;
    [[nodiscard]] FieldGridResult solveFieldGrid(const std::vector<Real>& thicknessesUm,
        const FieldPlaneRequest& request, const PlaneWaveExcitation& excitation) const;
    [[nodiscard]] SParameterResult solveSParameters(const std::vector<Real>& thicknessesUm) const;
    [[nodiscard]] SParameterResult solveComplexThickness(const std::vector<Complex>& thicknessesUm) const;
    [[nodiscard]] TruncatedScattering solveTruncated(const std::vector<Real>& thicknessesUm, Real cutoff) const;
    [[nodiscard]] std::vector<SpectrumResult> solveSpectrum(
        const std::vector<Real>& thicknessesUm,
        const std::vector<Polarization>& polarizations) const;
    // Output is profile-major, then polarization. A profile shares one S solve.
    [[nodiscard]] std::vector<SpectrumResult> solveSpectrumBatch(
        const std::vector<std::vector<Real>>& thicknessesUm,
        const std::vector<Polarization>& polarizations, int workers = 1) const;

private:
    struct Data;
    explicit PreparedStackSolver(std::shared_ptr<const Data> data) : mData(std::move(data)) {}
    std::shared_ptr<const Data> mData;
};

} // namespace rcwa
