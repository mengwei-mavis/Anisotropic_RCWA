#pragma once

#include <filesystem>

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
    // Whole-module displacement, shared by every repetition, in physical um.
    Vec2 shiftUm{};
};

// One scattering solve supplies the configured incident spectrum and the
// independent top zero-order thermal channels.
struct PreparedObservables {
    SpectrumResult spectrum;
    DirectionalThermalChannelResult thermal;
};

[[nodiscard]] std::vector<DiffractionAmplitude> samplePreparedDiffraction(
    const SolverState& state, const PreparedStack& ports, const SMatrix& scattering,
    const PlaneWaveExcitation& excitation);
[[nodiscard]] std::vector<DiffractionJonesResult> samplePreparedDiffractionJones(
    const SolverState& state, const PreparedStack& stack, const SMatrix& scattering,
    std::optional<bool> incidentSide, HarmonicIndex incidentOrder);
[[nodiscard]] SpectrumResult incidentSpectrumFromDiffraction(
    const SolverState& state, const std::vector<DiffractionAmplitude>& amplitudes);

// Shared sampler for ordinary and prepared states; no material eigensolve.
[[nodiscard]] FieldGridResult samplePreparedFieldGrid(const SolverState& state,
    const PreparedStack& stack, const PeriodicTensorCache& cache,
    const FieldPlaneRequest& request, const PlaneWaveExcitation& excitation);
struct PreparedFieldResponse {
    std::vector<Matrix> fields;
    std::vector<std::pair<Tensor3,Tensor3>> materials;
};
// Columns are independent simultaneous incident fields. Reuses propagation at
// repeated exact depths and retains the caller's point/column order.
[[nodiscard]] PreparedFieldResponse samplePreparedFieldResponse(const SolverState& state,
    const PreparedStack& stack, const PeriodicTensorCache& cache,
    const std::vector<Vec3>& points, const Matrix& top, const Matrix& bottom);
[[nodiscard]] PowerFluxResult samplePreparedPowerFlux(const SolverState& state,
    const PreparedStack& stack, const PeriodicTensorCache& cache,
    int layer, Real z, const PlaneWaveExcitation& excitation);
[[nodiscard]] std::vector<PowerDensity> samplePreparedPowerDensity(const SolverState& state,
    const PreparedStack& stack, const PeriodicTensorCache& cache,
    const std::vector<Vec3>& points, const PlaneWaveExcitation& excitation);
[[nodiscard]] std::vector<LayerAbsorption> samplePreparedLayerAbsorption(const SolverState& state,
    const PreparedStack& stack, const PeriodicTensorCache& cache,
    int gx, int gy, int gz, const PlaneWaveExcitation& excitation);
[[nodiscard]] std::vector<LayerAbsorption> samplePreparedLayerAbsorption(const SolverState& state,
    const PreparedStack& stack, const PeriodicTensorCache& cache,
    const AbsorptionOptions& options, const PlaneWaveExcitation& excitation);

// V10 res1/res2 separation: freeze wavelength, incidence and material textures,
// then compose profiles and evaluate thicknesses, modules and fields. Owns its
// data independently of the originating solver and supports concurrent reads.
// Ideal-conductor apertures reuse transverse couplings and rebuild the
// thickness-dependent face matching, including runs of touching layers.
class PreparedStackSolver {
public:
    explicit PreparedStackSolver(const SolverState& state);
    [[nodiscard]] const std::vector<Real>& thicknesses() const noexcept;
    [[nodiscard]] const StackGeometry& geometry() const noexcept;
    [[nodiscard]] std::size_t modalBasisBuilds() const noexcept;
    [[nodiscard]] PreparedStackSolver withProfile(const std::vector<std::size_t>& textures,
        const std::vector<Real>& thicknessesUm,
        std::optional<std::size_t> superstrateTexture = {},
        std::optional<std::size_t> substrateTexture = {},
        const std::vector<Vec2>& shiftsUm = {}) const;
    [[nodiscard]] PreparedStackSolver withModules(const std::vector<ProfileModule>& modules) const;
    [[nodiscard]] SParameterResult solveModules(const std::vector<ProfileModule>& modules) const;
    [[nodiscard]] FieldGridResult solveFieldGrid(const std::vector<Real>& thicknessesUm,
        const FieldPlaneRequest& request, const PlaneWaveExcitation& excitation) const;
    [[nodiscard]] PowerFluxResult solvePowerFlux(const std::vector<Real>& thicknessesUm,
        int layer, Real z, const PlaneWaveExcitation& excitation) const;
    [[nodiscard]] std::vector<PowerDensity> solvePowerDensity(const std::vector<Real>& thicknessesUm,
        const std::vector<Vec3>& points, const PlaneWaveExcitation& excitation) const;
    [[nodiscard]] std::vector<LayerAbsorption> solveLayerAbsorption(const std::vector<Real>& thicknessesUm,
        int gx, int gy, int gz, const PlaneWaveExcitation& excitation) const;
    [[nodiscard]] std::vector<LayerAbsorption> solveLayerAbsorption(const std::vector<Real>& thicknessesUm,
        const AbsorptionOptions& options, const PlaneWaveExcitation& excitation) const;
    [[nodiscard]] std::vector<DiffractionAmplitude> solveDiffractionAmplitudes(
        const std::vector<Real>& thicknessesUm, const PlaneWaveExcitation& excitation) const;
    [[nodiscard]] std::vector<DiffractionJonesResult> solveDiffractionJones(
        const std::vector<Real>& thicknessesUm, std::optional<bool> fromBottom = false,
        HarmonicIndex incidentOrder = {}) const;
    [[nodiscard]] std::vector<DiffractionMuellerResult> solveDiffractionMueller(
        const std::vector<Real>& thicknessesUm, std::optional<bool> fromBottom = false,
        HarmonicIndex incidentOrder = {}) const;
    [[nodiscard]] SpectrumResult solveIncidentSpectrum(const std::vector<Real>& thicknessesUm,
        const PlaneWaveExcitation& excitation) const;
    [[nodiscard]] DirectionalThermalChannelResult solveDirectionalThermalChannels(
        const std::vector<Real>& thicknessesUm) const;
    [[nodiscard]] PreparedObservables solveObservables(const std::vector<Real>& thicknessesUm,
        const PlaneWaveExcitation& excitation) const;
    [[nodiscard]] std::vector<PreparedObservables> solveObservablesBatch(
        const std::vector<std::vector<Real>>& profiles, const PlaneWaveExcitation& excitation,
        int workers = 1) const;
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

    // Wavelength-frozen archive. Loading restores modal/Fourier state without
    // rebuilding eigensystems. Unsupported state is rejected atomically.
    void save(const std::filesystem::path& path, const std::string& metadata = {}) const;
    [[nodiscard]] static PreparedStackSolver load(const std::filesystem::path& path,
                                                 std::string* metadata = nullptr);

private:
    struct Data;
    explicit PreparedStackSolver(std::shared_ptr<const Data> data) : mData(std::move(data)) {}
    std::shared_ptr<const Data> mData;
};

}
