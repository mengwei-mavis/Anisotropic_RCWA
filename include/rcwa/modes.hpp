#pragma once
#include "rcwa/geometry.hpp"
#include "rcwa/field.hpp"

namespace rcwa {
struct SolverState;
// A solved snapshot: mode fields reuse modes and material operators without
// repeating an eigensolve. z increases downwards; exp(-i omega t).
class ModeSolution {
  public:
    Real wavelengthUm{}, periodZUm{};
    std::vector<Complex> effectiveIndices, multipliers;
    std::vector<Real> residuals, fluxes;
    std::vector<int> directions;
    std::vector<bool> finite;
    Matrix tangentialModes;
    HarmonicBasis basis;
    [[nodiscard]] Matrix fields(std::size_t mode, const std::vector<Vec3> &points,
                                bool periodicPart = false) const;
    // Implementation state retains a complete, immutable physical snapshot.
    PreparedStack stack;
    std::vector<LayerSpec> layers;
    std::vector<TensorFourierMatrices> tensors;
    Matrix portModes, leftPortModes, pencilA, pencilB;
    bool repeatedCell{};
    FieldReconstruction fieldReconstruction{FieldReconstruction::Fourier};
};
[[nodiscard]] ModeSolution solveLayerEigenmodes(const SolverState &state, std::size_t layer,
                                                Vec2 periodUm, Complex blochX, Complex blochY);
[[nodiscard]] ModeSolution solveCellBlochModes(const SolverState &state, Vec2 periodUm, Complex blochX,
                                               Complex blochY, int branch = 0, bool fieldData = true,
                                               bool derivatives = false);
[[nodiscard]] std::pair<Matrix, Matrix> cellBlochPencil(const SolverState &, Vec2, Complex, Complex,
                                                        const LayerModes *referencePorts = nullptr);

// Lateral compactification and tilted-invariant layers (RETICOLO retcao/reti).
class CoordinateMap {
  public:
    Real period, center, width, strength;
    CoordinateMap(Real period, Real center, Real width, Real strength = 0);
    [[nodiscard]] Complex coefficient(Real difference) const;
    [[nodiscard]] Matrix derivative(const std::vector<Complex> &beta, bool apodize = true) const;
    [[nodiscard]] Complex physical(Real numerical) const;
    [[nodiscard]] Real numerical(Real physical) const;
};
struct InvariantLayer {
    std::vector<Real> boundaries;
    std::vector<Complex> epsilon, muX, muZ;
    int order{};
    Real period{1}, wavelength{1}, angleDeg{};
    Complex bloch{};
    std::optional<CoordinateMap> mapping;
};
struct InvariantScattering {
    SMatrix scattering;
    Matrix topModes, bottomModes;
    std::vector<Complex> eigenvalues, beta;
    Real eigenResidual{};
};
[[nodiscard]] std::pair<Matrix, std::vector<Complex>> invariantOperator(const InvariantLayer &layer);
[[nodiscard]] InvariantScattering invariantScattering(const InvariantLayer &layer, Real thickness,
                                                      std::array<Complex, 2> top = {1, 1},
                                                      std::array<Complex, 2> bottom = {1, 1});
struct MappedModes {
    std::vector<Complex> gamma;
    Matrix vectors;
    Real residual{};
};
using CoordinateMaps = std::array<std::optional<CoordinateMap>, 2>;
[[nodiscard]] std::pair<Matrix, Matrix> mappedWavevectors(const std::vector<HarmonicIndex> &orders,
                                                          Vec2 period, Real wavelength,
                                                          std::array<Complex, 2> bloch = {},
                                                          const CoordinateMaps &maps = {});
[[nodiscard]] Matrix mappedMaxwellOperator(const TensorFourierMatrices &tensors, const Matrix &kx,
                                           const Matrix &ky);
[[nodiscard]] MappedModes mappedModes(const TensorFourierMatrices &tensors, const Matrix &kx,
                                      const Matrix &ky);
class MappedStack {
  public:
    MappedStack(const std::vector<TensorFourierMatrices> &tensors,
                const std::vector<HarmonicIndex> &orders, Vec2 period, Real wavelength,
                std::array<Complex, 2> bloch = {}, const CoordinateMaps &maps = {});
    [[nodiscard]] SMatrix scattering(const std::vector<Real> &thicknesses) const;
    [[nodiscard]] const std::vector<MappedModes> &modes() const {
        return mModes;
    }

  private:
    Real mWavelength;
    std::vector<MappedModes> mModes;
    std::vector<SMatrix> mInterfaces;
};
} // namespace rcwa
