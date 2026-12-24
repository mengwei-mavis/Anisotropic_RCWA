#pragma once
#include "rcwa/geometry.hpp"
#include "rcwa/field.hpp"
#include "rcwa/spectrum.hpp"

namespace rcwa {
struct SolverState;
struct ResonanceData;
struct ResonanceModeData;
struct QnmNormalization {
    Complex norm{}, volume{}, exterior{};
    Real derivativeError{}, quadratureError{};
};
struct RadiationChannel {
    bool top{};
    HarmonicIndex order;
    Real teFlux{}, tmFlux{}, relativeAmplitude{};
};
class ResonanceMode {
  public:
    Complex k0{}, derivativePairing{};
    Real residual{}, qualityFactor{}, derivativeError{};
    Real k0Error{};
    std::string qualityStatus;
    std::vector<Real> singularValues;
    std::size_t multiplicity{1};
    [[nodiscard]] Matrix trackingVector() const;
    [[nodiscard]] std::vector<RadiationChannel> radiationChannels() const;
    [[nodiscard]] Matrix fields(const std::vector<Vec3>& points) const;
    [[nodiscard]] Matrix residue(const Matrix& rhs) const;
    [[nodiscard]] QnmNormalization normalization(int quadrature=24,
        std::optional<Real> derivativeStep={}, Real tolerance=2e-6) const;
    [[nodiscard]] Matrix qnmFields(const std::vector<Vec3>& points) const;
    [[nodiscard]] std::size_t matchingSize() const;
  private:
    friend class ResonanceProblem;
    std::shared_ptr<const ResonanceModeData> mData;
};
struct PoleSearch {
    std::vector<ResonanceMode> modes;
    std::size_t evaluations{}, candidates{};
    std::string status{"stable"};
};
class ResonanceProblem {
  public:
    using Layer=std::function<TensorFourierMatrices(Complex)>;
    ResonanceProblem(std::vector<Layer> layers,std::vector<Real> thicknesses,
        std::vector<HarmonicIndex> orders,Vec2 period,Real referenceK0,
        std::array<ComplexFunction,2> top,std::array<ComplexFunction,2> bottom,
        std::array<Complex,2> bloch={},std::vector<int> subdivisions={});
    [[nodiscard]] Matrix matrix(Complex k0) const;
    [[nodiscard]] ResonanceMode solve(Complex initial,RootOptions options={}) const;
    [[nodiscard]] std::vector<ResonanceMode> solveModes(Complex initial,RootOptions options={},
                                                      const ResonanceMode* previous=nullptr) const;
    [[nodiscard]] ResonanceProblem withBloch(std::array<Complex,2> bloch,
        std::optional<Real> referenceK0={}) const;
    [[nodiscard]] Vec2 period() const;
    [[nodiscard]] PoleSearch search(Vec2 bloch,std::array<Real,2> range,Real depth,
                                    int quadrature=8,RootOptions options={}) const;
  private:
    std::shared_ptr<const ResonanceData> mData;
};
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
    Matrix portModes;
    bool repeatedCell{};
    FieldReconstruction fieldReconstruction{FieldReconstruction::Fourier};
};
[[nodiscard]] ModeSolution solveLayerEigenmodes(const SolverState &state, std::size_t layer,
                                                Vec2 periodUm, Complex blochX, Complex blochY);
[[nodiscard]] ModeSolution solveCellBlochModes(const SolverState &state, Vec2 periodUm, Complex blochX,
                                               Complex blochY, int branch = 0, bool fieldData = true);

// Lateral compactification and tilted-invariant layers (RETICOLO retcao/reti).
class CoordinateMap {
  public:
    Real period, center, width, strength;
    CoordinateMap(Real period, Real center, Real width, Real strength = 0);
    [[nodiscard]] Complex coefficient(Real difference) const;
    [[nodiscard]] Matrix derivative(const std::vector<Complex> &beta, bool apodize = true) const;
    [[nodiscard]] Complex physical(Real numerical) const;
    [[nodiscard]] Real numerical(Real physical) const;
    [[nodiscard]] Real numericalDerivative(Real physical) const;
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
struct MappedStackData;
// Fourier sheet: N x 4 (Jx,Jy,Mx,My) or N x 6 (Jx,Jy,Jz,Mx,My,Mz).
// Normal currents require explicit local host epsilon/mu; H and J use Z0 units.
struct MappedCurrentSheet {
    Real z{};
    Matrix currents;
    std::optional<std::pair<Tensor3,Tensor3>> host{};
};
struct MappedBalanceInterval {
    std::array<Real, 2> z;
    Real electric{}, magnetic{};
};
struct MappedBalanceSource {
    Real z{}, supplied{};
};
struct MappedBalanceResult {
    Real electric{}, magnetic{}, absorbed{}, outward{}, supplied{}, residual{};
    std::array<Real, 6> faceFlux{};
    std::vector<MappedBalanceInterval> intervals;
    std::vector<MappedBalanceSource> sources;
};
// Immutable excitation snapshot; all samples share one interface-amplitude solve.
class MappedFieldSolution {
  public:
    // Rows follow points; columns are Ex,Ey,Ez,Hx,Hy,Hz (H impedance-normalized).
    [[nodiscard]] Matrix fields(const std::vector<Vec3>& points,
                                bool physicalCoordinates = false, bool upperTrace = false) const;
    [[nodiscard]] std::vector<std::array<Real, 3>> poynting(
        const std::vector<Vec3>& points, bool physicalCoordinates = false, bool upperTrace = false) const;
    // Explicit physical surface quadrature: weights include physical area.
    [[nodiscard]] Real flux(const std::vector<Vec3>& points, const std::vector<Real>& weights,
                            Vec3 normal, bool physicalCoordinates = false, bool upperTrace = false) const;
    [[nodiscard]] std::vector<PowerDensity> powerDensity(const std::vector<Vec3>& points,
        bool physicalCoordinates = false, bool upperTrace = false) const;
    [[nodiscard]] MappedBalanceResult balance(
        const std::array<std::array<Real, 2>, 3>& bounds,
        std::array<int, 3> order = {10, 10, 16},
        const std::array<std::vector<Real>, 3>& splits = {}) const;
    [[nodiscard]] const Matrix& reflected() const noexcept { return mAmplitudes.reflected; }
    [[nodiscard]] const Matrix& transmitted() const noexcept { return mAmplitudes.transmitted; }
    [[nodiscard]] const std::vector<Real>& boundaries() const noexcept { return mBoundaries; }
    [[nodiscard]] const std::vector<Real>& sourceDepths() const noexcept { return mSourceDepths; }

  private:
    friend class MappedStack;
    MappedFieldSolution() = default;
    std::shared_ptr<const MappedStackData> mData;
    std::vector<Real> mBoundaries;
    std::vector<Real> mSourceDepths;
    std::vector<std::size_t> mMedia;
    Matrix mTop, mBottom;
    StackAmplitudes mAmplitudes;
};
class MappedStack {
  public:
    MappedStack(const std::vector<TensorFourierMatrices> &tensors,
                const std::vector<HarmonicIndex> &orders, Vec2 period, Real wavelength,
                std::array<Complex, 2> bloch = {}, const CoordinateMaps &maps = {},
                FieldReconstruction reconstruction = FieldReconstruction::Fourier,
                Vec2 tilt = {});
    [[nodiscard]] SMatrix scattering(const std::vector<Real> &thicknesses) const;
    // Empty inputs mean zero illumination on that side. Entries use modes(),
    // with 2N downward top columns / 2N upward bottom columns, not s/p order.
    [[nodiscard]] MappedFieldSolution solve(const std::vector<Real>& thicknesses,
        const std::vector<Complex>& top = {}, const std::vector<Complex>& bottom = {},
        const std::vector<MappedCurrentSheet>& sheets = {}) const;
    [[nodiscard]] const std::vector<MappedModes>& modes() const;
    [[nodiscard]] LeastSquaresResult projectIncident(const std::vector<Vec2>& points,
        const Matrix& fields, bool bottom = false, bool physicalCoordinates = false,
        const std::vector<Real>& weights = {}, Real referenceZ = 0) const;
    [[nodiscard]] LeastSquaresResult projectCurrents(const std::vector<Vec2>& points,
        const Matrix& currents, bool physicalCoordinates = false,
        const std::vector<Real>& weights = {}, Real referenceZ = 0) const;
    [[nodiscard]] MappedCurrentSheet pointSheet(Vec3 position, const std::array<Complex,6>& current,
        bool physicalCoordinates = false, Real apodization = 0,
        std::optional<std::pair<Tensor3,Tensor3>> host = {}) const;

  private:
    std::shared_ptr<const MappedStackData> mData;
};
}
