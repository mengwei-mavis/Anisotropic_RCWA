#pragma once

#include <optional>
#include <limits>
#include "rcwa/matrix.hpp"
#include "rcwa/material.hpp"
#include <array>
#include <vector>
#include <memory>

#include "rcwa/types.hpp"

namespace rcwa {

// Continuous reconstructs D_n/B_n before local constitutive inversion.
// Full tensors support lamellar and ordered 2D piecewise recovery; the latter
// uses the full rectangular recovery envelope and a fixed overall Li sequence.
// Diagonal 2D tensors retain V10's local strip reconstruction.
enum class FieldReconstruction { Fourier, Continuous };

struct TensorFourierMatrices;
struct HarmonicBasis;
struct FourierFieldRecoveryData;
// Shared Li recovery for already reconstructed six-component Fourier fields.
class FourierFieldRecovery {
  public:
    FourierFieldRecovery(const TensorFourierMatrices&, const HarmonicBasis&, Vec2 period);
    [[nodiscard]] Matrix sample(const Matrix& coefficients, const std::vector<Vec2>& points,
                               std::array<Complex,2> bloch = {}) const;
  private:
    std::shared_ptr<const FourierFieldRecoveryData> mData;
};

enum class FieldComponent {
    Ex,
    Ey,
    Ez,
    E,
    Hx,
    Hy,
    Hz,
    H,
};

enum class FieldPlane {
    XY,
    XZ,
    YZ,
};

struct FieldValue {
    Complex Ex{};
    Complex Ey{};
    Complex Ez{};
    Complex Hx{};
    Complex Hy{};
    Complex Hz{};
};

struct DiffractionAmplitude {
    int m{}, n{};
    bool reflected{}, propagating{};
    std::array<Complex, 3> kNormalized{}, electric{}, magnetic{};
    // Physical electric amplitudes in s=(-ky,kx,0)/kt, p=s x k/n.
    std::array<Complex, 2> jones{};
    Real thetaDeg{}, phiDeg{}, efficiency{};
};

struct PowerDensity {
    std::array<Real, 3> poynting{}; // 1/2 Re(E x H*), H impedance-normalized
    Real electricLoss{}, magneticLoss{}; // k0/2 Im(E^H eps E), per micrometer
};

struct PowerFluxResult {
    Real forward{}, backward{}, net{}, incident{}; // signed, cell-averaged
    std::vector<Real> forwardOrders, backwardOrders;
};

struct LayerAbsorption {
    struct MaterialLoss {
        std::string material;
        Real electric{}, magnetic{}, volumeIntegral{}, fraction{};
    };
    Real topFlux{}, bottomFlux{}, absorbed{}, fraction{};
    Real volumeIntegral{}, integrationResidual{};
    Real sourceWork{}; // cell-averaged work injected strictly inside this layer
    std::vector<Real> zUm, zWeightsUm, lossByZ;
    std::vector<Real> xUm, yUm, xWeightsUm, yWeightsUm;
    // [z][x] average over y; [z][y] average over x.
    std::vector<Real> lossByZX, lossByZY;
    // Optional unaveraged density, [z][y][x], enabled by storeDensity.
    std::vector<Real> lossDensity;
    bool densityStored{};
    // Grouped by material name using the same physical volume quadrature.
    std::vector<MaterialLoss> byMaterial;
    Real lateralOutgoing{}; // finite-cell side flux / cell area; zero for periodic power analysis
    Real quadratureError{std::numeric_limits<Real>::quiet_NaN()};
    int quadratureRefinements{};
    bool quadratureConverged{};
};
[[nodiscard]] PowerDensity fieldPowerDensity(const FieldValue& field,
    const std::pair<Tensor3,Tensor3>& tensors, Real wavelength);

struct LayerQuadrature {
    std::array<int,3> orders{10,10,16};
    std::array<int,3> subdivisions{1,1,1};
};
struct AbsorptionOptions {
    LayerQuadrature quadrature;
    // Empty: use quadrature everywhere; otherwise one entry per finite layer.
    std::vector<LayerQuadrature> layers{};
    bool storeDensity{};
    // Zero disables automatic composite-quadrature refinement. Error estimates
    // compare grids for volume/material losses and integrated flux/work; they
    // do not equate the volume integral to the surface-flux balance. Source
    // slices refine together per original layer. Bloch power averages use a
    // common spatial grid, while coherent illumination sums fields first.
    int maxRefinements{};
    Real absoluteTolerance{1e-8}, relativeTolerance{1e-4};
};

struct SourceObservables {
    // Work-conjugate response of interface jumps and symmetric Fourier traces.
    // Tangential currents: integral J_i* E_j + M_i* H_j over one cell.
    Matrix response;
    std::vector<Real> sourcePower;
    Real suppliedPower{}, topOutgoing{}, bottomOutgoing{}, absorbed{}, balanceResidual{};
    Real radiativeEfficiency{}, absorbedFraction{};
    std::vector<LayerAbsorption> layers;
    std::vector<Complex> referenceSelfResponse, scatteredSelfResponse;
    std::vector<Real> emissionEnhancement;
};

struct OpticalForce {
    // Row-major, time and unit-cell averaged, vacuum Maxwell stress (Pa).
    std::array<Real,9> upper{},lower{};
    std::array<Real,3> pressurePa{},forceN{};
    Real areaUm2{};
};

struct RadiationRay {
    bool bottom{};
    HarmonicIndex order;
    Real kx{},ky{},thetaDeg{},phiDeg{},solidAngle{},power{};
};

struct DipoleRadiation {
    std::vector<RadiationRay> rays;
    Real supplied{},reference{},absorbed{},top{},bottom{},collected{},angularResidual{};
};

[[nodiscard]] Complex fieldComponentValue(const FieldValue& value, FieldComponent component);

struct FieldPlaneRequest {
    FieldPlane plane{FieldPlane::XY};
    Real uMinUm{};
    Real uMaxUm{};
    int uPoints{1};
    Real vMinUm{};
    Real vMaxUm{};
    int vPoints{1};
    // Fixed coordinate: z for XY, y for XZ, x for YZ.
    Real fixedUm{};
    std::vector<FieldComponent> components{FieldComponent::E};
    int workers{1};
    // Internal arbitrary-point layout: one point per row (uPoints=1).
    // Grid metadata is then only a storage layout, not spatial axes.
    std::vector<Vec3> samplePoints;
};

struct FieldPlaneBounds {
    Real uMinUm{};
    Real uMaxUm{};
    Real vMinUm{};
    Real vMaxUm{};
};

// Geometry-aware field sampling. Zero point counts are derived automatically;
// all other optional values inherit the configured solver state and stack.
struct FieldSamplingOptions {
    std::vector<FieldComponent> components{FieldComponent::E};
    std::optional<FieldPlane> plane;
    std::optional<FieldPlaneBounds> bounds;
    std::optional<Real> periodXUm;
    std::optional<Real> periodYUm;
    int uPoints{};
    int vPoints{};
    std::optional<Real> fixedUm;
    Real paddingBeforeUm{};
    Real paddingAfterUm{};
    int targetPoints{201};
    int minimumVariablePoints{33};
    int workers{};
};

// Compact component-major field storage. Values are contiguous in
// [component][v][u] order; axes and depth metadata are stored only once.
struct FieldGridResult {
    std::vector<Complex> values;
    std::vector<Real> uUm;
    std::vector<Real> vUm;
    std::vector<int> layerIndexByV;
    std::vector<Real> zLocalUmByV;
    std::vector<FieldComponent> components;
    FieldPlane plane{FieldPlane::XY};
    Real fixedUm{};
    Real wavelengthUm{};
    Real thetaDeg{};
    Real phiDeg{};
    int N{};
    int uPoints{};
    int vPoints{};
};

[[nodiscard]] const char* fieldComponentName(FieldComponent component);
[[nodiscard]] const char* fieldPlaneName(FieldPlane plane);

[[nodiscard]] Complex fieldOverlap(const std::vector<Complex> &first, const std::vector<Complex> &second,
                                   const std::vector<Real> &weights, Vec3 normal,
                                   bool reciprocity = false);

[[nodiscard]] LeastSquaresResult projectModes(const Matrix &samples, const Matrix &basis,
                                              std::size_t components,
                                              const std::vector<Real> &weights = {}, Real rcond = -1);
[[nodiscard]] LeastSquaresResult projectFieldSamples(const std::vector<Vec2> &points,
                                                     const Matrix &electric,
                                                     const std::vector<HarmonicIndex> &orders,
                                                     Vec2 period, std::array<Complex, 2> bloch = {},
                                                     const std::vector<Real> &weights = {},
                                                     bool quadrature = false);

}
