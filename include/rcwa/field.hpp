#pragma once

#include <optional>
#include "rcwa/matrix.hpp"
#include <array>
#include <vector>

#include "rcwa/types.hpp"

namespace rcwa {

// Continuous reconstructs D_n/B_n before division by local epsilon/mu.
// Includes V10's piecewise 2D local strip recovery for diagonal tensors.
enum class FieldReconstruction { Fourier, Continuous };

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
    std::vector<Real> zUm, zWeightsUm, lossByZ;
    std::vector<Real> xUm, yUm, xWeightsUm, yWeightsUm;
    // [z][x] average over y; [z][y] average over x.
    std::vector<Real> lossByZX, lossByZY;
    // Grouped by material name using the same physical volume quadrature.
    std::vector<MaterialLoss> byMaterial;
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

struct FieldPlaneSample {
    int iu{};
    int iv{};
    int layerIndex{};
    Real xUm{};
    Real yUm{};
    Real zUm{};
    Real zLocalUm{};
    FieldComponent component{FieldComponent::E};
    Complex value{};
    Real magnitude{};
};

struct FieldPlaneResult {
    std::vector<FieldPlaneSample> samples;
    FieldPlane plane{FieldPlane::XY};
    Real wavelengthUm{};
    Real thetaDeg{};
    Real phiDeg{};
    int N{};
    int uPoints{};
    int vPoints{};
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

} // namespace rcwa
