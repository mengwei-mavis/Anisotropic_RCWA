#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "rcwa/material.hpp"
#include "rcwa/matrix.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

struct HarmonicRanges {
    int minX{}, maxX{}, minY{}, maxY{};
};

struct HarmonicBasis {
    std::vector<HarmonicIndex> orders;
    int orderX{0};
    int orderY{0};
    LatticeTruncation truncation{LatticeTruncation::Circular};

    [[nodiscard]] std::size_t size() const noexcept { return orders.size(); }
    [[nodiscard]] bool is1dX() const noexcept;
    [[nodiscard]] int centerIndex() const;
};

[[nodiscard]] HarmonicRanges harmonicRanges(const HarmonicBasis& basis);
[[nodiscard]] HarmonicBasis makeHarmonicBasisRanges(HarmonicRanges ranges);

// Optional convergence enhancements compatible with the formulations exposed
// by the original S4 API.  The default keeps the existing analytic/Li route.
enum class PolarizationBasis {
    VectorField, // S4 PolBasisVL: smooth, globally normalized tangent field
    Normal,      // S4 PolBasisNV: pointwise unit-normal/tangent field
    Jones,       // S4 PolBasisJones: complex Jones-vector change of basis
};

enum class FourierFormulation {
    Default,
    PolBasisVL,
    PolBasisNV,
    PolBasisJones,
    Kottke,
};

// Applicability of Li's Cartesian tensor factorization to discontinuous
// anisotropic material interfaces.  CoordinateAligned means every relevant
// facet is parallel to x=const or y=const; curved/oblique interfaces require a
// convergence study and are not claimed to be finite-order strict equivalents.
enum class TensorFactorizationApplicability {
    Unknown,
    NotApplicable,
    CoordinateAligned,
    CurvedOrOblique,
};

// The names specify the order of the inner then outer Fourier/Li transform.
enum class LiOrder { YThenX, XThenY, Auto };
// V10 order: modal ez, hz, my, mx, ey, ex; field ez, hz, ex, hx, ey, hy.
using LiOperatorOrders = std::array<LiOrder, 12>;

// Dimensionless constitutive law with h=Z0 H: [D/eps0; c B] = C [E; h],
// C=[[epsilon,xi],[zeta,mu]]. Cells are y-major, each a complex 6x6 matrix.
// Exact rectangular partitions cover [-.5,.5] on each lattice axis.
struct ConstitutiveGrid {
    std::vector<Real> x{Real{-.5},Real{.5}}, y{Real{-.5},Real{.5}};
    std::vector<Matrix> cells;
};

namespace detail {
struct ConstitutiveInputs {
    std::vector<MatrixTape::Id> cells, x, y;
};
// Joint electric/magnetic normal pivots preserve magnetoelectric coupling.
[[nodiscard]] MatrixTape::Id differentiableConstitutiveFourier(
    MatrixTape& tape, const ConstitutiveGrid& grid, int orderX, int orderY,
    LiOrder order, ConstitutiveInputs& inputs);
}

struct FourierConvergenceOptions {
    bool polarizationDecomposition{false};
    PolarizationBasis polarizationBasis{PolarizationBasis::VectorField};
    bool subpixelSmoothing{false};
    bool lanczosSmoothing{false};
    int lanczosPower{1};
    Real lanczosWidth{1.0};
    int resolution{8};
    // Exact-disk formulation for contained disjoint circles. Native ellipses,
    // rings and polygons prefer exact direct coefficients via preferAnalytic;
    // their default ordered-Li blocks still require geometric convergence.
    bool analyticCircularGeometry{false};
    LiOrder liOrder{LiOrder::YThenX};
    std::optional<LiOperatorOrders> liOperatorOrders;
};

[[nodiscard]] FourierFormulation effectiveFourierFormulation(
    const FourierConvergenceOptions& options) noexcept;
void validateFourierConvergenceOptions(const FourierConvergenceOptions& options);
[[nodiscard]] Real lanczosSmoothingFactor(
    const HarmonicBasis& basis,
    int deltaOrderX,
    int deltaOrderY,
    Real periodXUm,
    Real periodYUm,
    const FourierConvergenceOptions& options);
void applyLanczosSmoothing(
    Matrix& convolution,
    const HarmonicBasis& basis,
    Real periodXUm,
    Real periodYUm,
    const FourierConvergenceOptions& options);

bool fourierUsesFftw();
// Normalized forward FFT of a C-row-major 1-D/2-D/3-D periodic sample grid.
// Coefficients are in unshifted FFT order. Shares the FFTW planner lock with
// the existing Fourier kernels so concurrent PWE/RCWA preparation is safe.
[[nodiscard]] std::vector<Complex> periodicSampleFourier(
    const std::vector<Real>& samples, const std::vector<int>& shape);

std::vector<Complex> fourierCoeffsUniform(Complex value, int harmonicCount);

std::vector<Complex> fourierCoeffsBinaryGrating(
    Real fillFactor,
    Complex ridgeValue,
    Complex grooveValue,
    int harmonicCount,
    Real centerOffsetFraction = 0.0
);

std::vector<Complex> fourierCoeffsFromSamples(
    const std::vector<Complex>& samples,
    int harmonicCount
);

std::vector<HarmonicIndex> harmonicIndices2d(int Nx, int Ny);

// Circular selection follows the physical reciprocal-lattice metric
// |m*b1+n*b2|.  The current lattice model is orthogonal, with
// b1=(2*pi/periodX,0) and b2=(0,2*pi/periodY).
HarmonicBasis makeHarmonicBasisCount(
    int harmonicCount,
    LatticeTruncation truncation = LatticeTruncation::Circular,
    Real periodXUm = 1.0,
    Real periodYUm = 1.0
);
// For explicit circular limits, the physical reciprocal-space disk is
// inscribed in the requested |m|<=orderX, |n|<=orderY bounds.
HarmonicBasis makeHarmonicBasisOrders(
    int orderX,
    int orderY,
    LatticeTruncation truncation = LatticeTruncation::Circular,
    Real periodXUm = 1.0,
    Real periodYUm = 1.0
);

std::vector<Complex> fourierCoeffsFromSamples2d(
    const std::vector<Complex>& samples,
    int sampleCountX,
    int sampleCountY,
    int Nx,
    int Ny
);

Matrix toeplitzConvMatrix(const std::vector<Complex>& coeffs);
Matrix toeplitzConvMatrix(const std::vector<Complex>& coeffs, int retainedHarmonicCount);
Matrix convMatrix2d(const std::vector<Complex>& coeffs, int Nx, int Ny);
Matrix convMatrix2d(
    const std::vector<Complex>& coeffs,
    int coeffCountX,
    int coeffCountY,
    int retainedCountX,
    int retainedCountY
);
Matrix convMatrix2d(
    const std::vector<Complex>& coeffs,
    int coeffCountX,
    int coeffCountY,
    const HarmonicBasis& basis
);

// The exact piecewise geometry used by ordered Li factorization. Coordinates
// span [-.5,.5]; material cells are y-major. Shared by modal and field routes.
struct PiecewiseMaterialGrid {
    std::vector<Real> x, y;
    std::vector<Tensor3> epsilon, mu;
    bool midpointQuadrature{false}; // raw sampled Fourier/Li discretization
    Vec2 originFraction{}; // Periodic translation of the stored local cell grid.
};

struct TensorFourierMatrices {
    std::shared_ptr<const PiecewiseMaterialGrid> fieldGrid;
    std::array<std::array<Matrix, 3>, 3> eps{};
    std::array<std::array<Matrix, 3>, 3> mu{};

    // Fourier-factorized material blocks used by the modal layer solver. The
    // interface-normal block follows Li's inverse rule and tangential blocks
    // follow the direct rule. TE and TM therefore consume different blocks of
    // this one Maxwell operator; incident polarization never selects a second
    // material factorization. Uniform media use uniform blocks, x/y-lamellar
    // gratings use the matching normal, and coordinate-aligned sampled 2D
    // media use RETICOLO li=1 y-then-x factorization on a complete rectangular
    // harmonic envelope before projection. Normal-vector and subpixel methods
    // for curved or oblique interfaces are separate convergence formulations.
    std::array<std::array<Matrix, 3>, 3> liEpsQ{};
    Matrix liEpsQZzInverse{};
    std::array<std::array<Matrix, 3>, 3> liMuQ{};
    Matrix liMuQZzInverse{};

    struct Metadata {
        bool valid{false};
        std::size_t harmonicCount{};
        bool factorizationComplete{false};
        bool scalarEpsilonBlocks{false};
        bool commonScalarMuIdentity{false};
        Complex commonScalarMu{};
        bool diagonalEpsilonBlocks{false};
        bool sequentialLiFactorization2d{false};
        LiOrder liOrder{LiOrder::YThenX};
        std::optional<LiOperatorOrders> liOperatorOrders;
        TensorFactorizationApplicability tensorFactorizationApplicability{
            TensorFactorizationApplicability::Unknown};
        // Direct epsilon/mu coefficients use exact shape integrals. This does
        // not imply that the separate Li blocks are independent of sampling.
        bool analyticDirectConvolution{false};
        bool factorizationUsesSampledGeometry{false};
        bool requiresJointConvergence{false};
        FourierFormulation formulation{FourierFormulation::Default};
        bool lanczosSmoothingApplied{false};
        int formulationResolution{};
        // Exact-content fingerprint for modal cache keys. It is generated
        // when tensor metadata is annotated and excludes layer thickness.
        std::uint64_t fingerprint{};
    };
    Metadata metadata{};
};
void validateMaterialGrid(const PiecewiseMaterialGrid& grid);

// Exact translation of an existing discretization; no geometric resampling.
[[nodiscard]] TensorFourierMatrices translateTensorFourierMatrices(
    TensorFourierMatrices tensors, const HarmonicBasis& basis, Vec2 shiftFraction);

TensorFourierMatrices tensorFourierMatricesUniform(
    const Tensor3& eps,
    const Tensor3& mu,
    int harmonicCount
);

TensorFourierMatrices tensorFourierMatricesUniform(
    const Tensor3& eps,
    const Tensor3& mu,
    const HarmonicBasis& basis
);

TensorFourierMatrices tensorFourierMatricesBinaryGrating(
    Real fillFactor,
    const Tensor3& epsRidge,
    const Tensor3& epsGroove,
    const Tensor3& muRidge,
    const Tensor3& muGroove,
    int harmonicCount,
    Real centerOffsetFraction = 0.0
);

TensorFourierMatrices tensorFourierMatricesBinaryGrating(
    Real fillFactor,
    const Tensor3& epsRidge,
    const Tensor3& epsGroove,
    const Tensor3& muRidge,
    const Tensor3& muGroove,
    const HarmonicBasis& basis,
    Real centerOffsetFraction,
    Real periodXUm,
    Real periodYUm,
    const FourierConvergenceOptions& options
);

// Analytic y-normal counterpart used when a full-width PatternedLayer2D
// rectangle is exactly a lamellar tensor grating.
TensorFourierMatrices tensorFourierMatricesBinaryGratingY(
    Real fillFactor,
    const Tensor3& epsRidge,
    const Tensor3& epsGroove,
    const Tensor3& muRidge,
    const Tensor3& muGroove,
    const HarmonicBasis& basis,
    Real centerOffsetFraction = 0.0
);

TensorFourierMatrices tensorFourierMatricesBinaryGrating2d(
    Real fillFactor,
    const Tensor3& epsRidge,
    const Tensor3& epsGroove,
    const Tensor3& muRidge,
    const Tensor3& muGroove,
    int retainedCountX,
    int retainedCountY,
    Real centerOffsetFraction = 0.0
);

TensorFourierMatrices tensorFourierMatricesBinaryGrating(
    Real fillFactor,
    const Tensor3& epsRidge,
    const Tensor3& epsGroove,
    const Tensor3& muRidge,
    const Tensor3& muGroove,
    const HarmonicBasis& basis,
    Real centerOffsetFraction = 0.0
);

TensorFourierMatrices tensorFourierMatricesFromSamples2d(
    const std::vector<Tensor3>& epsSamples,
    const std::vector<Tensor3>& muSamples,
    int sampleCountX,
    int sampleCountY,
    int Nx,
    int Ny,
    LiOrder order = LiOrder::YThenX,
    const std::optional<LiOperatorOrders>& operatorOrders = std::nullopt
);

TensorFourierMatrices tensorFourierMatricesFromSamples2d(
    const std::vector<Tensor3>& epsSamples,
    const std::vector<Tensor3>& muSamples,
    int sampleCountX,
    int sampleCountY,
    const HarmonicBasis& basis,
    LiOrder order = LiOrder::YThenX,
    const std::optional<LiOperatorOrders>& operatorOrders = std::nullopt
);

[[nodiscard]] std::pair<DiagonalOperator, DiagonalOperator>
makeTransverseWavevectorOperators(
    Complex kx0Normalized,
    Complex ky0Normalized,
    Real gxNormalized,
    Real gyNormalized,
    const HarmonicBasis& basis);

namespace detail {

inline void assignIsotropicTensorBlocks(
    std::array<std::array<Matrix, 3>, 3>& blocks,
    const Matrix& scalar) {
    const Matrix zero(scalar.rows(), scalar.cols());
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            blocks[row][column] = row == column ? scalar : zero;
        }
    }
}

inline bool matrixIsScalarIdentity(const Matrix& matrix,
                                   Real tolerance,
                                   Complex* value = nullptr) {
    if (matrix.empty() || matrix.rows() != matrix.cols()) {
        return false;
    }
    const Complex diagonal = matrix(0, 0);
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        for (std::size_t column = 0; column < matrix.cols(); ++column) {
            const Complex expected = row == column ? diagonal : Complex{};
            if (std::abs(matrix(row, column) - expected) > tolerance) {
                return false;
            }
        }
    }
    if (value != nullptr) {
        *value = diagonal;
    }
    return true;
}

}

// Exact Fourier convolution of a piecewise-constant one-dimensional profile.
// The returned basis is ordered from -order through +order.  This is shared by
// all scalar mapped-layer paths so callers do not duplicate the O(N^2 M)
// coefficient assembly in a scripting language.
[[nodiscard]] Matrix piecewiseConvolution(const std::vector<Real> &boundaries,
                                          const std::vector<Complex> &values, int order, Real period);

}
