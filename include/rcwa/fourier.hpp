#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "rcwa/material.hpp"
#include "rcwa/matrix.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

struct HarmonicBasis {
    std::vector<HarmonicIndex> orders;
    int orderX{0};
    int orderY{0};
    LatticeTruncation truncation{LatticeTruncation::Circular};

    [[nodiscard]] std::size_t size() const noexcept { return orders.size(); }
    [[nodiscard]] bool is1dX() const noexcept;
    [[nodiscard]] int centerIndex() const;
};

bool fourierUsesFftw();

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

HarmonicBasis makeHarmonicBasisCount(
    int harmonicCount,
    LatticeTruncation truncation = LatticeTruncation::Circular
);
HarmonicBasis makeHarmonicBasisOrders(
    int orderX,
    int orderY,
    LatticeTruncation truncation = LatticeTruncation::Circular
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

// Build only the Pol/NVF Li blocks from an auxiliary scalar geometry metric.
// directConv and reciprocalConv may therefore remain exact analytic material
// Fourier matrices rather than transforms of the auxiliary samples.
void fillScalarPol2dFactorizationFromSamples(
    std::array<std::array<Matrix, 3>, 3>& q,
    Matrix& zzInverse,
    const Matrix& directConv,
    const Matrix& reciprocalConv,
    const std::vector<Complex>& samples,
    int sampleCountX,
    int sampleCountY,
    const HarmonicBasis& basis
);

void fillScalarPol2dFactorizationFromTangentSamples(
    std::array<std::array<Matrix, 3>, 3>& q,
    Matrix& zzInverse,
    const Matrix& directConv,
    const Matrix& reciprocalConv,
    const std::vector<Real>& tangentX,
    const std::vector<Real>& tangentY,
    int sampleCountX,
    int sampleCountY,
    const HarmonicBasis& basis
);

struct TensorFourierMatrices {
    std::array<std::array<Matrix, 3>, 3> eps{};
    std::array<std::array<Matrix, 3>, 3> mu{};

    // Fourier-factorized material blocks used by the modal layer solver.
    // For lamellar 1D gratings this contains the Li inverse-rule Q tensor,
    // including when an x-only grating is lifted into a 2D harmonic grid.
    // Scalar and tensor layers use an adaptive factorization route: uniform
    // media use uniform blocks, x/y-lamellar gratings use the matching
    // normal-direction Li inverse-rule tensor, and genuinely 2D scalar
    // patterns use a Pol/NVF tangent-vector Fourier factorization while
    // retaining analytic material convolution whenever the geometry permits.
    // Genuinely 2D tensor patterns keep direct tensor convolution unless a
    // tensor-vector factorization is explicitly added and verified.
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
    };
    Metadata metadata{};
};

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
    int Ny
);

TensorFourierMatrices tensorFourierMatricesFromSamples2d(
    const std::vector<Tensor3>& epsSamples,
    const std::vector<Tensor3>& muSamples,
    int sampleCountX,
    int sampleCountY,
    const HarmonicBasis& basis
);

TensorFourierMatrices tensorFourierMatricesFromIndexedSamples2d(
    const std::vector<Tensor3>& epsByMaterial,
    const std::vector<Tensor3>& muByMaterial,
    const std::vector<std::size_t>& sampleMaterialIndices,
    const std::vector<std::vector<Complex>>& materialIndicatorCoeffs,
    int sampleCountX,
    int sampleCountY,
    int coeffCountX,
    int coeffCountY,
    const HarmonicBasis& basis
);

Matrix makeKxMatrix(Real kx0Normalized, Real gxNormalized, int N);
Matrix makeKyMatrix(Real ky0Normalized, int N);

Matrix makeKxMatrix2d(Real kx0Normalized, Real gxNormalized, int Nx, int Ny);
Matrix makeKyMatrix2d(Real ky0Normalized, Real gyNormalized, int Nx, int Ny);
Matrix makeKxMatrix(Real kx0Normalized, Real gxNormalized, const HarmonicBasis& basis);
Matrix makeKyMatrix(Real ky0Normalized, Real gyNormalized, const HarmonicBasis& basis);

} // namespace rcwa
