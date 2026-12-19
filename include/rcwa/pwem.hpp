#pragma once

#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

#include "rcwa/matrix.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

// z-invariant scalar modes: TE has Ez=0 and solves Hz; TM has Hz=0 and solves Ez.
// Vector solves the transverse magnetic field without scalar separation.
enum class PwemPolarization { TE, TM, Vector };
// Single canonical string boundary: exactly "TE", "TM", "vector"; no aliases.
[[nodiscard]] PwemPolarization parsePwemPolarization(std::string_view name);
enum class PwemInverseRule { Matrix, Fourier };

struct PwemBands {
    std::size_t pointCount{};
    std::size_t bandCount{};
    // Row-major: point first, band second. Values are k0=omega/c.
    std::vector<Real> k0;
};

struct PwemBerry {
    // Row-major plaquette phases: first fractional reciprocal axis, then second.
    std::vector<Real> flux;
    Real minimumGap{}; // Minimum sampled separation from adjacent bands, in k0.
};

// Plane-wave expansion for 1-D/2-D/3-D periodic cells, including oblique cells.
// Samples are positive real scalars or, in 3-D, real symmetric positive
// definite Cartesian tensors (nine row-major entries per grid point).
// The uniform fractional grid is half-open; opposite faces are periodic.
class PwemCrystal {
public:
    PwemCrystal(std::vector<Real> epsilon,
                std::vector<int> sampleShape,
                std::vector<Real> periods,
                std::vector<int> orders,
                // Optional Cartesian lattice vectors as rows; pass empty periods.
                std::vector<std::vector<Real>> latticeVectors = {});

    [[nodiscard]] int dimension() const noexcept { return mDimension; }
    [[nodiscard]] bool anisotropic() const noexcept { return mTensor; }
    [[nodiscard]] std::size_t planeWaveCount() const noexcept { return mBasis.size(); }
    [[nodiscard]] const std::vector<int>& sampleShape() const noexcept { return mShape; }
    [[nodiscard]] const std::vector<Real>& periods() const noexcept { return mPeriods; }
    [[nodiscard]] const std::vector<int>& orders() const noexcept { return mOrders; }
    [[nodiscard]] std::vector<std::vector<Real>> reciprocalVectors() const;

    [[nodiscard]] std::vector<Real> solve(
        const std::vector<Real>& reducedK,
        PwemPolarization polarization,
        std::size_t bandCount = 0,
        PwemInverseRule inverseRule = PwemInverseRule::Fourier,
        // Scalar periodic-field Fourier coefficients, one band per column.
        // TM uses epsilon normalization; TE uses Euclidean normalization.
        // Vector: Euclidean-normalized Cartesian H, rows 3*g + {x,y,z}.
        // At q=0, the two acoustic modes use an arbitrary x/y gauge.
        Matrix* vectors = nullptr) const;

    // Evaluate existing coefficients; no eigensolve. Points are flattened
    // fractional coordinates measured from epsilon's index-zero sample.
    // Full fields use exp(i*2*pi*(G+k).u); periodicPart omits k.
    // Output rows: point for scalar Ez/Hz, 3*point+{x,y,z} for vector H.
    [[nodiscard]] Matrix sampleModes(
        const std::vector<Real>& reducedK,
        const Matrix& coefficients,
        const std::vector<Real>& fractionalPoints,
        PwemPolarization polarization,
        bool periodicPart = false) const;

    [[nodiscard]] PwemBands solvePath(
        const std::vector<Real>& reducedK,
        std::size_t pointCount,
        PwemPolarization polarization,
        std::size_t bandCount = 0,
        PwemInverseRule inverseRule = PwemInverseRule::Fourier) const;

    // Isolated scalar band, zero-based. Inclusive grid boundaries are solved
    // explicitly; fixed-G coefficients must not be wrapped across the BZ seam.
    // bounds = {u_min,u_max,v_min,v_max}; mesh counts plaquettes, not vertices.
    [[nodiscard]] PwemBerry berryCurvature(
        const std::array<Real, 4>& bounds,
        const std::array<std::size_t, 2>& mesh,
        PwemPolarization polarization,
        std::size_t band = 0,
        PwemInverseRule inverseRule = PwemInverseRule::Fourier) const;

private:
    using Order = std::array<int, 3>;

    [[nodiscard]] std::vector<std::array<Real, 3>> wavevectors(
        const std::vector<Real>& reducedK) const;
    [[nodiscard]] Matrix scalarOperator(
        const std::vector<std::array<Real, 3>>& wavevectors,
        PwemPolarization polarization,
        PwemInverseRule inverseRule) const;
    [[nodiscard]] Matrix vectorOperator(
        const std::vector<std::array<Real, 3>>& wavevectors,
        PwemInverseRule inverseRule) const;
    [[nodiscard]] const Matrix& inverseEpsilon(PwemInverseRule rule) const;

    int mDimension{};
    bool mTensor{};
    std::vector<int> mShape;
    std::vector<Real> mPeriods;
    std::vector<int> mOrders;
    std::array<std::array<Real, 3>, 3> mReciprocal{};
    std::vector<Order> mBasis;
    Matrix mEpsilon;
    Matrix mInverseEpsilonFourier;
    Matrix mInverseEpsilonMatrix;
};

}
