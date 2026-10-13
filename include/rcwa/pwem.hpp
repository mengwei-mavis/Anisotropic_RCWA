#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "rcwa/matrix.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

// Zao-compatible names for z-invariant scalar problems:
// Electric (TE) solves for Ez; Magnetic (TM) solves for Hz.
enum class PwemPolarization { Electric, Magnetic, Vector };
enum class PwemInverseRule { Matrix, Fourier };

struct PwemBands {
    std::size_t pointCount{};
    std::size_t bandCount{};
    // Row-major: point first, band second. Values are k0=omega/c.
    std::vector<Real> k0;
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

    [[nodiscard]] std::vector<Real> solve(
        const std::vector<Real>& reducedK,
        PwemPolarization polarization,
        std::size_t bandCount = 0,
        PwemInverseRule inverseRule = PwemInverseRule::Fourier) const;

    [[nodiscard]] PwemBands solvePath(
        const std::vector<Real>& reducedK,
        std::size_t pointCount,
        PwemPolarization polarization,
        std::size_t bandCount = 0,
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

} // namespace rcwa
