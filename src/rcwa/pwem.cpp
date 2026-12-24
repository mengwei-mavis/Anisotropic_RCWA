#include "rcwa/pwem.hpp"

#include "rcwa/fourier.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace rcwa {
namespace {

using Vector = std::array<Real, 3>;

Real dot(const Vector& a, const Vector& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vector cross(const Vector& a, const Vector& b) {
    return {a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

Real norm(const Vector& a) {
    return std::hypot(std::hypot(a[0], a[1]), a[2]);
}

std::array<Vector, 2> transverseBasis(const Vector& q) {
    const Real length = norm(q);
    // At q=0 the two retained acoustic modes have no preferred direction.
    // Use an orthonormal Cartesian gauge, rather than zero field vectors.
    if (length == 0) return {Vector{1, 0, 0}, Vector{0, 1, 0}};
    Vector direction = q;
    for (auto& value : direction) value /= length;
    // Choose the least parallel axis for a well-conditioned cross product.
    const auto axis = static_cast<std::size_t>(std::min_element(
        direction.begin(), direction.end(), [](Real a, Real b) {
            return std::abs(a) < std::abs(b);
        }) - direction.begin());
    Vector reference{};
    reference[axis] = 1;
    Vector first = cross(direction, reference);
    const Real firstLength = norm(first);
    for (auto& value : first) value /= firstLength;
    const Vector second = cross(direction, first);
    return {first, second};
}

std::array<Vector, 2> transverseCurl(const Vector& q) {
    const auto basis = transverseBasis(q);
    return {cross(q, basis[0]), cross(q, basis[1])};
}

Matrix cartesianMagneticModes(const std::vector<Vector>& q,
                              const Matrix& transverse, std::size_t bands) {
    Matrix result(checkedProduct(q.size(), std::size_t{3}, "PWE magnetic modes"), bands);
    for (std::size_t g = 0; g < q.size(); ++g) {
        const auto basis = transverseBasis(q[g]);
        for (std::size_t component = 0; component < 3; ++component)
            for (std::size_t band = 0; band < bands; ++band)
                result(3*g + component, band) =
                    basis[0][component] * transverse(2*g, band) +
                    basis[1][component] * transverse(2*g + 1, band);
    }
    return result;
}

Matrix convolution(const std::vector<Complex>& coefficients,
                   const std::vector<int>& shape,
                   const std::vector<std::array<int, 3>>& basis) {
    const std::size_t count = basis.size();
    Matrix result(count, count);
    for (std::size_t r = 0; r < count; ++r) {

        result(r, r) = Complex{coefficients[0].real(), 0};
        for (std::size_t c = r + 1; c < count; ++c) {
            std::size_t index = 0;
            for (std::size_t axis = 0; axis < shape.size(); ++axis) {
                const int difference = basis[r][axis] - basis[c][axis];
                // Construction guarantees |difference| <= 2*order < shape.
                const int wrapped = difference < 0 ? difference + shape[axis] : difference;
                index = index * static_cast<std::size_t>(shape[axis]) +
                        static_cast<std::size_t>(wrapped);
            }
            const Complex value = coefficients[index];
            result(r, c) = value;
            result(c, r) = std::conj(value);
        }
    }
    return result;
}

// Validate and invert one lossless dielectric tensor via scaled Cholesky.
// This fixed-size operation avoids a LAPACK call/allocation per voxel.
std::array<Real, 9> inverseTensor(Real* values) {
    Real scale = 0;
    for (int i = 0; i < 9; ++i) {
        requireFinite(values[i], "PWE dielectric tensor");
        scale = std::max(scale, std::abs(values[i]));
    }
    requirePositive(scale, "PWE dielectric tensor scale");
    std::array<Real, 9> lower{}, reciprocal{}, result{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j <= i; ++j) {
            const Real a = values[3*i+j] / scale, b = values[3*j+i] / scale;
            if (std::abs(a-b) > Real{128} * std::numeric_limits<Real>::epsilon())
                throw std::invalid_argument("PWE dielectric tensor must be real symmetric positive definite");
            Real value = (a+b) / 2;
            values[3*i+j] = values[3*j+i] = value * scale;
            for (int k = 0; k < j; ++k) value -= lower[3*i+k] * lower[3*j+k];
            if (i == j) {
                requirePositive(value, "PWE dielectric tensor Cholesky pivot (positive definite required)");
                lower[3*i+j] = std::sqrt(value);
            } else lower[3*i+j] = value / lower[3*j+j];
        }
    }
    for (int j = 0; j < 3; ++j)
        for (int i = j; i < 3; ++i) {
            Real value = i == j ? Real{1} : Real{0};
            for (int k = j; k < i; ++k) value -= lower[3*i+k] * reciprocal[3*k+j];
            reciprocal[3*i+j] = value / lower[3*i+i];
        }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            Real value = 0;
            for (int k = std::max(i,j); k < 3; ++k)
                value += reciprocal[3*k+i] * reciprocal[3*k+j];
            result[3*i+j] = value / scale;
            requireFinite(result[3*i+j], "PWE inverse dielectric tensor");
        }
    return result;
}

Matrix tensorConvolution(const std::vector<Real>& samples, const std::vector<int>& shape,
                         const std::vector<std::array<int, 3>>& basis) {
    const std::size_t count = basis.size();
    Matrix result(3*count, 3*count);
    std::vector<Real> component(samples.size()/9);
    for (int i = 0; i < 3; ++i)
        for (int j = i; j < 3; ++j) {
            for (std::size_t p = 0; p < component.size(); ++p)
                component[p] = samples[9*p+3*i+j];
            const auto block = convolution(periodicSampleFourier(component, shape), shape, basis);
            for (std::size_t r = 0; r < count; ++r)
                for (std::size_t c = 0; c < count; ++c) {
                    result(3*r+i, 3*c+j) = block(r,c);
                    result(3*r+j, 3*c+i) = block(r,c);
                }
        }
    return result;
}

}

PwemPolarization parsePwemPolarization(std::string_view name) {
    if (name == "TE") return PwemPolarization::TE;
    if (name == "TM") return PwemPolarization::TM;
    if (name == "vector") return PwemPolarization::Vector;
    throw std::invalid_argument("PWE polarization must be exactly TE, TM or vector (TE: Hz; TM: Ez)");
}

PwemCrystal::PwemCrystal(std::vector<Real> epsilon,
                         std::vector<int> sampleShape,
                         std::vector<Real> periods,
                         std::vector<int> orders,
                         std::vector<std::vector<Real>> latticeVectors)
    : mDimension(static_cast<int>(sampleShape.size())),
      mShape(std::move(sampleShape)), mPeriods(std::move(periods)),
      mOrders(std::move(orders)) {
    if (mDimension < 1 || mDimension > 3 || mOrders.size() != mShape.size())
        throw std::invalid_argument("PWE requires matching 1-D, 2-D or 3-D shape/periods/orders");
    if (!latticeVectors.empty()) {
        if (latticeVectors.size() != mShape.size() || !mPeriods.empty())
            throw std::invalid_argument("PWE lattice vectors must match the sample dimension with empty periods");
        std::array<Vector, 3> axes{};
        for (int axis = 0; axis < 3; ++axis) axes[axis][axis] = 1;
        for (int axis = 0; axis < mDimension; ++axis) {
            const auto& vector = latticeVectors[axis];
            if (vector.size() != mShape.size())
                throw std::invalid_argument("PWE lattice matrix must be square");
            axes[axis] = {};
            for (int component = 0; component < mDimension; ++component) {
                requireFinite(vector[component], "PWE lattice vector");
                axes[axis][component] = vector[component];
            }
            const Real length = norm(axes[axis]);
            requirePositive(length, "PWE lattice vector length");
            mPeriods.push_back(length);
            for (Real& value : axes[axis]) value /= length;
        }
        const std::array<Vector, 3> dual{cross(axes[1], axes[2]),
                                       cross(axes[2], axes[0]),
                                       cross(axes[0], axes[1])};
        const Real determinant = dot(axes[0], dual[0]);
        if (std::abs(determinant) <= Real{128} * std::numeric_limits<Real>::epsilon())
            throw std::invalid_argument("PWE lattice vectors must be linearly independent");
        // b_i dot a_j = 2*pi delta_ij; normalize before inversion to avoid
        // overflow/underflow in the dimensional cell determinant.
        for (int axis = 0; axis < mDimension; ++axis)
            for (int component = 0; component < mDimension; ++component)
                mReciprocal[axis][component] = twoPi / mPeriods[axis] * (dual[axis][component] / determinant);
    } else {
        if (mPeriods.size() != mShape.size())
            throw std::invalid_argument("PWE periods must match the sample dimension");
        for (std::size_t axis = 0; axis < mPeriods.size(); ++axis) {
            requirePositive(mPeriods[axis], "PWE period");
            mReciprocal[axis][axis] = twoPi / mPeriods[axis];
        }
    }
    for (const auto& vector : mReciprocal)
        for (Real value : vector) requireFinite(value, "PWE reciprocal lattice vector");
    std::size_t samples = 1, count = 1;
    for (std::size_t axis = 0; axis < mShape.size(); ++axis) {
        const int order = mOrders[axis];
        if (order < 0 || order > (std::numeric_limits<int>::max() - 1) / 4 ||
            mShape[axis] < 4 * order + 1)
            throw std::invalid_argument("PWE samples per axis must be >= 4*order+1, with nonnegative orders");
        samples = checkedProduct(samples, static_cast<std::size_t>(mShape[axis]), "PWE grid");
        count = checkedProduct(count, static_cast<std::size_t>(2 * order + 1), "PWE basis");
    }
    mTensor = mDimension == 3 && epsilon.size() == checkedProduct(samples, std::size_t{9}, "PWE tensor grid");
    if (epsilon.size() != samples && !mTensor)
        throw std::invalid_argument("PWE epsilon size must match the sample grid");
    if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()) / (mTensor ? 3 : 2))
        throw std::invalid_argument("PWE basis exceeds the LAPACK dimension range");
    if (!mTensor)
        for (Real value : epsilon) requirePositive(value, "PWE scalar lossless epsilon");
    mBasis.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        std::size_t remainder = index;
        Order order{};
        for (int axis = mDimension - 1; axis >= 0; --axis) {
            const auto size = static_cast<std::size_t>(2 * mOrders[axis] + 1);
            order[axis] = static_cast<int>(remainder % size) - mOrders[axis];
            remainder /= size;
        }
        mBasis.push_back(order);
    }
    if (mTensor) {
        std::vector<Real> reciprocal(epsilon.size());
        for (std::size_t p = 0; p < samples; ++p) {
            const auto tensor = inverseTensor(epsilon.data() + 9*p);
            std::copy(tensor.begin(), tensor.end(), reciprocal.begin() + 9*p);
        }
        mInverseEpsilonFourier = tensorConvolution(reciprocal, mShape, mBasis);
        mInverseEpsilonMatrix = inverse(tensorConvolution(epsilon, mShape, mBasis));
        detail::enforceHermitian(mInverseEpsilonMatrix);
        return;
    }
    mEpsilon = convolution(periodicSampleFourier(epsilon, mShape), mShape, mBasis);
    for (Real& value : epsilon) {
        value = Real{1} / value;
        requirePositive(value, "PWE reciprocal epsilon");
    }
    mInverseEpsilonFourier = convolution(periodicSampleFourier(epsilon, mShape), mShape, mBasis);
    mInverseEpsilonMatrix = inverse(mEpsilon);
    detail::enforceHermitian(mInverseEpsilonMatrix);
}

std::vector<std::vector<Real>> PwemCrystal::reciprocalVectors() const {
    std::vector<std::vector<Real>> rows;
    rows.reserve(mDimension);
    for (int i = 0; i < mDimension; ++i)
        rows.emplace_back(mReciprocal[i].begin(), mReciprocal[i].begin() + mDimension);
    return rows;
}

const Matrix& PwemCrystal::inverseEpsilon(PwemInverseRule rule) const {
    if (rule == PwemInverseRule::Matrix) return mInverseEpsilonMatrix;
    if (rule == PwemInverseRule::Fourier) return mInverseEpsilonFourier;
    throw std::invalid_argument("invalid PWE inverse rule");
}

std::vector<Vector> PwemCrystal::wavevectors(const std::vector<Real>& reducedK) const {
    if (reducedK.size() != mShape.size())
        throw std::invalid_argument("PWE reduced k dimension must match the crystal");
    for (Real value : reducedK) requireFinite(value, "PWE reduced k");
    std::vector<Vector> result(mBasis.size());
    for (std::size_t i = 0; i < mBasis.size(); ++i) {
        for (int axis = 0; axis < mDimension; ++axis)
            for (int component = 0; component < mDimension; ++component)
                result[i][component] += (reducedK[axis] + Real(mBasis[i][axis])) *
                                        mReciprocal[axis][component];
        for (Real value : result[i]) requireFinite(value, "PWE wavevector");
    }
    return result;
}

Matrix PwemCrystal::scalarOperator(const std::vector<Vector>& q,
                                   PwemPolarization polarization,
                                   PwemInverseRule inverseRule) const {
    if (mDimension > 2)
        throw std::invalid_argument("3-D PWE requires vector polarization; Ez/Hz separation is not valid");
    const std::size_t count = q.size();
    Matrix result(count, count);
    if (polarization == PwemPolarization::TM) {
        for (std::size_t i = 0; i < count; ++i) result(i, i) = dot(q[i], q[i]);
    } else if (polarization == PwemPolarization::TE) {
        const Matrix& eta = inverseEpsilon(inverseRule);
        for (std::size_t r = 0; r < count; ++r)
            for (std::size_t c = 0; c < count; ++c)
                result(r, c) = eta(r, c) * dot(q[r], q[c]);
    } else {
        throw std::invalid_argument("invalid scalar PWE polarization");
    }
    return result;
}

Matrix PwemCrystal::vectorOperator(const std::vector<Vector>& q,
                                   PwemInverseRule inverseRule) const {
    const std::size_t count = q.size();
    const Matrix& eta = inverseEpsilon(inverseRule);
    std::vector<std::array<Vector, 2>> curls;
    curls.reserve(count);
    for (const auto& vector : q) curls.push_back(transverseCurl(vector));
    // Assemble directly in the 2N transverse basis; never allocate the 3N
    // operator or retain its N unphysical longitudinal zero eigenvalues.
    Matrix result(2 * count, 2 * count);
    if (!mTensor) {
        for (std::size_t r = 0; r < count; ++r)
            for (std::size_t c = 0; c < count; ++c)
                for (std::size_t i = 0; i < 2; ++i)
                    for (std::size_t j = 0; j < 2; ++j)
                        result(2*r+i, 2*c+j) = eta(r, c) * dot(curls[r][i], curls[c][j]);
        return result;
    }
    // C_r^T eta_rc C_c: contract eta_rc C_c once per column, then reuse it
    // for both rows. This replaces four 3x3 contractions per block with
    // two matrix-vector products and four dot products.
    for (std::size_t r = 0; r < count; ++r)
        for (std::size_t c = 0; c < count; ++c)
            for (std::size_t j = 0; j < 2; ++j) {
                std::array<Complex, 3> weighted{};
                for (std::size_t a = 0; a < 3; ++a)
                    for (std::size_t b = 0; b < 3; ++b)
                        weighted[a] += eta(3*r+a, 3*c+b) * curls[c][j][b];
                for (std::size_t i = 0; i < 2; ++i) {
                    Complex value{};
                    for (std::size_t a = 0; a < 3; ++a) value += curls[r][i][a] * weighted[a];
                    result(2*r+i, 2*c+j) = value;
                }
            }
    return result;
}

std::vector<Real> PwemCrystal::solve(const std::vector<Real>& reducedK,
                                     PwemPolarization polarization,
                                     std::size_t bandCount,
                                     PwemInverseRule inverseRule,
                                     Matrix* vectors) const {
    const auto q = wavevectors(reducedK);
    Matrix op = polarization == PwemPolarization::Vector
                    ? vectorOperator(q, inverseRule)
                    : scalarOperator(q, polarization, inverseRule);
    if (bandCount > op.rows())
        throw std::invalid_argument("requested PWE bands exceed the retained basis size");
    auto values = hermitianEigenvalues(op,
        polarization == PwemPolarization::TM ? &mEpsilon : nullptr, vectors);
    const Real scale = std::max(std::abs(values.back()),
                                std::numeric_limits<Real>::min());
    const Real tolerance = Real{128} * std::numeric_limits<Real>::epsilon() *
                           Real(op.rows()) * scale;
    for (Real& value : values) {
        if (value < -tolerance)
            throw std::runtime_error("positive-dielectric PWE produced a negative eigenvalue");
        value = std::sqrt(std::max(value, Real{0}));
    }
    // Retain the acoustic zero branches at Gamma. They are physical limits,
    // not longitudinal modes. q=0 has a fixed two-dimensional vector gauge.
    if (std::any_of(q.begin(), q.end(), [](const Vector& vector) { return norm(vector) == 0; })) {
        values[0] = 0;
        if (polarization == PwemPolarization::Vector) values[1] = 0;
    }
    if (bandCount != 0) values.resize(bandCount);
    if (vectors) {
        if (polarization == PwemPolarization::Vector)
            *vectors = cartesianMagneticModes(q, *vectors, values.size());
        else if (bandCount != 0)
            *vectors = vectors->block(0, 0, op.rows(), bandCount);
    }
    return values;
}

Matrix PwemCrystal::sampleModes(const std::vector<Real>& reducedK,
                                const Matrix& coefficients,
                                const std::vector<Real>& fractionalPoints,
                                PwemPolarization polarization,
                                bool periodicPart) const {
    if (reducedK.size() != mShape.size())
        throw std::invalid_argument("PWE reduced k dimension must match the crystal");
    for (Real value : reducedK) requireFinite(value, "PWE reduced k");
    const bool vector = polarization == PwemPolarization::Vector;
    if (!vector && (mDimension > 2 || (polarization != PwemPolarization::TE &&
                                      polarization != PwemPolarization::TM)))
        throw std::invalid_argument("PWE sampling requires TE/TM in 1-D/2-D or vector polarization");
    const std::size_t components = vector ? 3 : 1;
    if (coefficients.rows() != checkedProduct(mBasis.size(), components, "PWE coefficients") ||
        coefficients.cols() == 0)
        throw std::invalid_argument("PWE coefficients must match the harmonic/component basis and contain columns");
    for (Complex value : coefficients.data()) requireFinite(value, "PWE field coefficient");
    if (fractionalPoints.size() % mShape.size() != 0)
        throw std::invalid_argument("PWE sample points must have shape (points, dimension)");
    for (Real value : fractionalPoints) requireFinite(value, "PWE sample coordinate");
    const std::size_t points = fractionalPoints.size() / mShape.size();
    Matrix result(checkedProduct(points, components, "PWE sampled fields"), coefficients.cols());
    // The last reciprocal axis varies fastest. Evaluate independent 1-D
    // phases once per point, then form their tensor product in basis order.
    const auto width = [&](int axis) -> std::size_t {
        return axis < mDimension ? 2 * mOrders[axis] + 1 : 1;
    };
    const auto nx = width(0), ny = width(1), nz = width(2);
    std::vector<Complex> phases(nx + ny + nz, Complex{1});
    const std::size_t stride = components * coefficients.cols();
    const bool reduced = periodicPart || std::all_of(reducedK.begin(), reducedK.end(),
        [](Real k) { return std::abs(k) <= 1; });
    for (std::size_t point = 0; point < points; ++point) {
        const auto* u = fractionalPoints.data() + point * mShape.size();
        auto* dst = result.data().data() + point * stride;
        const auto* src = coefficients.data().data();
        const auto accumulate = [&](Complex phase) {
            for (std::size_t i = 0; i < stride; ++i) dst[i] += phase * src[i];
            src += stride;
        };
        // Preserve the original summation and overflow check for unbounded
        // coordinates, where separate argument reduction can lose accuracy.
        if (mDimension == 1 || !reduced || std::any_of(u, u + mDimension,
                [](Real x) { return std::abs(x) > 1; })) {
            for (const auto& order : mBasis) {
                Real phase{};
                for (int a = 0; a < mDimension; ++a)
                    phase += (Real(order[a]) + (periodicPart ? Real{0} : reducedK[a])) * u[a];
                requireFinite(twoPi * phase, "PWE field phase");
                accumulate(std::exp(Complex{0, twoPi * phase}));
            }
            continue;
        }
        auto* next = phases.data();
        for (int a = 0; a < mDimension; ++a) {
            const Real shift = periodicPart ? Real{0} : reducedK[a];
            for (int g = -mOrders[a]; g <= mOrders[a]; ++g)
                *next++ = std::exp(Complex{0, twoPi * ((Real(g) + shift) * u[a])});
        }
        for (std::size_t i = 0; i < nx; ++i)
            for (std::size_t j = 0; j < ny; ++j) {
                const Complex xy = phases[i] * phases[nx + j];
                for (std::size_t k = 0; k < nz; ++k)
                    accumulate(xy * phases[nx + ny + k]);
            }
    }
    return result;
}

PwemBerry PwemCrystal::berryCurvature(const std::array<Real, 4>& bounds,
                                      const std::array<std::size_t, 2>& mesh,
                                      PwemPolarization polarization,
                                      std::size_t band,
                                      PwemInverseRule inverseRule) const {
    if (mDimension != 2 || (polarization != PwemPolarization::TM &&
                            polarization != PwemPolarization::TE))
        throw std::invalid_argument("Berry curvature requires 2-D scalar Ez or Hz modes");
    for (Real value : bounds) requireFinite(value, "Berry k bounds");
    if (!(bounds[0] < bounds[1]) || !(bounds[2] < bounds[3]))
        throw std::invalid_argument("Berry k bounds must be increasing on each axis");
    for (auto size : mesh)
        if (size == 0 || size >= std::size_t(std::numeric_limits<int>::max()))
            throw std::invalid_argument("Berry mesh sizes must be positive and below the integer limit");
    const std::size_t count = mBasis.size();
    if (band >= count)
        throw std::invalid_argument("Berry band index exceeds the retained basis size");
    const Real du = (bounds[1] - bounds[0]) / Real(mesh[0]);
    const Real dv = (bounds[3] - bounds[2]) / Real(mesh[1]);
    requirePositive(du, "Berry grid spacing");
    requirePositive(dv, "Berry grid spacing");
    PwemBerry result;
    result.flux.resize(checkedProduct(mesh[0], mesh[1], "Berry flux"));
    result.minimumGap = std::numeric_limits<Real>::infinity();

    const auto rowSize = checkedProduct(mesh[1] + 1, count, "Berry states");
    std::vector<Complex> previous(rowSize), current(rowSize);
    std::vector<Complex> horizontal(mesh[1] + 1), vertical(mesh[1]), previousVertical(mesh[1]);
    const auto link = [&](const std::vector<Complex>& row, std::size_t j, const Matrix& weighted) {
        Complex overlap{};
        for (std::size_t g = 0; g < count; ++g)
            overlap += std::conj(row[j*count + g]) * weighted(g, 0);
        const Real magnitude = std::abs(overlap);
        if (!(magnitude > Real{128} * std::numeric_limits<Real>::epsilon()))
            throw std::runtime_error("vanishing Berry overlap: refine the k mesh");
        return overlap / magnitude;
    };
    for (std::size_t i = 0; i <= mesh[0]; ++i) {
        for (std::size_t j = 0; j <= mesh[1]; ++j) {
            Matrix vectors;
            const auto values = solve({bounds[0] + Real(i)*du, bounds[2] + Real(j)*dv},
                polarization, std::min(count, band + 2), inverseRule, &vectors);
            Real gap = std::numeric_limits<Real>::infinity();
            if (band > 0) gap = values[band] - values[band - 1];
            if (band + 1 < count) gap = std::min(gap, values[band + 1] - values[band]);
            const Real tolerance = Real{128} * std::numeric_limits<Real>::epsilon() *
                                   Real(count) * std::max(std::abs(values[band]),
                                                          std::numeric_limits<Real>::min());
            if (gap <= tolerance)
                throw std::runtime_error("Berry band is not isolated at a sampled k point");
            result.minimumGap = std::min(result.minimumGap, gap);
            Matrix state = vectors.block(0, band, count, 1);
            std::copy(state.data().begin(), state.data().end(), current.begin() + j*count);
            // Ez generalized modes require the epsilon metric; Hz uses identity.
            if (polarization == PwemPolarization::TM) state = multiply(mEpsilon, state);
            if (i > 0) horizontal[j] = link(previous, j, state);
            if (j > 0) vertical[j - 1] = link(current, j - 1, state);
        }
        if (i > 0)
            for (std::size_t j = 0; j < mesh[1]; ++j)
                // A = i <u|metric grad u>; positively oriented (u,v) loop.
                result.flux[(i - 1)*mesh[1] + j] = -std::arg(horizontal[j] * vertical[j] *
                    std::conj(horizontal[j + 1]) * std::conj(previousVertical[j]));
        previous.swap(current);
        previousVertical.swap(vertical);
    }
    return result;
}

PwemBands PwemCrystal::solvePath(const std::vector<Real>& reducedK,
                                 std::size_t pointCount,
                                 PwemPolarization polarization,
                                 std::size_t bandCount,
                                 PwemInverseRule inverseRule) const {
    if (pointCount == 0 || reducedK.size() != checkedProduct(pointCount, mShape.size(), "PWE k path"))
        throw std::invalid_argument("PWE path must be a nonempty (points, dimension) array");
    PwemBands result;
    result.pointCount = pointCount;
    std::vector<Real> point(mShape.size());
    // Sorted eigenvalues at an identical endpoint do not depend on path history.
    const bool closed = pointCount > 1 && std::equal(reducedK.begin(),
        reducedK.begin() + mDimension, reducedK.end() - mDimension);
    for (std::size_t i = 0; i < pointCount - closed; ++i) {
        std::copy_n(reducedK.begin() + i * mShape.size(), mShape.size(), point.begin());
        const auto values = solve(point, polarization, bandCount, inverseRule);
        if (i == 0) {
            result.bandCount = values.size();
            result.k0.reserve(checkedProduct(pointCount, result.bandCount, "PWE bands"));
        }
        result.k0.insert(result.k0.end(), values.begin(), values.end());
    }
    if (closed) {
        const auto end = result.k0.size();
        result.k0.resize(end + result.bandCount);
        std::copy_n(result.k0.begin(), result.bandCount, result.k0.begin() + end);
    }
    return result;
}

}
