#include "rcwa/computation.hpp"
#include "rcwa/fourier.hpp"
#include "rcwa/geometry.hpp"
#include "rcwa/matrix.hpp"
#include "rcwa/material.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>
#include <vector>

namespace {

using namespace rcwa;

constexpr Real tolerance = Real{256} * std::numeric_limits<Real>::epsilon();

// Slow, independent DFT reference for small asymmetric grids. No FFT or
// convolution helpers are shared with the implementation under test.
std::vector<Complex> directDft(const std::vector<Real>& samples,
                             const std::vector<int>& shape) {
    std::vector<Complex> result(samples.size());
    for (std::size_t k = 0; k < samples.size(); ++k) {
        for (std::size_t j = 0; j < samples.size(); ++j) {
            std::size_t frequency = k, position = j;
            Real phase = 0;
            for (auto axis = shape.rbegin(); axis != shape.rend(); ++axis) {
                phase += Real(frequency % *axis) * Real(position % *axis) / Real(*axis);
                frequency /= *axis;
                position /= *axis;
            }
            result[k] += samples[j] * std::exp(-iu * twoPi * phase) / Real(samples.size());
        }
    }
    return result;
}

TEST_CASE("Shared FFT plans preserve row-major axes and concurrent execution", "[kernels][fourier]") {
    const std::vector<std::vector<int>> shapes{{5}, {3, 4}, {4, 3}, {2, 3, 5}, {3, 2, 5}};
    std::vector<std::vector<Real>> samples;
    std::vector<std::vector<Complex>> expected;
    for (const auto& shape : shapes) {
        std::size_t count = 1;
        for (int size : shape) count *= size;
        std::vector<Real> values(count);
        for (std::size_t i = 0; i < count; ++i) {
            values[i] = std::sin(Real(i) * Real{.73}) + Real(i % 7) / Real{5};
        }
        expected.push_back(directDft(values, shape));
        samples.push_back(std::move(values));
    }
    std::vector<std::vector<Complex>> actual(40);
    runIndexedJobs(actual.size(), 4, [&](std::size_t job) {
        const auto index = job % shapes.size();
        actual[job] = periodicSampleFourier(samples[index], shapes[index]);
    });
    for (std::size_t job = 0; job < actual.size(); ++job) {
        const auto& reference = expected[job % shapes.size()];
        REQUIRE(actual[job].size() == reference.size());
        for (std::size_t k = 0; k < reference.size(); ++k) {
            REQUIRE(std::abs(actual[job][k] - reference[k]) < tolerance);
        }
    }
    // RCWA uses out-of-place FFTs with the same shape as the PWEM in-place
    // plan above. Both must coexist without aliasing their execution buffers.
    const std::vector<Complex> complexSamples(samples[0].begin(), samples[0].end());
    const auto coefficients = fourierCoeffsFromSamples(complexSamples, 5);
    for (int k = -2; k <= 2; ++k) {
        REQUIRE(std::abs(coefficients[k + 2] - expected[0][(k + 5) % 5]) < tolerance);
    }
    const auto repeated = periodicSampleFourier(samples[0], shapes[0]);
    for (std::size_t k = 0; k < repeated.size(); ++k) {
        REQUIRE(std::abs(repeated[k] - expected[0][k]) < tolerance);
    }
}

TEST_CASE("Periodic Fourier rejects invalid grids and nonfinite samples", "[kernels][fourier]") {
    REQUIRE_THROWS_AS(periodicSampleFourier({}, {}), std::invalid_argument);
    REQUIRE_THROWS_AS(periodicSampleFourier({}, {2, 0}), std::invalid_argument);
    REQUIRE_THROWS_AS(periodicSampleFourier({}, {2, -1}), std::invalid_argument);
    REQUIRE_THROWS_AS(periodicSampleFourier({1}, {1, 1, 1, 1}), std::invalid_argument);
    REQUIRE_THROWS_AS(periodicSampleFourier({1, 2}, {3}), std::invalid_argument);
    REQUIRE_THROWS_AS(periodicSampleFourier({std::numeric_limits<Real>::quiet_NaN()}, {1}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(periodicSampleFourier({std::numeric_limits<Real>::infinity()}, {1}),
                      std::invalid_argument);
}

TEST_CASE("Material grid ordering rejects unordered and unbounded axes", "[kernels][fourier]") {
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    const Real inf = std::numeric_limits<Real>::infinity();
    const auto gridFor = [](const std::vector<Real>& axis, bool alongX) {
        PiecewiseMaterialGrid grid;
        grid.x = alongX ? axis : std::vector<Real>{Real{-.5}, Real{.5}};
        grid.y = alongX ? std::vector<Real>{Real{-.5}, Real{.5}} : axis;
        const auto count = axis.empty() ? 0 : axis.size() - 1;
        grid.epsilon.assign(count, Tensor3::isotropic(4));
        grid.mu.assign(count, Tensor3::isotropic(1));
        return grid;
    };
    const std::vector<std::vector<Real>> invalid{
        {}, {Real{-.5}}, {Real{-.4}, Real{.5}}, {Real{-.5}, Real{.4}},
        {nan, Real{.5}}, {Real{-.5}, nan},
        {Real{-.5}, nan, Real{.5}}, {Real{-.5}, inf, Real{.5}},
        {Real{-.5}, -inf, Real{.5}}, {Real{-.5}, 0, 0, Real{.5}},
        {Real{-.5}, Real{.2}, Real{-.2}, Real{.5}}};
    for (bool alongX : {false, true}) {
        REQUIRE_NOTHROW(validateMaterialGrid(gridFor({Real{-.5}, Real{.5}}, alongX)));
        REQUIRE_NOTHROW(validateMaterialGrid(gridFor({Real{-.5}, 0, Real{.5}}, alongX)));
        for (const auto& axis : invalid)
            REQUIRE_THROWS_AS(validateMaterialGrid(gridFor(axis, alongX)), std::invalid_argument);
    }
}

TEST_CASE("Fourier translation preserves sparse block sets and exact diagonals", "[kernels][fourier]") {
    const auto basis = makeHarmonicBasisRanges({-1, 1, 0, 0});
    const Vec2 shift{Real{.23}, Real{-.17}};
    const Matrix original(3, 3, {{1, 2}, {2, -1}, {3, 1},
                                {4, -2}, {5, 3}, {6, -1},
                                {7, 2}, {8, -3}, {9, 4}});
    TensorFourierMatrices tensors;
    // Exercise all four tensor families and both standalone inverse blocks,
    // with holes between populated blocks in each family.
    for (auto* family : {&tensors.eps, &tensors.mu, &tensors.liEpsQ, &tensors.liMuQ})
        (*family)[1][2] = original;
    tensors.liEpsQZzInverse = tensors.liMuQZzInverse = original;
    Matrix phase(3, 3);
    for (std::size_t r = 0; r < basis.size(); ++r)
        phase(r, r) = std::exp(-iu * twoPi * Real(basis.orders[r].m) * shift.x);
    const auto expected = phase * original * adjoint(phase);
    const auto actual = translateTensorFourierMatrices(tensors, basis, shift);
    for (const auto* family : {&actual.eps, &actual.mu, &actual.liEpsQ, &actual.liMuQ}) {
        for (std::size_t r = 0; r < 3; ++r)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto& block = (*family)[r][c];
                if (r == 1 && c == 2) {
                    REQUIRE(maxAbs(block - expected) < tolerance * 10);
                    for (std::size_t i = 0; i < 3; ++i) REQUIRE(block(i, i) == original(i, i));
                } else REQUIRE(block.empty());
            }
    }
    REQUIRE(maxAbs(actual.liEpsQZzInverse - expected) < tolerance * 10);
    REQUIRE(maxAbs(actual.liMuQZzInverse - expected) < tolerance * 10);
    REQUIRE_NOTHROW(translateTensorFourierMatrices({}, basis, shift));
    tensors.mu[2][2] = Matrix(2, 3);
    REQUIRE_THROWS_AS(translateTensorFourierMatrices(tensors, basis, shift), std::invalid_argument);
    tensors.mu[2][2] = Matrix();
    tensors.liMuQZzInverse = Matrix(3, 2);
    REQUIRE_THROWS_AS(translateTensorFourierMatrices(tensors, basis, shift), std::invalid_argument);
}

TEST_CASE("Shared adjoint satisfies the complex inner product identity", "[kernels][matrix]") {
    const Matrix a(2, 3, {{1, 2}, {-2, 1}, {3, -4}, {2, 0}, {0, -3}, {-1, 2}});
    const Matrix x(3, 1, {{2, -1}, {0, 3}, {-1, 4}});
    const Matrix y(2, 1, {{1, 1}, {3, -2}});
    REQUIRE(maxAbs(adjoint(a * x) * y - adjoint(x) * (adjoint(a) * y)) < tolerance);
    REQUIRE(maxAbs(adjoint(adjoint(a)) - a) == 0);
    REQUIRE(adjoint(Matrix(0, 3)).rows() == 3);
    REQUIRE(adjoint(Matrix(0, 3)).cols() == 0);
}

TEST_CASE("Truncated Fourier convolution preserves both edges and zero padding", "[kernels][fourier]") {
    for (int coefficients : {1, 3, 9}) {
        std::vector<Complex> values(coefficients);
        for (int i = 0; i < coefficients; ++i) values[i] = Complex{Real(i + 1), Real(2 * i - 3)};
        for (int retained : {1, 2, 5, 12}) {
            const auto actual = toeplitzConvMatrix(values, retained);
            for (int r = 0; r < retained; ++r)
                for (int c = 0; c < retained; ++c) {
                    const int index = r - c + coefficients / 2;
                    const Complex expected = index >= 0 && index < coefficients ? values[index] : Complex{};
                    REQUIRE(actual(r, c) == expected);
                }
        }
    }
    for (const auto shape : {std::array{1, 3}, std::array{7, 5}, std::array{3, 1}}) {
        std::vector<Complex> values(shape[0] * shape[1]);
        for (std::size_t i = 0; i < values.size(); ++i) values[i] = Complex{Real(i + 1), -Real(i + 2)};
        for (const auto retained : {std::array{3, 5}, std::array{3, 1}, std::array{1, 3}}) {
            const auto basis = makeHarmonicBasisOrders(retained[0] / 2, retained[1] / 2,
                                                       LatticeTruncation::Parallelogramic);
            const auto actual = convMatrix2d(values, shape[0], shape[1], retained[0], retained[1]);
            REQUIRE(maxAbs(actual - convMatrix2d(values, shape[0], shape[1], basis)) == 0);
            // Repeated calls exercise the same cached map with new coefficients.
            auto shifted = values;
            for (auto& value : shifted) value += Complex{3, 2};
            const auto cached = convMatrix2d(shifted, shape[0], shape[1], retained[0], retained[1]);
            for (std::size_t r = 0; r < basis.size(); ++r)
                for (std::size_t c = 0; c < basis.size(); ++c) {
                    const int x = basis.orders[r].m - basis.orders[c].m + shape[0] / 2;
                    const int y = basis.orders[r].n - basis.orders[c].n + shape[1] / 2;
                    const bool available = x >= 0 && x < shape[0] && y >= 0 && y < shape[1];
                    REQUIRE(actual(r, c) == (available ? values[y * shape[0] + x] : Complex{}));
                    REQUIRE(cached(r, c) == (available ? shifted[y * shape[0] + x] : Complex{}));
                }
        }
    }
    REQUIRE_THROWS_AS(toeplitzConvMatrix({1, 2}, 3), std::invalid_argument);
    REQUIRE_THROWS_AS(toeplitzConvMatrix({1}, 0), std::invalid_argument);
    REQUIRE_THROWS_AS(convMatrix2d({1}, 1, 1, 2, 3), std::invalid_argument);
}

TEST_CASE("Profile allocation covers saturated budgets and sub-ulp midpoints", "[kernels][geometry]") {
    AdaptiveProfiledGratingLayer layer;
    layer.fillProfile = {{0, 0}, {Real{.25}, 1}, {1, 0}};
    layer.fillStepTolerance = Real{.1};
    layer.maxSlices = 5;
    auto slices = expandAdaptiveProfiledGratingLayer(layer);
    const std::array<Real, 5> expected{Real{1}/6, Real{.5}, Real{5}/6, Real{.75}, Real{.25}};
    REQUIRE(slices.size() == expected.size());
    for (std::size_t i = 0; i < slices.size(); ++i)
        REQUIRE(std::abs(slices[i].fillFactor - expected[i]) < tolerance);
    layer.maxSlices = 2;
    slices = expandAdaptiveProfiledGratingLayer(layer);
    REQUIRE(slices.size() == 2);
    for (const auto& slice : slices) REQUIRE(slice.fillFactor == Real{.5});
    layer.fillProfile = {{0, Real{.25}}, {Real{.4}, Real{.25}}, {1, Real{.25}}};
    layer.minSlices = layer.maxSlices = 5;
    slices = expandAdaptiveProfiledGratingLayer(layer);
    REQUIRE(slices.size() == 5);
    for (const auto& slice : slices) REQUIRE(slice.fillFactor == Real{.25});

    // There is no representable absolute midpoint between these two depths.
    // The segment's local midpoint and its material value remain well defined.
    layer.fillProfile = {{0, Real{.2}}, {Real{.5}, Real{.2}},
                         {std::nextafter(Real{.5}, Real{1}), Real{.8}}, {1, Real{.8}}};
    layer.minSlices = 1;
    layer.maxSlices = 3;
    slices = expandAdaptiveProfiledGratingLayer(layer);
    REQUIRE(slices.size() == 3);
    REQUIRE(std::abs(slices[1].fillFactor - Real{.5}) < tolerance);
    REQUIRE(slices[1].thicknessUm > 0);

    const std::vector<FillFactorProfilePoint> profile{{0, 0}, {Real{.25}, 1}, {1, 0}};
    for (const auto point : profile)
        REQUIRE(adaptiveProfiledGratingFillAt(profile, point.zFraction) == point.fillFactor);
    REQUIRE(adaptiveProfiledGratingFillAt(profile, Real{.125}) == Real{.5});
    REQUIRE(adaptiveProfiledGratingFillAt(profile, Real{.625}) == Real{.5});
    REQUIRE_THROWS_AS(adaptiveProfiledGratingFillAt(profile, std::numeric_limits<Real>::quiet_NaN()),
                      std::invalid_argument);
}

TEST_CASE("Alloy dispersion retains the configured arithmetic precision", "[kernels][material]") {
    // Afromowitz equation evaluated independently with 50-digit decimal
    // arithmetic for Al0.3Ga0.7As at 1.55 um.
    const auto material = catalogMaterial("AlGaAs", {}, Real{.3});
    const Complex epsilon = material.epsilon(Real{1.55});
    REQUIRE(isFinite(epsilon));
    REQUIRE(std::abs(epsilon.imag()) < tolerance);
    REQUIRE(std::abs(epsilon.real() - Real{10.401021892675245}) < tolerance * Real{11});
}

} // namespace
