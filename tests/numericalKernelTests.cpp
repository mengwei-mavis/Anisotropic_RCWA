#include "rcwa/computation.hpp"
#include "rcwa/fourier.hpp"
#include "rcwa/geometry.hpp"
#include "rcwa/matrix.hpp"
#include "rcwa/material.hpp"
#include "rcwa/physics.hpp"
#include "rcwa/li_factorization.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>
#include <vector>

namespace {

using namespace rcwa;

constexpr Real tolerance = Real{256} * std::numeric_limits<Real>::epsilon();

TEST_CASE("Mueller conversion preserves coherent and incoherent polarization statistics", "[kernels][polarization]") {
    const auto stokes=[](const std::array<Complex,2>& e) {
        return std::array<Real,4>{std::norm(e[0])+std::norm(e[1]),
            std::norm(e[0])-std::norm(e[1]),Real{2}*std::real(std::conj(e[0])*e[1]),
            Real{2}*std::imag(std::conj(e[0])*e[1])};
    };
    const std::array<std::array<Complex,4>,5> systems{{
        {1,0,0,1}, {1,0,0,0}, {1,0,0,iu}, {0,1,1,0},
        {Complex{.3,.4},Complex{-.2,.1},Complex{.7,-.3},Complex{.6,.2}}}};
    const std::array<std::array<Complex,2>,6> inputs{{
        {1,0},{0,1},{1,1},{1,-1},{1,iu},{Complex{.3,.7},Complex{-.8,.2}}}};
    for (const auto& j:systems) {
        const auto m=jonesToMueller(j);
        const auto phase=std::exp(iu*Real{.73});
        auto shifted=j;
        for (auto& entry:shifted) entry*=phase;
        const auto same=jonesToMueller(shifted);
        for (std::size_t k=0;k<16;++k) REQUIRE(std::abs(m[k]-same[k])<tolerance);
        for (std::size_t mixture=0;mixture<inputs.size();++mixture) {
            std::array<Real,4> incident{},expected{};
            // Weighted incoherent ensembles, including partially polarized
            // light; independent Jones-vector propagation builds the oracle.
            for (std::size_t k=0;k<=mixture;++k) {
                const Real weight=Real(k+1)/Real(21);
                const auto& e=inputs[k];
                const auto before=stokes(e);
                const auto after=stokes({j[0]*e[0]+j[1]*e[1],j[2]*e[0]+j[3]*e[1]});
                for (std::size_t r=0;r<4;++r) {incident[r]+=weight*before[r];expected[r]+=weight*after[r];}
            }
            for (std::size_t r=0;r<4;++r) {
                Real actual{};
                for (std::size_t c=0;c<4;++c) actual+=m[4*r+c]*incident[c];
                REQUIRE(std::abs(actual-expected[r])<tolerance*4);
            }
        }
    }
    const auto identity=jonesToMueller({1,0,0,1});
    for (std::size_t r=0;r<4;++r) for (std::size_t c=0;c<4;++c)
        REQUIRE(identity[4*r+c]==Real(r==c));
    const auto plate=jonesToMueller({1,0,0,iu});
    REQUIRE(plate[14]==1); // +45-degree input -> positive V (local LCP).
    REQUIRE(plate[11]==-1);
    REQUIRE_THROWS_AS(jonesToMueller({std::numeric_limits<Real>::quiet_NaN(),0,0,1}),std::invalid_argument);
}

TEST_CASE("Material loss eigenvalues retain scale without overflow or underflow", "[kernels][material]") {
    const Real large = sizeof(Real)==sizeof(float) ? Real{1e20f} : Real(1e200);
    const Real small = sizeof(Real)==sizeof(float) ? Real{1e-25f} : Real(1e-200);
    for (const Real scale : {small,Real{1},large}) {
        Tensor3 epsilon = Tensor3::diagonal(iu*(2*scale),iu*(2*scale),iu*(3*scale));
        epsilon(0,1) = epsilon(1,0) = iu*(3*scale);
        // The loss matrix has eigenvalues {-scale,3*scale,5*scale}.
        auto result = materialPassivity(epsilon,Tensor3::isotropic(1));
        REQUIRE(std::isfinite(result.epsilonMinimumLossEigenvalue));
        REQUIRE(std::abs(result.epsilonMinimumLossEigenvalue/scale+1) < tolerance);
        if (scale>=1) REQUIRE_FALSE(result.passive);
        epsilon(0,1) = epsilon(1,0) = iu*scale;
        result = materialPassivity(epsilon,Tensor3::isotropic(1));
        REQUIRE(std::isfinite(result.epsilonMinimumLossEigenvalue));
        REQUIRE(std::abs(result.epsilonMinimumLossEigenvalue/scale-1) < tolerance);
        REQUIRE(result.passive);
    }
    const Real nearLimit = std::numeric_limits<Real>::max()*Real{.75};
    for (const Real sign : {Real{-1},Real{1}}) {
        const auto result = materialPassivity(
            Tensor3::isotropic(iu*(sign*nearLimit)),Tensor3::isotropic(1));
        REQUIRE(std::isfinite(result.epsilonMinimumLossEigenvalue));
        REQUIRE(std::abs(result.epsilonMinimumLossEigenvalue/nearLimit-sign) < tolerance);
        REQUIRE(result.passive == (sign>0));
    }
}

TEST_CASE("Scalar dispatch preserves small anisotropy and rejects nonfinite tensors", "[kernels][material]") {
    Tensor3 tensor = Tensor3::isotropic(Real{1e-13});
    REQUIRE(tensorIsScalar(tensor));
    tensor(2, 2) = Real{1e-14};
    REQUIRE_FALSE(tensorIsScalar(tensor));
    tensor = Tensor3::isotropic(1);
    tensor(0, 1) = Real{1e-15};
    REQUIRE_FALSE(tensorIsScalar(tensor));
    REQUIRE(tensorIsScalar(tensor, nullptr, Real{1e-12}));
    tensor(0, 1) = std::numeric_limits<Real>::quiet_NaN();
    REQUIRE_FALSE(tensorIsScalar(tensor));
    REQUIRE_FALSE(tensorIsScalar(tensor, nullptr, Real{1e-12}));
}

TEST_CASE("Lamellar tensor Li rule preserves continuous normal flux and tangential fields", "[kernels][fourier]") {
    // Independent interface construction: specify constant D_n and E_t,
    // recover E_n and D_t pointwise from D=epsilon E, then integrate each
    // piecewise field analytically. This checks the operator against physical
    // continuity, including nonreciprocal off-diagonal entries and both axes.
    const std::array<Complex, 3> continuous{Complex{.7, .2}, Complex{-.3, .4}, Complex{.6, -.1}};
    Tensor3 ridge = Tensor3::diagonal(4, 3, 2);
    ridge(0, 1) = Complex{.2, .3}; ridge(1, 0) = Complex{.1, -.2};
    ridge(0, 2) = .15; ridge(2, 0) = -.12;
    ridge(1, 2) = Complex{.1, -.1}; ridge(2, 1) = .2;
    Tensor3 groove = Tensor3::diagonal(2, Real{1.5}, Real{1.2});
    groove(0, 1) = -.1; groove(1, 0) = .12;
    groove(1, 2) = .08; groove(2, 1) = -.04;
    constexpr int half = 2, count = 2*half+1;
    const Real fill = Real{.37};
    const auto integral = [fill](int order) -> Complex {
        return order == 0 ? fill : std::sin(pi*order*fill)/(pi*order);
    };
    for (const auto axis : {detail::LiInterfaceAxis::X, detail::LiInterfaceAxis::Y}) {
        const auto normal = static_cast<std::size_t>(axis);
        const auto convolution = [&](const detail::LiTensorFunction& function) {
            Matrix matrix(count, count);
            for (int r=0; r<count; ++r) for (int c=0; c<count; ++c)
                matrix(r,c) = (function(ridge)-function(groove))*integral(r-c) +
                              (r == c ? function(groove) : Complex{});
            return matrix;
        };
        const auto factorized = detail::liFactorizeTensorLamellar(axis, convolution, "test epsilon");
        const auto fields = [&](const Tensor3& epsilon) {
            auto electric = continuous;
            electric[normal] = continuous[normal];
            for (std::size_t t=0; t<3; ++t) if (t != normal)
                electric[normal] -= epsilon(normal,t)*electric[t];
            electric[normal] /= epsilon(normal,normal);
            std::array<Complex,3> displacement{};
            for (std::size_t r=0; r<3; ++r) for (std::size_t c=0; c<3; ++c)
                displacement[r] += epsilon(r,c)*electric[c];
            return std::pair{electric, displacement};
        };
        const auto [ridgeE, ridgeD] = fields(ridge);
        const auto [grooveE, grooveD] = fields(groove);
        std::array<Matrix,3> electric{Matrix(count,1),Matrix(count,1),Matrix(count,1)};
        std::array<Matrix,3> expected{Matrix(count,1),Matrix(count,1),Matrix(count,1)};
        for (std::size_t component=0; component<3; ++component) for (int i=0; i<count; ++i) {
            electric[component](i,0) = (ridgeE[component]-grooveE[component])*integral(i-half) +
                                      (i == half ? grooveE[component] : Complex{});
            expected[component](i,0) = (ridgeD[component]-grooveD[component])*integral(i-half) +
                                      (i == half ? grooveD[component] : Complex{});
        }
        for (std::size_t r=0; r<3; ++r) {
            Matrix actual(count,1);
            for (std::size_t c=0; c<3; ++c) actual = actual + factorized.q[r][c]*electric[c];
            REQUIRE(maxAbs(actual-expected[r]) < tolerance);
        }
    }
}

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
