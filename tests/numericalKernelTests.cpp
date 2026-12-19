#include "rcwa/computation.hpp"
#include "rcwa/fourier.hpp"
#include "rcwa/geometry.hpp"
#include "rcwa/matrix.hpp"
#include "rcwa/material.hpp"
#include "rcwa/physics.hpp"
#include "rcwa/li_factorization.hpp"
#include "rcwa/solver.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>
#include <vector>

namespace {

using namespace rcwa;

constexpr Real tolerance = Real{256} * std::numeric_limits<Real>::epsilon();

TEST_CASE("Independent harmonic solves match full continuity matrices", "[kernels][field]") {
    SolverState state;
    state.harmonicCountMode = false;
    state.orderX = 2;
    state.truncation = LatticeTruncation::Parallelogramic;
    state.periodUm = Vec2{Real{1.1}, Real{1.4}};
    state.thetaDeg = 14;
    state.phiDeg = 32;
    auto eps = Tensor3::diagonal(2,3,4);
    eps(0,2) = eps(2,0) = Real{.15};
    for (int layers : {0, 2, 5}) {
        state.layers.resize(layers, UniformLayer{Material::anisotropic("film", eps), Real{.12}});
        auto stack = prepareStackFromState(state);
        const auto n = stack.basis.size();
        REQUIRE(n == 5);
        Matrix top(2*n,3), bottom(2*n,3);
        std::vector<Matrix> jumps(layers+1);
        jumps[layers/2] = Matrix(4*n,3);
        for (std::size_t i=0; i<top.size(); ++i) {
            top.data()[i] = Real(i%7)/11;
            bottom.data()[i] = iu*(Real(i%5)/13);
            jumps[layers/2].data()[2*i] = Complex{Real{.01}, Real(i%3)/17};
        }
        const auto compact = solveStackAmplitudes(stack, top, bottom, jumps);
        REQUIRE_THROWS_AS(solveStackAmplitudes(stack, top, Matrix(n,3), jumps), std::invalid_argument);
        for (auto& modes : stack.media) {
            REQUIRE(hasCompactUniformModes(modes));
            modes.W = materializeModeMatrix(modes);
            modes.uniformBlocks.clear();
        }
        const auto dense = solveStackAmplitudes(stack, top, bottom, jumps);
        const auto check = [](const Matrix& a, const Matrix& b) {
            REQUIRE(maxAbs(a-b) <= 8*tolerance*std::max(Real{1},maxAbs(b)));
        };
        check(compact.reflected,dense.reflected);
        check(compact.transmitted,dense.transmitted);
        for (int j=0; j<layers; ++j) {
            check(compact.layerDownTop[j], dense.layerDownTop[j]);
            check(compact.layerUpBottom[j], dense.layerUpBottom[j]);
        }
    }
}

TEST_CASE("Grid sampling preserves periodic copies and region priority", "[kernels][pattern]") {
    PatternedLayer2D layer;
    layer.periodXUm = 1;
    layer.periodYUm = Real{1.25};
    layer.sampleCountX = 39;
    layer.sampleCountY = 28;
    const auto a = Material::constant("a", 2);
    const auto b = Material::constant("b", 3);
    const Vec2 center{Real{.47}, Real{-.56}};
    const auto basis = makeHarmonicBasisOrders(1,1,LatticeTruncation::Parallelogramic);
    for (const auto& region : {
        PatternRegion::ellipse(a,center,33,{Real{.18},Real{.27}}),
        PatternRegion::roundedRectangle(a,center,27,{Real{.3},Real{.24}},Real{.08}),
        PatternRegion::cross(a,center,72,{Real{.4},Real{.32}},{Real{.09},Real{.12}}),
        PatternRegion::ring(a,center,Real{.22},Real{.11}),
        PatternRegion::capsule(a,center,17,Real{.6},Real{.12}),
        PatternRegion::rectangle(a,center,13,{Real{.7},Real{.2}}),
        PatternRegion::polygon(a,center,7,{{0,0},{Real{.27},0},{0,Real{.32}}})}) {
        layer.regions = {region, PatternRegion::circle(b,center,Real{.11})};
        const auto cache = precomputePatternedLayer2dGeometry(layer,basis);
        const auto nx=cache.sampleCountX, ny=cache.sampleCountY;
        for (int j=0; j<ny; ++j) for (int i=0; i<nx; ++i) {
            const Real x=((i+Real{.5})/nx-Real{.5})*layer.periodXUm;
            const Real y=((j+Real{.5})/ny-Real{.5})*layer.periodYUm;
            const auto& mat = patternedMaterialAt(layer,x,y);
            const auto slot = &mat == &layer.background ? 0u : (&mat == &layer.regions[0].material ? 1u : 2u);
            REQUIRE(cache.sampleMaterialIndices[j*nx+i] == slot);
        }
    }
}

TEST_CASE("Joint film propagation equals separate TE and TM recurrences", "[kernels][film]") {
    const std::vector<IsotropicFilm> films{
        {{2,Real{.07}},{Real{1.3},Real{.02}},Real{.18}},
        {Real{.25},1,Real{.27}}, {1,1,0}, {4,1,Real{.41}}};
    for (Real kx : {Real{0},Real{.5},Real{.81}}) {
        const auto pair = detail::isotropicFilmChannels(1,1,Real{.25},1,films,kx,0,Real{.71});
        for (int p=0; p<2; ++p) {
            const auto single = isotropicFilmStack(1,1,Real{.25},1,films,kx,0,Real{.71},
                p==0 ? Polarization::TE : Polarization::TM);
            REQUIRE(std::abs(pair[p].reflection-single.reflection) < tolerance);
            REQUIRE(std::abs(pair[p].transmission-single.transmission) < tolerance);
            REQUIRE(std::abs(pair[p].transmittance-single.transmittance) < tolerance);
        }
    }
}

TEST_CASE("Piecewise convolution preserves lossy contrast for both Fourier signs", "[kernels][fourier]") {
    const Complex a{2,Real{.4}}, b{Real{1.4},Real{.9}};
    for (int order : {0,2,7}) {
        const auto matrix = piecewiseConvolution({-1, Real{-.25}, 1}, {a,b}, order, 2);
        const auto coefficients = fourierCoeffsBinaryGrating(Real{.375},a,b,4*order+1,Real{-.3125});
        REQUIRE(maxAbs(matrix - toeplitzConvMatrix(coefficients,2*order+1)) < tolerance);
    }
}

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
            // The same envelope with a permuted interior must keep its actual ordering.
            auto permuted = basis;
            if (permuted.size() > 3) std::swap(permuted.orders[1], permuted.orders[2]);
            const auto reordered = convMatrix2d(values, shape[0], shape[1], permuted);
            auto shifted = values;
            for (auto& value : shifted) value += Complex{3, 2};
            const auto cached = convMatrix2d(shifted, shape[0], shape[1], retained[0], retained[1]);
            for (std::size_t r = 0; r < basis.size(); ++r)
                for (std::size_t c = 0; c < basis.size(); ++c) {
                    const int x = basis.orders[r].m - basis.orders[c].m + shape[0] / 2;
                    const int y = basis.orders[r].n - basis.orders[c].n + shape[1] / 2;
                    const bool available = x >= 0 && x < shape[0] && y >= 0 && y < shape[1];
                    REQUIRE(actual(r, c) == (available ? values[y * shape[0] + x] : Complex{}));
                    const auto original = [&](std::size_t i) {
                        return basis.size() > 3 && (i == 1 || i == 2) ? 3 - i : i;
                    };
                    REQUIRE(reordered(r, c) == actual(original(r), original(c)));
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

Matrix coupledConstitutive() {
    Matrix c(6,6);
    for(std::size_t i=0;i<6;++i) for(std::size_t j=0;j<6;++j)
        c(i,j)=i==j ? Complex{Real(i<3?2.5:1.2)+Real{.06}*i,Real{.03}}
                    : Complex{Real{.013}*Real(int((3*i+j)%5)-2),Real{.011}*Real(int((i+2*j)%7)-3)};
    return c;
}

TEST_CASE("Autodiff LU reuses pivoted factors for complex adjoint solves", "[kernels][autodiff]") {
    Matrix a(3,3),b(3,2),da(3,3),db(3,2),seed(3,2);
    for(std::size_t i=0;i<a.size();++i) {
        a.data()[i]={Real{.17}*Real(i+1),Real{.09}*Real(int(i%3)-1)};
        da.data()[i]={Real{-.04}*Real(i+1),Real{.03}};
    }
    a(0,0)=Real{.01};a(1,1)+=2;a(2,2)+=3; // Force a nontrivial row pivot.
    for(std::size_t i=0;i<b.size();++i) {
        b.data()[i]={Real{.13}*Real(i+1),Real{-.1}};
        db.data()[i]={Real{-.07},Real{.02}*Real(i)};
        seed.data()[i]={Real{.08}*Real(i+1),Real{.05}};
    }
    detail::MatrixTape tape;const auto x=tape.input(a),y=tape.input(b),z=tape.solve(x,y);
    const auto result=solveLinear(a,b);REQUIRE(maxAbs(tape.value(z)-result)<tolerance*10);
    const auto gradients=tape.backward({{z,seed}});
    Real actual{};
    for(std::size_t i=0;i<da.size();++i) actual+=std::real(std::conj(gradients[x].data()[i])*da.data()[i]);
    for(std::size_t i=0;i<db.size();++i) actual+=std::real(std::conj(gradients[y].data()[i])*db.data()[i]);
    // Differentiate A X=B independently: dX=A^-1(dB-dA X).
    const auto derivative=solveLinear(a,db-da*result);Real expected{};
    for(std::size_t i=0;i<seed.size();++i) expected+=std::real(std::conj(seed.data()[i])*derivative.data()[i]);
    REQUIRE(std::abs(actual-expected)<tolerance*30);
    auto copy=tape;
    const auto again=copy.backward({{z,seed}});
    REQUIRE(maxAbs(again[x]-gradients[x])<tolerance);
    const auto rectangular=tape.input(Matrix(3,2,1));
    REQUIRE_THROWS_AS(tape.solve(rectangular,y),std::invalid_argument);
    const auto singular=tape.input(Matrix(3,3,1));
    REQUIRE_THROWS_AS(tape.solve(singular,y),std::runtime_error);
}

TEST_CASE("Adjoint products accumulate rectangular and shared complex operands", "[kernels][autodiff]") {
    for(const auto dimensions:{std::array<std::size_t,3>{1,3,5},{7,2,4},{3,5,1}}) {
        const auto [m,k,n]=dimensions;
        Matrix a(m,k),b(k,n),seed(m,n);
        for(std::size_t i=0;i<a.size();++i) a.data()[i]={Real(i+1)/13,Real(i%3)/7};
        for(std::size_t i=0;i<b.size();++i) b.data()[i]={Real(i+1)/17,-Real(i%4)/11};
        for(std::size_t i=0;i<seed.size();++i) seed.data()[i]={Real(i%5)/19,Real(i+1)/23};
        detail::MatrixTape tape;const auto x=tape.input(a),y=tape.input(b),z=tape.product(x,y);
        const Complex factor{Real{.7},Real{-.2}};
        const auto output=tape.add(z,tape.scale(z,factor));
        const auto gradients=tape.backward({{output,seed}});
        const auto effective=std::conj(Complex{1}+factor)*seed;
        REQUIRE(maxAbs(gradients[x]-effective*adjoint(b))<tolerance*20);
        REQUIRE(maxAbs(gradients[y]-adjoint(a)*effective)<tolerance*20);
    }
    Matrix a(5,5),seed(5,5);
    for(std::size_t i=0;i<a.size();++i) {
        a.data()[i]={Real(i+1)/31,Real(i%3)/11};
        seed.data()[i]={Real(i%7)/17,-Real(i+1)/37};
    }
    detail::MatrixTape tape;const auto x=tape.input(a),squared=tape.product(x,x);
    const auto expected=seed*adjoint(a)+adjoint(a)*seed;
    REQUIRE(maxAbs(tape.backward({{squared,seed}})[x]-expected)<tolerance*20);
}

TEST_CASE("Direct rational scattering preserves general port transforms and derivatives", "[kernels][autodiff]") {
    for(const std::size_t n:{2,3,6}) for(const Real thickness:{Real{0},Real{.13},Real{.71}}) {
        Matrix state(2*n,2*n),direction(2*n,2*n),ports=Matrix::identity(2*n);
        std::array<Matrix,4> seeds{Matrix(n,n),Matrix(n,n),Matrix(n,n),Matrix(n,n)};
        for(std::size_t i=0;i<state.size();++i) {
            state.data()[i]={Real{.15}*std::sin(Real(i)),Real{.11}*std::cos(Real(i+1))};
            direction.data()[i]={Real{.07}*std::cos(Real(i)),Real{.09}*std::sin(Real(i+1))};
            ports.data()[i]+=Complex{Real{.06}*std::sin(Real(i+2)),Real{.04}*std::cos(Real(i))};
        }
        for(std::size_t b=0;b<4;++b) for(std::size_t i=0;i<n*n;++i)
            seeds[b].data()[i]={Real{.1}*std::sin(Real(i+b)),Real{.13}*std::cos(Real(i+2*b))};
        const Real wavelength=Real{1.27};
        const auto reference=[&](const Matrix& a,Real d) {
            const auto transfer=solveLinear(ports,matrixExponential(iu*(twoPi*d/wavelength)*a)*ports);
            const auto aa=transfer.block(0,0,n,n),bb=transfer.block(0,n,n,n);
            const auto cc=transfer.block(n,0,n,n),dd=transfer.block(n,n,n,n);
            const auto di=inverse(dd),dc=solveLinear(dd,cc);
            return std::array<Matrix,4>{-dc,di,aa-bb*dc,bb*di};
        };
        detail::MatrixTape tape;const auto a=tape.input(state),d=tape.input(Matrix(1,1,thickness));int steps{};
        const auto outputs=detail::differentiableLayerScattering(tape,a,d,wavelength,ports,0,steps);
        const auto expected=reference(state,thickness);
        std::vector<std::pair<detail::MatrixTape::Id,Matrix>> cotangents;
        for(std::size_t b=0;b<4;++b) {
            REQUIRE(maxAbs(tape.value(outputs[b])-expected[b])<tolerance*100);
            cotangents.emplace_back(outputs[b],seeds[b]);
        }
        const auto gradients=tape.backward(cotangents);
        Real analytic=Real{.21}*gradients[d](0,0).real();
        for(std::size_t i=0;i<state.size();++i)
            analytic+=std::real(std::conj(gradients[a].data()[i])*direction.data()[i]);
        const Real step=sizeof(Real)==sizeof(float)?Real{.002}:Real{1e-4};
        const auto plus=reference(state+step*direction,thickness+Real{.21}*step);
        const auto minus=reference(state-step*direction,thickness-Real{.21}*step);
        const auto halfPlus=reference(state+(step/2)*direction,thickness+Real{.21}*step/2);
        const auto halfMinus=reference(state-(step/2)*direction,thickness-Real{.21}*step/2);
        Real numerical{},fine{};
        for(std::size_t b=0;b<4;++b) for(std::size_t i=0;i<n*n;++i)
            numerical+=std::real(std::conj(seeds[b].data()[i])*(plus[b].data()[i]-minus[b].data()[i]))/(2*step);
        for(std::size_t b=0;b<4;++b) for(std::size_t i=0;i<n*n;++i)
            fine+=std::real(std::conj(seeds[b].data()[i])*(halfPlus[b].data()[i]-halfMinus[b].data()[i]))/step;
        numerical=(4*fine-numerical)/3;
        CAPTURE(n,thickness,analytic,numerical);
        // Relative tolerance accounts for subtraction error near port resonances.
        const Real derivativeTolerance=sizeof(Real)==sizeof(float)?Real{5e-4}:Real{2e-8};
        REQUIRE(std::abs(analytic-numerical)<derivativeTolerance*std::max(Real{1},std::abs(analytic)));
    }
}

TEST_CASE("Power-norm propagation agrees with refined nonnormal scattering", "[kernels][autodiff]") {
    if constexpr(sizeof(Real)==sizeof(float)) SKIP("Power-norm Pade scaling uses double precision");
    for(const std::size_t n:{2,6}) for(const Real strength:{Real{1},Real{20},Real{200},Real{1000}}) {
        Matrix state(2*n,2*n);
        for(std::size_t i=0;i<n;++i) {
            state(i,i)=Real{.2};state(n+i,n+i)=Real{-.2};
            state(i,n+i)=strength*Complex{Real{.3},Real{.1}};
            state(n+i,i)=Real{.02}/strength;
        }
        const Real wavelength=Real{1.17},thickness=Real{.31};
        const auto evaluate=[&](int minimum,Matrix& scattering,Matrix& gradient,Real& thicknessGradient) {
            detail::MatrixTape tape;const auto a=tape.input(state),d=tape.input(Matrix(1,1,thickness));int steps{};
            const auto s=detail::differentiableLayerScattering(tape,a,d,wavelength,Matrix::identity(2*n),minimum,steps);
            scattering=tape.value(s[3]);
            const auto g=tape.backward({{s[2],Matrix::identity(n)}});
            gradient=g[a];thicknessGradient=g[d](0,0).real();return steps;
        };
        const int conservative=std::max(0,static_cast<int>(std::ceil(std::log2((strength+1)*twoPi*thickness/wavelength/4))));
        Matrix actual,expected,ga,ge;Real da{},de{};
        const int steps=evaluate(0,actual,ga,da);
        evaluate(conservative+2,expected,ge,de);
        REQUIRE(maxAbs(actual-expected)<tolerance*2000*std::max(Real{1},maxAbs(expected)));
        REQUIRE(maxAbs(ga-ge)<tolerance*2000*std::max(Real{1},maxAbs(ge)));
        REQUIRE(std::abs(da-de)<tolerance*2000*std::max(Real{1},std::abs(de)));
        if(strength>=20) REQUIRE(steps<conservative);
    }
}

TEST_CASE("Principal pivot exchanges arbitrary complex variables and preserves pullbacks", "[kernels][autodiff]") {
    for(const std::size_t n:{3,7}) {
        Matrix a(n,n),direction(n,n),seed(n,n),input(n,2);
        for(std::size_t i=0;i<a.size();++i) {
            a.data()[i]={Real{.13}*std::sin(Real(i+1)),Real{.07}*std::cos(Real(i))};
            direction.data()[i]={Real{.04}*std::cos(Real(i+2)),Real{.03}*std::sin(Real(i+3))};
            seed.data()[i]={Real{.12}*std::cos(Real(i)),Real{.09}*std::sin(Real(i+1))};
        }
        for(std::size_t i=0;i<n;++i) a(i,i)+=2;
        for(std::size_t i=0;i<input.size();++i) input.data()[i]={Real(i+1)/11,-Real(i%3)/7};
        std::vector<std::size_t> all;
        for(std::size_t i=n;i-->0;) all.push_back(i);
        for(const auto& indices:{std::vector<std::size_t>{},std::vector<std::size_t>{2,0},all}) {
            detail::MatrixTape tape;const auto x=tape.input(a),y=tape.principalPivot(x,indices);
            const auto response=a*input;auto exchangedInput=input,exchangedResponse=response;
            for(auto i:indices) for(std::size_t j=0;j<input.cols();++j) {
                exchangedInput(i,j)=response(i,j);exchangedResponse(i,j)=input(i,j);
            }
            REQUIRE(maxAbs(tape.value(y)*exchangedInput-exchangedResponse)<tolerance*30);
            REQUIRE(maxAbs(tape.value(tape.principalPivot(y,indices))-a)<tolerance*30);
            const auto g=tape.backward({{y,seed}});Real analytic{};
            for(std::size_t i=0;i<a.size();++i) analytic+=std::real(std::conj(g[x].data()[i])*direction.data()[i]);
            const auto objective=[&](Real delta) {
                detail::MatrixTape reference;
                const auto result=reference.principalPivot(reference.input(a+delta*direction),indices);
                Real value{};
                for(std::size_t i=0;i<a.size();++i) value+=std::real(std::conj(seed.data()[i])*reference.value(result).data()[i]);
                return value;
            };
            const Real step=sizeof(Real)==sizeof(float)?Real{.003}:Real{1e-5};
            REQUIRE(std::abs(analytic-(objective(step)-objective(-step))/(2*step))<
                (sizeof(Real)==sizeof(float)?Real{.001}:Real{2e-9}));
            REQUIRE_THROWS_AS(tape.principalPivot(x,{0,0}),std::invalid_argument);
            REQUIRE_THROWS_AS(tape.principalPivot(x,{n}),std::invalid_argument);
        }
    }
}

TEST_CASE("Fused autodiff assembly preserves complex repeated-input pullbacks", "[kernels][autodiff]") {
    detail::MatrixTape tape;
    Matrix a(2,3),b(3,2),direction(2,3),seed(6,6);
    for(std::size_t i=0;i<a.size();++i) {
        a.data()[i]={Real{.1}*Real(i+1),Real{-.07}*Real(i)};
        direction.data()[i]={Real{.03}*Real(i+1),Real{.02}};
        b.data()[i]={Real{-.2}*Real(i+1),Real{.04}};
    }
    for(std::size_t i=0;i<seed.size();++i) seed.data()[i]={Real{.01}*Real(i+1),Real{-.05}};
    const auto x=tape.input(a),y=tape.input(b,false);
    const Complex first{Real{.3},Real{.4}},second{Real{-.1},Real{.2}};
    const auto sum=tape.kroneckerSum({x,x},{y,y});
    const auto result=tape.linearCombination({sum,sum},{first,second});
    Matrix expected(6,6);Real directional{};
    for(std::size_t i=0;i<2;++i) for(std::size_t j=0;j<3;++j)
        for(std::size_t r=0;r<3;++r) for(std::size_t c=0;c<2;++c) {
            const auto factor=Real{2}*(first+second)*b(r,c);
            expected(i*3+r,j*2+c)=factor*a(i,j);
            directional+=std::real(std::conj(seed(i*3+r,j*2+c))*factor*direction(i,j));
        }
    REQUIRE(maxAbs(tape.value(result)-expected)<tolerance);
    const auto gradients=tape.backward({{result,seed}});
    Real actual{};
    for(std::size_t i=0;i<a.size();++i) actual+=std::real(std::conj(gradients[x].data()[i])*direction.data()[i]);
    REQUIRE(std::abs(actual-directional)<tolerance*10);
    REQUIRE(gradients[y].empty());
    REQUIRE_THROWS_AS(tape.kroneckerSum({x},{x,y}),std::invalid_argument);
    REQUIRE_THROWS_AS(tape.linearCombination({x,y},{1,1}),std::invalid_argument);
}

Real realPairing(const Matrix& a,const Matrix& b) {
    Real result{};
    for(std::size_t i=0;i<a.size();++i) result+=std::real(std::conj(a.data()[i])*b.data()[i]);
    return result;
}

TEST_CASE("Packed Kronecker contractions retain both complex gradients and shared operands", "[kernels][autodiff]") {
    Matrix x(2,3),y(3,2),dx(2,3),dy(3,2),seed(6,6);
    for(std::size_t i=0;i<6;++i) {
        x.data()[i]={Real{.17}*Real(i+1),Real{-.03}*Real(i)};
        y.data()[i]={Real{-.09}*Real(i),Real{.11}*Real(i+1)};
        dx.data()[i]={Real{.02}*Real(i+1),Real{.04}};
        dy.data()[i]={Real{-.06},Real{.03}*Real(i+1)};
    }
    for(std::size_t i=0;i<seed.size();++i) seed.data()[i]={Real{.015}*Real(i),Real{-.021}*Real(i+1)};
    for(int count:{1,3,9}) {
        detail::MatrixTape tape;
        const auto a=tape.input(x),b=tape.input(y);
        std::vector<detail::MatrixTape::Id> left(count,a),right(count,b);
        const auto c=tape.kroneckerSum(left,right);
        Matrix expected(6,6),derivative(6,6);
        for(std::size_t i=0;i<2;++i) for(std::size_t j=0;j<3;++j)
            for(std::size_t r=0;r<3;++r) for(std::size_t s=0;s<2;++s) {
                expected(i*3+r,j*2+s)=Real(count)*x(i,j)*y(r,s);
                derivative(i*3+r,j*2+s)=Real(count)*(dx(i,j)*y(r,s)+x(i,j)*dy(r,s));
            }
        REQUIRE(maxAbs(tape.value(c)-expected)<tolerance*10);
        const auto g=tape.backward({{c,seed}});
        REQUIRE(std::abs(realPairing(g[a],dx)+realPairing(g[b],dy)-realPairing(seed,derivative))<tolerance*100);
    }
}

TEST_CASE("Fixed sparse autodiff products preserve complex adjoints and zero design entries", "[kernels][autodiff]") {
    for(bool onLeft:{false,true}) {
        Matrix fixed(8,8),variable(8,8),direction(8,8),seed(8,8);
        for(std::size_t i=0;i<8;++i) {
            fixed(i,(i+3)%8)={Real{.4},Real{.2}};
            fixed(i,i)={Real{-.1},Real{.3}};
        }
        fixed(0,7)={Real{1e-20},Real{-2e-20}}; // Not a numerical sparsification threshold.
        for(std::size_t i=0;i<64;++i) {
            variable.data()[i]=i%3?Complex{Real{.02}*Real(i),Real{-.1}}:Complex{};
            direction.data()[i]={Real{-.03}*Real(i),Real{.08}};
            seed.data()[i]={Real{.01}*Real(i),Real{.04}};
        }
        detail::MatrixTape tape;const auto c=tape.input(fixed,false),x=tape.input(variable);
        const auto result=onLeft?tape.product(c,x):tape.product(x,c);
        const auto expected=onLeft?fixed*variable:variable*fixed;
        REQUIRE(maxAbs(tape.value(result)-expected)<tolerance*10);
        const auto g=tape.backward({{result,seed}});
        const auto derivative=onLeft?fixed*direction:direction*fixed;
        REQUIRE(std::abs(realPairing(g[x],direction)-realPairing(seed,derivative))<tolerance*100);
        REQUIRE(g[c].empty());
        REQUIRE(std::abs(g[x](0,0))>0); // Zero-valued variable still has a derivative.
    }
}

TEST_CASE("Differentiable full constitutive slab reduces to existing anisotropic solver", "[kernels][autodiff]") {
    const auto c=coupledConstitutive();
    Tensor3 eps,mu;Matrix uncoupled(6,6);
    for(std::size_t i=0;i<3;++i) for(std::size_t j=0;j<3;++j) {
        eps(i,j)=uncoupled(i,j)=c(i,j);mu(i,j)=uncoupled(i+3,j+3)=c(i+3,j+3);
    }
    const Real theta=23,phi=31,wavelength=Real{1.37};
    const Vec2 k{std::sin(degToRad(theta))*std::cos(degToRad(phi)),std::sin(degToRad(theta))*std::sin(degToRad(phi))};
    DifferentiableLayer layer;layer.constitutive.cells={uncoupled};layer.thicknessUm=Real{.31};
    DifferentiableScattering actual({layer},{1,1},0,0,wavelength,k,1,Real{1.4});
    RcwaSolver reference;reference.setWavelength(wavelength);reference.setIncidence(theta,phi);
    reference.setSuperstrate(Material::air());reference.setSubstrate(Material::constant("substrate",Real{1.4}*Real{1.4}));
    reference.addUniformLayer(Material::anisotropic("full tensor",eps,mu),layer.thicknessUm);
    for(auto pol:{Polarization::TE,Polarization::TM}) {
        reference.setPolarization(pol);const auto expected=reference.solveSpectrumOnly();
        const auto result=actual.power(pol==Polarization::TE?std::vector<Complex>{1,0}:std::vector<Complex>{0,1});
        REQUIRE(std::abs(result.R-expected.rTotal)<tolerance*30);
        REQUIRE(std::abs(result.T-expected.tTotal)<tolerance*30);
    }
}

TEST_CASE("Lamellar harmonic blocks preserve coupled scattering and shared gradients", "[kernels][autodiff]") {
    const auto c=coupledConstitutive();
    for(bool alongX:{false,true}) for(auto order:{LiOrder::YThenX,LiOrder::XThenY}) {
        DifferentiableLayer layer;layer.thicknessUm=Real{.17};
        layer.constitutive.cells={c,Real{1.13}*c};
        (alongX?layer.constitutive.x:layer.constitutive.y)={Real{-.5},Real{.12},Real{.5}};
        auto dense=layer;
        (alongX?dense.constitutive.y:dense.constitutive.x)={Real{-.5},Real{-.19},Real{.5}};
        dense.constitutive.cells=alongX?std::vector<Matrix>{c,Real{1.13}*c,c,Real{1.13}*c}:
            std::vector<Matrix>{c,c,Real{1.13}*c,Real{1.13}*c};
        const Vec2 period{Real{1.7},Real{1.9}},bloch{Real{.11},Real{-.07}};
        DifferentiableScattering fast({layer},period,1,1,Real{1.31},bloch,1,Real{1.4},order);
        DifferentiableScattering reference({dense},period,1,1,Real{1.31},bloch,1,Real{1.4},order);
        const auto& s=fast.scattering();const auto& r=reference.scattering();
        REQUIRE(maxAbs(s.S11-r.S11)<tolerance*500);
        REQUIRE(maxAbs(s.S12-r.S12)<tolerance*500);
        REQUIRE(maxAbs(s.S21-r.S21)<tolerance*500);
        REQUIRE(maxAbs(s.S22-r.S22)<tolerance*500);
        SMatrix seed;seed.S21=Matrix(18,18);
        for(std::size_t i=0;i<seed.S21.size();++i)
            seed.S21.data()[i]=Complex{std::sin(Real(i)),std::cos(Real(i))};
        const auto a=fast.vjp(seed),b=reference.vjp(seed);
        REQUIRE(std::abs(a.thicknessUm[0]-b.thicknessUm[0])<tolerance*1000);
        for(std::size_t cell=0;cell<2;++cell) {
            const auto expected=alongX?b.constitutive[0].cells[cell]+b.constitutive[0].cells[cell+2]:
                b.constitutive[0].cells[2*cell]+b.constitutive[0].cells[2*cell+1];
            REQUIRE(maxAbs(a.constitutive[0].cells[cell]-expected)<tolerance*1000);
        }
        const auto& actualBoundary=alongX?a.constitutive[0].x:a.constitutive[0].y;
        const auto& expectedBoundary=alongX?b.constitutive[0].x:b.constitutive[0].y;
        REQUIRE(std::abs(actualBoundary[1]-expectedBoundary[1])<tolerance*1000);
    }
}

TEST_CASE("Differentiable chiral slab has analytic rotation and coupling gradient", "[kernels][autodiff]") {
    const Real kappa=Real{.17},h=Real{.43},wavelength=Real{1.13},angle=twoPi*kappa*h/wavelength;
    auto c=Matrix::identity(6);
    for(std::size_t i=0;i<3;++i) {c(i,i+3)=iu*kappa;c(i+3,i)=-iu*kappa;}
    DifferentiableLayer layer;layer.constitutive.cells={c};layer.thicknessUm=h;
    DifferentiableScattering result({layer},{1,1},0,0,wavelength);
    const auto p=result.power({1,0});
    REQUIRE(std::abs(p.R)<tolerance*10);REQUIRE(std::abs(p.T-1)<tolerance*10);
    const auto phase=std::exp(iu*(twoPi*h/wavelength));const auto& t=result.scattering().S21;
    REQUIRE(std::abs(t(0,0)+t(1,1)-Real{2}*phase*std::cos(angle))<tolerance*20);
    REQUIRE(std::abs(t(0,1)*t(0,1)-phase*phase*(std::sin(angle)*std::sin(angle)))<tolerance*20);
    SMatrix seed;seed.S21=Matrix::identity(2);const auto g=result.vjp(seed);
    Real dk{};
    for(std::size_t i=0;i<3;++i) dk+=g.constitutive[0].cells[0](i,i+3).imag()-g.constitutive[0].cells[0](i+3,i).imag();
    const Real expected=std::real(-Real{2}*phase*std::sin(angle)*(twoPi*h/wavelength));
    REQUIRE(std::abs(dk-expected)<tolerance*100);
    // A second pullback uses a fresh adjoint workspace, without consuming the graph.
    REQUIRE(std::abs(result.vjp(seed).thicknessUm[0]-g.thicknessUm[0])<tolerance);
}

TEST_CASE("Bounded rational propagation agrees with refined scattering and gradients", "[kernels][autodiff]") {
    if constexpr(sizeof(Real)==sizeof(float)) {
        SKIP("Rational propagation is double precision; float retains the tested Taylor kernel");
    }
    auto c=coupledConstitutive();
    // Strong off-diagonal coupling and lossy modes exercise a nonnormal state.
    c(0,4)+=Real{.45};c(4,0)-=Real{.23};c(1,3)+=iu*Real{.31};
    for(const Real thickness:{Real{0},Real{.017},Real{.24},Real{2.7}}) {
        DifferentiableLayer layer;layer.constitutive.cells={c};layer.thicknessUm=thickness;
        DifferentiableScattering result({layer},{1,1},0,0,Real{1.13},{Real{.21},Real{-.16}},1,Real{1.4});
        const auto steps=result.doublings()[0];
        DifferentiableScattering reference({layer},{1,1},0,0,Real{1.13},{Real{.21},Real{-.16}},1,Real{1.4},LiOrder::YThenX,steps+4);
        const auto& s=result.scattering();const auto& r=reference.scattering();
        REQUIRE(maxAbs(s.S11-r.S11)<tolerance*200);
        REQUIRE(maxAbs(s.S21-r.S21)<tolerance*200);
        const auto g=result.powerGradient({Complex{.7,.2},Complex{.3,-.4}},Real{.2},Real{.8});
        const auto q=reference.powerGradient({Complex{.7,.2},Complex{.3,-.4}},Real{.2},Real{.8});
        REQUIRE(std::abs(g.thicknessUm[0]-q.thicknessUm[0])<tolerance*500);
        REQUIRE(maxAbs(g.constitutive[0].cells[0]-q.constitutive[0].cells[0])<tolerance*500);
    }
}

TEST_CASE("Joint electric magnetic Li factorization reduces to uncoupled tensor Li", "[kernels][autodiff]") {
    ConstitutiveGrid grid;grid.x={Real{-.5},Real{-.12},Real{.5}};grid.y={Real{-.5},Real{.17},Real{.5}};
    std::vector<Tensor3> eps,mu;
    for(int cell=0;cell<4;++cell) {
        auto c=coupledConstitutive();Tensor3 e,m;
        for(std::size_t i=0;i<3;++i) for(std::size_t j=0;j<3;++j) {
            c(i,j)*=Real{1}+Real{.2}*cell;c(i+3,j+3)*=Real{1}+Real{.1}*cell;
            e(i,j)=c(i,j);m(i,j)=c(i+3,j+3);c(i,j+3)=c(i+3,j)=0;
        }
        eps.push_back(e);mu.push_back(m);grid.cells.push_back(std::move(c));
    }
    const auto basis=makeHarmonicBasisOrders(1,1,LatticeTruncation::Parallelogramic);
    for(auto order:{LiOrder::YThenX,LiOrder::XThenY}) {
        detail::MatrixTape tape;detail::ConstitutiveInputs inputs;
        const auto node=detail::differentiableConstitutiveFourier(tape,grid,1,1,order,inputs);
        const auto e=detail::liFactorizeTensor2dReticoloCells(eps,grid.x,grid.y,basis,"eps",order);
        const auto m=detail::liFactorizeTensor2dReticoloCells(mu,grid.x,grid.y,basis,"mu",order);
        // Existing basis can have a different ordering: compare by harmonic labels.
        for(std::size_t i=0;i<3;++i) for(std::size_t j=0;j<3;++j)
            for(std::size_t r=0;r<basis.size();++r) for(std::size_t c=0;c<basis.size();++c) {
                const auto rr=(basis.orders[r].n+1)*3+basis.orders[r].m+1;
                const auto cc=(basis.orders[c].n+1)*3+basis.orders[c].m+1;
                REQUIRE(std::abs(tape.value(node)(i*9+rr,j*9+cc)-e.q[i][j](r,c))<tolerance*20);
                REQUIRE(std::abs(tape.value(node)((i+3)*9+rr,(j+3)*9+cc)-m.q[i][j](r,c))<tolerance*20);
            }
    }
}

TEST_CASE("Full constitutive state satisfies all six Maxwell curl equations", "[kernels][autodiff]") {
    const auto c=coupledConstitutive();detail::MatrixTape tape;
    const Real x=Real{.23},y=Real{-.17};
    const auto node=detail::differentiableMaxwellOperator(tape,tape.input(c),DiagonalOperator({x}),DiagonalOperator({y}));
    const auto modes=eig(tape.value(node));
    for(std::size_t mode=0;mode<4;++mode) {
        Matrix f(6,1),z(2,2),rhs(2,1);
        f(0,0)=modes.vectors(0,mode);f(1,0)=modes.vectors(1,mode);
        f(3,0)=modes.vectors(2,mode);f(4,0)=modes.vectors(3,mode);
        rhs(0,0)=y*f(3,0)-x*f(4,0);rhs(1,0)=x*f(1,0)-y*f(0,0);
        for(int i=0;i<2;++i) {
            for(int j=0;j<6;++j) rhs(i,0)-=c(2+3*i,j)*f(j,0);
            for(int j=0;j<2;++j) z(i,j)=c(2+3*i,2+3*j);
        }
        const auto longitudinal=solveLinear(z,rhs);f(2,0)=longitudinal(0,0);f(5,0)=longitudinal(1,0);
        const auto flux=c*f;const auto k=modes.values[mode];
        REQUIRE(std::abs(y*f(2,0)-k*f(1,0)-flux(3,0))<tolerance*20);
        REQUIRE(std::abs(k*f(0,0)-x*f(2,0)-flux(4,0))<tolerance*20);
        REQUIRE(std::abs(x*f(1,0)-y*f(0,0)-flux(5,0))<tolerance*20);
        REQUIRE(std::abs(y*f(5,0)-k*f(4,0)+flux(0,0))<tolerance*20);
        REQUIRE(std::abs(k*f(3,0)-x*f(5,0)+flux(1,0))<tolerance*20);
        REQUIRE(std::abs(x*f(4,0)-y*f(3,0)+flux(2,0))<tolerance*20);
    }
}

TEST_CASE("Native reverse mode differentiates every complex constitutive component and thickness", "[kernels][autodiff]") {
    DifferentiableLayer layer;layer.constitutive.cells={coupledConstitutive()};layer.thicknessUm=Real{.27};
    const auto evaluate=[](const DifferentiableLayer& value) {
        return DifferentiableScattering({value},{1,1},0,0,Real{1.21},{Real{.21},Real{-.13}},1,Real{1.3});
    };
    SMatrix seed;seed.S11=Matrix(2,2);seed.S21=Matrix(2,2);
    for(std::size_t i=0;i<4;++i) {seed.S11.data()[i]={Real{.1}*(i+1),Real{-.07}};seed.S21.data()[i]={Real{-.13},Real{.08}*(i+1)};}
    const auto objective=[&](const DifferentiableLayer& value) {
        const auto solution=evaluate(value);const auto& s=solution.scattering();
        return realPairing(seed.S11,s.S11)+realPairing(seed.S21,s.S21);
    };
    const auto g=evaluate(layer).vjp(seed);
    const Real step=sizeof(Real)==sizeof(float)?Real{.002}:Real{.000002};
    const Real error=sizeof(Real)==sizeof(float)?Real{.003}:Real{.0000001};
    for(std::size_t i=0;i<36;++i) for(bool imaginary:{false,true}) {
        auto plus=layer,minus=layer;const Complex delta=imaginary?iu*step:Complex{step};
        plus.constitutive.cells[0].data()[i]+=delta;minus.constitutive.cells[0].data()[i]-=delta;
        const Real fd=(objective(plus)-objective(minus))/(2*step);
        const auto value=g.constitutive[0].cells[0].data()[i];
        REQUIRE(std::abs(fd-(imaginary?value.imag():value.real()))<error);
    }
    auto plus=layer,minus=layer;plus.thicknessUm+=step;minus.thicknessUm-=step;
    REQUIRE(std::abs((objective(plus)-objective(minus))/(2*step)-g.thicknessUm[0])<error*5);
}

TEST_CASE("Magnetoelectric Li blocks enforce joint normal flux continuity", "[kernels][autodiff]") {
    const Real cut=Real{-.13};
    const auto left=coupledConstitutive(),right=Real{1.4}*coupledConstitutive()+Real{.15}*Matrix::identity(6);
    for(int axis:{0,1}) {
        ConstitutiveGrid grid;grid.cells={left,right};
        (axis==0?grid.x:grid.y)={Real{-.5},cut,Real{.5}};
        detail::MatrixTape tape;detail::ConstitutiveInputs inputs;
        const auto node=detail::differentiableConstitutiveFourier(tape,grid,axis==0?2:0,axis==1?2:0,LiOrder::YThenX,inputs);
        const auto fields=[&](const Matrix& c) {
            Matrix f(6,1),normal(2,2),rhs(2,1);
            for(int i=0;i<6;++i) if(i!=axis && i!=axis+3) f(i,0)={Real{.13}*(i+1),Real{-.09}};
            for(int i=0;i<2;++i) {
                const int row=axis+3*i;rhs(i,0)=Complex{Real{.3}*(i+1),Real{.2}};
                for(int j=0;j<6;++j) rhs(i,0)-=c(row,j)*f(j,0);
                for(int j=0;j<2;++j) normal(i,j)=c(row,axis+3*j);
            }
            const auto fn=solveLinear(normal,rhs);f(axis,0)=fn(0,0);f(axis+3,0)=fn(1,0);
            return std::pair{f,c*f};
        };
        const auto [fl,gl]=fields(left);const auto [fr,gr]=fields(right);
        Matrix f(30,1),g(30,1);
        for(int m=-2;m<=2;++m) {
            const Complex weight=m==0?Complex{cut+Real{.5}}:
                (std::exp(-iu*(twoPi*m*cut))-std::exp(iu*(pi*m)))/(-iu*(twoPi*m));
            for(int c=0;c<6;++c) {
                f(c*5+m+2,0)=weight*(fl(c,0)-fr(c,0))+(m==0?fr(c,0):Complex{});
                g(c*5+m+2,0)=weight*(gl(c,0)-gr(c,0))+(m==0?gr(c,0):Complex{});
            }
        }
        REQUIRE(maxAbs(tape.value(node)*f-g)<tolerance*30);
    }
}

TEST_CASE("Patterned bianisotropic power gradients include cells and movable boundaries", "[kernels][autodiff]") {
    DifferentiableLayer layer;layer.thicknessUm=Real{.18};
    layer.constitutive.x={Real{-.5},Real{-.13},Real{.5}};layer.constitutive.y={Real{-.5},Real{.08},Real{.5}};
    for(int cell=0;cell<4;++cell) layer.constitutive.cells.push_back((Real{1}+Real{.08}*cell)*coupledConstitutive());
    const auto evaluate=[](const DifferentiableLayer& l,LiOrder order) {
        return DifferentiableScattering({l,l},{Real{.7},Real{.8}},1,1,Real{1.21},{Real{.11},Real{.07}},1,Real{1.2},order);
    };
    std::vector<Complex> incident(18);incident[4]=Complex{.7,.2};incident[13]=Complex{.3,-.4};
    const Real defaultStep=sizeof(Real)==sizeof(float)?Real{.003}:Real{.000003};
    const Real error=sizeof(Real)==sizeof(float)?Real{.004}:Real{.000002};
    for(auto order:{LiOrder::YThenX,LiOrder::XThenY}) for(bool bottom:{false,true}) {
        const auto result=evaluate(layer,order);const auto g=result.powerGradient(incident,Real{.3},Real{.7},bottom);
        const auto objective=[&](const DifferentiableLayer& l) {const auto p=evaluate(l,order).power(incident,bottom);return Real{.3}*p.R+Real{.7}*p.T;};
        for(int variable=0;variable<4;++variable) {
            const Real step=variable==3 && sizeof(Real)==sizeof(float)?Real{.001}:defaultStep;
            auto plus=layer,minus=layer;Real analytic{};
            if(variable<2) {
                auto& a=variable?plus.constitutive.y:plus.constitutive.x;
                auto& b=variable?minus.constitutive.y:minus.constitutive.x;a[1]+=step;b[1]-=step;
                for(const auto& v:g.constitutive) analytic+=(variable?v.y:v.x)[1];
            } else if(variable==2) {
                plus.constitutive.cells[2](1,5)+=iu*step;minus.constitutive.cells[2](1,5)-=iu*step;
                for(const auto& v:g.constitutive) analytic+=v.cells[2](1,5).imag();
            } else {
                plus.thicknessUm+=step;minus.thicknessUm-=step;analytic=g.thicknessUm[0]+g.thicknessUm[1];
            }
            Real finiteDifference=(objective(plus)-objective(minus))/(2*step);
            if(variable==3 && sizeof(Real)==sizeof(float)) {
                // Thickness is resonance-sensitive: cancel the O(h^2) bias
                // without making float subtraction dominated by roundoff.
                plus.thicknessUm=layer.thicknessUm+step/2;
                minus.thicknessUm=layer.thicknessUm-step/2;
                const Real fine=(objective(plus)-objective(minus))/step;
                finiteDifference=(4*fine-finiteDifference)/3;
            }
            CAPTURE(variable,bottom,static_cast<int>(order),finiteDifference,analytic);
            REQUIRE(std::abs(finiteDifference-analytic)<error);
        }
        REQUIRE(g.constitutive[0].x.front()==0);REQUIRE(g.constitutive[0].y.back()==0);
    }
}

TEST_CASE("Differentiable scattering stays finite for thick evanescent stacks and validates inputs", "[kernels][autodiff]") {
    DifferentiableLayer layer;layer.constitutive.cells={coupledConstitutive()};layer.thicknessUm=100;
    DifferentiableScattering result({layer},{Real{.6},Real{.7}},1,1,Real{1.31});
    std::vector<Complex> incident(18);incident[4]=1;
    const auto power=result.power(incident);const auto gradient=result.powerGradient(incident,1,0);
    REQUIRE(std::isfinite(power.R));REQUIRE(std::isfinite(power.T));REQUIRE(std::isfinite(gradient.thicknessUm[0]));
    REQUIRE(result.doublings()[0]>0); // Thick layer must use scattering composition.
    auto more=DifferentiableScattering({layer},{Real{.6},Real{.7}},1,1,Real{1.31},{},1,1,LiOrder::YThenX,result.doublings()[0]+2);
    REQUIRE(std::abs(more.power(incident).R-power.R)<tolerance*200);
    incident[0]=1;REQUIRE_THROWS_AS(result.power(incident),std::invalid_argument);
    REQUIRE_THROWS_AS(DifferentiableScattering({layer},{1,1},1,1,1),std::invalid_argument);
    layer.constitutive.cells[0](2,2)=std::numeric_limits<Real>::quiet_NaN();
    REQUIRE_THROWS_AS(DifferentiableScattering({layer},{1,1},0,0,1),std::invalid_argument);
}

} // namespace
