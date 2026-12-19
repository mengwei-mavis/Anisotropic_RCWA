#include <catch2/catch_test_macros.hpp>

#include "rcwa/pwem.hpp"
#include "rcwa/bands.hpp"
#include "rcwa/fourier.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {
using namespace rcwa;

Real accuracy() {
    return sizeof(Real) == sizeof(float) ? Real{2e-3} : Real{1e-8};
}

Real bilayerDiscriminant(Real k0) {
    const Real n1 = std::sqrt(Real{12}), n2 = 1;
    const Real x = k0 * n1 * Real{.5}, y = k0 * n2 * Real{.5};
    return std::cos(x) * std::cos(y) -
           (n1 / n2 + n2 / n1) / Real{2} * std::sin(x) * std::sin(y);
}
} // namespace

TEST_CASE("PWE canonical polarizations have one strict parser", "[pwem]") {
    using namespace rcwa;
    REQUIRE(parsePwemPolarization("TE") == PwemPolarization::TE);
    REQUIRE(parsePwemPolarization("TM") == PwemPolarization::TM);
    REQUIRE(parsePwemPolarization("vector") == PwemPolarization::Vector);
    for (const auto name : {"Ez", "Hz", "te", "tm", "VECTOR", "Electric", "Magnetic", ""})
        REQUIRE_THROWS_AS(parsePwemPolarization(name), std::invalid_argument);
}

TEST_CASE("PWE Berry isolation and flux are independent of the length unit", "[pwem]") {
    const std::array<Real,4> bounds{Real{.1},Real{.2},Real{.12},Real{.22}};
    const std::array<std::size_t,2> mesh{2,2};
    for (const auto pol : {PwemPolarization::TE,PwemPolarization::TM}) {
        const PwemCrystal reference(std::vector<Real>(25,4),{5,5},{1,1},{1,1});
        const auto expected = reference.berryCurvature(bounds,mesh,pol);
        for (const Real length : {Real{1e-8},Real{1e8},Real{1e16}}) {
            const PwemCrystal scaled(std::vector<Real>(25,4),{5,5},{length,length},{1,1});
            const auto actual = scaled.berryCurvature(bounds,mesh,pol);
            REQUIRE(std::abs(actual.minimumGap*length-expected.minimumGap) < accuracy()*10);
            for (std::size_t p=0;p<actual.flux.size();++p)
                REQUIRE(std::abs(actual.flux[p]) < accuracy());
            // A real degeneracy at the zone boundary must still be rejected.
            REQUIRE_THROWS_AS(scaled.berryCurvature(
                {Real{.5},Real{.6},Real{.1},Real{.2}},mesh,pol),std::runtime_error);
        }
    }
}

TEST_CASE("PWE homogeneous dispersion in 1D 2D 3D", "[pwem]") {
    using namespace rcwa;
    for (int dimension = 1; dimension <= 3; ++dimension) {
        std::vector<int> shape(dimension, 9), orders(dimension, 1);
        std::vector<Real> periods(dimension), k(dimension);
        std::size_t sampleCount = 1;
        for (int axis = 0; axis < dimension; ++axis) {
            sampleCount *= 9;
            periods[axis] = Real{1} + Real{.2} * axis;
            k[axis] = Real{.13} + Real{.07} * axis;
        }
        PwemCrystal crystal(std::vector<Real>(sampleCount, 4), shape, periods, orders);
        const std::vector<PwemPolarization> polarizations = dimension == 3
            ? std::vector<PwemPolarization>{PwemPolarization::Vector}
            : std::vector<PwemPolarization>{PwemPolarization::TM,
                                           PwemPolarization::TE,
                                           PwemPolarization::Vector};
        for (auto pol : polarizations) {
            std::vector<Real> expected;
            const int lastY = dimension > 1 ? 1 : 0;
            const int lastZ = dimension > 2 ? 1 : 0;
            for (int x = -1; x <= 1; ++x)
                for (int y = -lastY; y <= lastY; ++y)
                    for (int z = -lastZ; z <= lastZ; ++z) {
                        const int m[] = {x, y, z};
                        Real squared = 0;
                        for (int axis = 0; axis < dimension; ++axis)
                            squared += std::pow(twoPi * (k[axis] + m[axis]) / periods[axis], 2);
                        expected.push_back(std::sqrt(squared) / Real{2});
                        if (pol == PwemPolarization::Vector) expected.push_back(expected.back());
                    }
            std::sort(expected.begin(), expected.end());
            for (auto rule : {PwemInverseRule::Matrix, PwemInverseRule::Fourier}) {
                const auto result = crystal.solve(k, pol, 0, rule);
                REQUIRE(result.size() == expected.size());
                for (std::size_t i = 0; i < result.size(); ++i)
                    REQUIRE(std::abs(result[i] - expected[i]) < accuracy());
            }
        }
    }
}

TEST_CASE("PWE uses the crystal reciprocal basis for closed paths", "[pwem][bands]") {
    const std::vector<std::vector<Real>> lattice{{2,0,0},{1,3,0},{1,-1,4}};
    const PwemCrystal crystal({4}, {1,1,1}, {}, {0,0,0}, lattice);
    const auto dual = crystal.reciprocalVectors();
    REQUIRE(dual.size() == 3);
    for (int i = 0; i < 3; ++i) {
        REQUIRE(dual[i].size() == 3);
        for (int j = 0; j < 3; ++j) {
            Real product = 0;
            for (int d = 0; d < 3; ++d) product += dual[i][d]*lattice[j][d];
            REQUIRE(std::abs(product - (i == j ? twoPi : Real{0})) < accuracy());
        }
    }
    const auto path = reciprocalPath({{0,0,0},{0,0,.5},{0,0,0}}, 2, dual);
    const auto bands = crystal.solvePath(path.points, path.distance.size(), PwemPolarization::Vector);
    REQUIRE(bands.pointCount == 5);
    REQUIRE(bands.bandCount == 2);
    REQUIRE(std::abs(path.distance.back() - twoPi/4) < accuracy());
    REQUIRE(std::abs(bands.k0[4] - twoPi/16) < accuracy());
    REQUIRE(bands.k0.front() == bands.k0[8]);
    REQUIRE(bands.k0[1] == bands.k0[9]);
}

TEST_CASE("PWE zero modes and unsupported boundaries", "[pwem]") {
    using namespace rcwa;
    PwemCrystal crystal(std::vector<Real>(125, 4), {5, 5, 5}, {1, 1, 1}, {1, 1, 1});
    const auto result = crystal.solve({0, 0, 0}, PwemPolarization::Vector);
    REQUIRE(result.size() == 54);
    REQUIRE(result[0] == 0);
    REQUIRE(result[1] == 0);
    REQUIRE(result[2] > 3);
    REQUIRE_THROWS(crystal.solve({0, 0, 0}, PwemPolarization::TM));
    REQUIRE_THROWS(crystal.solve({0, 0}, PwemPolarization::Vector));
    REQUIRE_THROWS(crystal.solve({0, 0, 0}, PwemPolarization::Vector, 55));
    REQUIRE_THROWS(PwemCrystal(std::vector<Real>(9, 0), {9}, {1}, {1}));
    REQUIRE_THROWS(PwemCrystal(std::vector<Real>(4, 1), {4}, {1}, {1}));
    REQUIRE_THROWS(PwemCrystal(std::vector<Real>(9, 1), {9}, {0}, {1}));
    REQUIRE_THROWS(crystal.solvePath({}, 0, PwemPolarization::Vector));
}

TEST_CASE("PWE validates dimensions and periods before reciprocal assembly", "[pwem]") {
    REQUIRE_THROWS_AS(PwemCrystal({}, {}, {}, {}), std::invalid_argument);
    REQUIRE_THROWS_AS(PwemCrystal({4}, {1, 1, 1, 1}, {1, 1, 1, 1}, {0, 0, 0, 0}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(PwemCrystal({4}, {1}, {}, {0}), std::invalid_argument);
    REQUIRE_THROWS_AS(PwemCrystal({4}, {1}, {1, 1, 1, 1}, {0}), std::invalid_argument);
    REQUIRE_THROWS_AS(PwemCrystal({4}, {1}, {1}, {}), std::invalid_argument);
    REQUIRE_THROWS_AS(PwemCrystal({4}, {1}, {}, {}, {{1}}), std::invalid_argument);
    REQUIRE_THROWS_AS(PwemCrystal({4}, {1}, {1}, {-1}), std::invalid_argument);
    REQUIRE_THROWS_AS(PwemCrystal({4}, {1}, {1}, {std::numeric_limits<int>::max()}),
                      std::invalid_argument);
    for (Real period : {Real{0}, Real{-1}, std::numeric_limits<Real>::quiet_NaN(),
                        std::numeric_limits<Real>::infinity(), std::numeric_limits<Real>::min()})
        REQUIRE_THROWS_AS(PwemCrystal({4}, {1}, {period}, {0}), std::invalid_argument);
    for (Real length : {Real{0}, std::numeric_limits<Real>::quiet_NaN(),
                        std::numeric_limits<Real>::infinity(), std::numeric_limits<Real>::min()})
        REQUIRE_THROWS_AS(PwemCrystal({4}, {1}, {}, {0}, {{length}}),
                          std::invalid_argument);
    // The order-zero basis has no off-diagonal convolution entries.
    PwemCrystal single({4}, {1}, {1}, {0});
    const auto bands = single.solve({Real{.25}}, PwemPolarization::Vector);
    REQUIRE(bands.size() == 2);
    for (Real band : bands) REQUIRE(std::abs(band - twoPi / 8) < accuracy());
}

TEST_CASE("PWE minimal sampling retains the largest positive and negative differences", "[pwem]") {
    // eta(x) = 1 + .2 sin(4*pi*x) couples the two extreme orders (-1,+1).
    // Build the reference from its analytic Fourier series, independently
    // of sample FFT indexing and the private convolution assembly.
    const Real k = Real{.21};
    std::vector<Real> epsilon(5);
    for (int i = 0; i < 5; ++i)
        epsilon[i] = 1 / (1 + Real{.2} * std::sin(2 * twoPi * Real(i) / 5));
    Matrix reference(3, 3);
    for (int i = 0; i < 3; ++i) {
        const Real q = twoPi * (k + Real(i - 1));
        reference(i, i) = q * q;
    }
    reference(0, 2) = Complex{0, Real{.1}} * twoPi * twoPi * (k - 1) * (k + 1);
    reference(2, 0) = std::conj(reference(0, 2));
    const auto expected = hermitianEigenvalues(reference);
    const auto actual = PwemCrystal(epsilon, {5}, {1}, {1}).solve(
        {k}, PwemPolarization::TE, 0, PwemInverseRule::Fourier);
    for (std::size_t i = 0; i < expected.size(); ++i)
        REQUIRE(std::abs(actual[i] - std::sqrt(expected[i])) < accuracy());
}

TEST_CASE("Oblique PWE homogeneous bands use Cartesian reciprocal vectors", "[pwem]") {
    using namespace rcwa;
    // a1=(2,0), a2=(1,1.5); b1/(2*pi)=(.5,-1/3), b2/(2*pi)=(0,2/3).
    const std::vector<std::vector<Real>> lattice{{2, 0}, {1, Real{1.5}}};
    PwemCrystal crystal(std::vector<Real>(81, 4), {9, 9}, {}, {1, 1}, lattice);
    std::vector<Real> expected;
    for (int m = -1; m <= 1; ++m)
        for (int n = -1; n <= 1; ++n) {
            const Real u = Real{.19} + m, v = Real{.31} + n;
            expected.push_back(twoPi * std::hypot(u / 2, (-u + 2 * v) / 3) / 2);
        }
    std::sort(expected.begin(), expected.end());
    for (auto pol : {PwemPolarization::TM, PwemPolarization::TE}) {
        const auto actual = crystal.solve({Real{.19}, Real{.31}}, pol);
        for (std::size_t i = 0; i < actual.size(); ++i)
            REQUIRE(std::abs(actual[i] - expected[i]) < accuracy());
    }
    const auto vector = crystal.solve({Real{.19}, Real{.31}}, PwemPolarization::Vector);
    for (std::size_t i = 0; i < vector.size(); ++i)
        REQUIRE(std::abs(vector[i] - expected[i / 2]) < accuracy());
    REQUIRE_THROWS(PwemCrystal(std::vector<Real>(81, 4), {9, 9}, {2, 2}, {1, 1}, lattice));
    REQUIRE_THROWS(PwemCrystal(std::vector<Real>(81, 4), {9, 9}, {}, {1, 1}, {{1, 0}, {2, 0}}));
    REQUIRE_THROWS(PwemCrystal(std::vector<Real>(81, 4), {9, 9}, {}, {1, 1}, {{0, 0}, {0, 1}}));
    REQUIRE_THROWS(PwemCrystal(std::vector<Real>(9, 4), {9}, {}, {1}, lattice));
    REQUIRE_THROWS(PwemCrystal(std::vector<Real>(81, 4), {9, 9}, {}, {1, 1},
                              {{1, 0}, {0, std::numeric_limits<Real>::infinity()}}));
}

TEST_CASE("Oblique nonuniform PWE is invariant under cell rotation and reflection", "[pwem]") {
    using namespace rcwa;
    std::vector<Real> epsilon(32 * 32);
    for (int i = 0; i < 32; ++i)
        for (int j = 0; j < 32; ++j)
            epsilon[i * 32 + j] = Real{3} + std::cos(twoPi * Real(i) / 32) +
                                                   Real{.4} * std::sin(twoPi * Real(j) / 32);
    const std::vector<std::vector<Real>> original{{1, 0}, {Real{.5}, Real{.8}}};
    const std::vector<std::vector<Real>> rotated{{0, 1}, {Real{-.8}, Real{.5}}};
    const std::vector<std::vector<Real>> reflected{{1, 0}, {Real{.5}, Real{-.8}}};
    PwemCrystal crystal(epsilon, {32, 32}, {}, {2, 2}, original);
    for (const auto& lattice : {rotated, reflected}) {
        PwemCrystal transformed(epsilon, {32, 32}, {}, {2, 2}, lattice);
        for (auto pol : {PwemPolarization::TM, PwemPolarization::TE, PwemPolarization::Vector})
            for (auto rule : {PwemInverseRule::Matrix, PwemInverseRule::Fourier}) {
                const auto expected = crystal.solve({Real{.17}, Real{.29}}, pol, 10, rule);
                const auto actual = transformed.solve({Real{.17}, Real{.29}}, pol, 10, rule);
                for (std::size_t i = 0; i < actual.size(); ++i)
                    REQUIRE(std::abs(actual[i] - expected[i]) < accuracy());
            }
    }
    PwemCrystal rectangular(epsilon, {32, 32}, {1, Real{.8}}, {2, 2});
    PwemCrystal explicitCell(epsilon, {32, 32}, {}, {2, 2}, {{1, 0}, {0, Real{.8}}});
    const auto expected = rectangular.solve({Real{.17}, Real{.29}}, PwemPolarization::TM);
    const auto actual = explicitCell.solve({Real{.17}, Real{.29}}, PwemPolarization::TM);
    for (std::size_t i = 0; i < actual.size(); ++i)
        REQUIRE(std::abs(actual[i] - expected[i]) < accuracy());
}

TEST_CASE("PWE vector and scalar separation for a nonuniform 2D cell", "[pwem]") {
    using namespace rcwa;
    std::vector<Real> epsilon(32 * 32);
    for (int x = 0; x < 32; ++x)
        for (int y = 0; y < 32; ++y)
            epsilon[x * 32 + y] = 3 + std::cos(twoPi * Real(x) / 32) +
                                          Real{.3} * std::sin(twoPi * Real(y) / 32);
    PwemCrystal crystal(epsilon, {32, 32}, {1, Real{1.3}}, {2, 2});
    const std::vector<Real> k{Real{.23}, Real{.11}};
    auto expected = crystal.solve(k, PwemPolarization::TM);
    const auto magnetic = crystal.solve(k, PwemPolarization::TE, 0, PwemInverseRule::Matrix);
    expected.insert(expected.end(), magnetic.begin(), magnetic.end());
    std::sort(expected.begin(), expected.end());
    const auto vector = crystal.solve(k, PwemPolarization::Vector, 0, PwemInverseRule::Matrix);
    REQUIRE(vector.size() == expected.size());
    for (std::size_t i = 0; i < vector.size(); ++i)
        REQUIRE(std::abs(vector[i] - expected[i]) < accuracy());
    const auto path = crystal.solvePath({Real{.23}, Real{.11}, Real{.31}, Real{.17}},
                                        2, PwemPolarization::Vector, 6);
    REQUIRE(path.pointCount == 2);
    REQUIRE(path.bandCount == 6);
    REQUIRE(path.k0.size() == 12);
}

TEST_CASE("Oblique 3D PWE preserves analytic transverse bands and rejects singular cells", "[pwem]") {
    using namespace rcwa;
    const std::vector<std::vector<Real>> lattice{{1, 0, 0}, {Real{.3}, Real{1.2}, 0},
                                                {Real{.2}, Real{.4}, Real{.8}}};
    PwemCrystal crystal(std::vector<Real>(729, 4), {9, 9, 9}, {}, {1, 1, 1}, lattice);
    std::vector<Real> expected;
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
            for (int l = -1; l <= 1; ++l) {
                const Real u = Real{.13} + i, v = Real{.27} + j, w = Real{.19} + l;
                const Real x = u, y = -u / 4 + 5 * v / 6;
                const Real z = -u / 8 - 5 * v / 12 + 5 * w / 4;
                const Real frequency = twoPi * std::hypot(std::hypot(x, y), z) / 2;
                expected.push_back(frequency);
                expected.push_back(frequency);
            }
    std::sort(expected.begin(), expected.end());
    for (auto rule : {PwemInverseRule::Matrix, PwemInverseRule::Fourier}) {
        const auto actual = crystal.solve({Real{.13}, Real{.27}, Real{.19}}, PwemPolarization::Vector, 0, rule);
        REQUIRE(actual.size() == 54);
        for (std::size_t i = 0; i < actual.size(); ++i)
            REQUIRE(std::abs(actual[i] - expected[i]) < accuracy());
    }
    const auto zero = crystal.solve({0, 0, 0}, PwemPolarization::Vector);
    REQUIRE(zero[0] == 0);
    REQUIRE(zero[1] == 0);
    REQUIRE(zero[2] > 0);
    REQUIRE_THROWS(crystal.solve({0, 0, 0}, PwemPolarization::TM));
    REQUIRE_THROWS(PwemCrystal(std::vector<Real>(729, 4), {9, 9, 9}, {}, {1, 1, 1},
                              {{1, 0, 0}, {0, 1, 0}, {1, 1, 0}}));
    REQUIRE_THROWS(PwemCrystal(std::vector<Real>(729, 4), {9, 9, 9}, {}, {1, 1, 1},
                              {{1, 0}, {0, 1}, {0, 0}}));

    // Rotate the same nonuniform fractional geometry into a different frame.
    std::vector<Real> epsilon(729);
    for (std::size_t i = 0; i < epsilon.size(); ++i)
        epsilon[i] = Real{3} + Real{.4} * std::cos(twoPi * Real(i % 9) / 9);
    auto rotated = lattice;
    for (auto& vector : rotated) std::rotate(vector.begin(), vector.begin() + 1, vector.end());
    PwemCrystal original(epsilon, {9, 9, 9}, {}, {1, 1, 1}, lattice);
    PwemCrystal transformed(epsilon, {9, 9, 9}, {}, {1, 1, 1}, rotated);
    const auto first = original.solve({Real{.13}, Real{.27}, Real{.19}}, PwemPolarization::Vector);
    const auto second = transformed.solve({Real{.13}, Real{.27}, Real{.19}}, PwemPolarization::Vector);
    for (std::size_t i = 0; i < first.size(); ++i)
        REQUIRE(std::abs(first[i] - second[i]) < accuracy());
}

TEST_CASE("PWE bilayer converges to exact transfer matrix dispersion", "[pwem]") {
    using namespace rcwa;
    std::vector<Real> epsilon(1024, 1);
    std::fill_n(epsilon.begin(), 512, Real{12});
    const std::vector<Real> k{Real{.23}};
    for (auto pol : {PwemPolarization::TM, PwemPolarization::TE}) {
        PwemCrystal low(epsilon, {1024}, {1}, {4});
        PwemCrystal high(epsilon, {1024}, {1}, {24});
        const auto lowBands = low.solve(k, pol, 4, PwemInverseRule::Matrix);
        const auto highBands = high.solve(k, pol, 4, PwemInverseRule::Matrix);
        Real lowError = 0, highError = 0;
        for (std::size_t band = 0; band < highBands.size(); ++band) {
            const Real target = std::cos(twoPi * k[0]);
            lowError += std::abs(bilayerDiscriminant(lowBands[band]) - target);
            highError += std::abs(bilayerDiscriminant(highBands[band]) - target);
        }
        REQUIRE(highError < lowError);
        REQUIRE(highError < Real{.02});
    }
}

TEST_CASE("Periodic sample FFT uses the same phase and normalization in every dimension", "[pwem]") {
    using namespace rcwa;
    for (int dimension = 1; dimension <= 3; ++dimension) {
        const std::vector<int> shape(dimension, 9);
        std::size_t count = 1;
        for (int axis = 0; axis < dimension; ++axis) count *= 9;
        std::vector<Real> samples(count);
        for (std::size_t i = 0; i < count; ++i) {
            // Modulate the last C-row-major axis with a non-even function.
            const Real angle = twoPi * Real(i % 9) / Real{9};
            samples[i] = 3 + std::cos(angle) + Real{.4} * std::sin(angle);
        }
        const auto coefficients = periodicSampleFourier(samples, shape);
        REQUIRE(std::abs(coefficients[0] - Complex{3}) < accuracy());
        REQUIRE(std::abs(coefficients[1] - Complex{Real{.5}, Real{-.2}}) < accuracy());
        REQUIRE(std::abs(coefficients[8] - Complex{Real{.5}, Real{.2}}) < accuracy());
        for (std::size_t i = 2; i < count; ++i)
            if (i != 8) REQUIRE(std::abs(coefficients[i]) < accuracy());
    }
}

TEST_CASE("Nonuniform 3D PWE removes exactly the longitudinal nullspace", "[pwem]") {
    using namespace rcwa;
    std::vector<Real> epsilon(9 * 9 * 9);
    for (int x = 0; x < 9; ++x)
        for (int y = 0; y < 9; ++y)
            for (int z = 0; z < 9; ++z)
                epsilon[(x * 9 + y) * 9 + z] = Real{3} +
                    Real{.4} * std::cos(twoPi * Real(x) / 9) +
                    Real{.3} * std::sin(twoPi * Real(y) / 9) +
                    Real{.2} * std::cos(twoPi * Real(z) / 9);
    PwemCrystal crystal(epsilon, {9, 9, 9}, {1, Real{1.2}, Real{.8}}, {1, 1, 1});
    const std::vector<Real> k{Real{.19}, Real{.23}, Real{.17}};
    auto reciprocal = epsilon;
    for (auto& value : reciprocal) value = 1 / value;
    const auto coefficients = periodicSampleFourier(reciprocal, {9, 9, 9});
    std::vector<std::array<int, 3>> basis;
    std::vector<std::array<Real, 3>> q;
    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            for (int z = -1; z <= 1; ++z) {
                basis.push_back({x, y, z});
                q.push_back({twoPi * (k[0] + x), twoPi * (k[1] + y) / Real{1.2},
                             twoPi * (k[2] + z) / Real{.8}});
            }
    Matrix full(81, 81);
    for (std::size_t r = 0; r < 27; ++r)
        for (std::size_t c = 0; c < 27; ++c) {
            std::size_t index = 0;
            for (int axis = 0; axis < 3; ++axis)
                index = index * 9 + (basis[r][axis] - basis[c][axis] + 9) % 9;
            const Real dot = q[r][0] * q[c][0] + q[r][1] * q[c][1] + q[r][2] * q[c][2];
            // Full-space identity: -[qr]cross [qc]cross = dot I - qc qr^T.
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    full(3 * r + i, 3 * c + j) = coefficients[index] *
                        ((i == j ? dot : Real{0}) - q[c][i] * q[r][j]);
        }
    const auto reference = hermitianEigenvalues(full);
    Matrix modes;
    const auto reduced = crystal.solve(k, PwemPolarization::Vector, 0, PwemInverseRule::Fourier, &modes);
    REQUIRE(reduced.size() == 54);
    REQUIRE(modes.rows() == 81);
    REQUIRE(modes.cols() == reduced.size());
    for (std::size_t i = 0; i < 27; ++i) REQUIRE(std::abs(reference[i]) < accuracy() * 100);
    for (std::size_t i = 0; i < reduced.size(); ++i)
        REQUIRE(std::abs(reduced[i] - std::sqrt(reference[i + 27])) < accuracy());

    const Matrix applied = full * modes;
    for (std::size_t band = 0; band < reduced.size(); ++band) {
        Real normSquared = 0, residualSquared = 0;
        for (std::size_t g = 0; g < q.size(); ++g) {
            Complex divergence{};
            for (std::size_t axis = 0; axis < 3; ++axis) {
                const auto h = modes(3*g + axis, band);
                divergence += q[g][axis] * h;
                normSquared += std::norm(h);
                residualSquared += std::norm(applied(3*g + axis, band) -
                    reduced[band]*reduced[band]*h);
            }
            REQUIRE(std::abs(divergence) < accuracy()*10);
        }
        REQUIRE(std::abs(normSquared - 1) < accuracy());
        REQUIRE(std::sqrt(residualSquared) / std::max(Real{1}, reduced[band]*reduced[band]) < accuracy()*10);
    }
}

TEST_CASE("PWE vector fields retain normalized acoustic modes at Gamma", "[pwem]") {
    PwemCrystal crystal({4}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0});
    for (std::size_t bands : {std::size_t{0}, std::size_t{1}}) {
        Matrix modes;
        const auto frequencies = crystal.solve({0, 0, 0}, PwemPolarization::Vector,
            bands, PwemInverseRule::Fourier, &modes);
        REQUIRE(modes.rows() == 3);
        REQUIRE(modes.cols() == (bands == 0 ? 2 : bands));
        for (std::size_t b = 0; b < modes.cols(); ++b) {
            REQUIRE(frequencies[b] == 0);
            Real normSquared = 0;
            for (std::size_t axis = 0; axis < 3; ++axis) normSquared += std::norm(modes(axis, b));
            REQUIRE(std::abs(normSquared - 1) < accuracy());
            REQUIRE(std::abs(modes(2, b)) < accuracy());
        }
    }
}

TEST_CASE("PWE separable sampling matches direct multi-axis Fourier sums", "[pwem]") {
    for (int dim : {2, 3}) {
        const std::vector<int> shape(dim,5), orders(dim,1);
        PwemCrystal crystal(std::vector<Real>(dim==2 ? 25 : 125, 2), shape, std::vector<Real>(dim,1), orders);
        for (auto pol : {PwemPolarization::TE, PwemPolarization::Vector}) {
            if (dim==3 && pol==PwemPolarization::TE) continue;
            const std::size_t components = pol==PwemPolarization::Vector ? 3 : 1;
            Matrix modes(components*crystal.planeWaveCount(), 3);
            for (std::size_t i=0; i<modes.size(); ++i)
                modes.data()[i] = Complex{Real(i%11), Real(i%7)} / Real{20};
            std::vector<Real> k(dim,Real{.17}), points(3*dim,Real{-.21});
            points[1]=Real{.35};
            points[dim]=Real{1.3};
            for (bool periodic : {false,true}) {
                auto fields = crystal.sampleModes(k,modes,points,pol,periodic);
                Matrix expected(3*components, modes.cols());
                for (int p=0; p<3; ++p) for (std::size_t g=0; g<crystal.planeWaveCount(); ++g) {
                    Real phase{};
                    std::size_t q=g;
                    for (int a=dim-1; a>=0; --a,q/=3)
                        phase += (Real(q%3)-1+(periodic ? 0 : k[a])) * points[p*dim+a];
                    const Complex weight=std::exp(Complex{0,twoPi*phase});
                    for (std::size_t c=0; c<components; ++c)
                        for (std::size_t b=0; b<modes.cols(); ++b)
                            expected(p*components+c,b) += weight*modes(g*components+c,b);
                }
                REQUIRE(maxAbs(fields-expected) < accuracy());
            }
        }
    }
}

TEST_CASE("PWE sampled fields reproduce analytic traveling harmonics", "[pwem]") {
    PwemCrystal crystal(std::vector<Real>(5, 4), {5}, {Real{1.3}}, {1});
    const std::vector<Real> k{Real{.17}}, points{Real{-.3}, 0, Real{.2}, Real{1.2}};
    for (auto pol : {PwemPolarization::TE, PwemPolarization::TM, PwemPolarization::Vector}) {
        const std::size_t components = pol == PwemPolarization::Vector ? 3 : 1;
        Matrix coefficients(3*components, 2);
        coefficients(0, 0) = Complex{1, Real{.3}}; // G=-1, first component.
        coefficients(3*components - 1, 1) = Complex{Real{-.2}, 1}; // G=+1, last component.
        for (bool periodic : {false, true}) {
            const Matrix fields = crystal.sampleModes(k, coefficients, points, pol, periodic);
            REQUIRE(fields.rows() == points.size()*components);
            REQUIRE(fields.cols() == 2);
            for (std::size_t p = 0; p < points.size(); ++p)
                for (std::size_t c = 0; c < components; ++c) {
                    const auto left = c == 0 ? coefficients(0, 0) *
                        std::exp(Complex{0, twoPi*((periodic ? 0 : k[0]) - 1)*points[p]}) : Complex{};
                    const auto right = c == components - 1 ? coefficients(3*components - 1, 1) *
                        std::exp(Complex{0, twoPi*((periodic ? 0 : k[0]) + 1)*points[p]}) : Complex{};
                    REQUIRE(std::abs(fields(components*p+c, 0) - left) < accuracy());
                    REQUIRE(std::abs(fields(components*p+c, 1) - right) < accuracy());
                }
        }
        const auto empty = crystal.sampleModes(k, coefficients, {}, pol);
        REQUIRE(empty.rows() == 0);
        REQUIRE(empty.cols() == 2);
    }
}

TEST_CASE("PWE sampling rejects malformed native inputs", "[pwem]") {
    PwemCrystal crystal({4}, {1, 1}, {1, 1}, {0, 0});
    Matrix coefficients(1, 1);
    const auto pol = PwemPolarization::TE;
    REQUIRE_THROWS_AS(crystal.sampleModes({0}, coefficients, {0, 0}, pol), std::invalid_argument);
    REQUIRE_THROWS_AS(crystal.sampleModes({0, 0}, coefficients, {0}, pol), std::invalid_argument);
    REQUIRE_THROWS_AS(crystal.sampleModes({0, 0}, Matrix(2, 1), {0, 0}, pol), std::invalid_argument);
    REQUIRE_THROWS_AS(crystal.sampleModes({0, 0}, Matrix(1, 0), {0, 0}, pol), std::invalid_argument);
    REQUIRE_THROWS_AS(crystal.sampleModes({0, 0}, coefficients, {0, 0},
        static_cast<PwemPolarization>(-1)), std::invalid_argument);
    const Real infinity = std::numeric_limits<Real>::infinity();
    REQUIRE_THROWS_AS(crystal.sampleModes({infinity, 0}, coefficients, {0, 0}, pol), std::invalid_argument);
    REQUIRE_THROWS_AS(crystal.sampleModes({0, 0}, coefficients, {infinity, 0}, pol), std::invalid_argument);
    coefficients(0, 0) = Complex{0, infinity};
    REQUIRE_THROWS_AS(crystal.sampleModes({0, 0}, coefficients, {0, 0}, pol), std::invalid_argument);
}
