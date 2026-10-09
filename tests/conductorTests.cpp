#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <cmath>
#include <limits>
#include "rcwa/solver.hpp"

using namespace rcwa;

namespace {
RcwaSolver conductorSolver(const ConductorLayer& layer, int nx = 2, int ny = 2) {
    RcwaSolver solver;
    solver.setSuperstrate(Material::vacuum());
    solver.setSubstrate(Material::vacuum());
    solver.setWavelength(1.37);
    solver.setHarmonicOrders(nx, ny, LatticeTruncation::Parallelogramic);
    solver.addConductorLayer(layer);
    return solver;
}

FieldGridResult pointField(const RcwaSolver& solver, Real x, Real y, Real z) {
    FieldPlaneRequest request;
    request.uMinUm = request.uMaxUm = x;
    request.vMinUm = request.vMaxUm = y;
    request.fixedUm = z;
    request.components = {FieldComponent::Ex, FieldComponent::Ey, FieldComponent::Ez,
                          FieldComponent::Hx, FieldComponent::Hy, FieldComponent::Hz};
    return solver.solveFieldGrid(request);
}
}

TEST_CASE("internal solid PEC and PMC plates decouple both exterior ports", "[conductor]") {
    for (const auto boundary : {PerfectBoundary::PEC, PerfectBoundary::PMC}) {
        ConductorLayer plate;
        plate.boundary = boundary;
        plate.thicknessUm = 0.23;
        auto solver = conductorSolver(plate, 1, 1);
        solver.setIncidence(31, 23);
        solver.addUniformLayer(Material::constant("behind", {3, 0.3}), 0.4);
        for (const auto pol : {Polarization::TE, Polarization::TM}) {
            solver.setPolarization(pol);
            const auto spectrum = solver.solveSpectrumOnly();
            REQUIRE(spectrum.rTotal == Catch::Approx(1).margin(2e-11));
            REQUIRE(spectrum.tTotal == Catch::Approx(0).margin(2e-12));
            const auto field = pointField(solver, 0.1, 0.2, 0.1);
            for (auto value : field.values) { REQUIRE(std::abs(value) == 0); }
        }
        const auto s = solver.solveSParameters();
        REQUIRE(maxAbs(s.S12) < 1e-12);
        REQUIRE(maxAbs(s.S21) < 1e-12);
        REQUIRE(maxAbs(s.S22) > 0.1);
    }
}

TEST_CASE("PEC slit TEM transmission matches independent single-channel formula", "[conductor]") {
    const Real width = 0.31, wavelength = 1.37;
    ConductorLayer layer;
    layer.apertures = {{Material::vacuum(), {}, {width, std::numeric_limits<Real>::infinity()}, 1, 1}};
    for (const Real thickness : {0.07, 0.29, 0.685, 40.0}) {
        layer.thicknessUm = thickness;
        auto solver = conductorSolver(layer, 0, 0);
        solver.setPolarization(Polarization::TM);
        const auto spectrum = solver.solveSpectrumOnly();
        const Real mismatch = (1 - width * width) / (2 * width);
        const Real expected = 1 / (1 + mismatch * mismatch * std::pow(std::sin(twoPi * thickness / wavelength), 2));
        REQUIRE(spectrum.tTotal == Catch::Approx(expected).margin(2e-10));
        REQUIRE(spectrum.rTotal + spectrum.tTotal == Catch::Approx(1).margin(2e-10));
    }
}

TEST_CASE("conductor aperture modes conserve power for holes slits screens and stacks", "[conductor]") {
    for (const bool slit : {false, true}) {
        for (const auto boundary : {PerfectBoundary::PEC, PerfectBoundary::PMC}) {
            for (const Real thickness : {0.0, 0.13, 15.0}) {
                ConductorLayer layer;
                layer.boundary = boundary;
                layer.thicknessUm = thickness;
                layer.apertures = {{Material::constant("fill", {2.25, 0}), {0.12, -0.08},
                    {0.36, slit ? std::numeric_limits<Real>::infinity() : 0.42}, 1, 1}};
                auto solver = conductorSolver(layer, 2, slit ? 1 : 2);
                solver.setIncidence(21, 37);
                solver.addUniformLayer(Material::constant("film", {1.7, 0}), 0.12);
                if (thickness == 0.13) { solver.addConductorLayer(layer); }
                for (const auto pol : {Polarization::TE, Polarization::TM}) {
                    CAPTURE(slit, thickness, pol, boundary);
                    solver.setPolarization(pol);
                    const auto spectrum = solver.solveSpectrumOnly();
                    REQUIRE(spectrum.rTotal >= -1e-10);
                    REQUIRE(spectrum.tTotal >= -1e-10);
                    REQUIRE(spectrum.rTotal + spectrum.tTotal == Catch::Approx(1).margin(3e-9));
                }
            }
        }
    }
}

TEST_CASE("waveguide cutoff and conducting sidewalls have finite correct fields", "[conductor]") {
    ConductorLayer layer;
    layer.thicknessUm = 0.2;
    layer.apertures = {{Material::vacuum(), {}, {0.4, 0.3}, 1, 1}};
    auto solver = conductorSolver(layer);
    solver.setPolarization(Polarization::TE);
    // TE10 cutoff at wavelength 2*width.
    solver.setWavelength(0.8);
    const auto cutoff = solver.solveSpectrumOnly();
    REQUIRE(cutoff.rTotal + cutoff.tTotal == Catch::Approx(1).margin(2e-9));
    solver.setWavelength(0.8 + 1e-8);
    REQUIRE(solver.solveSpectrumOnly().tTotal == Catch::Approx(cutoff.tTotal).margin(2e-7));
    solver.setWavelength(0.8);
    const auto center = pointField(solver, 0.0, 0.0, 0.1);
    REQUIRE(std::abs(center.values[1]) > 1e-4);
    for (auto value : center.values) { REQUIRE(std::isfinite(std::abs(value))); }
    const auto wallX = pointField(solver, 0.2, 0.04, 0.1);
    REQUIRE(std::abs(wallX.values[1]) < 2e-10);
    REQUIRE(std::abs(wallX.values[2]) < 2e-10);
    const auto wallY = pointField(solver, 0.03, 0.15, 0.1);
    REQUIRE(std::abs(wallY.values[0]) < 2e-10);
    REQUIRE(std::abs(wallY.values[2]) < 2e-10);
    const auto metal = pointField(solver, 0.3, 0.0, 0.1);
    for (auto value : metal.values) { REQUIRE(std::abs(value) == 0); }
}

TEST_CASE("multiple periodic holes preserve translation and reject overlapping geometry", "[conductor]") {
    ConductorLayer layer;
    layer.apertures = {{Material::vacuum(), {-0.32, 0}, {0.23, 0.4}, 1, 1},
                      {Material::constant("fill", {2, 0.1}), {0.25, 0}, {0.25, 0.3}, 1, 1}};
    auto solver = conductorSolver(layer);
    solver.setIncidence(17, 41);
    const auto before = solver.solveSpectrumOnly();
    REQUIRE(before.rTotal + before.tTotal < 1);
    for (auto& aperture : layer.apertures) { aperture.center.x += 0.4; aperture.center.y += 0.3; }
    solver = conductorSolver(layer);
    solver.setIncidence(17, 41);
    const auto translated = solver.solveSpectrumOnly();
    REQUIRE(translated.rTotal == Catch::Approx(before.rTotal).margin(1e-10));
    REQUIRE(translated.tTotal == Catch::Approx(before.tTotal).margin(1e-10));
    layer.apertures[1].center = layer.apertures[0].center;
    REQUIRE_THROWS_AS(validateConductorLayer(layer), std::invalid_argument);
}

TEST_CASE("analytic fields in conductor apertures satisfy both Maxwell curl equations", "[conductor]") {
    for (const auto boundary : {PerfectBoundary::PEC, PerfectBoundary::PMC}) {
        ConductorLayer layer;
        layer.boundary = boundary;
        layer.thicknessUm = 0.24;
        layer.apertures = {{Material::constant("fill", {2.1, 0.05}), {}, {0.5, 0.4}, 2, 2}};
        auto solver = conductorSolver(layer, 2, 2);
        solver.setIncidence(19, 33);
        solver.setPolarization(Polarization::TM);
        const Real x = 0.07, y = -0.04, z = 0.11, delta = 1e-5;
        const auto f = pointField(solver, x, y, z).values;
        std::array<std::vector<Complex>, 3> derivative;
        for (int axis = 0; axis < 3; ++axis) {
            const auto plus = pointField(solver, x + (axis == 0 ? delta : 0),
                y + (axis == 1 ? delta : 0), z + (axis == 2 ? delta : 0)).values;
            const auto minus = pointField(solver, x - (axis == 0 ? delta : 0),
                y - (axis == 1 ? delta : 0), z - (axis == 2 ? delta : 0)).values;
            for (int c = 0; c < 6; ++c) { derivative[axis].push_back((plus[c] - minus[c]) / (2 * delta)); }
        }
        const Real k0 = twoPi / 1.37;
        for (int c = 0; c < 3; ++c) {
            const int a = (c + 1) % 3, b = (c + 2) % 3;
            const Complex curlE = derivative[a][b] - derivative[b][a];
            const Complex curlH = derivative[a][b + 3] - derivative[b][a + 3];
            REQUIRE(std::abs(curlE - iu * k0 * f[c + 3]) < 2e-6);
            REQUIRE(std::abs(curlH + iu * k0 * Complex{2.1, 0.05} * f[c]) < 2e-6);
        }
    }
}

TEST_CASE("touching conductor layers agree with an unsplit waveguide", "[conductor]") {
    for (const bool solid : {false, true}) {
        ConductorLayer layer;
        layer.thicknessUm = 0.34;
        if (!solid) { layer.apertures = {{Material::vacuum(), {}, {0.43, 0.36}, 1, 1}}; }
        const auto reference = conductorSolver(layer).solveSParameters();
        layer.thicknessUm = 0.17;
        auto split = conductorSolver(layer);
        split.addConductorLayer(layer);
        const auto actual = split.solveSParameters();
        REQUIRE(maxAbs(actual.S11 - reference.S11) < 2e-9);
        REQUIRE(maxAbs(actual.S21 - reference.S21) < 2e-9);
        const auto field = pointField(split, 0.02, 0.03, 0.23);
        for (auto value : field.values) { REQUIRE(std::isfinite(std::abs(value))); }
    }
}

TEST_CASE("unbounded openings reduce to a film but period-wide openings retain metal walls", "[conductor]") {
    const auto material = Material::constant("fill", {2.1, 0.1});
    ConductorLayer layer;
    layer.apertures = {{material, {}, {2, 2}, 1, 1}};
    auto open = conductorSolver(layer);
    auto film = open;
    film.clearLayers();
    film.addUniformLayer(material, layer.thicknessUm);
    REQUIRE(maxAbs(open.solveSParameters().S11 - film.solveSParameters().S11) < 1e-12);
    const auto a = pointField(open, 0.1, 0.1, 0.05);
    const auto b = pointField(film, 0.1, 0.1, 0.05);
    for (std::size_t i = 0; i < a.values.size(); ++i) { REQUIRE(std::abs(a.values[i] - b.values[i]) < 1e-12); }
    layer.apertures[0].widthsUm = {1, 1};
    auto walls = conductorSolver(layer);
    const auto wall = pointField(walls, 0.5, 0.1, 0.05);
    REQUIRE(std::abs(wall.values[1]) < 1e-10);
    REQUIRE(std::abs(wall.values[2]) < 1e-10);
}

TEST_CASE("conductor stacks support anisotropic surrounding films and passive thermal channels", "[conductor]") {
    ConductorLayer layer;
    layer.apertures = {{Material::constant("lossy hole", {2, 0.15}), {}, {0.5, 0.4}, 1, 1}};
    auto solver = conductorSolver(layer);
    const Tensor3 epsilon = Tensor3::diagonal({2.4, 0}, {1.7, 0}, {2.0, 0});
    solver.addUniformLayer(Material::anisotropic("tensor film", epsilon), 0.2);
    const auto thermal = solver.solveDirectionalThermalChannels();
    REQUIRE(thermal.teAbsorptivity >= 0);
    REQUIRE(thermal.tmAbsorptivity >= 0);
    REQUIRE(thermal.teEmissivity == Catch::Approx(thermal.teAbsorptivity).margin(1e-9));
    REQUIRE(thermal.tmEmissivity == Catch::Approx(thermal.tmAbsorptivity).margin(1e-9));
    layer.apertures[0].material = Material::anisotropic("unsupported fill", epsilon);
    REQUIRE_THROWS_AS(conductorSolver(layer).solveSpectrumOnly(), std::invalid_argument);
}

TEST_CASE("touching unequal apertures retain V10 Fourier junction constraints", "[conductor]") {
    ConductorLayer upper;
    upper.thicknessUm = 0.12;
    upper.apertures = {{Material::vacuum(), {0.0, 0.0}, {0.42, 0.3}, 2, 2}};
    ConductorLayer lower = upper;
    lower.thicknessUm = 0.18;
    lower.apertures[0].widthsUm = {0.65, 0.55};
    for (const bool shifted : {false, true}) {
        if (shifted) { lower.apertures[0].center = {0.31, 0.19}; }
        auto solver = conductorSolver(upper, 3, 3);
        solver.addConductorLayer(lower);
        const auto spectrum = solver.solveSpectrumOnly();
        REQUIRE(spectrum.rTotal + spectrum.tTotal == Catch::Approx(1).margin(2e-9));
        // At these truncations the two electric Fourier subspaces have no
        // common nonzero vector. V10 gives total reflection, despite the
        // geometric overlap; this is not a converged physical aperture step.
        REQUIRE(spectrum.tTotal < 2e-9);
        const auto field = pointField(solver, 0.15, 0.1, 0.2);
        for (const auto value : field.values) { REQUIRE(std::isfinite(std::abs(value))); }
    }
}

TEST_CASE("touching slit TEM junction agrees with transmission-line impedance steps", "[conductor]") {
    ConductorLayer upper;
    upper.thicknessUm = 0.12;
    upper.apertures = {{Material::vacuum(), {}, {0.3, std::numeric_limits<Real>::infinity()}, 1, 1}};
    auto lower = upper;
    lower.thicknessUm = 0.18;
    lower.apertures[0].widthsUm.x = 0.6;
    const auto transfer = [](Real width, Real thickness) {
        const Real phase = twoPi * thickness / 1.37;
        Matrix result(2, 2);
        result(0, 0) = result(1, 1) = std::cos(phase);
        result(0, 1) = iu * width * std::sin(phase);
        result(1, 0) = iu * std::sin(phase) / width;
        return result;
    };
    const Matrix abcd = transfer(0.3, 0.12) * transfer(0.6, 0.18);
    const Real expected = std::norm(Real{2} / (abcd(0, 0) + abcd(0, 1) + abcd(1, 0) + abcd(1, 1)));
    auto solver = conductorSolver(upper, 0, 0);
    solver.addConductorLayer(lower);
    solver.setPolarization(Polarization::TM);
    const auto result = solver.solveSpectrumOnly();
    REQUIRE(result.tTotal == Catch::Approx(expected).margin(2e-11));
    REQUIRE(result.rTotal + result.tTotal == Catch::Approx(1).margin(2e-11));
    // A translated unit cell must preserve the Fourier junction constraints.
    upper.apertures[0].center.x = lower.apertures[0].center.x = 0.45;
    auto shifted = conductorSolver(upper, 0, 0);
    shifted.addConductorLayer(lower);
    shifted.setPolarization(Polarization::TM);
    REQUIRE(shifted.solveSpectrumOnly().tTotal == Catch::Approx(expected).margin(2e-11));
}
