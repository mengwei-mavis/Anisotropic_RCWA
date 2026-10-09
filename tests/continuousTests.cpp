#include <catch2/catch_test_macros.hpp>
#include "rcwa/fourier.hpp"
#include "rcwa/field.hpp"
#include "rcwa/excitation.hpp"
#include "rcwa/spectrum.hpp"
#include "rcwa/smatrix.hpp"
#include "rcwa/solver.hpp"

using namespace rcwa;

TEST_CASE("native paired spectra preserve reciprocal lossless energy and validate requests", "[native]") {
    RcwaSolver solver;
    solver.setHarmonicOrders(0, 0);
    solver.addUniformLayer(Material::constant("film", 4.), .27);
    const auto rows = solver.solveForwardReverseSpectrum(
        {.91, .83}, {Polarization::TE, Polarization::TM, Polarization::LCP, Polarization::RCP},
        {17., -17.}, 23., 2);
    REQUIRE(rows.size() == 8);
    REQUIRE(rows.front().forward.wavelength == .83);
    for (const auto& row : rows) {
        REQUIRE(std::abs(row.forward.reflection + row.forward.transmission - 1) < 1e-10);
        REQUIRE(std::abs(row.forward.reflection - row.reverse.reflection) < 1e-10);
        REQUIRE(std::abs(row.forward.absorption) < 1e-10);
        REQUIRE(std::abs(row.emissivitySame) < 1e-10);
        REQUIRE(row.contrast < 1e-10);
    }
    REQUIRE_THROWS(solver.solveForwardReverseSpectrum({}, {Polarization::TE}, {17., -17.}, 0));
    REQUIRE_THROWS(solver.solveForwardReverseSpectrum({.8, .8}, {Polarization::TE}, {17., -17.}, 0));
    REQUIRE_THROWS(solver.solveForwardReverseSpectrum({.8}, {Polarization::TE, Polarization::TE}, {17., -17.}, 0));
    REQUIRE_THROWS(solver.solveForwardReverseSpectrum({.8}, {Polarization::TE}, {17., 17.}, 0));
    REQUIRE_THROWS(solver.solveForwardReverseSpectrum({.8}, {Polarization::TE}, {17., -17.}, 0, -1));
}

TEST_CASE("thermal polarization projection retains opposite circular coherence", "[native]") {
    TopDirectionalThermalChannels channels;
    channels.absorptivity = {.4, .6};
    channels.emissivity = {.3, .5};
    channels.incidentScattering = {.6, .4};
    channels.outgoingScattering = {.7, .5};
    channels.teTmAbsorptivityCoherence = {Complex{0, .1}};
    channels.teTmEmissivityCoherence = {Complex{0, -.05}};
    const auto powers = projectThermalChannels(channels, 1, 0);
    REQUIRE(std::abs(powers[2].absorption - .4) < 1e-14);
    REQUIRE(std::abs(powers[3].absorption - .6) < 1e-14);
    REQUIRE(std::abs(powers[2].emissivity - .45) < 1e-14);
    REQUIRE(std::abs(powers[3].emissivity - .35) < 1e-14);
    for (const auto& power : powers) {
        REQUIRE(std::abs(power.absorption + power.incident - 1) < 1e-14);
        REQUIRE(std::abs(power.emissivity + power.outgoing - 1) < 1e-14);
    }
    REQUIRE_THROWS(projectThermalChannels(channels, 1, 1));
}

TEST_CASE("piecewise 2D continuous fields enforce normal D and B jumps", "[continuous]") {
    RcwaSolver solver;
    solver.setWavelength(.83);
    solver.setHarmonicOrders(3, 3, LatticeTruncation::Parallelogramic);
    solver.setIncidence(17, 23);
    solver.setFieldReconstruction(FieldReconstruction::Continuous);
    const auto fill = Material::anisotropic("fill", Tensor3::diagonal(4., 3., 2.5),
                                           Tensor3::diagonal(1.2, 1.4, 1.1));
    PatternedLayer2D layer;
    layer.background = Material::air();
    layer.thicknessUm = .3;
    layer.regions.push_back(PatternRegion::rectangle(fill, {.03, -.02}, 0, {.225, .275}));
    solver.addPatternedLayer2d(layer);
    for (bool y : {false, true}) {
        FieldPlaneRequest request;
        request.plane = y ? FieldPlane::YZ : FieldPlane::XZ;
        request.uMinUm = .255 - 1e-8;
        request.uMaxUm = .255 + 1e-8;
        request.uPoints = 2;
        request.vMinUm = request.vMaxUm = .13;
        request.components = y ? std::vector{FieldComponent::Ey, FieldComponent::Hy}
                               : std::vector{FieldComponent::Ex, FieldComponent::Hx};
        const auto field = solver.solveFieldGrid(request);
        REQUIRE(std::abs((y ? 3. : 4.) * field.values[0] - field.values[1]) < 2e-6);
        REQUIRE(std::abs((y ? 1.4 : 1.2) * field.values[2] - field.values[3]) < 2e-6);
        REQUIRE(std::abs(field.values[0] - field.values[1]) > 1e-3);
    }
}

TEST_CASE("continuous piecewise geometry survives precomputation and periodic wrapping", "[continuous]") {
    RcwaSolver solver;
    solver.setWavelength(.83);
    solver.setHarmonicOrders(2, 2, LatticeTruncation::Parallelogramic);
    solver.setFieldReconstruction(FieldReconstruction::Continuous);
    PatternedLayer2D layer;
    layer.background = Material::air();
    layer.regions.push_back(PatternRegion::circle(Material::constant("fill", {4., .1}), {0,0}, .27));
    solver.addPatternedLayer2d(layer);
    FieldPlaneRequest request;
    request.plane = FieldPlane::XY;
    request.fixedUm = .12;
    request.uMinUm = -.32; request.uMaxUm = .32; request.uPoints = 7;
    request.vMinUm = -.31; request.vMaxUm = .31; request.vPoints = 5;
    request.components = {FieldComponent::Ex, FieldComponent::Ey, FieldComponent::Ez,
                          FieldComponent::Hx, FieldComponent::Hy, FieldComponent::Hz};
    const auto expected = solver.solveFieldGrid(request);
    const auto basis = makeHarmonicBasisOrders(2,2,LatticeTruncation::Parallelogramic,1,1);
    solver.clearLayers();
    solver.addPrecomputedPeriodicLayer2d(precomputePatternedLayer2d(layer,basis,.83));
    const auto actual = solver.solveFieldGrid(request);
    for (std::size_t i=0; i<actual.values.size(); ++i) REQUIRE(std::abs(actual.values[i]-expected.values[i]) < 1e-10);
    request.uMinUm += 1; request.uMaxUm += 1;
    request.vMinUm -= 1; request.vMaxUm -= 1;
    const auto wrapped = solver.solveFieldGrid(request);
    for (std::size_t i=0; i<actual.values.size(); ++i) REQUIRE(std::abs(actual.values[i]-wrapped.values[i]) < 1e-10);
}

TEST_CASE("sampled two-dimensional continuous fields retain their discrete Li quadrature", "[continuous]") {
    RcwaSolver solver;
    solver.setWavelength(.83); solver.setHarmonicOrders(2,2,LatticeTruncation::Parallelogramic);
    solver.setFieldReconstruction(FieldReconstruction::Continuous);
    PeriodicLayer2D layer;
    layer.periodXUm=layer.periodYUm=1;layer.thicknessUm=.3;layer.sampleCountX=layer.sampleCountY=12;
    layer.cells.resize(144,Material::air());
    for (int y=3;y<9;++y) for (int x=3;x<9;++x) layer.cells[y*12+x]=Material::constant("fill",4.);
    solver.addPeriodicLayer2d(layer);
    FieldPlaneRequest request;
    request.plane=FieldPlane::XZ;request.uMinUm=.25-1e-8;request.uMaxUm=.25+1e-8;request.uPoints=2;
    request.vMinUm=request.vMaxUm=.14;request.components={FieldComponent::Ex};
    const auto field=solver.solveFieldGrid(request,planeWavePolarization(Polarization::TM));
    REQUIRE(std::abs(4.*field.values[0]-field.values[1])<2e-6);
    REQUIRE(std::abs(field.values[0]-field.values[1])>1e-3);
}

#include "rcwa/modes.hpp"
#include "rcwa/computation.hpp"
#include <random>

TEST_CASE("native piecewise Fourier coefficients preserve absolute origin", "[native]") {
    for (int order : {0, 1, 4})
        for (Real origin : {-.7, 0., .23}) {
            const auto a =
                piecewiseConvolution({origin, origin + .3, origin + 1}, {{2, .4}, {1, -.2}}, order, 1);
            const auto base = piecewiseConvolution({0, .3, 1}, {{2, .4}, {1, -.2}}, order, 1);
            for (std::size_t r = 0; r < a.rows(); ++r)
                for (std::size_t c = 0; c < a.cols(); ++c)
                    REQUIRE(std::abs(a(r, c) - base(r, c) * std::exp(-iu * twoPi * (Real(r) - Real(c)) *
                                                                     origin)) < 2e-14);
        }
    REQUIRE_THROWS(piecewiseConvolution({0, 1}, {1}, -1, 1));
    REQUIRE_THROWS(piecewiseConvolution({0, .2}, {1}, 1, 1));
}
TEST_CASE("native mapped and invariant vacuum layers retain phase and decay", "[native]") {
    InvariantLayer l;
    l.boundaries = {-.5, .5};
    l.epsilon = l.muX = l.muZ = {1};
    l.wavelength = .73;
    l.order = 2;
    l.bloch = .13;
    for (Real tilt : {0., 17., -23.}) {
        l.angleDeg = tilt;
        const auto s = invariantScattering(l, .21);
        REQUIRE(maxAbs(s.scattering.S11) < 2e-13);
        REQUIRE(s.eigenResidual < 2e-14);
        for (std::size_t j = 0; j < s.beta.size(); ++j) {
            auto kz = std::sqrt(Complex{std::pow(twoPi / l.wavelength, 2)} - s.beta[j] * s.beta[j]);
            if (kz.imag() < 0)
                kz = -kz;
            REQUIRE(std::abs(s.scattering.S21(j, j) - std::exp(iu * kz * Real{.21})) < 2e-12);
        }
    }
    CoordinateMap identity(1, .2, 0, 0);
    const auto k = identity.derivative({-twoPi, 0, twoPi});
    REQUIRE(maxAbs(k - Matrix::diagonal({-twoPi, 0, twoPi})) == 0);
    REQUIRE_THROWS(CoordinateMap(1, 0, 2));
}
TEST_CASE("native sampled projections distinguish rank loss and complex Bloch", "[native]") {
    Matrix a(6, 2), b(6, 1);
    for (std::size_t j = 0; j < 6; ++j) {
        a(j, 0) = 1;
        a(j, 1) = Real(j);
        b(j, 0) = Complex{2, .1} + Complex{-.3, .2} * Real(j);
    }
    auto fit = leastSquares(a, b);
    REQUIRE(fit.rank == 2);
    REQUIRE(fit.relativeResidual < 1e-14);
    REQUIRE(std::abs(fit.coefficients(1, 0) - Complex{-.3, .2}) < 1e-14);
    for (std::size_t j = 0; j < 6; ++j)
        a(j, 1) = 2;
    REQUIRE(leastSquares(a, b).rank == 1);
    std::vector<Vec2> xy;
    Matrix e(9, 2);
    const Complex bx{.13, .08};
    for (int j = 0; j < 9; ++j) {
        xy.push_back({Real(j) / 9, 0});
        e(j, 0) = std::exp(iu * twoPi * bx * xy.back().x);
        e(j, 1) = Complex{.2, .3} * e(j, 0);
    }
    const auto projection =
        projectFieldSamples(xy, e, {{0, 0}}, {1, 1}, {bx, 0}, std::vector<Real>(9, Real{1} / 9), true);
    REQUIRE(std::abs(projection.coefficients(0, 0) - Complex{1}) < 2e-14);
    REQUIRE(std::abs(projection.coefficients(0, 1) - Complex{.2, .3}) < 2e-14);
}
TEST_CASE("native resonance algorithms certify residuals and winding", "[native]") {
    auto root = findComplexRoot([](Complex z) { return z * z - Complex{2, .3}; }, {1});
    REQUIRE(root.converged);
    REQUIRE(root.residual < 1e-10);
    RootOptions options;
    options.analytic = false;
    auto realRoot =
        findComplexRoot([](Complex z) { return Complex{2 * z.real() - 1, 3 * z.imag() + 2}; },
                        {Complex{.2, -.2}}, options);
    REQUIRE(realRoot.converged);
    REQUIRE(std::abs(realRoot.root - Complex{.5, -2. / 3}) < 1e-9);
    std::vector<Complex> circle;
    for (int j = 0; j <= 128; ++j)
        circle.push_back(std::exp(iu * twoPi * Real(j) / 128.));
    circle.back() = circle.front();
    REQUIRE(contourCount([](Complex z) { return z * z; }, circle) == 2);
    REQUIRE_THROWS(qualityFactor({2, .1}));
    REQUIRE(std::abs(qualityFactor({2, -.1}) - 10) < 1e-14);
}
TEST_CASE("native disk LU pivots across panels under a small workspace", "[native]") {
    const std::size_t n = 19;
    Matrix a(n, n), b(n, 3);
    std::mt19937 rng(123);
    std::uniform_real_distribution<Real> random(-1, 1);
    for (auto &v : a.data())
        v = {random(rng), random(rng)};
    for (auto &v : b.data())
        v = {random(rng), random(rng)};
    for (std::size_t j = 0; j < n; ++j)
        a(j, (j + 7) % n) += 8;
    DiskWorkspace disk({}, 32768, 4);
    auto da = disk.array(a), db = disk.array(b);
    auto solved = disk.solve(da, db);
    auto x = solved.read(0, 0, n, 3);
    REQUIRE(maxAbs(a * x - b) < 2e-13);
    REQUIRE(maxAbs(da.read(0, 0, n, n) - a) == 0);
    auto zero = disk.empty(0, 3);
    REQUIRE(zero.read(0, 0, 0, 3).rows() == 0);
    disk.close();
    REQUIRE_THROWS(da.read(0, 0, 1, 1));
}
TEST_CASE("native reciprocal and phase interpolation preserve nodes and polynomials", "[native]") {
    for (const std::string method : {"linear", "cubic", "pchip", "spline"}) {
        std::vector<Real> x{0, .2, .53, .8, 1};
        Matrix s(x.size(), 4);
        for (std::size_t j = 0; j < x.size(); ++j) {
            s(j, 0) = .2;
            s(j, 1) = s(j, 2) = std::exp(iu * x[j]);
            s(j, 3) = .1;
        }
        const auto result = interpolateScattering(x, s, x, 2, 2, method, "reciprocal");
        REQUIRE(maxAbs(result - s) < 3e-14);
        const auto phase = interpolateScattering(x, s, {.3, .6}, 2, 2, method, "phase");
        REQUIRE(std::abs(phase(0, 1) - std::exp(iu * Real{.3})) < 3e-14);
    }
}
TEST_CASE("native field feedback preserves diagnostics", "[native]") {
    Matrix g(2, 2), chi = Complex{.2} * Matrix::identity(2);
    g(0, 0) = {.3, .1};
    g(1, 1) = {-.2, .4};
    g(0, 1) = g(1, 0) = .1;
    auto out = solveSourceFeedback(g, chi, {1, iu});
    REQUIRE(out.relativeResidual < 1e-14);
    REQUIRE(out.condition >= 1);
    REQUIRE(std::abs(fieldOverlap({1, 0, 0, 0, 1, 0}, {1, 0, 0, 0, 1, 0}, {1}, {0, 0, 1}) -
                     Complex{.5}) < 1e-14);
}

TEST_CASE("native checkpoints validate identity and detect corrupt records", "[native]") {
    REQUIRE(sha256Bytes("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    REQUIRE(sha256Bytes("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    DiskWorkspace workspace;
    ScanStore store(workspace.directory() / "scan", "configuration", "solver");
    REQUIRE_FALSE(store.get("missing").has_value());
    const std::string payload("a\0b", 3);
    store.put("key", payload);
    REQUIRE(store.get("key") == payload);
    store.put("key", "replacement");
    REQUIRE(store.get("key") == payload);
    ScanStore reopened(workspace.directory() / "scan", "configuration", "solver");
    REQUIRE(reopened.get("key") == payload);
    REQUIRE_THROWS(ScanStore(workspace.directory() / "scan", "other", "solver"));
    std::filesystem::remove(workspace.directory() / "scan" / sha256Bytes("key") / "digest");
    REQUIRE_THROWS(store.get("key"));
    store.close();
    REQUIRE_THROWS(store.put("key", "x"));
}
TEST_CASE("native directional pairing is independent of row order and structure", "[native]") {
    std::vector<DirectionalSpectrumRow> raw, forward, reverse;
    for (const auto &pol : {"TE", "TM", "LCP", "RCP", "Both"})
        for (Real wave : {.6, .8}) {
            DirectionalSpectrumRow f{wave, 17, 23, 9, pol, .2, .3, .5}, r = f;
            r.theta = -17;
            r.reflection = .3;
            r.absorption = .4;
            raw.push_back(r);
            raw.push_back(f);
            auto ft = f, rt = r;
            ft.absorption = .6;
            ft.emissivity = .55;
            ft.incidentScattering = .4;
            rt.absorption = .5;
            rt.emissivity = .45;
            rt.incidentScattering = .5;
            forward.push_back(ft);
            reverse.push_back(rt);
        }
    std::reverse(raw.begin(), raw.end());
    auto paired = combineDirectionalSpectra(raw, forward, reverse, 17, -17);
    REQUIRE(paired.size() == 10);
    for (const auto &row : paired) {
        REQUIRE(std::abs(row.forward.transmission - .2) < 1e-14);
        REQUIRE(std::abs(row.contrast - .15) < 1e-14);
        REQUIRE(std::abs(row.conservation - 1) < 1e-14);
    }
    raw.push_back(raw.front());
    REQUIRE_THROWS(combineDirectionalSpectra(raw, forward, reverse, 17, -17));
}
TEST_CASE("native disk rectangular cascade matches in-memory ports", "[native]") {
    std::mt19937 rng(51);
    std::uniform_real_distribution<Real> random(-.1, .1);
    const auto matrix = [&](std::size_t r, std::size_t c) {
        Matrix out(r, c);
        for (auto &v : out.data())
            v = {random(rng), random(rng)};
        return out;
    };
    SMatrix a{matrix(2, 3), matrix(2, 5), matrix(4, 3), matrix(4, 5)},
        b{matrix(5, 4), matrix(5, 6), matrix(7, 4), matrix(7, 6)};
    auto expected = cascadeSelectedPorts(a, b);
    DiskWorkspace disk({}, 8192, 2);
    auto result =
        disk.cascade({disk.array(a.S11), disk.array(a.S12), disk.array(a.S21), disk.array(a.S22)},
                     {disk.array(b.S11), disk.array(b.S12), disk.array(b.S21), disk.array(b.S22)});
    std::array<Matrix, 4> e{expected.S11, expected.S12, expected.S21, expected.S22};
    for (std::size_t j = 0; j < 4; ++j)
        REQUIRE(maxAbs(result[j].read(0, 0, e[j].rows(), e[j].cols()) - e[j]) < 2e-14);
}
