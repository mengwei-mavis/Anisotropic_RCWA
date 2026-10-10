#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <cmath>
#include <limits>
#include "rcwa/solver.hpp"
#include "rcwa/spectrum.hpp"
#include <atomic>

using namespace rcwa;

namespace {
TEST_CASE("internal PEC and PMC aperture currents conserve supplied power", "[conductor][source]") {
    for (const auto boundary:{PerfectBoundary::PEC,PerfectBoundary::PMC}) {
        RcwaSolver solver;
        solver.setWavelength(.73);
        solver.setHarmonicOrders(1,0,LatticeTruncation::Parallelogramic);
        ConductorLayer layer;
        layer.thicknessUm=.4;
        layer.boundary=boundary;
        layer.apertures={{Material::vacuum(),{}, {.6,std::numeric_limits<Real>::infinity()},2,1}};
        solver.addConductorLayer(layer);
        CurrentSource source;
        source.positionUm={0,0,.17};
        (boundary==PerfectBoundary::PEC ? source.electric : source.magnetic)={1,0,0};
        const auto result=solver.solveSourceObservables({source},{},{},false);
        REQUIRE(result.suppliedPower>0);
        REQUIRE(std::abs(result.balanceResidual)<1e-9);
        REQUIRE(std::abs(result.absorbed)<1e-9);
        auto second=source;
        (boundary==PerfectBoundary::PEC ? second.electric : second.magnetic)={-1,0,0};
        const auto cancel=solver.solveSourceObservables({source,second},{},{},false);
        REQUIRE(std::abs(cancel.suppliedPower)<1e-10);
        REQUIRE(std::abs(cancel.topOutgoing)+std::abs(cancel.bottomOutgoing)<1e-10);
        source.positionUm.x=.49;
        REQUIRE_THROWS_AS(solver.solveSourceObservables({source},{},{},false),std::invalid_argument);
        source.positionUm.x=0;
        source.positionUm.z=0;
        REQUIRE_THROWS_AS(solver.solveSourceObservables({source},{},{},false),std::invalid_argument);
        source.positionUm.z=.17;
        (boundary==PerfectBoundary::PEC ? source.magnetic : source.electric)={1,0,0};
        REQUIRE_THROWS_AS(solver.solveSourceObservables({source},{},{},false),std::invalid_argument);
    }
}

RcwaSolver conductorSolver(const ConductorLayer& layer, int nx = 2, int ny = 2) {
    RcwaSolver solver;
    solver.setSuperstrate(Material::vacuum());
    solver.setSubstrate(Material::vacuum());
    solver.setWavelength(1.37);
    solver.setHarmonicOrders(nx, ny, LatticeTruncation::Parallelogramic);
    solver.addConductorLayer(layer);
    return solver;
}

TEST_CASE("prepared conductor thickness continuation matches the analytic TEM slit", "[conductor][prepared]") {
    const Real width=.31, wavelength=1.37;
    for (const auto boundary : {PerfectBoundary::PEC,PerfectBoundary::PMC}) {
        ConductorLayer layer;
        layer.boundary=boundary;
        layer.apertures={{Material::vacuum(),{}, {width,std::numeric_limits<Real>::infinity()},1,1}};
        const auto prepared=conductorSolver(layer,0,0).prepareStackSolver();
        const std::size_t polarization=boundary==PerfectBoundary::PEC?1:0;
        for (Complex height : {Complex{},Complex{.29},Complex{40},Complex{.2,.03},Complex{.685,-.13}}) {
            const Complex phase=twoPi*height/wavelength;
            const Complex expected=Real{1}/(std::cos(phase)-iu*Real{.5}*(width+Real{1}/width)*std::sin(phase));
            const auto actual=prepared.solveComplexThickness({height});
            REQUIRE(std::abs(actual.S21(polarization,polarization)-expected) < 2e-9);
            if (height.imag()==0) {
                const auto power=prepared.solveSpectrum({height.real()},
                    {boundary==PerfectBoundary::PEC?Polarization::TM:Polarization::TE});
                REQUIRE(std::abs(power[0].tTotal-std::norm(expected)) < 2e-10);
            }
        }
        // Locate the inverse-transmission zero near the first thickness pole.
        RootOptions options;options.residualTolerance=1e-8;options.tolerance=1e-8;
        const auto pole=findComplexRoot([&](Complex h) {
            return Real{1}/prepared.solveComplexThickness({h}).S21(polarization,polarization);
        },{Complex{.67,-.13}},options);
        const Complex expectedPole{wavelength/2,-wavelength/twoPi*std::log((1+width)/(1-width))};
        REQUIRE(pole.converged);
        REQUIRE(std::abs(pole.root-expectedPole) < 1e-7);
        REQUIRE_THROWS(prepared.solveSParameters({-.1}));
        REQUIRE_THROWS(prepared.solveComplexThickness({{0,std::numeric_limits<Real>::infinity()}}));
        REQUIRE_THROWS(prepared.solveTruncated({.2},1e-6));
        const auto untruncated=prepared.solveTruncated({.2},0);
        REQUIRE(maxAbs(untruncated.scattering.S21-prepared.solveSParameters({.2}).S21) < 1e-12);
    }
}

TEST_CASE("prepared touching conductors retain fields and constraints after profile changes", "[conductor][prepared]") {
    ConductorLayer a,b;
    a.apertures={{Material::constant("fill",{2.1,.05}),{.03,-.02},{.46,.54},1,1}};
    b=a;b.boundary=PerfectBoundary::PMC;b.apertures[0].widthsUm={.52,.38};
    const auto make=[&](const std::vector<std::size_t>& ids,const std::vector<Real>& heights) {
        RcwaSolver s;s.setWavelength(1.13);s.setIncidence(17,23);
        s.setHarmonicOrders(1,1,LatticeTruncation::Parallelogramic);
        s.setSubstrate(Material::constant("substrate",1.69));
        for (std::size_t i=0;i<ids.size();++i) {
            if(ids[i]==2) s.addUniformLayer(Material::constant("spacer",{1.4,.01}),heights[i]);
            else {auto layer=ids[i]==0?a:b;layer.thicknessUm=heights[i];s.addConductorLayer(layer);}
        }
        return s;
    };
    const auto prepared=make({0,1,2},{.1,.2,.1}).prepareStackSolver();
    const std::vector<std::vector<std::size_t>> profiles{{0,1,2},{1,0},{1},{0,2,1},{1,0,1},{0,1,2}};
    for (std::size_t profile=0;profile<profiles.size();++profile) {
        const auto& ids=profiles[profile];
        std::vector<Real> heights(ids.size(),.17);
        if (profile+1==profiles.size()) heights={0,0,0};
        const auto direct=make(ids,heights);
        const auto composed=prepared.withProfile(ids,heights);
        const auto expected=direct.solveSParameters(),actual=composed.solveSParameters(heights);
        REQUIRE(maxAbs(actual.S11-expected.S11) < 2e-9);
        REQUIRE(maxAbs(actual.S12-expected.S12) < 2e-9);
        REQUIRE(maxAbs(actual.S21-expected.S21) < 2e-9);
        REQUIRE(maxAbs(actual.S22-expected.S22) < 2e-9);
        if (heights.front()==0) continue;
        FieldPlaneRequest request;request.uMinUm=request.uMaxUm=.03;
        request.vMinUm=.08;request.vMaxUm=.17*ids.size()-.08;
        request.vPoints=static_cast<int>(ids.size());request.plane=FieldPlane::XZ;request.fixedUm=-.02;
        request.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Ez,
                            FieldComponent::Hx,FieldComponent::Hy,FieldComponent::Hz};
        for (bool bottom : {false,true}) {
            const PlaneWaveExcitation excitation{{.8,.2},{.1,.3},bottom};
            const auto f=direct.solveFieldGrid(request,excitation);
            const auto g=composed.solveFieldGrid(heights,request,excitation);
            for (std::size_t i=0;i<f.values.size();++i) REQUIRE(std::abs(f.values[i]-g.values[i]) < 2e-9);
            const auto loss=direct.solveLayerAbsorption(3,3,5,excitation);
            const auto reused=composed.solveLayerAbsorption(heights,3,3,5,excitation);
            for (std::size_t i=0;i<ids.size();++i) {
                REQUIRE(std::abs(loss[i].absorbed-reused[i].absorbed) < 2e-9);
                REQUIRE(std::abs(loss[i].volumeIntegral-reused[i].volumeIntegral) < 2e-9);
            }
        }
    }
    for (const auto& modules : {std::vector<ProfileModule>{{{0,1},{.13,.21},2}},
             std::vector<ProfileModule>{{{0,2},{.1,.12},2},{{1},{.19},1}},
             std::vector<ProfileModule>{{{1},{.1},1},{{0},{.2},1}}}) {
        const auto expanded=prepared.withModules(modules);
        const auto expected=expanded.solveSParameters(expanded.thicknesses());
        const auto actual=prepared.solveModules(modules);
        REQUIRE(maxAbs(actual.S11-expected.S11) < 2e-9);
        REQUIRE(maxAbs(actual.S21-expected.S21) < 2e-9);
    }
}

TEST_CASE("shifted conductor modules preserve internal aperture junctions", "[conductor][prepared][translation]") {
    ConductorLayer a, b;
    a.apertures = {{Material::constant("fill", {2.1,.05}), {.03,-.02}, {.46,.54}, 1, 1}};
    b = a; b.boundary = PerfectBoundary::PMC; b.apertures[0].widthsUm = {.52,.38};
    auto solver = conductorSolver(a, 1, 1);
    solver.setIncidence(17,23);
    solver.setSubstrate(Material::constant("substrate", 1.69));
    solver.addConductorLayer(b);
    solver.addUniformLayer(Material::vacuum(), .12);
    const auto prepared = solver.prepareStackSolver();
    const std::vector<ProfileModule> modules{
        {{0,1,2}, {.13,.21,.12}, 2, {.13,-.17}}, {{1}, {.19}, 1, {-.11,.07}}};
    auto direct = solver;
    direct.clearLayers();
    for (const auto& module : modules) for (std::uint64_t r = 0; r < module.repetitions; ++r) {
        for (std::size_t i = 0; i < module.textures.size(); ++i) {
            const auto id = module.textures[i];
            if (id == 2) direct.addUniformLayer(Material::vacuum(), module.thicknessesUm[i]);
            else {
                auto moved = id == 0 ? a : b;
                moved.thicknessUm = module.thicknessesUm[i];
                moved.apertures[0].center.x += module.shiftUm.x;
                moved.apertures[0].center.y += module.shiftUm.y;
                direct.addConductorLayer(moved);
            }
        }
    }
    const auto actual = prepared.solveModules(modules), expected = direct.solveSParameters();
    REQUIRE(maxAbs(actual.S11-expected.S11) < 2e-9);
    REQUIRE(maxAbs(actual.S12-expected.S12) < 2e-9);
    REQUIRE(maxAbs(actual.S21-expected.S21) < 2e-9);
    REQUIRE(maxAbs(actual.S22-expected.S22) < 2e-9);
    for (const auto& seams:std::vector<std::vector<ProfileModule>>{
            {{{0,1,0},{.13,.21,.09},2,{.13,-.17}}}, {{{0},{.13},1},{{1},{.21},1,{.13,-.17}}}}) {
        auto reference=solver;reference.clearLayers();
        for (const auto& module:seams) for (std::uint64_t r=0;r<module.repetitions;++r)
            for (std::size_t i=0;i<module.textures.size();++i) {
                auto layer=module.textures[i]==0?a:b;
                layer.thicknessUm=module.thicknessesUm[i];
                layer.apertures[0].center.x+=module.shiftUm.x;
                layer.apertures[0].center.y+=module.shiftUm.y;
                reference.addConductorLayer(layer);
            }
        const auto expanded=prepared.withModules(seams);
        const auto directS=reference.solveSParameters(),moduleS=prepared.solveModules(seams);
        REQUIRE(maxAbs(moduleS.S11-directS.S11)<2e-9);
        REQUIRE(maxAbs(moduleS.S21-directS.S21)<2e-9);
        FieldPlaneRequest request;request.fixedUm=.06;request.uPoints=request.vPoints=3;
        request.uMinUm=request.vMinUm=-.12;request.uMaxUm=request.vMaxUm=.12;
        request.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Ez,
                            FieldComponent::Hx,FieldComponent::Hy,FieldComponent::Hz};
        const auto excitation=planeWavePolarization(Polarization::TE);
        const auto fields=expanded.solveFieldGrid(expanded.thicknesses(),request,excitation);
        const auto expectedFields=reference.solveFieldGrid(request,excitation);
        for (std::size_t j=0;j<fields.values.size();++j)
            REQUIRE(std::abs(fields.values[j]-expectedFields.values[j])<2e-9);
        const auto loss=expanded.solveLayerAbsorption(expanded.thicknesses(),3,3,5,excitation);
        const auto expectedLoss=reference.solveLayerAbsorption(3,3,5,excitation);
        for (std::size_t j=0;j<loss.size();++j)
            REQUIRE(loss[j].volumeIntegral==Catch::Approx(expectedLoss[j].volumeIntegral).margin(2e-9));
    }
    // A skipped shifted module must not disable the unshifted seam solver.
    const std::vector<ProfileModule> periodic{{{0,1},{.13,.21},2,{1,-1}},{{0},{.1},0,{.13,-.17}}};
    const auto expanded = prepared.withModules(periodic);
    REQUIRE(maxAbs(prepared.solveModules(periodic).S21-expanded.solveSParameters(expanded.thicknesses()).S21) < 2e-9);
}

TEST_CASE("prepared aperture bases freeze dispersive fills and preserve cutoff", "[conductor][prepared]") {
    auto enabled=std::make_shared<std::atomic<bool>>(true);
    ConductorLayer layer;
    layer.apertures={{Material::dispersive("fill",[enabled](Real) {
        if(!enabled->load()) throw std::runtime_error("aperture fill resampled");
        return std::pair{Complex{1},Complex{1}};
    }),{},{.4,.3},1,1}};
    auto solver=conductorSolver(layer,1,1);solver.setWavelength(.8);
    const auto prepared=solver.prepareStackSolver();enabled->store(false);
    const auto batch=prepared.solveSpectrumBatch({{0},{.1},{.2},{1}}, {Polarization::TE,Polarization::TM},3);
    for (const auto& row : batch) REQUIRE(std::abs(row.rTotal+row.tTotal-1) < 2e-9);
    const auto loss=prepared.solveLayerAbsorption({.2},3,3,5,planeWavePolarization(Polarization::TE));
    REQUIRE(std::abs(loss[0].absorbed) < 2e-9);
    REQUIRE(std::abs(loss[0].volumeIntegral) < 2e-9);
    for (auto z : {Complex{.2},Complex{.2,.01}}) {
        const auto s=prepared.solveComplexThickness({z});
        REQUIRE(std::isfinite(maxAbs(s.S11)));
    }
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
