#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "rcwa/solver.hpp"

using namespace rcwa;
namespace {
RcwaSolver vacuum() {
    RcwaSolver s; s.setWavelength(1.37); s.setHarmonicOrders(0,0);
    s.setSuperstrate(Material::vacuum()); s.setSubstrate(Material::vacuum());
    s.addUniformLayer(Material::vacuum(),1); return s;
}
FieldPlaneRequest point(Real x,Real y,Real z) {
    FieldPlaneRequest r; r.uMinUm=r.uMaxUm=x; r.vMinUm=r.vMaxUm=y; r.fixedUm=z;
    r.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Ez,FieldComponent::Hx,FieldComponent::Hy,FieldComponent::Hz};
    return r;
}
}
TEST_CASE("physical current sheets radiate with Maxwell jump signs", "[excitation]") {
    auto s=vacuum();
    FieldExcitation e; CurrentSource j; j.positionUm={0,0,.4}; j.electric[0]=1; e.sources={j};
    for (Real z : {-.1,.2,.6,1.1}) {
        const auto f=s.solveExcitedFieldGrid(point(0,0,z),e).values;
        const Complex expected=-Real{.5}*std::exp(iu*twoPi/Real{1.37}*std::abs(z-.4));
        REQUIRE(std::abs(f[0]-expected)<1e-11);
        REQUIRE(std::abs(f[4]-(z>.4 ? expected : -expected))<1e-11);
    }
    e.sources[0].electric={}; e.sources[0].magnetic[1]=1;
    const auto above=s.solveExcitedFieldGrid(point(0,0,.4-1e-8),e).values;
    const auto below=s.solveExcitedFieldGrid(point(0,0,.4+1e-8),e).values;
    REQUIRE(std::abs(below[0]-above[0]+Real{1})<1e-7);
    REQUIRE(std::abs(below[4]-above[4])<1e-11);
}

TEST_CASE("native source response matches analytic vacuum current sheets", "[excitation]") {
    auto solver = vacuum();
    std::vector<CurrentSource> sources(2);
    sources[0].positionUm = {0, 0, .3};
    sources[1].positionUm = {.1, -.2, .7};
    for (auto& source : sources) source.electric[0] = 1;
    const Real offset = .01, k0 = twoPi / Real{1.37};
    // With only the zero harmonic, all normalized profiles radiate the same sheet.
    for (auto profile : {SourceProfile::Point, SourceProfile::Rectangle, SourceProfile::Gaussian}) {
        sources[1].profile = profile;
        const auto response = solver.solveSourceResponse(sources, offset, 2);
        REQUIRE(response.rows() == 2);
        REQUIRE(response.cols() == 2);
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j = 0; j < 2; ++j) {
                const Real distance = std::abs(sources[i].positionUm.z - sources[j].positionUm.z);
                const Complex expected = -Real{.5} * (i == j
                    ? std::exp(iu * k0 * offset)
                    : std::exp(iu * k0 * distance) * std::cos(k0 * offset));
                REQUIRE(std::abs(response(i, j) - expected) < 1e-11);
            }
    }
    REQUIRE_THROWS(solver.solveSourceResponse(sources, 0));
    REQUIRE_THROWS(solver.solveSourceResponse(sources, offset, 2, {}, {}, -1));
}
TEST_CASE("source superposition and incident waves are coherent", "[excitation]") {
    auto s=vacuum(); FieldExcitation a,b,combined;
    CurrentSource j; j.positionUm={.1,.2,.2}; j.electric={1,iu,0}; a.sources={j};
    j.positionUm.z=.7; j.electric={Complex{.2,.3},0,0}; b.sources={j};
    combined.sources={a.sources[0],b.sources[0]};
    const auto r=point(.2,.1,.5);
    const auto fa=s.solveExcitedFieldGrid(r,a).values, fb=s.solveExcitedFieldGrid(r,b).values;
    const auto fc=s.solveExcitedFieldGrid(r,combined).values;
    for (int i=0;i<6;++i) REQUIRE(std::abs(fc[i]-fa[i]-fb[i])<1e-11);
    FieldExcitation waves; waves.waves={{.2,.1,.3,Complex{1,.2},Complex{.3,-.1},false}};
    const auto f=s.solveExcitedFieldGrid(r,waves).values;
    const Real kz=std::sqrt(.95);
    const Complex phase=std::exp(iu*twoPi/Real{1.37}*(.2*.2+.1*.1+kz*(.5-.3)));
    REQUIRE(std::abs(f[0]-Complex{1,.2}*phase)<1e-11);
    REQUIRE(std::abs(f[2]+(.2*Complex{1,.2}+.1*Complex{.3,-.1})/kz*phase)<1e-11);
    waves.waves[0].fromBottom=true;
    const auto g=s.solveExcitedFieldGrid(r,waves).values;
    const Complex up=std::exp(iu*twoPi/Real{1.37}*(.2*.2+.1*.1-kz*(.5-.3)));
    REQUIRE(std::abs(g[0]-Complex{1,.2}*up)<1e-11);
}
TEST_CASE("Gaussian angular spectrum has the analytic band-limited waist amplitude", "[excitation]") {
    auto s=vacuum(); FieldExcitation e; BeamExcitation b;
    b.widthsUm={.8,.8}; b.numericalAperture=.85; b.radialPoints=16; b.azimuthalPoints=16;
    b.centerUm={.17,-.11,.4}; e.beams={b};
    const auto f=s.solveExcitedFieldGrid(point(.17,-.11,.4),e).values;
    const Real expected=1-std::exp(-std::pow(twoPi/1.37*.85*.8/2,2));
    REQUIRE(std::abs(f[0]-expected)<1e-11);
    REQUIRE(std::abs(f[2])<1e-11);
    REQUIRE(std::abs(f[5])<1e-11);
}

TEST_CASE("excited power preserves coherent interference and single-wave normalization", "[excitation][power]") {
    auto s = vacuum();
    s.clearLayers();
    s.addUniformLayer(Material::constant("loss", Complex{2.4,.18}, Complex{1.1,.03}), .6);
    FieldExcitation e;
    e.waves = {{0,0,0,1,0,false}};
    AbsorptionOptions q;
    q.quadrature.orders = {4,4,20};
    q.storeDensity = true;
    const auto direct = s.solveLayerAbsorption(q, PlaneWaveExcitation{0,1});
    const auto excited = s.solveExcitedLayerAbsorption(e,q);
    REQUIRE(excited[0].absorbed == Catch::Approx(direct[0].absorbed).margin(2e-11));
    REQUIRE(excited[0].volumeIntegral == Catch::Approx(direct[0].volumeIntegral).margin(2e-11));
    REQUIRE(std::abs(excited[0].lateralOutgoing) < 1e-12);
    REQUIRE(std::isnan(excited[0].fraction));
    const std::vector<Vec3> points{{.13,-.17,.3},{0,0,-.1}};
    const auto pd = s.solveExcitedPowerDensity(points,e);
    const auto reference = s.solvePowerDensity(points, PlaneWaveExcitation{0,1});
    for (std::size_t i = 0; i < points.size(); ++i) {
        REQUIRE(pd[i].electricLoss == Catch::Approx(reference[i].electricLoss).margin(1e-11));
        REQUIRE(pd[i].magneticLoss == Catch::Approx(reference[i].magneticLoss).margin(1e-11));
        for (int axis = 0; axis < 3; ++axis)
            REQUIRE(pd[i].poynting[axis] == Catch::Approx(reference[i].poynting[axis]).margin(1e-11));
    }
    e.waves.push_back(e.waves.front());
    const auto doubled = s.solveExcitedLayerAbsorption(e,q);
    REQUIRE(doubled[0].volumeIntegral == Catch::Approx(4*direct[0].volumeIntegral).margin(2e-11));
    e.waves.back().ex = -1;
    const auto cancelled = s.solveExcitedLayerAbsorption(e,q);
    REQUIRE(std::abs(cancelled[0].volumeIntegral) < 1e-25);
    REQUIRE(std::abs(cancelled[0].absorbed) < 1e-25);
    REQUIRE_THROWS(s.solveExcitedLayerAbsorption({},q));
    REQUIRE_THROWS(s.solveExcitedPowerDensity({},e));
}

TEST_CASE("coherent finite-cell power includes lateral flux for waves beams and complex Bloch fields", "[excitation][power]") {
    auto s = vacuum();
    AbsorptionOptions q;
    q.quadrature.orders = {10,10,16};
    for (int route = 0; route < 3; ++route) {
        FieldExcitation e;
        e.periodUm = Vec2{1.2,.9};
        if (route == 0) e.waves = {{.2,.1,0,1,.3,false},{-.15,.06,.3,iu,.2,false}};
        if (route == 1) {
            BeamExcitation b;
            b.widthsUm = {.4,.6}; b.centerUm = {.12,.13,.4}; b.carrierNormalized = {.2,.07};
            b.numericalAperture = .7; b.radialPoints = 3; b.azimuthalPoints = 8;
            e.beams = {b};
        }
        if (route == 2) e.waves = {{Complex{.1,.02},.03,0,1,.2,false}};
        const auto result = s.solveExcitedLayerAbsorption(e,q);
        REQUIRE(std::abs(result[0].volumeIntegral) < 1e-13);
        REQUIRE(std::abs(result[0].absorbed) < 2e-10);
        REQUIRE(std::abs(result[0].integrationResidual) < 2e-10);
        REQUIRE(std::abs(result[0].topFlux-result[0].bottomFlux) > 1e-7);
        REQUIRE(result[0].lateralOutgoing == Catch::Approx(result[0].topFlux-result[0].bottomFlux).margin(2e-10));
    }
}

TEST_CASE("mixed illumination and source power merge internal splits without losing source work", "[excitation][power]") {
    auto s = vacuum();
    s.clearLayers();
    s.addUniformLayer(Material::constant("film",Complex{2,.15}),1);
    s.setPeriod({1.2,.9});
    FieldExcitation e;
    CurrentSource a,b;
    a.positionUm.z = .41; a.electric[0] = .3;
    b.positionUm.z = .7; b.electric[1] = Complex{.1,.2};
    e.sources = {a,b};
    AbsorptionOptions q;
    q.quadrature.orders = {4,4,20};
    q.storeDensity = true;
    const auto periodic = s.solveSourceObservables(e.sources,{},q);
    const auto coherent = s.solveExcitedLayerAbsorption(e,q);
    REQUIRE(coherent.size() == 1);
    REQUIRE(coherent[0].volumeIntegral == Catch::Approx(periodic.layers[0].volumeIntegral).margin(2e-11));
    REQUIRE(coherent[0].absorbed == Catch::Approx(periodic.layers[0].absorbed).margin(2e-11));
    REQUIRE(coherent[0].sourceWork == Catch::Approx(periodic.suppliedPower/1.08).margin(2e-11));
    REQUIRE(coherent[0].lossDensity.size() == 3*4*4*20);
    e.waves = {{0,0,0,1,.2,false}};
    const auto mixed = s.solveExcitedLayerAbsorption(e,q);
    REQUIRE(std::abs(mixed[0].integrationResidual) < 2e-11);
    REQUIRE(std::abs(mixed[0].sourceWork-coherent[0].sourceWork) > 1e-4);
    REQUIRE(mixed[0].absorbed == Catch::Approx(mixed[0].topFlux-mixed[0].bottomFlux+
                                            mixed[0].sourceWork-mixed[0].lateralOutgoing).margin(1e-12));
    const auto field = s.solveExcitedFieldGrid(point(.1,.2,.3),e).values;
    const auto power = s.solveExcitedPowerDensity({{.1,.2,.3}},e);
    const Real sz = .5*std::real(field[0]*std::conj(field[4])-field[1]*std::conj(field[3]));
    REQUIRE(power[0].poynting[2] == Catch::Approx(sz).margin(1e-12));
    REQUIRE_THROWS(s.solveExcitedPowerDensity({{0,0,.41}},e));
}

TEST_CASE("Fourier multi-order illumination agrees with physical waves from either port", "[excitation][power]") {
    auto s = vacuum();
    s.setWavelength(.71); s.setPeriod({1.2,.9}); s.setHarmonicOrders(1,0);
    s.clearLayers(); s.addUniformLayer(Material::constant("loss",Complex{2,.12}),.3);
    AbsorptionOptions q; q.quadrature.orders = {12,4,16};
    for (bool bottom : {false,true}) {
        FourierIncidentField input;
        input.fromBottom = bottom; input.referenceZUm = bottom ? .3 : 0;
        input.orders = {{1,0},{-1,0}};
        input.electric = {{Complex{.7,.2},Complex{.1,0}},
                          {Complex{.2,-.1},Complex{.3,.2}}};
        FieldExcitation fourier, waves;
        fourier.fourierFields = {input};
        for (std::size_t i=0;i<2;++i)
            waves.waves.push_back({input.orders[i].m*.71/1.2,0,input.referenceZUm,
                                   input.electric[i][0],input.electric[i][1],bottom});
        const auto a = s.solveExcitedLayerAbsorption(fourier,q);
        const auto b = s.solveExcitedLayerAbsorption(waves,q);
        REQUIRE(a[0].volumeIntegral == Catch::Approx(b[0].volumeIntegral).margin(2e-11));
        REQUIRE(a[0].absorbed == Catch::Approx(b[0].absorbed).margin(2e-11));
        REQUIRE(std::abs(a[0].integrationResidual) < 2e-11);
    }
}

TEST_CASE("patterned tensor loss integrates the same coherent fields as arbitrary-point sampling", "[excitation][power]") {
    auto s = vacuum(); s.clearLayers();
    s.setPeriod({1,1.2}); s.setHarmonicOrders(1,1); s.setWavelength(.83);
    PatternedLayer2D layer; layer.periodYUm=1.2; layer.thicknessUm=.2;
    auto eps = Tensor3::diagonal(Complex{3,.1},Complex{2.6,.12},Complex{2.8,.09});
    eps(0,1)=.1*iu; eps(1,0)=-.1*iu;
    layer.regions.push_back(PatternRegion::rectangle(Material::anisotropic("tensor",eps,
        Tensor3::diagonal(Complex{1.1,.02},1.,1.)),{.03,-.02},0,{.2,.25}));
    s.addPatternedLayer2d(layer);
    FieldExcitation e;
    e.waves={{.12,.05,0,1,.2,false},{-.16,.02,0,iu,.3,false}};
    AbsorptionOptions q; q.quadrature.orders={3,3,4}; q.storeDensity=true;
    const auto r=s.solveExcitedLayerAbsorption(e,q).front();
    std::vector<Vec3> points;
    for (Real z:r.zUm) for (Real y:r.yUm) for (Real x:r.xUm) points.push_back({x,y,z});
    const auto power=s.solveExcitedPowerDensity(points,e);
    Real volume=0;
    for (std::size_t z=0,i=0;z<r.zUm.size();++z)
        for (std::size_t y=0;y<r.yUm.size();++y) for (std::size_t x=0;x<r.xUm.size();++x,++i) {
            const Real loss=power[i].electricLoss+power[i].magneticLoss;
            REQUIRE(loss == Catch::Approx(r.lossDensity[i]).margin(2e-10));
            volume+=loss*r.zWeightsUm[z]*r.yWeightsUm[y]*r.xWeightsUm[x]/1.2;
        }
    REQUIRE(volume == Catch::Approx(r.volumeIntegral).margin(2e-11));
    REQUIRE(r.byMaterial.size()==2);
    REQUIRE(std::isfinite(r.integrationResidual));
}
TEST_CASE("central-cell Bloch source power retains interference and balances mixed illumination", "[excitation][power]") {
    auto s = vacuum();
    FieldExcitation e;
    CurrentSource j; j.positionUm = {.1,0,.4}; j.electric[0] = 1;
    e.sources = {j}; e.sourceBlochPointsX = 2; e.sourceBlochPointsY = 1;
    e.waves = {{.15,.1,0,1,.2,false}};
    AbsorptionOptions q; q.quadrature.orders = {12,10,16};
    const auto r = s.solveExcitedLayerAbsorption(e,q).front();
    REQUIRE(std::abs(r.absorbed) < 2e-11);
    REQUIRE(std::abs(r.volumeIntegral) < 2e-11);
    REQUIRE(std::abs(r.lateralOutgoing) > 1e-5);
    // Independently integrate the two one-sided traces at the source sheet.
    std::vector<Vec3> points;
    for (Real y : r.yUm) for (Real x : r.xUm) {
        points.push_back({x,y,.4-1e-8}); points.push_back({x,y,.4+1e-8});
    }
    const auto power = s.solveExcitedPowerDensity(points,e);
    Real work = 0;
    for (std::size_t y=0,i=0; y<r.yUm.size(); ++y) for (std::size_t x=0; x<r.xUm.size(); ++x,i+=2)
        work += r.xWeightsUm[x]*r.yWeightsUm[y]*(power[i+1].poynting[2]-power[i].poynting[2]);
    REQUIRE(r.sourceWork == Catch::Approx(work).margin(2e-7));
    e.waves.clear();
    const auto central = s.solveExcitedLayerAbsorption(e,q).front();
    const auto lattice = s.solveSourceObservables(e.sources,{},q,false,{2,1});
    REQUIRE(std::abs(central.sourceWork-lattice.suppliedPower) > 1e-4);
}

TEST_CASE("interface source absorption preserves original layers and their one-sided fluxes", "[excitation][power]") {
    auto s = vacuum(); s.clearLayers();
    s.addUniformLayer(Material::constant("a",Complex{2,.1}),.4);
    s.addUniformLayer(Material::constant("b",Complex{3,.2}),.6);
    FieldExcitation e;
    CurrentSource j; j.positionUm = {0,0,.4}; j.electric[0] = 1; e.sources = {j};
    AbsorptionOptions q;
    q.layers = {{{3,4,16}},{{4,5,20}}};
    const auto r = s.solveExcitedLayerAbsorption(e,q);
    const auto reference = s.solveSourceObservables(e.sources,{},q);
    REQUIRE(r.size() == 2);
    for (std::size_t i=0; i<2; ++i) {
        REQUIRE(std::abs(r[i].sourceWork) < 1e-12);
        REQUIRE(std::abs(r[i].integrationResidual) < 2e-11);
        REQUIRE(r[i].absorbed == Catch::Approx(reference.layers[i].absorbed).margin(2e-11));
        REQUIRE(r[i].xUm.size() == static_cast<std::size_t>(q.layers[i].orders[0]));
    }
    REQUIRE(r[1].topFlux-r[0].bottomFlux == Catch::Approx(reference.suppliedPower).margin(2e-11));
}

TEST_CASE("adaptive coherent quadrature resolves lossless lateral power", "[excitation][power]") {
    auto solver = vacuum();
    solver.setPeriod({1.2,.9});
    FieldExcitation excitation;
    excitation.waves = {{.2,.1,0,1,.3,false},{-.15,.06,.3,iu,.2,false}};
    AbsorptionOptions options;
    options.quadrature.orders = {1,1,2};
    const auto coarse = solver.solveExcitedLayerAbsorption(excitation, options).front();
    options.maxRefinements = 1;
    options.absoluteTolerance = 1e-9;
    options.relativeTolerance = 1e-6;
    const auto limited = solver.solveExcitedLayerAbsorption(excitation, options).front();
    REQUIRE_FALSE(limited.quadratureConverged);
    REQUIRE(limited.volumeIntegral == 0);
    REQUIRE(limited.quadratureError > 1e-6);
    options.quadrature.orders = {3,3,3};
    options.maxRefinements = 5;
    const auto refined = solver.solveExcitedLayerAbsorption(excitation, options).front();
    options.maxRefinements = 0;
    options.quadrature.orders = {18,18,20};
    const auto reference = solver.solveExcitedLayerAbsorption(excitation, options).front();
    REQUIRE(refined.quadratureConverged);
    REQUIRE(std::abs(refined.absorbed) < 1e-8);
    REQUIRE(refined.lateralOutgoing == Catch::Approx(reference.lateralOutgoing).margin(1e-8));
    REQUIRE(std::abs(coarse.absorbed) > std::abs(refined.absorbed));
}

TEST_CASE("adaptive source loss preserves merged density grids and Bloch power averages", "[excitation][power]") {
    auto solver = vacuum();
    solver.setPeriod({.7,.8});
    solver.clearLayers();
    solver.addUniformLayer(Material::constant("loss",Complex{2,.2}),.6);
    solver.addUniformLayer(Material::vacuum(),.4);
    CurrentSource a, b;
    a.positionUm = {.1,0,.17}; a.electric[0] = 1;
    b.positionUm = {-.1,.03,.43}; b.magnetic[1] = Complex{.1,.2};
    AbsorptionOptions options;
    options.layers = {{{2,2,3}},{{2,2,4}}};
    options.storeDensity = true;
    options.maxRefinements = 4;
    options.absoluteTolerance = 1e-8;
    options.relativeTolerance = 1e-5;
    const auto checkDensity = [](const LayerAbsorption& layer) {
        const auto nx = layer.xUm.size(), ny = layer.yUm.size(), nz = layer.zUm.size();
        REQUIRE(layer.lossDensity.size() == nx*ny*nz);
        REQUIRE(layer.lossByZX.size() == nx*nz);
        REQUIRE(layer.lossByZY.size() == ny*nz);
        Real volume = 0;
        for (std::size_t z=0; z<nz; ++z) for (std::size_t y=0; y<ny; ++y)
            for (std::size_t x=0; x<nx; ++x)
                volume += layer.lossDensity[(z*ny+y)*nx+x] * layer.zWeightsUm[z] *
                          layer.yWeightsUm[y] * layer.xWeightsUm[x] / Real{.56};
        REQUIRE(volume == Catch::Approx(layer.volumeIntegral).margin(1e-11));
    };
    for (const std::array<int,2> points : {std::array<int,2>{0,0}, std::array<int,2>{2,1}}) {
        const auto result = solver.solveSourceObservables({a,b},{},options,false,points);
        REQUIRE(std::abs(result.balanceResidual) < 1e-10);
        REQUIRE(result.layers.front().quadratureConverged);
        REQUIRE(result.layers.front().sourceWork == Catch::Approx(result.suppliedPower/.56).margin(1e-10));
        auto fixed = options;
        fixed.maxRefinements = 0;
        fixed.layers = {{{12,12,24}},{{12,12,24}}};
        const auto reference = solver.solveSourceObservables({a,b},{},fixed,false,points);
        for (std::size_t i=0; i<result.layers.size(); ++i) {
            checkDensity(result.layers[i]);
            REQUIRE(result.layers[i].volumeIntegral ==
                    Catch::Approx(reference.layers[i].volumeIntegral).margin(1e-8));
        }
    }
    FieldExcitation excitation;
    excitation.sources = {a,b};
    excitation.waves = {{.15,.05,0,1,.2,false}};
    const auto mixed = solver.solveExcitedLayerAbsorption(excitation, options);
    for (const auto& layer : mixed) {
        checkDensity(layer);
        REQUIRE(layer.quadratureConverged);
        REQUIRE(std::abs(layer.integrationResidual) < 1e-7);
    }
    // Stopping at the subdivision limit must not manufacture convergence.
    auto capped = options;
    capped.layers.clear();
    capped.quadrature = {{1,1,1},{1,1,4096}};
    const auto exhausted = solver.solveSourceObservables({a},{},capped);
    REQUIRE_FALSE(exhausted.layers[0].quadratureConverged);
    REQUIRE(exhausted.layers[0].quadratureRefinements == 0);
    REQUIRE(std::isnan(exhausted.layers[0].quadratureError));
}

TEST_CASE("point currents obey Fourier area and translation normalization", "[excitation]") {
    auto s=vacuum(); FieldExcitation e; e.periodUm=Vec2{2,3};
    CurrentSource j; j.positionUm={0,0,.4}; j.electric[0]=6; e.sources={j};
    const auto f=s.solveExcitedFieldGrid(point(0,0,.6),e).values;
    REQUIRE(std::abs(f[0]+Real{.5}*std::exp(iu*twoPi/Real{1.37}*Real{.2}))<1e-11);
}

TEST_CASE("general tensor host normal currents satisfy distributional jump equations", "[excitation]") {
    auto s=vacuum(); s.clearLayers();
    Tensor3 eps=Tensor3::diagonal(2.2,1.8,2.5), mu=Tensor3::diagonal(1.2,1.4,1.1);
    eps(0,2)=eps(2,0)=.17; eps(1,2)=eps(2,1)=.11;
    mu(0,2)=mu(2,0)=.07; mu(1,2)=mu(2,1)=-.04;
    s.addUniformLayer(Material::anisotropic("host",eps,mu),1);
    FieldExcitation e; e.sourceBlochReduced={.13,-.07};
    CurrentSource j; j.positionUm={0,0,.4}; j.electric[2]=Complex{.4,.2}; j.magnetic[2]=Complex{-.1,.3};
    e.sources={j};
    const auto above=s.solveExcitedFieldGrid(point(0,0,.4-1e-8),e).values;
    const auto below=s.solveExcitedFieldGrid(point(0,0,.4+1e-8),e).values;
    const Complex jz=j.electric[2]/eps(2,2), mz=j.magnetic[2]/mu(2,2);
    const Real kx=.13*1.37, ky=-.07*1.37;
    const std::array<Complex,4> jump{kx*jz+mu(1,2)*mz,ky*jz-mu(0,2)*mz,
                                    kx*mz-eps(1,2)*jz,ky*mz+eps(0,2)*jz};
    const std::array<int,4> indices{0,1,3,4};
    for (int c=0;c<4;++c) REQUIRE(std::abs(below[indices[c]]-above[indices[c]]-jump[c])<1e-7);
}

TEST_CASE("arbitrary internal Fourier currents preserve analytic profiles and Maxwell jumps", "[excitation]") {
    auto solver=vacuum();solver.setPeriod({2,3});solver.setHarmonicOrders(1,1,LatticeTruncation::Parallelogramic);
    CurrentSource source;source.positionUm={.13,-.17,.4};source.electric={1,Complex{.2,.3},0};
    source.profile=SourceProfile::Gaussian;source.widthsUm={.4,.7};
    FieldExcitation excitation;excitation.sources={source};excitation.sourceBlochReduced={.11,.07};
    const auto request=point(.2,.1,.65);
    const auto expected=solver.solveExcitedFieldGrid(request,excitation).values;
    source.fourierTransform=[](const auto& q) {
        std::vector<Complex> out;
        for (const auto& v:q) out.push_back(std::exp(-pi*pi*(v[0]*v[0]*Real{.16}+v[1]*v[1]*Real{.49})));
        return out;
    };
    excitation.sources={source};
    const auto actual=solver.solveExcitedFieldGrid(request,excitation).values;
    for (std::size_t c=0;c<6;++c) REQUIRE(std::abs(actual[c]-expected[c])<1e-11);
    source.fourierTransform={};source.orders.clear();source.coefficients.clear();
    for (int x=-1;x<=1;++x) for (int y=-1;y<=1;++y) {
        source.orders.push_back({x,y});
        const Real qx=(x+.11)/2,qy=(y+.07)/3;
        const Real envelope=std::exp(-pi*pi*(qx*qx*.16+qy*qy*.49));
        source.coefficients.push_back({envelope,Complex{.2,.3}*envelope,0,0,0,0});
    }
    excitation.sources={source};
    const auto explicitResult=solver.solveExcitedFieldGrid(request,excitation).values;
    for (std::size_t c=0;c<6;++c) REQUIRE(std::abs(explicitResult[c]-expected[c])<1e-11);
    excitation.sources[0].orders.clear();
    REQUIRE_THROWS_AS(solver.solveExcitedFieldGrid(request,excitation),std::invalid_argument);
    excitation.sources[0]=source;
    excitation.sources[0].coefficients.clear();
    REQUIRE_THROWS_AS(solver.solveExcitedFieldGrid(request,excitation),std::invalid_argument);
    excitation.sources[0]=source;
    excitation.sources[0].orders.push_back({0,0});excitation.sources[0].coefficients.push_back({});
    REQUIRE_THROWS(solver.solveExcitedFieldGrid(request,excitation));
    source.orders.clear();source.coefficients.clear();
    source.fourierTransform=[](const auto&) {return std::vector<Complex>{1};};
    excitation.sources={source};REQUIRE_THROWS(solver.solveExcitedFieldGrid(request,excitation));
}

TEST_CASE("source splitting supports a bare interface after finite layers are cleared", "[excitation]") {
    // Preserve allocated storage containing a conductor: reading front/back after
    // clear used to mistake this stale variant for a live exterior layer.
    std::vector<LayerSpec> layers{ConductorLayer{}};
    layers.clear();
    CurrentSource source;
    source.electric[0] = 1;
    REQUIRE(splitLayersAtSources(layers, {source}).empty());
    for (Real depth : {Real{-0.1}, Real{0.1}}) {
        source.positionUm.z = depth;
        REQUIRE_THROWS_AS(splitLayersAtSources(layers, {source}), std::invalid_argument);
    }

    auto solver = vacuum();
    solver.clearLayers();
    source.positionUm.z = 0;
    const auto result = solver.solveSourceObservables({source});
    REQUIRE(result.response(0, 0).real() == Catch::Approx(-0.5));
    REQUIRE(result.suppliedPower == Catch::Approx(0.25));
    REQUIRE(std::abs(result.balanceResidual) < 1e-12);
    REQUIRE(result.layers.empty());
}

TEST_CASE("spectral source work and self response obey independent vacuum sheet formulas", "[excitation]") {
    auto solver=vacuum();solver.setPeriod({2,3});
    CurrentSource a,b;a.positionUm={0,0,.3};a.electric[0]=6;
    b=a;b.positionUm.z=.7;b.electric[0]=Complex{3,2};
    const auto result=solver.solveSourceObservables({a,b},{}, {},true);
    const Real k0=twoPi/1.37,area=6;
    for (std::size_t i=0;i<2;++i) for (std::size_t j=0;j<2;++j) {
        const std::array<CurrentSource,2> sources{a,b};
        const auto expected=-Real{.5}/area*std::conj(sources[i].electric[0])*sources[j].electric[0]*
            std::exp(iu*k0*std::abs(sources[i].positionUm.z-sources[j].positionUm.z));
        REQUIRE(std::abs(result.response(i,j)-expected)<1e-11);
    }
    REQUIRE(std::abs(result.balanceResidual)<1e-11);
    REQUIRE(std::abs(result.absorbed)<1e-11);
    REQUIRE(result.layers.size()==1);
    for (std::size_t i=0;i<2;++i) {
        REQUIRE(std::abs(result.scatteredSelfResponse[i])<1e-11);
        REQUIRE(result.emissionEnhancement[i]==Catch::Approx(1));
    }
    CurrentSource magnetic=a;magnetic.electric={};magnetic.magnetic[1]=6;
    const auto m=solver.solveSourceObservables({magnetic});
    REQUIRE(m.suppliedPower==Catch::Approx(1.5));
    REQUIRE(m.topOutgoing==Catch::Approx(.75));
    REQUIRE(m.bottomOutgoing==Catch::Approx(.75));
    REQUIRE(std::abs(m.balanceResidual)<1e-11);
    std::vector<CurrentSource> many(5,a);
    for (std::size_t i=0;i<many.size();++i) many[i].positionUm.z=.1+.17*i;
    const auto band=solver.solveSourceObservables(many);
    for (std::size_t i=0;i<many.size();++i) for (std::size_t j=0;j<many.size();++j)
        REQUIRE(std::abs(band.response(i,j)+Real{3}*std::exp(iu*k0*std::abs(many[i].positionUm.z-many[j].positionUm.z)))<1e-10);
    REQUIRE(std::abs(band.balanceResidual)<1e-10);
}

TEST_CASE("source absorption excludes source work and returns original layer densities", "[excitation]") {
    auto solver=vacuum();solver.clearLayers();
    solver.addUniformLayer(Material::constant("loss",Complex{2,.2}),.6);
    solver.addUniformLayer(Material::vacuum(),.4);
    CurrentSource a;a.positionUm={0,0,.2};a.electric[0]=1;
    CurrentSource b=a;b.positionUm.z=.45;b.magnetic[1]=Complex{.1,.2};
    AbsorptionOptions options;options.storeDensity=true;
    options.layers={{{2,3,12},{1,1,2}},{{3,2,8},{1,1,1}}};
    const auto r=solver.solveSourceObservables({a,b},{},options);
    REQUIRE(r.layers.size()==2);
    REQUIRE(r.absorbed>0);
    REQUIRE(r.radiativeEfficiency+r.absorbedFraction==Catch::Approx(1).margin(1e-11));
    REQUIRE(r.layers[0].sourceWork==Catch::Approx(r.suppliedPower));
    REQUIRE(std::abs(r.balanceResidual)<1e-11);
    for (const auto& layer:r.layers) {
        REQUIRE(std::abs(layer.integrationResidual)<1e-10);
        Real integral=0;
        for (std::size_t z=0;z<layer.zUm.size();++z)
            for (std::size_t y=0;y<layer.yUm.size();++y)
                for (std::size_t x=0;x<layer.xUm.size();++x)
                    integral+=layer.lossDensity[(z*layer.yUm.size()+y)*layer.xUm.size()+x]*
                        layer.zWeightsUm[z]*layer.yWeightsUm[y]*layer.xWeightsUm[x];
        REQUIRE(integral==Catch::Approx(layer.volumeIntegral).margin(1e-12));
    }
    REQUIRE(r.layers[0].zUm.size()==72);
    REQUIRE(r.layers[1].zUm.size()==8);
    REQUIRE_THROWS(solver.solveSourceObservables({a},{},AbsorptionOptions{{},{{}},false}));
}

TEST_CASE("Bloch integrated source observables average power not coherent field intensity", "[excitation]") {
    auto solver=vacuum();solver.setPeriod({.7,.8});solver.setHarmonicOrders(1,1);
    CurrentSource source;source.positionUm={.1,.03,.4};source.profile=SourceProfile::Gaussian;
    source.widthsUm={.3,.25};source.electric={1,0,Complex{.1,.2}};
    AbsorptionOptions options;options.quadrature.orders={2,2,3};options.storeDensity=true;
    const auto result=solver.solveSourceObservables({source},{},options,true,{2,2});
    Complex response{};Real power=0;
    for (Real x:{-.25,.25}) for (Real y:{-.25,.25}) {
        const auto sample=solver.solveSourceObservables({source},{x,y},options);
        response+=sample.response(0,0)/Real{4};power+=sample.suppliedPower/4;
        REQUIRE(std::abs(sample.balanceResidual)<1e-10);
    }
    REQUIRE(std::abs(result.response(0,0)-response)<1e-10);
    REQUIRE(result.suppliedPower==Catch::Approx(power).margin(1e-11));
    REQUIRE(std::abs(result.balanceResidual)<1e-10);
    REQUIRE(result.emissionEnhancement[0]==Catch::Approx(1));
    REQUIRE_THROWS(solver.solveSourceObservables({source},{},options,false,{2,0}));
}

TEST_CASE("normal Fourier current power matches an oblique vacuum sheet", "[excitation]") {
    auto solver=vacuum();solver.setPeriod({1,1});
    CurrentSource source;source.positionUm={.1,-.2,.4};source.orders={{0,0}};
    source.coefficients={{0,0,Complex{.7,.3},0,0,0}};
    const Real kx=.2*1.37,ky=.1*1.37,kz=std::sqrt(1-kx*kx-ky*ky);
    const auto result=solver.solveSourceObservables({source},{.2,.1},{},true);
    const Real expected=(kx*kx+ky*ky)/(4*kz)*std::norm(source.coefficients[0][2]);
    REQUIRE(result.suppliedPower==Catch::Approx(expected).margin(1e-12));
    REQUIRE(result.topOutgoing==Catch::Approx(expected/2).margin(1e-12));
    REQUIRE(result.bottomOutgoing==Catch::Approx(expected/2).margin(1e-12));
    REQUIRE(std::abs(result.balanceResidual)<1e-12);
}
