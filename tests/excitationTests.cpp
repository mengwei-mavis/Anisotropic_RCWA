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
