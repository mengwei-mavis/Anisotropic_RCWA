#include <catch2/catch_test_macros.hpp>
#include "rcwa/bands.hpp"
#include "rcwa/solver.hpp"
#include <algorithm>
#include <limits>

namespace {
rcwa::ModeSolution frame(std::vector<rcwa::Complex> values,rcwa::Matrix vectors) {
    rcwa::ModeSolution s;s.periodZUm=1;s.wavelengthUm=rcwa::twoPi;
    s.effectiveIndices=std::move(values);s.tangentialModes=std::move(vectors);
    s.finite.assign(s.effectiveIndices.size(),true);return s;
}
}
TEST_CASE("Band assignment is globally optimal") {
    rcwa::Matrix cost(3,3,std::vector<rcwa::Complex>{4,1,3,2,0,5,3,2,2});
    const auto assignment=rcwa::minimumCostAssignment(cost);
    REQUIRE(assignment==std::vector<std::size_t>{1,0,2});
}
TEST_CASE("Band tracking transports a rotating degenerate subspace through a crossing") {
    using namespace rcwa;
    const auto a=frame({-.2,.2,1},Matrix::identity(3));
    auto tracked=trackBandFrame(a);
    Matrix rotation=Matrix::identity(3);
    const Real c=std::cos(.71),s=std::sin(.71);
    rotation(0,0)=c;rotation(1,0)=iu*s;rotation(0,1)=iu*s;rotation(1,1)=c;
    auto middle=trackBandFrame(frame({0,0,1},rotation),{},&tracked);
    REQUIRE(middle.clusterSizes[0]==2);
    REQUIRE(middle.clusterSizes[1]==2);
    REQUIRE(middle.resolved[0]);REQUIRE(middle.resolved[1]);
    // Exiting eigenvalues are sorted in the opposite order; the physical
    // basis, not the instantaneous eigenvalue ordering, determines labels.
    Matrix swapped(3,3);swapped(1,0)=1;swapped(0,1)=1;swapped(2,2)=1;
    auto last=trackBandFrame(frame({-.2,.2,1},swapped),{},&middle);
    REQUIRE(std::abs(last.kz[0]-Complex{.2})<1e-13);
    REQUIRE(std::abs(last.kz[1]+Complex{.2})<1e-13);
    REQUIRE(last.modeIndices[0]==1);REQUIRE(last.modeIndices[1]==0);
    REQUIRE(last.resolved[0]);REQUIRE(last.resolved[1]);
}
TEST_CASE("Band tracking follows resolved avoided crossings and flags undersampling") {
    using namespace rcwa;
    BandFrame previous;
    for(int step=0;step<=20;++step) {
        const Real angle=Real(step)*pi/40;
        Matrix v(2,2);v(0,0)=std::cos(angle);v(1,0)=std::sin(angle);
        v(0,1)=-std::sin(angle);v(1,1)=std::cos(angle);
        auto next=trackBandFrame(frame({-.1,.1},v),{},step?&previous:nullptr);
        REQUIRE(next.resolved[0]);REQUIRE(next.resolved[1]);
        REQUIRE(next.modeIndices[0]==0);
        previous=std::move(next);
    }
    auto first=trackBandFrame(frame({-.1,.1},Matrix::identity(2)));
    Matrix ambiguous(2,2);const Real q=1/std::sqrt(Real{2});
    ambiguous(0,0)=q;ambiguous(1,0)=q;ambiguous(0,1)=-q;ambiguous(1,1)=q;
    const auto next=trackBandFrame(frame({-.1,.1},ambiguous),{},&first);
    REQUIRE_FALSE(next.resolved[0]);REQUIRE_FALSE(next.resolved[1]);
    const auto later=trackBandFrame(frame({-.1,.1},ambiguous),{},&next);
    // Good local overlap cannot restore a label lost at an earlier sample.
    REQUIRE_FALSE(later.resolved[0]);REQUIRE_FALSE(later.resolved[1]);
}
TEST_CASE("Band tracking unwraps physical kz and rejects defective subspaces") {
    using namespace rcwa;
    auto first=trackBandFrame(frame({3.0},Matrix::identity(1)));
    const auto next=trackBandFrame(frame({-3.0},Matrix::identity(1)),{},&first);
    REQUIRE(std::abs(next.kz[0]-Complex{twoPi-3})<1e-13);
    Matrix defective(2,2);defective(0,0)=1;defective(0,1)=1;defective(1,1)=1e-12;
    const auto bad=trackBandFrame(frame({.2,.2},defective));
    REQUIRE_FALSE(bad.resolved[0]);REQUIRE_FALSE(bad.resolved[1]);
}

TEST_CASE("Guided poles near the air light line refine their derivative stencil", "[bands][resonance]") {
    using namespace rcwa;
    const auto basis=makeHarmonicBasisOrders(0,0,LatticeTruncation::Parallelogramic);
    const Real k0=4,x=4.0001;
    const Real beta=std::sqrt(4*k0*k0-x*x),alpha=std::sqrt(x*x-k0*k0);
    // Independent even-TE slab dispersion: beta*tan(beta*h/2)=alpha.
    const Real height=2*std::atan(alpha/beta)/beta;
    const auto one=[](Complex) {return Complex{1};};
    SECTION("analytic pole closer to cutoff than the initial stencil") {
        const auto layer=[=](Complex) {
            return tensorMatricesForLayer(UniformLayer{Material::anisotropic("TE film",
                Tensor3::diagonal(1.,4.,1.)),height},basis,1.);
        };
        ResonanceProblem problem({layer},{height},basis.orders,{1,1},k0,
                                 {one,one},{one,one},{x/twoPi,0});
        const auto mode=problem.solve({k0,-1e-8});
        REQUIRE(std::abs(mode.k0-k0)<1e-9);
        REQUIRE(mode.residual<1e-9);
    }
    SECTION("refinement still rejects a nonanalytic constitutive callback") {
        const auto layer=[=](Complex k) {
            const Complex eps=4+Real{.2}*(k.real()-twoPi);
            return tensorMatricesForLayer(UniformLayer{Material::anisotropic("film",
                Tensor3::diagonal(eps,4.41,4.)),.5},basis,1.);
        };
        ResonanceProblem problem({layer},{.5},basis.orders,{1,1},6.,{one,one},{one,one});
        REQUIRE_THROWS_AS(problem.solve(twoPi-iu*std::log(Real{3})),std::invalid_argument);
    }
}

TEST_CASE("Slab phase enumeration includes zero order, handles cutoff and uses physical distances", "[bands]") {
    using namespace rcwa;
    const Real height=pi/(2*std::sqrt(Real{15}));
    const Vec2 period{twoPi/10,twoPi/5};
    const std::vector<std::vector<Real>> path{{0,0},{.5,0},{.5,.5}};
    const auto slab=guidedSlabBands(period,height,2,1,1,path,1,0,Polarization::TE);
    const auto& te=slab.spectra.at(0);
    REQUIRE(te.indices.size()==2);
    REQUIRE(te.indices[0]==std::array<int,3>{0,0,0});
    REQUIRE(te.indices[1]==std::array<int,3>{0,0,1});
    REQUIRE(std::isnan(te.k0[0]));
    REQUIRE(std::isnan(te.k0[1]));
    REQUIRE(std::abs(te.k0[2]-std::sqrt(Real{10}))<1e-12);
    REQUIRE(te.k0[3]>te.k0[2]);
    REQUIRE(te.k0[3]<5);
    REQUIRE(std::abs(slab.path.distance.back()-7.5)<1e-12);
    const auto both=guidedSlabBands(period,2,2,1.5,1,path,3,1,Polarization::Both);
    REQUIRE(both.spectra.size()==2);
    for (auto pol:{Polarization::TE,Polarization::TM}) {
        const auto& a=both.spectra.at(pol==Polarization::TE?0:1);
        const auto single=guidedSlabBands(period,2,2,1,1.5,path,3,1,pol);
        const auto& b=single.spectra.at(0);
        REQUIRE(both.harmonics.size()==9);
        REQUIRE(a.polarization==pol);
        REQUIRE(a.k0.size()==b.k0.size());
        REQUIRE(a.indices==b.indices);
        REQUIRE(a.indices.size()>9);
        for (std::size_t i=0;i<a.k0.size();++i) {
            const Real k=a.k0[i];
            if (std::isnan(k)) { REQUIRE(std::isnan(b.k0[i]));continue; }
            REQUIRE(std::abs(k-b.k0[i])<1e-11);
            const auto j=i/a.indices.size();
            const auto [m,n,order]=a.indices[i%a.indices.size()];
            const Real beta=std::hypot(10*(m+both.path.points[2*j]),5*(n+both.path.points[2*j+1]));
            REQUIRE(k>beta/2);
            REQUIRE(k<beta/1.5);
            const Real q=std::sqrt(4*k*k-beta*beta);
            const Real u=std::sqrt(beta*beta-k*k)*(pol==Polarization::TE?1:4);
            const Real v=std::sqrt(beta*beta-2.25*k*k)*(pol==Polarization::TE?1:4/2.25);
            REQUIRE(std::abs((u+v)*q*std::cos(2*q)+(u*v-q*q)*std::sin(2*q))<1e-8);
        }
        REQUIRE(guidedSlabBands(period,height,1.5,1.5,1,path,1,1,pol).spectra.at(0).indices.empty());
    }
    const auto cutoff=guidedSlabBands(period,pi/(5*std::sqrt(Real{3})),2,1,1,
                                      {{0,0},{.5,0}},1,0,Polarization::TE);
    REQUIRE(cutoff.spectra.at(0).indices.size()==1);
}

TEST_CASE("Lossless, weakly absorbing and unresolved guided poles have distinct Q diagnostics", "[bands]") {
    using namespace rcwa;
    const Real height=pi/(2*std::sqrt(Real{15}));
    const auto one=[](Complex) {return Complex{1};};
    const auto solve=[&](Real loss,int segments,int order) {
        const auto basis=makeHarmonicBasisOrders(order,0,LatticeTruncation::Parallelogramic);
        const auto layer=[=](Complex) {
            return tensorMatricesForLayer(UniformLayer{Material::constant("core",{4,loss}),height},basis,1.);
        };
        ResonanceProblem p({layer},{height},basis.orders,{twoPi/50,1},3.2,
                           {one,one},{one,one},{.1,0},{segments});
        return p.solve({3.16,-.001});
    };
    for (int segments:{1,2,5}) {
        // The +/-2 harmonics grow by exp(42) in an unbalanced transfer.
        const auto mode=solve(0,segments,2);
        REQUIRE(std::abs(mode.k0-std::sqrt(Real{10}))<1e-11);
        REQUIRE(mode.qualityStatus=="guided");
        REQUIRE(std::isinf(mode.qualityFactor));
        const auto f=mode.fields({{0,0,0},{0,0,height/2},{0,0,height}});
        REQUIRE(std::abs(f(1,1)/f(0,1)-std::sqrt(Real{2}))<1e-10);
        REQUIRE(std::abs(f(2,1)/f(0,1)-Real{1})<1e-10);
    }
    const auto lossy=solve(1e-10,1,0);
    REQUIRE(lossy.qualityStatus=="finite");
    REQUIRE(lossy.qualityFactor>1e10);
    REQUIRE(lossy.k0Error<-lossy.k0.imag());
    REQUIRE(std::abs(lossy.qualityFactor/solve(1e-8,2,0).qualityFactor-100)<.01);
    const auto tiny=solve(1e-16,1,0);
    REQUIRE(tiny.qualityStatus=="unresolved_decay");
    REQUIRE(std::isnan(tiny.qualityFactor));
}

TEST_CASE("Close independent polarization poles remain distinct", "[bands]") {
    using namespace rcwa;
    const auto basis=makeHarmonicBasisOrders(0,0,LatticeTruncation::Parallelogramic);
    const Real n=2+1e-8;
    const auto layer=[=](Complex) {
        return tensorMatricesForLayer(UniformLayer{Material::anisotropic("film",
            Tensor3::diagonal(4.,n*n,4.)),.5},basis,1.);
    };
    const auto one=[](Complex) {return Complex{1};};
    ResonanceProblem problem({layer},{.5},basis.orders,{1,1},6,{one,one},{one,one});
    const std::vector<Complex> poles{twoPi-iu*std::log(Real{3}),
        (twoPi-iu*std::log((n+1)/(n-1)))*Real{2}/n};
    const auto result=metasurfaceBands(problem,{{0,0},{.00001,0}},1,{5,7},2,{.seeds=poles});
    for (std::size_t i=0;i<2;++i) {
        REQUIRE(result.resolved[i]);
        REQUIRE(result.qualityStatus[i]=="finite");
        REQUIRE(std::abs(result.k0[i]-poles[i])<1e-12);
        REQUIRE(std::abs(result.qualityFactors[i]-qualityFactor(poles[i]))<1e-12);
    }
}

TEST_CASE("Contour discovery resolves repeated film poles without seeds", "[bands][resonance]") {
    using namespace rcwa;
    const auto basis=makeHarmonicBasisOrders(0,0,LatticeTruncation::Parallelogramic);
    const auto layer=[basis](Complex) {
        return tensorMatricesForLayer(UniformLayer{Material::constant("film",4.),.5},basis,1.);
    };
    const auto one=[](Complex) {return Complex{1};};
    ResonanceProblem problem({layer},{.5},basis.orders,{1,1},6.,{one,one},{one,one});
    const auto wide=problem.search({0,0},{2.5,25},3.5);
    REQUIRE(wide.status=="stable");
    REQUIRE(wide.modes.size()==14);
    REQUIRE(wide.candidates==14);
    for (std::size_t i=0;i<14;++i) {
        const Complex pole=Real(1+i/2)*pi-iu*std::log(Real{3});
        REQUIRE(std::abs(wide.modes[i].k0-pole)<1e-9);
        REQUIRE(wide.modes[i].multiplicity==2);
        REQUIRE(std::abs(wide.modes[i].qualityFactor-qualityFactor(pole))<1e-9);
    }
    const auto empty=metasurfaceBands(problem,{{0,0},{.01,0}},1,{5,7},.5);
    REQUIRE(empty.bandCount==0);
    REQUIRE(empty.k0.empty());
    REQUIRE(empty.rootCounts==std::vector<std::size_t>{0,0});
    const auto split=metasurfaceBands(problem,{{0,0},{.01,0}},1,{5,7},1.5);
    REQUIRE(split.bandCount==2);
    REQUIRE(split.status.front()=="degenerate_subspace");
    REQUIRE(split.resolved[2]);
    REQUIRE(split.resolved[3]);
    REQUIRE_THROWS_AS(problem.search({0,0},{5,4},1),std::invalid_argument);
    REQUIRE_THROWS_AS(problem.search({0,0},{4,5},0),std::invalid_argument);
    REQUIRE_THROWS_AS(problem.search({0,0},{4,5},1,0),std::invalid_argument);
}

TEST_CASE("Square-hole slab BIC opens into symmetric TE radiation", "[bands][resonance]") {
    using namespace rcwa;
    const auto basis=makeHarmonicBasisOrders(2,2,LatticeTruncation::Parallelogramic);
    PatternedLayer2D slab;
    slab.periodXUm=slab.periodYUm=1;
    slab.thicknessUm=.35;
    slab.background=Material::constant("core",4.);
    slab.regions.push_back(PatternRegion::rectangle(Material::air(),{0,0},0,{.16,.16}));
    const auto tensors=tensorMatricesForLayer(slab,basis,1.);
    const auto one=[](Complex) {return Complex{1};};
    ResonanceProblem problem({[tensors](Complex){return tensors;}},{.35},basis.orders,
        {1,1},4.,{one,one},{one,one});
    const auto bands=metasurfaceBands(problem,{{0,0},{.004,0}},2,{3.9,4.05},1.,
                                      {.storeModes=true,.seeds={{3.98,-1e-5}}});
    const auto automatic=metasurfaceBands(problem,{{0,0},{.004,0}},2,{3.9,4.05},1.,{.storeModes=true});
    REQUIRE(automatic.bandCount==2);
    REQUIRE(automatic.rootCounts==std::vector<std::size_t>{2,2,2});
    REQUIRE(automatic.searchStatus==std::vector<std::string>{"stable","stable","stable"});
    const auto grazing=problem.search({Real{5}/24,0},{4.96,5.02},.1);
    REQUIRE(grazing.status=="stable");
    REQUIRE(grazing.candidates==1);
    REQUIRE(grazing.modes.size()==1);
    REQUIRE(grazing.modes.front().k0.real()>twoPi*Real{19}/24);
    REQUIRE(grazing.modes.front().k0.imag()<0);
    for (std::size_t j=0;j<3;++j) {
        REQUIRE(automatic.modes[2*j].has_value());
        REQUIRE(std::abs(automatic.k0[2*j]-bands.k0[j])<1e-10);
        REQUIRE(automatic.qualityStatus[2*j]==bands.qualityStatus[j]);
    }
    REQUIRE(bands.qualityStatus==std::vector<std::string>{"bic_candidate","finite","finite"});
    REQUIRE(std::isinf(bands.qualityFactors[0]));
    REQUIRE(std::abs(bands.qualityFactors[1]/bands.qualityFactors[2]-4)<.2);
    for (std::size_t i=0;i<3;++i) {
        REQUIRE(bands.resolved[i]);
        const auto channels=bands.modes[i]->radiationChannels();
        REQUIRE(channels.size()==2);
        REQUIRE(channels[0].top);
        REQUIRE_FALSE(channels[1].top);
        for (const auto& channel:channels) {
            REQUIRE(channel.order.m==0);
            REQUIRE(channel.order.n==0);
            if (!i) REQUIRE(channel.relativeAmplitude<1e-12);
            else {
                REQUIRE(channel.teFlux>0);
                REQUIRE(std::abs(channel.tmFlux)<1e-12*channel.teFlux);
            }
        }
        if (i) REQUIRE(std::abs(channels[0].teFlux/channels[1].teFlux-1)<1e-8);
    }
}

TEST_CASE("Open slab resonance bands recover analytic poles and preserve the finite geometry", "[bands]") {
    using namespace rcwa;
    const auto basis=makeHarmonicBasisOrders(0,0,LatticeTruncation::Parallelogramic);
    const auto layer=[basis](Complex) {
        return tensorMatricesForLayer(UniformLayer{Material::anisotropic("film",
            Tensor3::diagonal(4.,4.41,4.)),.5},basis,1.);
    };
    const auto one=[](Complex) {return Complex{1};};
    ResonanceProblem problem({layer},{.5},{{0,0}},{1.2,.9},6.,{one,one},{one,one});
    const Complex expected=twoPi-iu*std::log(Real{3});
    REQUIRE(std::abs(problem.solve({6.3,-1.1}).k0-expected)<1e-8);
    MetasurfaceOptions options{.storeModes=true,.seeds={{6.3,-1.1},{6.,-1.}}};
    auto result=metasurfaceBands(problem,{{0,0},{.1,0},{.1,.1},{0,0}},3,{5,7},2,options);
    REQUIRE(result.path.dimension==2);
    REQUIRE(result.path.points.size()==20);
    REQUIRE(result.path.vertexIndices==std::vector<std::size_t>{0,3,6,9});
    REQUIRE(result.bandCount==2);
    REQUIRE(std::abs(result.k0[0]-expected)<1e-8);
    REQUIRE(std::abs(result.k0[18]-expected)<1e-8);
    const Complex other=twoPi/Real{1.05}-iu*std::log(Real{3.1}/Real{1.1})/Real{1.05};
    REQUIRE(std::abs(result.k0[1]-other)<1e-8);
    for (std::size_t i=0;i<result.k0.size();++i) {
        REQUIRE(isFinite(result.k0[i]));
        REQUIRE(result.residuals[i]<1e-8);
        REQUIRE(result.qualityFactors[i]>0);
        REQUIRE(result.resolved[i]);
        REQUIRE(result.modes[i].has_value());
        REQUIRE(result.modes[i]->fields({{0,0,.25}}).cols()==6);
    }
    REQUIRE(std::abs(result.path.distance.back()-twoPi*(.1/1.2+.1/.9+std::hypot(.1/1.2,.1/.9)))<1e-12);
    REQUIRE_THROWS(metasurfaceBands(problem,{{0,0},{0,0}},3,{5,7},2));
    REQUIRE_THROWS(metasurfaceBands(problem,{{0,0},{.1,0}},0,{5,7},2));
    options.seeds={{6.3,-1.1},{6.3,-1.1}};
    const auto duplicate=metasurfaceBands(problem,{{0,0},{.02,0}},1,{5,7},2,options);
    REQUIRE(std::count_if(duplicate.k0.begin(),duplicate.k0.begin()+2,
                         [](Complex k) {return isFinite(k);})==1);
    REQUIRE(std::count(duplicate.status.begin(),duplicate.status.begin()+2,
                       "not_present")==1);
    const std::vector<std::vector<Real>> path{{0,0},{.1,0}};
    REQUIRE_THROWS_AS(metasurfaceBands(problem,path,1,{5,7},1,options),std::invalid_argument);
    REQUIRE_THROWS_AS(metasurfaceBands(problem,path,1,{5,6},2,options),std::invalid_argument);
    REQUIRE_THROWS_AS(metasurfaceBands(problem,path,1,{5,7},2,{.seedPoint=1}),std::invalid_argument);
    options.minimumOverlap=std::numeric_limits<Real>::quiet_NaN();
    REQUIRE_THROWS_AS(metasurfaceBands(problem,path,1,{5,7},2,options),std::invalid_argument);
}

TEST_CASE("Open slab bands expose semisimple degeneracy and do not duplicate simple roots", "[bands]") {
    using namespace rcwa;
    const auto basis=makeHarmonicBasisOrders(0,0,LatticeTruncation::Parallelogramic);
    const auto layer=[basis](Complex) {
        return tensorMatricesForLayer(UniformLayer{Material::constant("film",4.),.5},basis,1.);
    };
    const auto one=[](Complex) {return Complex{1};};
    ResonanceProblem problem({layer},{.5},{{0,0}},{1,1},6.,{one,one},{one,one});
    const auto modes=problem.solveModes({6.3,-1.1});
    REQUIRE(modes.size()==2);
    for (const auto& mode:modes) {
        REQUIRE(mode.multiplicity==2);
        REQUIRE(std::abs(mode.k0-(twoPi-iu*std::log(Real{3})))<1e-8);
        REQUIRE_THROWS(mode.normalization());
    }
    const auto result=metasurfaceBands(problem,{{0,0},{.1,0}},2,{5,7},2,
                                       {.seeds={{6.3,-1.1},{6.3,-1.1}}});
    REQUIRE(result.status[0]=="degenerate_subspace");
    REQUIRE(result.status[1]=="degenerate_subspace");
    REQUIRE_FALSE(result.resolved[0]);
    REQUIRE(result.modes.empty());
    // At nonzero k the two independent polarizations split into simple roots.
    REQUIRE(isFinite(result.k0[4]));
    REQUIRE(isFinite(result.k0[5]));
    REQUIRE(std::abs(result.k0[4]-result.k0[5])>1e-5);
    // Along the diagonal the split modes project equally onto the two
    // Cartesian polarizations at Gamma. Both poles must continue past it.
    const auto diagonal=metasurfaceBands(problem,{{0,0},{.1,.1}},4,{5,7},2,
        {.minimumOverlap=.25,.seeds={{6.3,-1.1},{6.3,-1.1}}});
    for (std::size_t i=1;i<5;++i) {
        REQUIRE(diagonal.rootCounts[i]==2);
        REQUIRE(std::abs(diagonal.k0[2*i]-diagonal.k0[2*i+1])>1e-6);
    }
}

TEST_CASE("Patterned open slab bands close the path and preserve poles under subdivision", "[bands]") {
    using namespace rcwa;
    const auto basis=makeHarmonicBasisOrders(1,1,LatticeTruncation::Parallelogramic);
    PatternedLayer2D slab;
    slab.periodXUm=.6;slab.periodYUm=.7;slab.thicknessUm=.5;
    slab.background=Material::anisotropic("film",Tensor3::diagonal(4.,4.41,4.));
    slab.regions.push_back(PatternRegion::rectangle(Material::air(),{.04,-.03},0,{.04,.06}));
    const auto tensors=tensorMatricesForLayer(slab,basis,1.);
    const auto layer=[tensors](Complex) {return tensors;};
    const auto one=[](Complex) {return Complex{1};};
    ResonanceProblem problem({layer},{.5},basis.orders,{.6,.7},6.,{one,one},{one,one});
    ResonanceProblem subdivided({layer},{.5},basis.orders,{.6,.7},6.,{one,one},{one,one},{},{2});
    const std::vector<Complex> seeds{{6.3,-1.1},{6.,-1.}};
    const std::vector<std::vector<Real>> path{{0,0},{.04,0},{.04,.04},{0,0}};
    const auto result=metasurfaceBands(problem,path,2,{5,7},2,{.seeds=seeds});
    const auto split=metasurfaceBands(subdivided,path,2,{5,7},2,{.seeds=seeds});
    REQUIRE(result.k0.size()==14);
    for (std::size_t i=0;i<result.k0.size();++i) {
        REQUIRE(result.resolved[i]);
        REQUIRE(split.resolved[i]);
        REQUIRE(result.residuals[i]<1e-8);
        REQUIRE(std::abs(result.k0[i]-split.k0[i])<1e-8);
    }
    for (std::size_t band=0;band<2;++band)
        REQUIRE(std::abs(result.k0[band]-result.k0[12+band])<1e-8);
}

TEST_CASE("Interior resonance seeds trace both path directions with local radiation anchors", "[bands]") {
    using namespace rcwa;
    const auto basis=makeHarmonicBasisOrders(0,0,LatticeTruncation::Parallelogramic);
    const auto layer=[basis](Complex) {
        return tensorMatricesForLayer(UniformLayer{Material::anisotropic("film",
            Tensor3::diagonal(4.,4.41,4.)),.5},basis,1.);
    };
    const auto one=[](Complex) {return Complex{1};};
    ResonanceProblem problem({layer},{.5},basis.orders,{1,1},6.,{one,one},{one,one});
    const std::vector<std::vector<Real>> path{{0,0},{.12,0}};
    const auto reference=metasurfaceBands(problem,path,6,{5,7},2,{.seeds={{6.3,-1.1},{6.,-1.}}});
    const auto seed=reference.k0[6];
    MetasurfaceOptions options{.storeModes=true,.seeds={seed,reference.k0[7]},.seedPoint=3};
    const auto result=metasurfaceBands(problem,path,6,{5,7},2,options);
    for (std::size_t i=0;i<reference.k0.size();++i) {
        REQUIRE(reference.resolved[i]);
        REQUIRE(result.resolved[i]);
        REQUIRE(std::abs(reference.k0[i]-result.k0[i])<1e-8);
        REQUIRE(result.modes[i].has_value());
    }
    options.seeds={seed,seed};
    const auto duplicate=metasurfaceBands(problem,path,6,{5,7},2,options);
    for (std::size_t point=0;point<7;++point)
        REQUIRE(std::count_if(duplicate.k0.begin()+2*point,duplicate.k0.begin()+2*point+2,
                             [](Complex k) {return isFinite(k);})==1);
    // A narrow physical search window ends each sweep without inventing roots.
    const Real width=std::abs(reference.k0[12].real()-reference.k0[0].real())/8;
    options.seeds={seed};
    const auto window=metasurfaceBands(problem,path,6,{seed.real()-width,seed.real()+width},2,options);
    REQUIRE(window.resolved[3]);
    REQUIRE(window.status.front()=="not_present");
    REQUIRE(window.status.back()=="not_present");
    REQUIRE_FALSE(isFinite(window.k0.front()));
    REQUIRE_FALSE(isFinite(window.k0.back()));
    options.seedPoint=7;
    REQUIRE_THROWS_AS(metasurfaceBands(problem,path,6,{5,7},2,options),std::invalid_argument);
    options.seedPoint=3;
    REQUIRE_THROWS_AS(metasurfaceBands(problem,path,6,{7,6},2,options),std::invalid_argument);
}

TEST_CASE("Band paths share physical reciprocal metrics in one to three dimensions", "[bands][pwem]") {
    using namespace rcwa;
    const auto path=reciprocalPath({{0,0},{.5,0},{.5,.5}},2,{{2,0},{1,3}});
    REQUIRE(path.dimension==2);
    REQUIRE(path.points==std::vector<Real>{0,0,.25,0,.5,0,.5,.25,.5,.5});
    REQUIRE(path.vertexIndices==std::vector<std::size_t>{0,2,4});
    const std::vector<Real> expected{0,.5,1,1+std::sqrt(Real{10})/4,1+std::sqrt(Real{10})/2};
    for (std::size_t i=0;i<expected.size();++i)
        REQUIRE(std::abs(path.distance[i]-expected[i])<1e-12);
    const auto line=reciprocalPath({{.5},{-.5}},2,{{4}});
    REQUIRE(line.points==std::vector<Real>{.5,0,-.5});
    REQUIRE(line.distance==std::vector<Real>{0,2,4});
    const auto volume=reciprocalPath({{0,0,0},{1,2,2}},3);
    REQUIRE(volume.dimension==3);
    REQUIRE(volume.distance==std::vector<Real>{0,1,2,3});
    REQUIRE_THROWS_AS(reciprocalPath({{0,0},{0,0}},2),std::invalid_argument);
    REQUIRE_THROWS_AS(reciprocalPath({{0,0},{1}},2),std::invalid_argument);
    REQUIRE_THROWS_AS(reciprocalPath({{0},{1}},0),std::invalid_argument);
    REQUIRE_THROWS_AS(reciprocalPath({{0},{1}},2,{{1,0}}),std::invalid_argument);
    REQUIRE_THROWS_AS(reciprocalPath({{0},{1}},2,{{0}}),std::invalid_argument);
    REQUIRE_THROWS_AS(reciprocalPath({{0},{std::numeric_limits<Real>::quiet_NaN()}},2),std::invalid_argument);
}
