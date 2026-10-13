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

TEST_CASE("Cell group velocity matches homogeneous dispersion", "[bands]") {
    using namespace rcwa;
    const Vec2 period{1.2, 1.1};
    for (const Complex epsilon : {Complex{2.25, 0}, Complex{2.25, .08}}) {
        RcwaSolver solver;
        solver.setWavelength(1.37);
        solver.setHarmonicOrders(0, 0);
        solver.addUniformLayer(Material::constant("film", epsilon), .2);
        for (const Vec2 bloch : {Vec2{0, 0}, Vec2{.13, -.07}}) {
            const auto modes = solver.getBlochModes(period, bloch.x, bloch.y, 0, false, true);
            const auto velocity = cellGroupVelocity(solver.state(), period, bloch.x, bloch.y, modes);
            const Real k0 = twoPi / solver.state().wavelengthUm;
            const Complex kx = twoPi * bloch.x / period.x;
            const Complex ky = twoPi * bloch.y / period.y;
            for (std::size_t i = 0; i < modes.effectiveIndices.size(); ++i) {
                CAPTURE(epsilon, bloch.x, bloch.y, i, velocity.status[i]);
                REQUIRE(velocity.derivativeValid[i]);
                const Complex kz = k0 * modes.effectiveIndices[i];
                const std::array<Complex, 3> expected{kx / (epsilon * k0),
                    ky / (epsilon * k0), kz / (epsilon * k0)};
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    REQUIRE(std::abs(velocity.dispersionVelocityOverC(i, axis) - expected[axis]) < 2e-7);
                    if (epsilon.imag() == 0) {
                        REQUIRE(std::abs(velocity.groupVelocityOverC(i, axis) - expected[axis]) < 2e-7);
                    } else {
                        REQUIRE(std::isnan(velocity.groupVelocityOverC(i, axis).real()));
                    }
                }
                REQUIRE(velocity.propagating[i] == (epsilon.imag() == 0));
                REQUIRE(velocity.status[i] == (epsilon.imag() == 0 ? "ok" : "complex_dispersion"));
            }
        }
    }
}

TEST_CASE("Cell group velocity includes electric and magnetic dispersion", "[bands]") {
    using namespace rcwa;
    const Vec2 period{1.2, 1.1};
    const Real wavelength = 1.37, k0 = twoPi / wavelength;
    for (const Real loss : {Real{0}, Real{.04}}) {
        RcwaSolver solver;
        solver.setWavelength(wavelength);
        solver.setHarmonicOrders(0, 0);
        solver.addUniformLayer(Material::dispersive("dispersive film", [=](Real w) {
            const Real ratio = wavelength / w;
            return std::pair{Complex{2 + Real{.4} * ratio * ratio, loss},
                             Complex{1 + Real{.1} * ratio * ratio}};
        }), .2);
        for (const Real decay : {Real{0}, Real{.02}}) {
            const Complex bx{.13, decay}, by{-.07};
            const auto modes = solver.getBlochModes(period, bx, by, 0, false, true);
            const auto velocity = cellGroupVelocity(solver.state(), period, bx, by, modes);
            const Complex epsilon{2.4, loss}, mu{1.1};
            // Differentiate k.k = epsilon(k0) * mu(k0) * k0^2 independently.
            const Complex denominator = k0 * (epsilon * mu + Real{.4} * mu + Real{.1} * epsilon);
            for (std::size_t i = 0; i < modes.effectiveIndices.size(); ++i) {
                CAPTURE(loss, decay, i, velocity.status[i]);
                REQUIRE(velocity.derivativeValid[i]);
                const std::array<Complex, 3> expected{twoPi * bx / period.x / denominator,
                    twoPi * by / period.y / denominator, k0 * modes.effectiveIndices[i] / denominator};
                const bool realVelocity = loss == 0 && decay == 0;
                REQUIRE(velocity.propagating[i] == realVelocity);
                REQUIRE(velocity.status[i] == (realVelocity ? "ok" : "complex_dispersion"));
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    REQUIRE(std::abs(velocity.dispersionVelocityOverC(i, axis) - expected[axis]) < 2e-7);
                    if (realVelocity)
                        REQUIRE(std::abs(velocity.groupVelocityOverC(i, axis) - expected[axis]) < 2e-7);
                    else
                        REQUIRE(std::isnan(velocity.groupVelocityOverC(i, axis).real()));
                }
            }
        }
    }
}

TEST_CASE("Cell group velocity rejects a material table kink", "[bands]") {
    using namespace rcwa;
    RcwaSolver solver;
    solver.setWavelength(1.37);
    solver.setHarmonicOrders(0, 0);
    solver.addUniformLayer(Material::tabulatedIndex("kink", {1, 1.37, 2}, {1.4, 1.5, 2}), .2);
    const auto modes = solver.getBlochModes({1, 1}, .13, -.07, 0, false, true);
    const auto velocity = cellGroupVelocity(solver.state(), {1, 1}, .13, -.07, modes);
    for (std::size_t i = 0; i < modes.effectiveIndices.size(); ++i) {
        REQUIRE_FALSE(velocity.derivativeValid[i]);
        REQUIRE(velocity.status[i] == "derivative_not_converged");
        REQUIRE(std::isnan(velocity.groupVelocityOverC(i, 2).real()));
    }
}

TEST_CASE("Bloch pencil derivatives retain their own cascade policy", "[bands][disk]") {
    using namespace rcwa;
    DiskWorkspace temporary;
    RcwaSolver solver;
    solver.setWavelength(1.37);
    solver.setHarmonicOrders(1, 0);
    GratingLayer layer;
    layer.periodUm = 1;
    layer.fillFactor = .4;
    layer.thicknessUm = .2;
    layer.materialRidge = Material::constant("ridge", 2.25);
    layer.materialGroove = Material::air();
    solver.addGratingLayer(layer);
    ComputationOptions options;
    options.symmetry.automatic = false;
    solver.setComputationOptions(options);
    const auto expected = cellBlochPencil(solver.state(), {1, 1}, .13, -.07);
    options.statistics = std::make_shared<ComputationStatistics>();
    options.scatteringMemory = {4096, 4, temporary.directory()};
    solver.setComputationOptions(options);
    ComputationOptions ambient;
    ambient.statistics = std::make_shared<ComputationStatistics>();
    const ComputationScope outer(ambient);
    const auto actual = cellBlochPencil(solver.state(), {1, 1}, .13, -.07);
    REQUIRE(maxAbs(actual.first - expected.first) < 1e-11);
    REQUIRE(maxAbs(actual.second - expected.second) < 1e-11);
    REQUIRE(options.statistics->diskCascades > 0);
    REQUIRE(ambient.statistics->diskCascades == 0);
    REQUIRE(&computationOptions() == &ambient);
    REQUIRE(std::filesystem::is_empty(temporary.directory()));
    REQUIRE_THROWS(cellBlochPencil(solver.state(), {0, 1}, .13, -.07));
    REQUIRE(&computationOptions() == &ambient);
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
    ResonanceBandOptions options;
    options.storeModes=true;
    options.root.residualTolerance=1e-8;
    auto result=resonanceBands(problem,{{0,0},{.1,0},{.1,.1},{0,0}},3,
                              {{6.3,-1.1},{6.,-1.}},options);
    REQUIRE(result.blochVectors.size()==10);
    REQUIRE(result.vertexIndices==std::vector<std::size_t>{0,3,6,9});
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
    REQUIRE(std::abs(result.distance.back()-twoPi*(.1/1.2+.1/.9+std::hypot(.1/1.2,.1/.9)))<1e-12);
    REQUIRE_THROWS(resonanceBands(problem,{{0,0},{0,0}},3,{{6.3,-1.1}}));
    REQUIRE_THROWS(resonanceBands(problem,{{0,0},{.1,0}},0,{{6.3,-1.1}}));
    // Repeated seeds at a simple root must not manufacture another band.
    const auto duplicate=resonanceBands(problem,{{0,0},{.02,0}},1,
                                        {{6.3,-1.1},{6.3,-1.1}});
    REQUIRE(std::count_if(duplicate.k0.begin(),duplicate.k0.begin()+2,
                         [](Complex k) {return isFinite(k);})==1);
    REQUIRE(std::count(duplicate.status.begin(),duplicate.status.begin()+2,
                       "missing_or_duplicate_root")==1);
    options.root.tolerance=std::numeric_limits<Real>::quiet_NaN();
    REQUIRE_THROWS_AS(resonanceBands(problem,{{0,0},{.1,0}},1,{{6.3,-1.1}},options),std::invalid_argument);
    options.root=RootOptions{};
    options.root.maxIterations=0;
    REQUIRE_THROWS_AS(resonanceBands(problem,{{0,0},{.1,0}},1,{{6.3,-1.1}},options),std::invalid_argument);
    options.root=RootOptions{};
    options.root.bounds=std::array<Real,4>{7,6,-2,0};
    REQUIRE_THROWS_AS(resonanceBands(problem,{{0,0},{.1,0}},1,{{6.3,-1.1}},options),std::invalid_argument);
    // One invalid radiation anchor does not discard the remaining path.
    const Real threshold=6.*1.2/twoPi;
    const auto skipped=resonanceBands(problem,{{0,0},{threshold,0},{0,0}},1,{{6.3,-1.1}});
    REQUIRE(isFinite(skipped.k0.front()));
    REQUIRE_FALSE(isFinite(skipped.k0[1]));
    REQUIRE_FALSE(skipped.resolved[1]);
    REQUIRE(skipped.status[1].find("Rayleigh")!=std::string::npos);
    REQUIRE(std::abs(skipped.k0.back()-expected)<1e-8);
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
    const auto result=resonanceBands(problem,{{0,0},{.1,0}},2,{{6.3,-1.1},{6.3,-1.1}});
    REQUIRE(result.status[0]=="degenerate_subspace");
    REQUIRE(result.status[1]=="degenerate_subspace");
    REQUIRE_FALSE(result.resolved[0]);
    REQUIRE(result.modes.empty());
    // At nonzero k the two independent polarizations split into simple roots.
    REQUIRE(isFinite(result.k0[4]));
    REQUIRE(isFinite(result.k0[5]));
    REQUIRE(std::abs(result.k0[4]-result.k0[5])>1e-5);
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
    const std::vector<Vec2> path{{0,0},{.04,0},{.04,.04},{0,0}};
    const auto result=resonanceBands(problem,path,2,seeds);
    const auto split=resonanceBands(subdivided,path,2,seeds);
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
    const std::vector<Vec2> path{{0,0},{.12,0}};
    const auto reference=resonanceBands(problem,path,6,{{6.3,-1.1},{6.,-1.}});
    ResonanceBandOptions options;
    options.seedPoint=3;options.adaptiveReference=true;options.storeModes=true;
    const std::vector<Complex> seeds{reference.k0[6],reference.k0[7]};
    const auto result=resonanceBands(problem,path,6,seeds,options);
    for (std::size_t i=0;i<reference.k0.size();++i) {
        REQUIRE(reference.resolved[i]);
        REQUIRE(result.resolved[i]);
        REQUIRE(std::abs(reference.k0[i]-result.k0[i])<1e-8);
        REQUIRE(result.modes[i].has_value());
    }
    const auto duplicate=resonanceBands(problem,path,6,{seeds[0],seeds[0]},options);
    for (std::size_t point=0;point<7;++point)
        REQUIRE(std::count_if(duplicate.k0.begin()+2*point,duplicate.k0.begin()+2*point+2,
                             [](Complex k) {return isFinite(k);})==1);
    // A narrow physical search window ends each sweep without inventing roots.
    const Real width=std::abs(reference.k0[12].real()-reference.k0[0].real())/8;
    options.searchRange=std::array<Real,2>{seeds[0].real()-width,seeds[0].real()+width};
    const auto window=resonanceBands(problem,path,6,{seeds[0]},options);
    REQUIRE(window.resolved[3]);
    REQUIRE(window.status.front()=="outside_search_range");
    REQUIRE(window.status.back()=="outside_search_range");
    REQUIRE_FALSE(isFinite(window.k0.front()));
    REQUIRE_FALSE(isFinite(window.k0.back()));
    options.seedPoint=7;
    REQUIRE_THROWS_AS(resonanceBands(problem,path,6,{seeds[0]},options),std::invalid_argument);
    options.seedPoint=3;options.searchRange=std::array<Real,2>{7,6};
    REQUIRE_THROWS_AS(resonanceBands(problem,path,6,{seeds[0]},options),std::invalid_argument);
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
