#include <catch2/catch_test_macros.hpp>
#include <fstream>
#include "rcwa/fourier.hpp"
#include "rcwa/field.hpp"
#include "rcwa/excitation.hpp"
#include "rcwa/spectrum.hpp"
#include "rcwa/smatrix.hpp"
#include "rcwa/solver.hpp"
#include "rcwa/engine.hpp"

using namespace rcwa;

TEST_CASE("Batched field responses preserve channels depths and local tensor recovery", "[continuous][field-response]") {
    for (int geometry=0;geometry<3;++geometry)
    for (auto reconstruction:{FieldReconstruction::Fourier,FieldReconstruction::Continuous})
    for (auto order:{LiOrder::YThenX,LiOrder::XThenY}) {
        CAPTURE(geometry,static_cast<int>(reconstruction),static_cast<int>(order));
        RcwaSolver solver;solver.setWavelength(1.37);solver.setPeriod({1.2,1.1});
        solver.setIncidence(13,21);solver.setHarmonicCount(9,LatticeTruncation::Circular);
        solver.setFieldReconstruction(reconstruction);
        FourierConvergenceOptions options;options.liOrder=order;solver.setFourierConvergenceOptions(options);
        Tensor3 epsilon=Tensor3::diagonal({2.5,.12},{2.8,.15},{2.3,.09});
        epsilon(0,1)={.12,.03};epsilon(1,0)={-.04,.02};epsilon(2,0)={.06,-.02};
        const auto material=Material::anisotropic("tensor",epsilon,Tensor3::isotropic({1.1,.01}));
        if (geometry==0) solver.addUniformLayer(material,.31);
        else {
            PatternedLayer2D layer;layer.periodXUm=1.2;layer.periodYUm=1.1;layer.thicknessUm=.31;
            layer.background=Material::constant("background",{1.7,.04});
            layer.regions.push_back(PatternRegion::rectangle(material,{.03,-.04},0,{.23,geometry==1?Real{.6}:Real{.19}}));
            solver.addPatternedLayer2d(layer);
        }
        solver.addUniformLayer(Material::constant("film",{2.1,.08}),.12);
        const auto& state=solver.state();const StackEngine engine(state);
        const auto cache=engine.builder().makePeriodicTensorCache(state.wavelengthUm);
        const auto stack=engine.prepare(state.wavelengthUm,state.thetaDeg,state.phiDeg,&cache);
        const auto n=2*stack.basis.size();Matrix top(n,3),bottom(n,3);
        for (std::size_t i=0;i<n;++i) for (std::size_t col=0;col<3;++col) {
            top(i,col)={Real{.07}*std::sin(Real(i+col+1)),Real{.03}*std::cos(Real(2*i+col))};
            bottom(i,col)={Real{.04}*std::cos(Real(i+col)),Real{.02}*std::sin(Real(i+2*col))};
        }
        const std::vector<Vec3> points{{.1,.03,.17},{-.4,.3,-.05},{.4,-.3,.17},
            {.02,-.01,.37},{-.2,.1,.48},{.1,.03,.17},{.3,.2,0},{.2,.3,.31}};
        const auto batch=samplePreparedFieldResponse(state,stack,cache,points,top,bottom);
        REQUIRE(batch.fields.size()==points.size());
        for (std::size_t p=0;p<points.size();++p) for (std::size_t col=0;col<3;++col) {
            const auto single=samplePreparedFieldResponse(state,stack,cache,{points[p]},
                top.block(0,col,n,1),bottom.block(0,col,n,1));
            constexpr Real tolerance=2e-10;
            REQUIRE(maxAbs(batch.fields[p].block(0,col,6,1)-single.fields[0])<
                tolerance*std::max(Real{1},maxAbs(single.fields[0])));
            REQUIRE(batch.materials[p].first.v==single.materials[0].first.v);
            REQUIRE(batch.materials[p].second.v==single.materials[0].second.v);
        }
        REQUIRE(maxAbs(batch.fields[0]-batch.fields[5])==0);
        REQUIRE(samplePreparedFieldResponse(state,stack,cache,{},top,bottom).fields.empty());
        REQUIRE_THROWS_AS(samplePreparedFieldResponse(state,stack,cache,
            {{0,0,std::numeric_limits<Real>::quiet_NaN()}},top,bottom),std::invalid_argument);
    }
}

TEST_CASE("asymmetric continuous fields match independent V10 complex fields", "[continuous][reticolo]") {
    for (const auto order : {LiOrder::YThenX,LiOrder::XThenY,LiOrder::Auto}) {
        INFO("Li order " << static_cast<int>(order));
        RcwaSolver solver;
        FourierConvergenceOptions options;
        options.liOrder=order;
        solver.setFourierConvergenceOptions(options);
        solver.setWavelength(1.13);
        solver.setIncidence(17,23);
        solver.setHarmonicRanges({-1,3,-2,1});
        solver.setFieldReconstruction(FieldReconstruction::Continuous);
        solver.setSubstrate(Material::constant("bottom",1.3*1.3));
        PatternedLayer2D layer;
        layer.periodXUm=1; layer.periodYUm=1.2; layer.thicknessUm=.27;
        layer.background=Material::air();
        layer.regions.push_back(PatternRegion::rectangle(
            Material::constant("fill",Complex{2,.03}*Complex{2,.03}),{.04,-.03},0,{.23,.27}));
        solver.addPatternedLayer2d(layer);
        FieldPlaneRequest request;
        request.plane=FieldPlane::XY;request.fixedUm=.135;
        request.uMinUm=request.uMaxUm=-.4;request.vMinUm=request.vMaxUm=-.4;
        request.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Ez,
                            FieldComponent::Hx,FieldComponent::Hy,FieldComponent::Hz};
        // Reference values use the V10 champ=1 convention and local z direction.
        const std::array<Complex,6> forward{{
            {-.572664959212439,.146803522457099}, {.811369296379932,-.440341514141343},
            {.0403533715366975,-.107779408361522}, {-.812967295767473,-.0552461292431756},
            {-.43217044900865,.130320962786851}, {.0782931040710804,-.114779511956956}}};
        // V10 res1.li=-1, res1.champ=1, res3([-0.4],[-0.4],...,[0,1]).
        // Convert z-up to local z-down: (Ex,Ey,-Ez,-Hx,-Hy,Hz).
        const std::array<Complex,6> reverse{{
            {-.57655584647872171,.14404297887674589},{.80375400146602083,-.43541785500980706},
            {.040446150566718762,-.10767011666400605},{-.81186041525157027,-.057798001306427205},
            {-.43351563299203172,.13281127784382135},{.074064814246128513,-.12275017156950277}}};
        const std::array<Complex,6> automatic{{
            {-.57091590211481646,.15127116662611528},{.80626647421605124,-.44073142124333209},
            {.040386930198368635,-.10846913866985176},{-.81217084054878264,-.056249025382013651},
            {-.43093449218610136,.13227057503727815},{.078628207614406295,-.1211116475839204}}};
        const auto& expected=order==LiOrder::Auto ? automatic : order==LiOrder::YThenX ? forward : reverse;
        const auto result=solver.solveFieldGrid(request);
        for (std::size_t i=0;i<expected.size();++i)
            REQUIRE(std::abs(result.values[i]-expected[i]) < 2e-10);
        if (order!=LiOrder::YThenX) {
            const auto spectra=solver.solveSpectrumOnlyForPolarizations({Polarization::TE,Polarization::TM});
            const bool automaticOrder=order==LiOrder::Auto;
            REQUIRE(std::abs(spectra[0].rTotal-(automaticOrder ? .039027755248214654 : .038649081873268536))<2e-11);
            REQUIRE(std::abs(spectra[0].tTotal-(automaticOrder ? .93031014014447033 : .93008644114205352))<2e-11);
            REQUIRE(std::abs(spectra[1].rTotal-(automaticOrder ? .041599923353907407 : .0417803255441462))<2e-11);
            REQUIRE(std::abs(spectra[1].tTotal-(automaticOrder ? .93452947964024746 : .93415585598345807))<2e-11);
            const auto prepared=solver.prepareStackSolver().solveFieldGrid({.27},request,planeWavePolarization(Polarization::TE));
            for (std::size_t i=0; i<expected.size(); ++i)
                REQUIRE(std::abs(prepared.values[i]-expected[i])<2e-10);
        }
    }
}

TEST_CASE("diagonal magnetic fields match V10 automatic and component Li orders", "[continuous][reticolo][li]") {
    for (bool mixed : {false,true}) {
        INFO("component orders " << mixed);
        RcwaSolver solver;
        FourierConvergenceOptions options;
        options.liOrder=LiOrder::Auto;
        if (mixed) {
            // V10 [1,-1,1,-1,-1,1,-1,0,1,-1,0,1].
            using enum LiOrder;
            options.liOperatorOrders=LiOperatorOrders{
                YThenX,XThenY,YThenX,XThenY,XThenY,YThenX,XThenY,Auto,YThenX,XThenY,Auto,YThenX};
        }
        solver.setFourierConvergenceOptions(options);
        solver.setWavelength(1.13);
        solver.setIncidence(17,23);
        solver.setHarmonicRanges({-1,3,-2,1});
        solver.setFieldReconstruction(FieldReconstruction::Continuous);
        solver.setSubstrate(Material::constant("bottom",1.3*1.3));
        PatternedLayer2D layer;
        layer.periodXUm=1; layer.periodYUm=1.2; layer.thicknessUm=.27;
        layer.background=Material::air();
        const auto eps=Tensor3::diagonal({4,.1},{3,.07},{2.5,.03});
        const auto mu=Tensor3::diagonal({1.4,.02},{1.3,.01},{1.2,.04});
        layer.regions.push_back(PatternRegion::rectangle(
            Material::anisotropic("fill",eps,mu),{.04,-.03},0,{.23,.27}));
        solver.addPatternedLayer2d(layer);
        FieldPlaneRequest request;
        request.plane=FieldPlane::XY;request.fixedUm=.135;
        request.uMinUm=request.uMaxUm=-.4;request.vMinUm=request.vMaxUm=-.4;
        request.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Ez,
                            FieldComponent::Hx,FieldComponent::Hy,FieldComponent::Hz};
        // MATLAB R2024a, V10 change_index diagonal epsilon/mu, li=0, champ=1.
        // z-up to z-down: (Ex,Ey,-Ez,-Hx,-Hy,Hz).
        const std::array<Complex,6> automatic{{
            {-.55796880979752861,.13801318517238731},{.81790267205295841,-.44522595505945428},
            {-.029545400144618428,-.12822576871906297},{-.90677048119913428,.022902734757123233},
            {-.3777508459711163,.12498523291923846},{.14982297223566038,-.065215986140149507}}};
        const std::array<Complex,6> independent{{
            {-.56193474314625413,.12922854428926805},{.82247784554980319,-.44192104253280973},
            {-.029344713437326524,-.12721452818935042},{-.90743250749581006,.022613245355125156},
            {-.38033492850077322,.12343981655117825},{.14460084802828599,-.058412661102046001}}};
        const auto& expected=mixed ? independent : automatic;
        const auto result=solver.solveFieldGrid(request);
        const auto prepared=solver.prepareStackSolver().solveFieldGrid({.27},request,planeWavePolarization(Polarization::TE));
        for (std::size_t i=0;i<expected.size();++i) {
            REQUIRE(std::abs(result.values[i]-expected[i])<2e-10);
            REQUIRE(std::abs(prepared.values[i]-expected[i])<2e-10);
        }
        const auto spectra=solver.solveSpectrumOnlyForPolarizations({Polarization::TE,Polarization::TM});
        REQUIRE(std::abs(spectra[0].rTotal-(mixed ? .013247734297400527 : .013317947728423707))<2e-11);
        REQUIRE(std::abs(spectra[0].tTotal-(mixed ? .94520012586686508 : .94534744562672968))<2e-11);
        REQUIRE(std::abs(spectra[1].rTotal-(mixed ? .023868744784263575 : .023803618837102119))<2e-11);
        REQUIRE(std::abs(spectra[1].tTotal-(mixed ? .94095540183677295 : .94174859210870165))<2e-11);
        if (mixed) {
            layer.fourierOptions=options;
            const auto tensors=tensorFourierMatricesPatternedLayer2d(
                layer,makeHarmonicBasisRanges({-1,3,-2,1}),1.13);
            // Independent V10 w{9,8,7,6}, MATLAB entries (12,12) and (12,7).
            const std::array<const Matrix*,4> blocks{
                &tensors.liEpsQ[0][0],&tensors.liEpsQ[1][1],&tensors.liMuQ[0][0],&tensors.liMuQ[1][1]};
            const std::array<Complex,4> diagonal{{
                {1.538618034391648,.016055660564903641},{1.3668111112070571,.011746631087318899},
                {1.0804118851504299,.003913130422930667},{1.0603721278101186,.0019611782880910233}}};
            const std::array<Complex,4> offDiagonal{{
                {.36509854331935659,.06893249301080491},{.28409957666937746,.055156534951886514},
                {.055060150791330989,.011488644721814848},{.042639877203447321,.0082194131557521422}}};
            for (std::size_t i=0;i<blocks.size();++i) {
                REQUIRE(std::abs((*blocks[i])(11,11)-diagonal[i])<2e-12);
                REQUIRE(std::abs((*blocks[i])(11,6)-offDiagonal[i])<2e-12);
            }
        }
    }
}

TEST_CASE("modal power flux does not depend on local field reconstruction", "[continuous][power]") {
    RcwaSolver solver;
    solver.setWavelength(.83);solver.setIncidence(17,23);
    solver.setHarmonicOrders(1,1,LatticeTruncation::Parallelogramic);
    auto eps=Tensor3::diagonal(Complex{4,.1},Complex{3,.1},Complex{2.5,.1});
    eps(0,1)=iu*Real{.1};eps(1,0)=-iu*Real{.1};
    PatternedLayer2D layer;
    layer.background=Material::air();layer.thicknessUm=.3;
    layer.regions.push_back(PatternRegion::rectangle(
        Material::anisotropic("fill",eps),{.03,-.02},0,{.225,.275}));
    solver.addPatternedLayer2d(layer);
    const PlaneWaveExcitation excitation{{.8,.2},{.1,.3}};
    const auto expected=solver.solvePowerFlux(0,.13,excitation);
    solver.setFieldReconstruction(FieldReconstruction::Continuous);
    const auto actual=solver.solvePowerFlux(0,.13,excitation);
    REQUIRE(std::abs(actual.net-expected.net) < 1e-12);
    const auto prepared=solver.prepareStackSolver();
    REQUIRE(std::abs(prepared.solvePowerFlux({.3},0,.13,excitation).net-expected.net) < 1e-12);
    REQUIRE(std::isfinite(solver.solvePowerDensity({{0,0,.13}},excitation).front().electricLoss));
    solver.setHarmonicOrders(0,0);
    REQUIRE(std::isfinite(solver.solvePowerDensity({{0,0,.13}},excitation).front().electricLoss));
    solver.setHarmonicOrders(2,2,LatticeTruncation::Circular);
    REQUIRE(std::isfinite(solver.solvePowerDensity({{0,0,.13}},excitation).front().electricLoss));
}

TEST_CASE("ordered tensor reconstruction approaches either lamellar limit without losing coupling", "[continuous][tensor]") {
    auto eps = Tensor3::diagonal(Complex{3,.12},Complex{2.5,.1},Complex{2,.08});
    auto mu = Tensor3::diagonal(Complex{1.3,.03},Complex{1.2,.04},Complex{1.1,.02});
    eps(0,1)={.23,.07}; eps(1,0)={.23,-.07};
    eps(0,2)=eps(2,0)=.21; eps(1,2)=eps(2,1)=-.19;
    mu(0,1)={.08,.02}; mu(1,0)={.08,-.02};
    mu(0,2)=mu(2,0)=-.06; mu(1,2)=mu(2,1)=.05;
    const auto fill = Material::anisotropic("tensor",eps,mu);
    auto perturbed = eps; perturbed(0,0)+=1e-8;
    const auto near = Material::anisotropic("near",perturbed,mu);
    for (int normal : {0,1}) for (const auto order : {LiOrder::YThenX,LiOrder::XThenY}) {
        INFO("normal " << normal << ", Li order " << static_cast<int>(order));
        RcwaSolver solver;
        solver.setWavelength(.83); solver.setIncidence(17,23);
        solver.setHarmonicRanges({-2,3,-1,2});
        solver.setFieldReconstruction(FieldReconstruction::Continuous);
        FourierConvergenceOptions options; options.liOrder=order;
        solver.setFourierConvergenceOptions(options);
        PatternedLayer2D layer; layer.thicknessUm=.3;
        layer.regions.push_back(PatternRegion::rectangle(fill,{0,0},0,
            normal==0 ? Vec2{.23,.5} : Vec2{.5,.23}));
        solver.addPatternedLayer2d(layer);
        FieldPlaneRequest r;
        r.plane=FieldPlane::XY; r.fixedUm=.13;
        r.uMinUm=-.31; r.uMaxUm=.31; r.uPoints=4;
        r.vMinUm=-.29; r.vMaxUm=.29; r.vPoints=4;
        r.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Ez,
                      FieldComponent::Hx,FieldComponent::Hy,FieldComponent::Hz};
        const PlaneWaveExcitation illumination{{.8,.2},{.1,.3}};
        const auto reference=solver.solveFieldGrid(r,illumination);
        layer.regions.push_back(PatternRegion::rectangle(near,{0,0},0,{.12,.12}));
        solver.clearLayers(); solver.addPatternedLayer2d(layer);
        const auto result=solver.solveFieldGrid(r,illumination);
        for (std::size_t i=0;i<result.values.size();++i)
            REQUIRE(std::abs(result.values[i]-reference.values[i])<2e-7);
    }
}

TEST_CASE("two-dimensional coupled continuous fields share reconstruction across all samplers", "[continuous][tensor]") {
    auto eps=Tensor3::diagonal(Complex{3,.12},Complex{2.5,.1},Complex{2,.08});
    auto mu=Tensor3::diagonal(Complex{1.3,.03},Complex{1.2,.04},Complex{1.1,.02});
    eps(0,1)={.23,.07}; eps(1,0)={.23,-.07};
    eps(0,2)=eps(2,0)=.21; eps(1,2)=eps(2,1)=-.19;
    mu(0,1)={.08,.02}; mu(1,0)={.08,-.02};
    mu(0,2)=mu(2,0)=-.06; mu(1,2)=mu(2,1)=.05;
    for (bool circular : {false,true}) for (const auto order : {LiOrder::YThenX,LiOrder::XThenY}) {
        INFO("circular " << circular << ", Li order " << static_cast<int>(order));
        RcwaSolver solver;
        solver.setWavelength(.83); solver.setIncidence(17,23);
        if (circular) solver.setHarmonicOrders(2,2,LatticeTruncation::Circular);
        else solver.setHarmonicRanges({-2,3,-1,2});
        solver.setFieldReconstruction(FieldReconstruction::Continuous);
        FourierConvergenceOptions options; options.liOrder=order;
        solver.setFourierConvergenceOptions(options);
        PatternedLayer2D layer; layer.thicknessUm=.3; layer.fourierOptions=options;
        layer.regions.push_back(PatternRegion::rectangle(Material::anisotropic("fill",eps,mu),
            {.03,-.02},0,{.225,.275}));
        solver.addPatternedLayer2d(layer);
        const int normal=order==LiOrder::YThenX ? 1 : 0;
        const PlaneWaveExcitation illumination{{.8,.2},{.1,.3}};
        FieldPlaneRequest r;
        r.plane=normal==1 ? FieldPlane::YZ : FieldPlane::XZ;
        r.uMinUm=.255-1e-9; r.uMaxUm=.255+1e-9; r.uPoints=2;
        r.vMinUm=r.vMaxUm=.13;
        r.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Ez,
                      FieldComponent::Hx,FieldComponent::Hy,FieldComponent::Hz};
        const auto reference=solver.solveFieldGrid(r,illumination);
        for (int magnetic : {0,1}) {
            const auto& tensor=magnetic ? mu : eps;
            Complex inside{};
            for (int c=0;c<3;++c) inside+=tensor(normal,c)*reference.values[2*(3*magnetic+c)];
            REQUIRE(std::abs(inside-reference.values[2*(3*magnetic+normal)+1])<2e-7);
            for (int c=0;c<3;++c) if (c!=normal)
                REQUIRE(std::abs(reference.values[2*(3*magnetic+c)]-reference.values[2*(3*magnetic+c)+1])<2e-7);
        }
        for (std::size_t c=0;c<6;++c) {
            auto single=r; single.components={r.components[c]};
            const auto result=solver.solveFieldGrid(single,illumination);
            for (std::size_t p=0;p<2;++p) REQUIRE(std::abs(result.values[p]-reference.values[2*c+p])<2e-11);
        }
        AbsorptionOptions quadrature; quadrature.quadrature.orders={12,12,16};
        const auto absorption=solver.solveLayerAbsorption(quadrature,illumination).front();
        REQUIRE(std::abs(absorption.integrationResidual)<2e-10);
        REQUIRE(absorption.volumeIntegral>0);
        const auto base=solver.prepareStackSolver();
        const auto prepared=base.solveFieldGrid({.3},r,illumination);
        for (std::size_t i=0;i<reference.values.size();++i)
            REQUIRE(std::abs(prepared.values[i]-reference.values[i])<2e-11);
        const auto basis=circular ? makeHarmonicBasisOrders(2,2,LatticeTruncation::Circular,1,1)
                                  : makeHarmonicBasisRanges({-2,3,-1,2});
        solver.clearLayers(); solver.addPrecomputedPeriodicLayer2d(precomputePatternedLayer2d(layer,basis,.83));
        const auto precomputed=solver.solveFieldGrid(r,illumination);
        for (std::size_t i=0;i<reference.values.size();++i)
            REQUIRE(std::abs(precomputed.values[i]-reference.values[i])<2e-11);
        const Vec2 shift{.11,-.07};
        const auto moved=base.withProfile({0},{.3},{},{},{shift}).solveFieldGrid({.3},r,illumination);
        layer.regions.clear();
        layer.regions.push_back(PatternRegion::rectangle(Material::anisotropic("fill",eps,mu),
            {.03+shift.x,-.02+shift.y},0,{.225,.275}));
        solver.clearLayers(); solver.addPatternedLayer2d(layer);
        const auto rebuilt=solver.solveFieldGrid(r,illumination);
        for (std::size_t i=0;i<moved.values.size();++i)
            REQUIRE(std::abs(moved.values[i]-rebuilt.values[i])<2e-10);
    }
}

TEST_CASE("coupled 2D local Maxwell residuals decrease under harmonic refinement", "[continuous][tensor]") {
    auto eps=Tensor3::diagonal(Complex{3,.12},Complex{2.5,.1},Complex{2,.08});
    auto mu=Tensor3::diagonal(Complex{1.3,.03},Complex{1.2,.04},Complex{1.1,.02});
    eps(0,1)={.23,.07}; eps(1,0)={.23,-.07};
    eps(0,2)=eps(2,0)=.21; eps(1,2)=eps(2,1)=-.19;
    mu(0,1)={.08,.02}; mu(1,0)={.08,-.02};
    mu(0,2)=mu(2,0)=-.06; mu(1,2)=mu(2,1)=.05;
    for (bool circular : {false,true}) for (const auto order : {LiOrder::YThenX,LiOrder::XThenY}) {
        INFO("circular " << circular << ", Li order " << static_cast<int>(order));
        RcwaSolver solver; solver.setWavelength(.83);
        solver.setFieldReconstruction(FieldReconstruction::Continuous);
        FourierConvergenceOptions options; options.liOrder=order;
        solver.setFourierConvergenceOptions(options);
        PatternedLayer2D layer; layer.thicknessUm=.3;
        layer.regions.push_back(PatternRegion::rectangle(Material::anisotropic("fill",eps,mu),
            {.03,-.02},0,{.225,.275}));
        solver.addPatternedLayer2d(layer);
        FieldExcitation excitation;
        excitation.waves={{std::sin(17*pi/180)*std::cos(23*pi/180),
                           std::sin(17*pi/180)*std::sin(23*pi/180),0,1,.2*iu,false}};
        FieldPlaneRequest r; r.plane=FieldPlane::XZ; r.vPoints=7;
        const Real h=1e-5;
        r.samplePoints={{0,0,.13},{-h,0,.13},{h,0,.13},{0,-h,.13},{0,h,.13},{0,0,.13-h},{0,0,.13+h}};
        r.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Ez,
                      FieldComponent::Hx,FieldComponent::Hy,FieldComponent::Hz};
        std::array<Real,2> coarse{};
        // A circular cutoff retains fewer modes at equal per-axis order.
        for (int n : {1,circular ? 6 : 4}) {
            solver.setHarmonicOrders(n,n,circular ? LatticeTruncation::Circular : LatticeTruncation::Parallelogramic);
            const auto f=solver.solveExcitedFieldGrid(r,excitation).values;
            const auto derivative=[&](int axis,int c) { return (f[7*c+2*axis+2]-f[7*c+2*axis+1])/(2*h); };
            for (int magnetic=0;magnetic<2;++magnetic) {
                const int offset=3*magnetic;
                const std::array<Complex,3> curl{
                    derivative(1,offset+2)-derivative(2,offset+1),
                    derivative(2,offset)-derivative(0,offset+2),
                    derivative(0,offset+1)-derivative(1,offset)};
                Real residual=0, reference=0;
                const auto& tensor=magnetic ? eps : mu;
                for (int a=0;a<3;++a) {
                    Complex rhs{};
                    for (int c=0;c<3;++c) rhs+=tensor(a,c)*f[7*(3-offset+c)];
                    rhs*=(magnetic ? -iu : iu)*twoPi/.83;
                    residual+=std::norm(curl[a]-rhs); reference+=std::norm(rhs);
                }
                const Real relative=std::sqrt(residual/reference);
                if (n==1) coarse[magnetic]=relative;
                else {
                    REQUIRE(relative<.5*coarse[magnetic]);
                    REQUIRE(relative<.06);
                }
            }
        }
    }
}

TEST_CASE("circular tensor mode fields retain complex Bloch phases with cached and direct sampling", "[continuous][tensor][modes]") {
    auto eps=Tensor3::diagonal(Complex{3,.1},Complex{2.7,.08},Complex{2.3,.09});
    eps(0,1)=eps(1,0)=.17; eps(0,2)=eps(2,0)=.13;
    for (const auto order : {LiOrder::YThenX,LiOrder::XThenY}) {
        RcwaSolver solver; solver.setWavelength(.83); solver.setPeriod({1,1.2});
        solver.setHarmonicOrders(2,2,LatticeTruncation::Circular);
        solver.setFieldReconstruction(FieldReconstruction::Continuous);
        FourierConvergenceOptions options; options.liOrder=order;
        solver.setFourierConvergenceOptions(options);
        PatternedLayer2D layer; layer.periodYUm=1.2; layer.thicknessUm=.3;
        layer.regions.push_back(PatternRegion::rectangle(Material::anisotropic("fill",eps),
            {.03,-.02},0,{.225,.275}));
        solver.addPatternedLayer2d(layer);
        const Complex bx{.13,.015}, by{-.07,.009};
        const auto modes=solver.layerEigenmodes(0,{1,1.2},bx,by);
        std::vector<Vec3> points;
        for (int y=0;y<5;++y) for (int x=0;x<4;++x) points.push_back({-.31+.17*x,-.39+.19*y,0});
        const auto cached=modes.fields(0,points);
        const auto periodic=modes.fields(0,points,true);
        for (std::size_t i=0;i<points.size();++i) {
            const auto direct=modes.fields(0,{points[i]});
            for (std::size_t c=0;c<6;++c) REQUIRE(std::abs(cached(i,c)-direct(0,c))<2e-10);
        }
        for (auto& p : points) { p.x+=1; p.y-=1.2; }
        const auto shifted=modes.fields(0,points), shiftedPeriodic=modes.fields(0,points,true);
        const auto phase=std::exp(iu*twoPi*(bx-by));
        for (std::size_t i=0;i<points.size();++i) for (std::size_t c=0;c<6;++c) {
            REQUIRE(std::abs(shifted(i,c)-phase*cached(i,c))<2e-10);
            REQUIRE(std::abs(shiftedPeriodic(i,c)-periodic(i,c))<2e-10);
        }
    }
}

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

TEST_CASE("full tensor lamellar continuous fields preserve Maxwell interface conditions", "[continuous][tensor]") {
    auto eps=Tensor3::diagonal(Complex{4,.12},Complex{3,.1},Complex{2.5,.08});
    auto mu=Tensor3::diagonal(Complex{1.4,.03},Complex{1.3,.04},Complex{1.2,.02});
    eps(0,1)={.23,.07}; eps(1,0)={.23,-.07};
    eps(0,2)=eps(2,0)=.31; eps(1,2)=eps(2,1)=-.19;
    mu(0,1)={.08,.02}; mu(1,0)={.08,-.02};
    mu(0,2)=mu(2,0)=-.06; mu(1,2)=mu(2,1)=.05;
    const auto fill=Material::anisotropic("tensor",eps,mu);
    const PlaneWaveExcitation excitation{{.8,.2},{.1,.3}};
    for (int normal : {0,1}) {
        INFO("normal axis " << normal);
        RcwaSolver solver;
        solver.setWavelength(.83); solver.setIncidence(17,23);
        solver.setHarmonicRanges({-2,3,-1,2});
        solver.setFieldReconstruction(FieldReconstruction::Continuous);
        PatternedLayer2D layer;
        layer.background=Material::air(); layer.thicknessUm=.3;
        layer.regions.push_back(PatternRegion::rectangle(fill,{0,0},0,
            normal==0 ? Vec2{.23,.5} : Vec2{.5,.23}));
        solver.addPatternedLayer2d(layer);
        FieldPlaneRequest request;
        request.plane=normal==0 ? FieldPlane::XZ : FieldPlane::YZ;
        request.uMinUm=.23-1e-9; request.uMaxUm=.23+1e-9; request.uPoints=2;
        request.vMinUm=request.vMaxUm=.13;
        request.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Ez,
                            FieldComponent::Hx,FieldComponent::Hy,FieldComponent::Hz};
        const auto expected=solver.solveFieldGrid(request,excitation);
        for (int magnetic : {0,1}) {
            const auto& tensor=magnetic ? mu : eps;
            Complex inside{};
            for (int c=0; c<3; ++c) {
                inside+=tensor(normal,c)*expected.values[2*(3*magnetic+c)];
                if (c!=normal) REQUIRE(std::abs(expected.values[2*(3*magnetic+c)]-
                                                expected.values[2*(3*magnetic+c)+1])<2e-7);
            }
            REQUIRE(std::abs(inside-expected.values[2*(3*magnetic+normal)+1])<2e-7);
            REQUIRE(std::abs(expected.values[2*(3*magnetic+normal)]-
                             expected.values[2*(3*magnetic+normal)+1])>1e-4);
        }
        for (std::size_t c=0; c<6; ++c) {
            auto single=request; single.components={request.components[c]};
            const auto actual=solver.solveFieldGrid(single,excitation);
            for (std::size_t p=0; p<2; ++p) REQUIRE(std::abs(actual.values[p]-expected.values[2*c+p])<2e-11);
        }
        const auto prepared=solver.prepareStackSolver().solveFieldGrid({.3},request,excitation);
        for (std::size_t p=0; p<expected.values.size(); ++p)
            REQUIRE(std::abs(prepared.values[p]-expected.values[p])<2e-11);
        solver.clearLayers();
        const auto basis=makeHarmonicBasisRanges({-2,3,-1,2});
        solver.addPrecomputedPeriodicLayer2d(precomputePatternedLayer2d(layer,basis,.83));
        const auto precomputed=solver.solveFieldGrid(request,excitation);
        for (std::size_t p=0; p<expected.values.size(); ++p)
            REQUIRE(std::abs(precomputed.values[p]-expected.values[p])<2e-11);
        if (normal==0) {
            solver.clearLayers();
            GratingLayer grating;
            grating.periodUm=1; grating.thicknessUm=.3; grating.fillFactor=.46;
            grating.materialRidge=fill; grating.materialGroove=Material::air();
            solver.addGratingLayer(grating);
            const auto analytic=solver.solveFieldGrid(request,excitation);
            for (std::size_t p=0; p<expected.values.size(); ++p)
                REQUIRE(std::abs(analytic.values[p]-expected.values[p])<2e-10);
        }
        solver.clearLayers();
        PeriodicLayer2D sampled;
        sampled.sampleCountX=sampled.sampleCountY=16; sampled.thicknessUm=.3;
        sampled.cells.resize(256,Material::air());
        for (int y=0; y<16; ++y) for (int x=0; x<16; ++x) {
            const int cell=normal==0 ? x : y;
            if (cell>=4 && cell<12) sampled.cells[y*16+x]=fill;
        }
        solver.addPeriodicLayer2d(sampled);
        request.uMinUm=.25-1e-9; request.uMaxUm=.25+1e-9;
        const auto discrete=solver.solveFieldGrid(request,excitation);
        for (int magnetic : {0,1}) {
            Complex inside{};
            const auto& tensor=magnetic ? mu : eps;
            for (int c=0; c<3; ++c) inside+=tensor(normal,c)*discrete.values[2*(3*magnetic+c)];
            REQUIRE(std::abs(inside-discrete.values[2*(3*magnetic+normal)+1])<2e-7);
        }
        // Periodic constitutive recovery plus the physical Bloch phase.
        request.uMinUm+=1; request.uMaxUm+=1;
        const auto wrapped=solver.solveFieldGrid(request,excitation);
        const Real theta=17*pi/180, phi=23*pi/180;
        const auto phase=std::exp(iu*twoPi/.83*std::sin(theta)*(normal==0 ? std::cos(phi) : std::sin(phi)));
        for (std::size_t p=0; p<discrete.values.size(); ++p)
            REQUIRE(std::abs(wrapped.values[p]-phase*discrete.values[p])<2e-10);
    }
}

TEST_CASE("uniform full tensor continuous fields reproduce Fourier fields", "[continuous][tensor]") {
    auto eps=Tensor3::diagonal(Complex{3,.1},Complex{2.5,.1},Complex{2,.1});
    eps(0,1)=eps(1,0)=.2; eps(0,2)=eps(2,0)=.3; eps(1,2)=eps(2,1)=-.1;
    auto mu=Tensor3::diagonal(1.3,1.2,1.1);
    mu(0,2)=mu(2,0)=.08;
    RcwaSolver solver;
    solver.setWavelength(.83); solver.setIncidence(17,23); solver.setHarmonicOrders(1,1);
    PatternedLayer2D layer;
    layer.background=Material::anisotropic("uniform",eps,mu); layer.thicknessUm=.3;
    layer.regions.push_back(PatternRegion::rectangle(layer.background,{0,0},0,{.23,.5}));
    solver.addPatternedLayer2d(layer);
    FieldPlaneRequest request;
    request.plane=FieldPlane::XY; request.fixedUm=.13;
    request.uMinUm=-.3; request.uMaxUm=.3; request.uPoints=3;
    request.vMinUm=-.2; request.vMaxUm=.2; request.vPoints=3;
    request.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Ez,
                        FieldComponent::Hx,FieldComponent::Hy,FieldComponent::Hz};
    const auto expected=solver.solveFieldGrid(request);
    solver.setFieldReconstruction(FieldReconstruction::Continuous);
    const auto actual=solver.solveFieldGrid(request);
    for (std::size_t i=0; i<actual.values.size(); ++i)
        REQUIRE(std::abs(actual.values[i]-expected.values[i])<2e-11);
}

#include "rcwa/modes.hpp"
#include "rcwa/computation.hpp"
#include <random>

TEST_CASE("binary module repetition agrees with linear expansion and full width counts", "[native][prepared]") {
    const SMatrix cell{Matrix(2,2,{{.1,.02},{.03,0},{0,.04},{-.1,.01}}),
        Matrix(2,2,{{.7,.1},{.02,.03},{-.01,.02},{.8,-.1}}),
        Matrix(2,2,{{.6,.2},{-.03,.02},{.02,.01},{.7,-.2}}),
        Matrix(2,2,{{-.12,.01},{.01,.02},{.02,-.01},{.08,.02}})};
    const SMatrix identity{Matrix(2,2),Matrix::identity(2),Matrix::identity(2),Matrix(2,2)};
    auto expanded = identity;
    for (std::uint64_t count = 0; count <= 17; ++count) {
        const auto actual = repeatSMatrix(cell, count);
        REQUIRE(maxAbs(actual.S11-expanded.S11) < 2e-13);
        REQUIRE(maxAbs(actual.S12-expanded.S12) < 2e-13);
        REQUIRE(maxAbs(actual.S21-expanded.S21) < 2e-13);
        REQUIRE(maxAbs(actual.S22-expanded.S22) < 2e-13);
        expanded = cascadeSMatrix(expanded, cell);
    }
    // Exact phase powers test the top bit without expanding 2^63 layers.
    const SMatrix phase{Matrix(1,1),Matrix(1,1,iu),Matrix(1,1,-iu),Matrix(1,1)};
    for (const auto count : {std::uint64_t{1} << 63, std::numeric_limits<std::uint64_t>::max()}) {
        const auto actual = repeatSMatrix(phase, count);
        REQUIRE(actual.S12(0,0) == (count % 4 == 0 ? Complex{1} : -iu));
        REQUIRE(actual.S21(0,0) == (count % 4 == 0 ? Complex{1} : iu));
    }
    auto invalid = cell;
    invalid.S11(0,0) = std::numeric_limits<Real>::quiet_NaN();
    REQUIRE_THROWS_AS(repeatSMatrix(invalid, 0), std::invalid_argument);
    invalid = cell; invalid.S12 = Matrix(1,2);
    REQUIRE_THROWS_AS(repeatSMatrix(invalid, 1), std::invalid_argument);
}

TEST_CASE("object translations match V10 rettr for S and singular G constraints", "[native][translation]") {
    Matrix a(6,6);
    for (std::size_t r=0;r<6;++r) for (std::size_t c=0;c<6;++c)
        a(r,c)={Real(r+1+2*(c+1))/50,Real(2*int(r+1)-int(c+1))/70};
    const SMatrix s{a.block(0,0,3,3),a.block(0,3,3,3),a.block(3,0,3,3),a.block(3,3,3,3)};
    const std::vector<HarmonicIndex> orders{{-1,0},{0,0},{1,0}};
    const Vec2 shift{.17,0},period{1.2,1};
    const auto actual=translateSMatrix(s,orders,shift,period);
    // MATLAB R2024a, V10 rettr with beta=2*pi*[-1,0,1]/1.2.
    REQUIRE(std::abs(actual.S11(0,1)-Complex{.062932039104983739,.077714596145697104})<2e-15);
    REQUIRE(std::abs(actual.S12(1,1)-Complex{.24,-.014285714285714285})<2e-15);
    REQUIRE(std::abs(actual.S21(0,2)-Complex{-.1114500239302523,.18077868508834974})<2e-15);
    REQUIRE(std::abs(actual.S21(2,0)-Complex{.12044303815589937,-.18917545324591395})<2e-15);
    const GMatrix singular{a,scale(2.,a),3,3,3,3};
    const auto shifted=translateGMatrix(singular,orders,shift,period);
    REQUIRE(std::abs(shifted.G1(0,0)-Complex{.048861308626661257,-.037638466386706287})<2e-15);
    REQUIRE(std::abs(shifted.G1(1,2)-Complex{.089589177404302972,.13333364513382731})<2e-15);
    REQUIRE(std::abs(shifted.G1(3,4)-Complex{.28,.042857142857142858})<2e-15);
    REQUIRE(maxAbs(shifted.G2-scale(2.,shifted.G1))<2e-15);
    const auto viaG=gMatrixToSMatrix(translateGMatrix(sMatrixToGMatrix(s),orders,shift,period));
    const auto reversed=translateSMatrix(actual,orders,{-shift.x,-shift.y},period);
    const auto periodic=translateSMatrix(s,orders,{1.2,1},period);
    for (const auto pair : {std::pair{&actual.S11,&viaG.S11},std::pair{&actual.S12,&viaG.S12},
                           std::pair{&actual.S21,&viaG.S21},std::pair{&actual.S22,&viaG.S22},
                           std::pair{&reversed.S11,&s.S11},std::pair{&reversed.S22,&s.S22}})
        REQUIRE(maxAbs(*pair.first-*pair.second)<2e-14);
    REQUIRE(periodic.S11.data()==s.S11.data());
    REQUIRE(periodic.S21.data()==s.S21.data());
    REQUIRE_THROWS(translateSMatrix(s,{},shift,period));
    REQUIRE_THROWS(translateSMatrix(s,{{0,0},{0,0},{1,0}},shift,period));
    REQUIRE_THROWS(translateSMatrix(s,orders,shift,{0,1}));
    REQUIRE_THROWS(translateSMatrix(s,orders,{std::numeric_limits<Real>::infinity(),0},period));
    auto invalid=s;invalid.S12=Matrix(2,3);
    REQUIRE_THROWS(translateSMatrix(invalid,orders,shift,period));
    invalid=s;invalid.S22(0,0)={std::numeric_limits<Real>::quiet_NaN(),0};
    REQUIRE_THROWS(translateSMatrix(invalid,orders,shift,period));
    auto badG=singular;badG.n2=2;
    REQUIRE_THROWS(translateGMatrix(badG,orders,shift,period));
    REQUIRE_NOTHROW(translateSMatrix(s,orders,{std::numeric_limits<Real>::max(),0},period));
}

TEST_CASE("translated prepared modules equal displaced full tensor geometries", "[native][translation][prepared]") {
    const Vec2 period{1,1.2},shift{.13,-.17};
    auto eps=Tensor3::diagonal({4,.1},{3,.07},{2.5,.03});
    eps(0,1)={.12,.08};eps(1,0)={.12,-.08};eps(0,2)=eps(2,0)=.09;
    PatternedLayer2D layer;
    layer.periodXUm=period.x;layer.periodYUm=period.y;layer.thicknessUm=.23;
    layer.background=Material::air();
    layer.regions.push_back(PatternRegion::rectangle(
        Material::anisotropic("fill",eps,Tensor3::diagonal(1.4,1.3,1.2)),{.02,-.06},0,{.19,.23}));
    const auto scattering=[](const SParameterResult& s) { return SMatrix{s.S11,s.S12,s.S21,s.S22}; };
    for (bool circular : {false,true}) for (auto order : {LiOrder::YThenX,LiOrder::XThenY}) {
        layer.fourierOptions.liOrder=order;
        const auto makeSolver=[&](const std::vector<PatternedLayer2D>& layers) {
            RcwaSolver solver;
            solver.setWavelength(.91);solver.setIncidence(17,23);
            if (circular) solver.setHarmonicOrders(2,1,LatticeTruncation::Circular);
            else solver.setHarmonicRanges({-1,2,-2,1});
            for (const auto& item : layers) solver.addPatternedLayer2d(item);
            return solver;
        };
        const auto solver=makeSolver({layer});
        const auto prepared=solver.prepareStackSolver();
        const auto original=prepared.solveSParameters({layer.thicknessUm});
        const auto translated=translateSMatrix(scattering(original),original.orders,shift,period);
        auto moved=layer;
        moved.regions[0].center.x+=shift.x;moved.regions[0].center.y+=shift.y;
        const auto direct=makeSolver({moved}).solveSParameters();
        REQUIRE(maxAbs(translated.S11-direct.S11)<2e-10);
        REQUIRE(maxAbs(translated.S12-direct.S12)<2e-10);
        REQUIRE(maxAbs(translated.S21-direct.S21)<2e-10);
        REQUIRE(maxAbs(translated.S22-direct.S22)<2e-10);
        REQUIRE(maxAbs(translated.S11-original.S11)>1e-3);
        const auto cascade=cascadeSMatrix(scattering(original),translated);
        const auto stacked=makeSolver({layer,moved}).solveSParameters();
        REQUIRE(maxAbs(cascade.S11-stacked.S11)<3e-10);
        REQUIRE(maxAbs(cascade.S21-stacked.S21)<3e-10);
        const auto g=gMatrixToSMatrix(cascadeGMatrix(sMatrixToGMatrix(scattering(original)),
            translateGMatrix(sMatrixToGMatrix(scattering(original)),original.orders,shift,period)));
        REQUIRE(maxAbs(g.S11-stacked.S11)<3e-10);
        REQUIRE(maxAbs(g.S21-stacked.S21)<3e-10);
        const auto spectrum=makeSolver({moved}).solveSpectrumOnlyForPolarizations({Polarization::TE,Polarization::TM});
        const auto initial=solver.solveSpectrumOnlyForPolarizations({Polarization::TE,Polarization::TM});
        for (std::size_t i=0;i<2;++i) {
            REQUIRE(std::abs(spectrum[i].rTotal-initial[i].rTotal)<2e-11);
            REQUIRE(std::abs(spectrum[i].tTotal-initial[i].tTotal)<2e-11);
        }
    }
}

TEST_CASE("generalized cascade eliminates rectangular complex internal ports", "[native][gmatrix]") {
    const auto block=[](std::size_t rows,std::size_t cols,Real phase) {
        Matrix out(rows,cols);
        for (std::size_t r=0; r<rows; ++r) for (std::size_t c=0; c<cols; ++c)
            out(r,c)=Real{.15}*std::exp(iu*(phase+Real(2*r+3*c)));
        return out;
    };
    // Different counts in every external and internal direction.
    const SMatrix upper{block(2,1,.1),block(2,4,.2),block(3,1,.3),block(3,4,.4)};
    const SMatrix lower{block(4,3,.5),block(4,2,.6),block(1,3,.7),block(1,2,.8)};
    const auto expected=cascadeSelectedPorts(upper,lower);
    // MATLAB R2024a, V10 retgs(retss(retgs(lower,1),retgs(upper,1),0)).
    // V10 orders outgoing rows [bottom;top]; reorder to local [top;bottom].
    const Matrix reference(3,3,std::vector<Complex>{
        {.14636398111140148,.011258651800279884},{.0082127031577487811,-.018253595411232882},
        {-.0055545669714233432,.01922989922891569},{-.0711463708354763,.12840313907408782},
        {.013180256899153191,.015063965834620139},{-.015174182413423089,-.013053215185479789},
        {.032904121658629937,-.010410149759060537},{.10469232482871911,.10290135727528861},
        {-.11816605640014845,-.087097389868902281}});
    REQUIRE(maxAbs(expected.S11-reference.block(0,0,2,1))<2e-14);
    REQUIRE(maxAbs(expected.S12-reference.block(0,1,2,2))<2e-14);
    REQUIRE(maxAbs(expected.S21-reference.block(2,0,1,1))<2e-14);
    REQUIRE(maxAbs(expected.S22-reference.block(2,1,1,2))<2e-14);
    const auto transformed=[&](const SMatrix& s) {
        auto g=sMatrixToGMatrix(s);
        // Complex row mixing, a redundant equation, and disparate row units
        // must not change the represented continuity constraints.
        auto transform=block(g.G1.rows()+1,g.G1.rows(),.9);
        for (std::size_t r=0; r<g.G1.rows(); ++r) transform(r,r)+=1.;
        transform=leftScaleRows(std::vector<Complex>{1e-12,1e8,1e-6,1e4,1,1e10},transform);
        g.G1=transform*g.G1; g.G2=transform*g.G2;
        return g;
    };
    for (bool mixed : {false,true}) {
        const auto gu=mixed ? transformed(upper) : sMatrixToGMatrix(upper);
        const auto gl=mixed ? transformed(lower) : sMatrixToGMatrix(lower);
        const auto g=cascadeGMatrix(gu,gl);
        REQUIRE(g.n1==1); REQUIRE(g.n2==2); REQUIRE(g.n3==2); REQUIRE(g.n4==1);
        const auto actual=gMatrixToSMatrix(g);
        REQUIRE(maxAbs(actual.S11-expected.S11)<2e-12);
        REQUIRE(maxAbs(actual.S12-expected.S12)<2e-12);
        REQUIRE(maxAbs(actual.S21-expected.S21)<2e-12);
        REQUIRE(maxAbs(actual.S22-expected.S22)<2e-12);
    }
    auto invalid=sMatrixToGMatrix(lower); ++invalid.n1;
    REQUIRE_THROWS(cascadeGMatrix(sMatrixToGMatrix(upper),invalid));
}

TEST_CASE("generalized cascade keeps dark internal degeneracies and rejects external ambiguity", "[native][gmatrix]") {
    const auto scalar=[](Complex x) {return Matrix::scaledIdentity(1,x);};
    const SMatrix upper{scalar(-.7),scalar(0),scalar(0),scalar(1)};
    const SMatrix lower{scalar(1),scalar(0),scalar(0),scalar(.4)};
    const auto g=cascadeGMatrix(sMatrixToGMatrix(upper),sMatrixToGMatrix(lower));
    // Internal roundtrip is exactly one with undetermined trapped amplitude;
    // the external response is nevertheless unique for every incident wave.
    const auto s=gMatrixToSMatrix(g);
    REQUIRE(maxAbs(s.S11-scalar(-.7))<2e-14);
    REQUIRE(maxAbs(s.S22-scalar(.4))<2e-14);
    REQUIRE(maxAbs(s.S12)<2e-14); REQUIRE(maxAbs(s.S21)<2e-14);
    // Cascading another cell must retain that valid external relation.
    const auto again=gMatrixToSMatrix(cascadeGMatrix(g,sMatrixToGMatrix(lower)));
    REQUIRE(maxAbs(again.S11-s.S11)<2e-14);
    REQUIRE(maxAbs(again.S22-s.S22)<2e-14);
    REQUIRE_THROWS(gMatrixToSMatrix({Matrix(1,2),Matrix(1,2),1,1,1,1}));
    REQUIRE_THROWS(gMatrixToSMatrix({scalar(1),scalar(0),1,0,1,0}));
    REQUIRE_THROWS(gMatrixToSMatrix({Matrix(0,2),Matrix(0,2),1,1,1,1}));
    // Two individually invalid S conversions can compose to a unique S.
    const GMatrix first{Matrix(1,2),Matrix(1,2),1,1,1,1};
    auto second=first;
    auto constrained=first;
    constrained.G2(0,0)=1; // top outgoing=0; other amplitudes unconstrained
    second.G1(0,1)=1; // bottom outgoing=0
    REQUIRE_THROWS(gMatrixToSMatrix(constrained));
    REQUIRE_THROWS(gMatrixToSMatrix(second));
    const auto joined=gMatrixToSMatrix(cascadeGMatrix(constrained,second));
    REQUIRE(maxAbs(joined.S11)+maxAbs(joined.S12)+maxAbs(joined.S21)+maxAbs(joined.S22)==0);
    // Zero incident or outgoing port counts are valid if all constraints agree.
    const auto sourceFree=gMatrixToSMatrix({Matrix(1,0),scalar(1),0,0,1,0});
    REQUIRE(sourceFree.S11.rows()==1); REQUIRE(sourceFree.S11.cols()==0);
    REQUIRE_NOTHROW(gMatrixToSMatrix({Matrix(0,1),Matrix(0,0),1,0,0,0}));
    REQUIRE_THROWS(gMatrixToSMatrix({scalar(1),Matrix(1,0),1,0,0,0}));
    REQUIRE_THROWS(gMatrixToSMatrix({Matrix(2,1,std::vector<Complex>{1,2}),
        Matrix(2,1,std::vector<Complex>{1,1}),1,0,1,0}));
}

TEST_CASE("left nullspace isolates uncoupled rows without discarding small couplings", "[native][gmatrix]") {
    Matrix a(5, 2);
    a(1, 0) = -1; a(1, 1) = 1;
    a(2, 0) = 1; a(2, 1) = -1;
    a(4, 1) = 1e-10;
    const auto n = leftNullspace(a);
    REQUIRE(n.rows() == 3);
    REQUIRE(maxAbs(n * a) < 1e-14);
    REQUIRE(maxAbs(n * adjoint(n) - Matrix::identity(3)) < 1e-14);
    for (std::size_t c = 0; c < a.rows(); ++c) {
        REQUIRE(n(0, c) == Complex(c == 0));
        REQUIRE(n(1, c) == Complex(c == 3));
    }
}

TEST_CASE("complex left nullspace preserves conjugation and numerical rank", "[native][gmatrix]") {
    Matrix a(4,2);
    for (std::size_t r=0; r<4; ++r) {
        a(r,0)={Real(r+1),Real(2-r%2)};
        a(r,1)=Complex{.4,.8}*a(r,0);
    }
    const auto n=leftNullspace(a);
    REQUIRE(n.rows()==3); REQUIRE(n.cols()==4);
    REQUIRE(maxAbs(n*a)<3e-14);
    for (std::size_t r=0; r<n.rows(); ++r) for (std::size_t s=0; s<n.rows(); ++s) {
        Complex product{};
        for (std::size_t c=0; c<n.cols(); ++c) product+=n(r,c)*std::conj(n(s,c));
        REQUIRE(std::abs(product-Complex{r==s ? 1. : 0.})<3e-14);
    }
    REQUIRE(maxAbs(leftNullspace(Matrix(3,0))-Matrix::identity(3))==0);
}

TEST_CASE("Li order propagates through sampled tensors and modal reuse", "[native][li]") {
    auto eps=Tensor3::diagonal(4.,3.,2.5), mu=Tensor3::diagonal(1.4,1.3,1.2);
    eps(0,1)={.2,.1}; eps(1,0)={.2,-.1}; eps(0,2)=eps(2,0)=.3;
    mu(1,2)={.07,.03}; mu(2,1)={.07,-.03};
    PeriodicLayer2D layer;
    layer.sampleCountX=9; layer.sampleCountY=7; layer.thicknessUm=.19;
    layer.cells.resize(63,Material::air());
    for (int y=1; y<5; ++y) for (int x=2; x<7; ++x)
        if (x+2*y<13) layer.cells[y*9+x]=Material::anisotropic("fill",eps,mu);
    auto reversed=layer;
    reversed.fourierOptions.liOrder=LiOrder::XThenY;
    auto repeated=reversed; repeated.thicknessUm=.23;
    const std::vector<LayerSpec> layers{reversed,layer,repeated};
    const StackBuilder builder(1,2,1,false,LatticeTruncation::Parallelogramic,layers,
        std::nullopt,{},HarmonicRanges{-1,2,-1,1});
    const auto tensors=builder.makePeriodicTensorCache(.87);
    REQUIRE(tensors[0]->metadata.liOrder==LiOrder::XThenY);
    REQUIRE(tensors[1]->metadata.liOrder==LiOrder::YThenX);
    REQUIRE(tensors[0]->metadata.fingerprint!=tensors[1]->metadata.fingerprint);
    REQUIRE(tensors[0]->metadata.fingerprint==tensors[2]->metadata.fingerprint);
    REQUIRE(maxAbs(tensors[0]->liEpsQ[0][0]-tensors[1]->liEpsQ[0][0])>1e-4);
    REQUIRE(maxAbs(tensors[0]->liMuQ[1][1]-tensors[1]->liMuQ[1][1])>1e-5);
    const auto stack=builder.prepare(.87,17,23,Material::air(),Material::air(),&tensors);
    REQUIRE(stack.finiteLayerModalBasisBuilds==2);
    REQUIRE(stack.finiteLayerModalBasisReuses==1);
    const auto spectra=computeStackEfficienciesForPolarizations(stack.media,stack.totalHarmonics,
        stack.centerIdx,{Polarization::TE,Polarization::TM});
    for (const auto& spectrum : spectra) REQUIRE(std::abs(spectrum.conservation-1)<2e-10);

    // Projection follows inversion on the full envelope for either sequence.
    for (auto order : {LiOrder::YThenX,LiOrder::XThenY,LiOrder::Auto}) {
        PatternedLayer2D pattern;
        pattern.fourierOptions.liOrder=order;
        pattern.background=Material::air();
        const auto patternEps=order==LiOrder::Auto ? Tensor3::diagonal(4.,3.,2.5) : eps;
        const auto patternMu=order==LiOrder::Auto ? Tensor3::diagonal(1.4,1.3,1.2) : mu;
        pattern.regions.push_back(PatternRegion::rectangle(Material::anisotropic("fill",patternEps,patternMu),
            {.07,-.11},0,{.2,.3}));
        const auto basis=makeHarmonicBasisOrders(2,1,LatticeTruncation::Circular);
        const auto fullBasis=makeHarmonicBasisRanges(harmonicRanges(basis));
        const auto selected=tensorFourierMatricesPatternedLayer2d(pattern,basis,.87);
        const auto full=tensorFourierMatricesPatternedLayer2d(pattern,fullBasis,.87);
        std::vector<std::size_t> indices;
        for (const auto h : basis.orders) {
            const auto found=std::find_if(fullBasis.orders.begin(),fullBasis.orders.end(),[&](auto v) {
                return h.m==v.m && h.n==v.n;
            });
            REQUIRE(found!=fullBasis.orders.end());
            indices.push_back(static_cast<std::size_t>(found-fullBasis.orders.begin()));
        }
        for (const auto pair : {std::pair{&selected.liEpsQ,&full.liEpsQ},std::pair{&selected.liMuQ,&full.liMuQ}}) {
            for (int r=0; r<3; ++r) for (int c=0; c<3; ++c)
                for (std::size_t i=0; i<indices.size(); ++i) for (std::size_t j=0; j<indices.size(); ++j)
                    REQUIRE(std::abs((*pair.first)[r][c](i,j)-(*pair.second)[r][c](indices[i],indices[j]))<2e-12);
        }
        REQUIRE(maxAbs(selected.liEpsQ[2][2]*selected.liEpsQZzInverse-Matrix::identity(basis.size()))<2e-12);
    }
    FourierConvergenceOptions invalid;
    for (auto order : {LiOrder::XThenY,LiOrder::Auto}) {
        invalid.liOrder=order;
        for (auto member : {&FourierConvergenceOptions::polarizationDecomposition,
                           &FourierConvergenceOptions::subpixelSmoothing,
                           &FourierConvergenceOptions::lanczosSmoothing,
                           &FourierConvergenceOptions::analyticCircularGeometry}) {
            invalid.*member=true;
            REQUIRE_THROWS(validateFourierConvergenceOptions(invalid));
            invalid.*member=false;
        }
    }
}

TEST_CASE("Auto Li sampled diagonal operators preserve continuity and cache identity", "[native][li]") {
    constexpr int nx=11,ny=9;
    std::vector<Tensor3> eps(nx*ny,Tensor3{}),mu(nx*ny,Tensor3{});
    PeriodicLayer2D layer;
    layer.sampleCountX=nx;layer.sampleCountY=ny;layer.thicknessUm=.19;
    layer.cells.clear();
    layer.fourierOptions.liOrder=LiOrder::Auto;
    for (int y=0;y<ny;++y) for (int x=0;x<nx;++x) {
        const int i=y*nx+x;
        if (x>1 && y>0 && x+2*y<11) {
            eps[i]=Tensor3::diagonal(4.,3.,2.5);
            mu[i]=Tensor3::diagonal(1.4,1.3,1.2);
        }
        layer.cells.push_back(Material::anisotropic("cell",eps[i],mu[i]));
    }
    const auto basis=makeHarmonicBasisRanges({-1,2,-2,1});
    const auto automatic=tensorFourierMatricesFromSamples2d(eps,mu,nx,ny,basis,LiOrder::Auto);
    const auto forward=tensorFourierMatricesFromSamples2d(eps,mu,nx,ny,basis,LiOrder::YThenX);
    const auto reverse=tensorFourierMatricesFromSamples2d(eps,mu,nx,ny,basis,LiOrder::XThenY);
    REQUIRE(maxAbs(automatic.liEpsQ[0][0]-reverse.liEpsQ[0][0])<2e-12);
    REQUIRE(maxAbs(automatic.liEpsQ[1][1]-forward.liEpsQ[1][1])<2e-12);
    REQUIRE(maxAbs(automatic.liMuQ[0][0]-reverse.liMuQ[0][0])<2e-12);
    REQUIRE(maxAbs(automatic.liMuQ[1][1]-forward.liMuQ[1][1])<2e-12);
    REQUIRE(maxAbs(automatic.liEpsQ[0][0]-forward.liEpsQ[0][0])>1e-4);
    REQUIRE(maxAbs(automatic.liEpsQ[1][1]-reverse.liEpsQ[1][1])>1e-4);

    // Zero retained order still applies the normal inverse rule on each strip.
    const auto zero=tensorFourierMatricesFromSamples2d(eps,mu,nx,ny,1,1,LiOrder::Auto);
    Complex xx{},yy{},zz{};
    for (int y=0;y<ny;++y) {
        Complex reciprocal{};
        for (int x=0;x<nx;++x) reciprocal+=Complex{1}/eps[y*nx+x](0,0);
        xx+=Real(nx)/reciprocal/Real(ny);
    }
    for (int x=0;x<nx;++x) {
        Complex reciprocal{};
        for (int y=0;y<ny;++y) reciprocal+=Complex{1}/eps[y*nx+x](1,1);
        yy+=Real(ny)/reciprocal/Real(nx);
    }
    for (const auto& tensor : eps) zz+=tensor(2,2)/Real(nx*ny);
    REQUIRE(std::abs(zero.liEpsQ[0][0](0,0)-xx)<2e-13);
    REQUIRE(std::abs(zero.liEpsQ[1][1](0,0)-yy)<2e-13);
    REQUIRE(std::abs(zero.liEpsQZzInverse(0,0)-Complex{1}/zz)<2e-13);

    auto fixed=layer;fixed.fourierOptions.liOrder=LiOrder::YThenX;
    auto repeated=layer;repeated.thicknessUm=.23;
    auto explicitOrders=layer;
    explicitOrders.fourierOptions.liOperatorOrders.emplace().fill(LiOrder::Auto);
    const std::vector<LayerSpec> layers{layer,fixed,repeated,explicitOrders};
    const StackBuilder builder(1,2,2,false,LatticeTruncation::Parallelogramic,
        layers,std::nullopt,{},HarmonicRanges{-1,2,-2,1});
    const auto tensors=builder.makePeriodicTensorCache(.87);
    REQUIRE(tensors[0]->metadata.fingerprint!=tensors[1]->metadata.fingerprint);
    REQUIRE(tensors[0]->metadata.fingerprint==tensors[2]->metadata.fingerprint);
    REQUIRE(tensors[3]->metadata.liOperatorOrders==explicitOrders.fourierOptions.liOperatorOrders);
    REQUIRE(tensors[0]->metadata.fingerprint!=tensors[3]->metadata.fingerprint);
    REQUIRE(maxAbs(tensors[0]->liEpsQ[0][0]-tensors[3]->liEpsQ[0][0])<2e-12);
    const auto stack=builder.prepare(.87,17,23,Material::air(),Material::air(),&tensors);
    REQUIRE(stack.finiteLayerModalBasisBuilds==3);
    REQUIRE(stack.finiteLayerModalBasisReuses==1);
    const auto spectra=computeStackEfficienciesForPolarizations(stack.media,stack.totalHarmonics,
        stack.centerIdx,{Polarization::TE,Polarization::TM});
    for (const auto& spectrum : spectra) REQUIRE(std::abs(spectrum.conservation-1)<2e-10);

    // The binary-grating API and exact patterned partition use the same
    // full-envelope inverse rule before a circular projection.
    const auto circle=makeHarmonicBasisOrders(2,2,LatticeTruncation::Circular);
    PatternedLayer2D lamellar;
    lamellar.fourierOptions.liOrder=LiOrder::Auto;
    lamellar.background=Material::air();
    const auto fill=Tensor3::diagonal(4.,3.,2.5);
    lamellar.regions.push_back(PatternRegion::rectangle(
        Material::anisotropic("fill",fill),{.07,0},0,{.2,.5}));
    const auto patterned=tensorFourierMatricesPatternedLayer2d(lamellar,circle,.87);
    const auto binary=tensorFourierMatricesBinaryGrating(
        .4,fill,Tensor3{},Tensor3{},Tensor3{},circle,.07,1,1,lamellar.fourierOptions);
    for (std::size_t component=0;component<3;++component)
        REQUIRE(maxAbs(patterned.liEpsQ[component][component]-binary.liEpsQ[component][component])<2e-12);
    REQUIRE(maxAbs(patterned.liEpsQZzInverse-binary.liEpsQZzInverse)<2e-12);

    // Even tiny off-diagonal coupling must not be silently discarded by Auto.
    eps[0](0,1)=1e-15;
    REQUIRE_THROWS(tensorFourierMatricesFromSamples2d(eps,mu,nx,ny,basis,LiOrder::Auto));
    REQUIRE_THROWS(tensorFourierMatricesBinaryGrating(
        .4,eps[0],Tensor3{},Tensor3{},Tensor3{},basis,0,1,1,lamellar.fourierOptions));
    PatternedLayer2D pattern;
    pattern.fourierOptions.liOrder=LiOrder::Auto;
    pattern.background=Material::anisotropic("coupled",eps[0]);
    REQUIRE_THROWS(tensorFourierMatricesPatternedLayer2d(pattern,basis,.87));
    pattern.regions.push_back(PatternRegion::rectangle(Material::air(),{0,0},0,{.2,.5}));
    REQUIRE_THROWS(tensorFourierMatricesPatternedLayer2d(pattern,basis,.87));
}

TEST_CASE("each V10 Li operator selects its diagonal component", "[native][li][reticolo]") {
    constexpr int nx=11,ny=9;
    const auto eps=Tensor3::diagonal({4,.1},{3,.07},{2.5,.03});
    const auto mu=Tensor3::diagonal({1.4,.02},{1.3,.01},{1.2,.04});
    std::vector<Tensor3> epsSamples(nx*ny),muSamples(nx*ny);
    for (int y=1;y<7;++y) for (int x=2;x<8;++x) {
        epsSamples[y*nx+x]=eps;muSamples[y*nx+x]=mu;
    }
    PatternedLayer2D pattern;
    pattern.background=Material::air();
    pattern.regions.push_back(PatternRegion::rectangle(
        Material::anisotropic("fill",eps,mu),{.07,-.11},0,{.2,.3}));
    for (bool sampled : {false,true}) for (bool circular : {false,true}) {
        const auto basis=circular ? makeHarmonicBasisOrders(2,1,LatticeTruncation::Circular)
                                  : makeHarmonicBasisRanges({-1,2,-2,1});
        const auto build=[&](LiOrder order,const std::optional<LiOperatorOrders>& operators) {
            if (sampled) return tensorFourierMatricesFromSamples2d(
                epsSamples,muSamples,nx,ny,basis,order,operators);
            pattern.fourierOptions.liOrder=order;
            pattern.fourierOptions.liOperatorOrders=operators;
            return tensorFourierMatricesPatternedLayer2d(pattern,basis,.87);
        };
        const std::array<TensorFourierMatrices,3> reference{
            build(LiOrder::YThenX,std::nullopt),build(LiOrder::XThenY,std::nullopt),
            build(LiOrder::Auto,std::nullopt)};
        for (std::size_t slot=0;slot<12;++slot) for (std::size_t sequence=0;sequence<3;++sequence) {
            INFO("sampled " << sampled << " circular " << circular << " slot " << slot << " sequence " << sequence);
            LiOperatorOrders orders;
            orders.fill(LiOrder::YThenX);
            orders[slot]=std::array{LiOrder::YThenX,LiOrder::XThenY,LiOrder::Auto}[sequence];
            // Explicit component orders override the whole-tensor setting.
            const auto actual=build(LiOrder::XThenY,orders);
            REQUIRE(actual.metadata.liOperatorOrders==std::optional{orders});
            for (std::size_t component=0;component<3;++component) {
                const auto epsSlot=std::array<std::size_t,3>{5,4,0}[component];
                const auto muSlot=std::array<std::size_t,3>{3,2,1}[component];
                const auto& e=reference[slot==epsSlot ? sequence : 0];
                const auto& m=reference[slot==muSlot ? sequence : 0];
                REQUIRE(maxAbs(actual.liEpsQ[component][component]-e.liEpsQ[component][component])<3e-12);
                REQUIRE(maxAbs(actual.liMuQ[component][component]-m.liMuQ[component][component])<3e-12);
            }
            REQUIRE(maxAbs(actual.liEpsQZzInverse-reference[0].liEpsQZzInverse)<3e-12);
            REQUIRE(maxAbs(actual.liMuQZzInverse-reference[0].liMuQZzInverse)<3e-12);
            REQUIRE(maxAbs(actual.eps[0][0]-reference[0].eps[0][0])==0);
        }
    }
    FourierConvergenceOptions options;
    options.liOperatorOrders.emplace().fill(LiOrder::YThenX);
    for (auto member : {&FourierConvergenceOptions::polarizationDecomposition,
                       &FourierConvergenceOptions::subpixelSmoothing,
                       &FourierConvergenceOptions::lanczosSmoothing,
                       &FourierConvergenceOptions::analyticCircularGeometry}) {
        options.*member=true;
        REQUIRE_THROWS(validateFourierConvergenceOptions(options));
        options.*member=false;
    }
    const auto basis=makeHarmonicBasisOrders(1,1,LatticeTruncation::Parallelogramic);
    epsSamples[0](0,1)=1e-15;
    REQUIRE_THROWS(tensorFourierMatricesFromSamples2d(
        epsSamples,muSamples,nx,ny,basis,LiOrder::YThenX,options.liOperatorOrders));
    pattern.fourierOptions=options;
    pattern.background=Material::anisotropic("coupled",epsSamples[0]);
    REQUIRE_THROWS(tensorFourierMatricesPatternedLayer2d(pattern,basis,.87));
    (*options.liOperatorOrders)[11]=static_cast<LiOrder>(99);
    REQUIRE_THROWS(validateFourierConvergenceOptions(options));
}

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
TEST_CASE("real coordinate maps invert the same physical chart on both sides of the cut", "[mapped]") {
    for (Real center : {Real{-.2}, Real{.1}, Real{.5}, Real{.9}}) {
        for (Real width : {Real{.05}, Real{.2}, Real{.6}}) {
            const CoordinateMap map(1.3,center,width);
            Real cut=std::fmod(center,Real{1.3});
            if (cut<0) cut+=Real{1.3};
            const Real lower=cut+width/2-Real{1.3},upper=cut-width/2;
            for (Real physical : {lower-5,lower-Real{.1},(lower+upper)/2,upper+Real{.1},upper+5}) {
                const auto numerical=map.numerical(physical);
                REQUIRE(std::abs(map.physical(numerical)-physical)<1e-10);
                REQUIRE(std::abs(map.physical(numerical+Real{3.9})-physical)<1e-10);
            }
        }
    }
}

TEST_CASE("mapped excitation snapshots reproduce analytic oblique vacuum fields", "[mapped]") {
    const auto vacuum = tensorFourierMatricesUniform(Tensor3::isotropic(1), Tensor3::isotropic(1), 1);
    const Real wavelength=.73;
    const Vec2 period{1.1,.9};
    for (Complex bx : {Complex{.17}, Complex{.17,.02}}) {
        const Complex by=.09, kx=wavelength/period.x*bx, ky=wavelength/period.y*by;
        Complex kz=std::sqrt(Complex{1}-kx*kx-ky*ky);
        // MappedModes partitions complex branches by decay, then real flux.
        if (kz.imag()<0) kz=-kz;
        const std::array<Complex,3> e{1,Complex{.3,.2},-(kx+ky*Complex{.3,.2})/kz};
        const std::array<Complex,3> h{ky*e[2]-kz*e[1],kz*e[0]-kx*e[2],kx*e[1]-ky*e[0]};
        MappedStack stack({vacuum,vacuum,vacuum},{{0,0}},period,wavelength,{bx,by});
        Matrix tangential(4,1);
        tangential(0,0)=e[0]; tangential(1,0)=e[1]; tangential(2,0)=h[0]; tangential(3,0)=h[1];
        auto amplitudes=solveLinear(stack.modes()[0].vectors,tangential);
        std::vector<Complex> top{amplitudes(0,0),amplitudes(1,0)};
        auto solved=stack.solve({.21},top);
        const std::vector<Vec3> points{{-.21,.17,-.1},{.05,-.08,0},{.15,.2,.1},{1.4,-1.2,.21},{.3,.4,.35}};
        const auto fields=solved.fields(points);
        for (std::size_t i=0; i<points.size(); ++i) {
            auto p=points[i];
            const auto phase=std::exp(iu*twoPi/wavelength*(kx*p.x+ky*p.y+kz*p.z));
            for (std::size_t c=0; c<3; ++c) {
                REQUIRE(std::abs(fields(i,c)-e[c]*phase)<2e-12);
                REQUIRE(std::abs(fields(i,c+3)-h[c]*phase)<2e-12);
            }
        }
        REQUIRE(maxAbs(solved.reflected())<1e-13);
        const auto s=stack.scattering({.21});
        Matrix incident(2,1,top);
        REQUIRE(maxAbs(solved.transmitted()-s.S21*incident)<2e-13);
        REQUIRE(maxAbs(solved.fields(points,true)-fields)<2e-13);
        const auto p=solved.poynting(points);
        const Real expected=.5*std::real(e[0]*std::conj(h[1])-e[1]*std::conj(h[0]));
        REQUIRE(std::abs(p[1][2]-expected*std::norm(std::exp(iu*twoPi/wavelength*(kx*.05-ky*.08))))<1e-12);
        REQUIRE(std::abs(solved.flux({points[1]},{2},{0,0,-3})+2*p[1][2])<1e-12);
        REQUIRE(solved.fields({}).rows()==0);
        REQUIRE_THROWS(stack.solve({-.1},top));
        REQUIRE_THROWS(stack.solve({},top));
        REQUIRE_THROWS(stack.solve({.1},{1}));
        REQUIRE_THROWS(stack.solve({.1},{std::numeric_limits<Real>::quiet_NaN(),0}));
        REQUIRE_THROWS(solved.flux(points,{1},{0,0,1}));
        REQUIRE_THROWS(solved.flux({points[0]},{-1},{0,0,1}));
        REQUIRE_THROWS(solved.flux({points[0]},{1},{0,0,0}));
        REQUIRE_THROWS(solved.fields({{0,0,std::numeric_limits<Real>::quiet_NaN()}}));
    }
}

TEST_CASE("mapped lossy film fields obey Fresnel amplitudes and coherent two-sided flux", "[mapped]") {
    const auto vacuum=tensorFourierMatricesUniform(Tensor3::isotropic(1),Tensor3::isotropic(1),1);
    const Complex index{1.7,.12};
    const auto film=tensorFourierMatricesUniform(Tensor3::isotropic(index*index),Tensor3::isotropic(1),1);
    const Real wavelength=.81, height=.23;
    MappedStack stack({vacuum,film,vacuum},{{0,0}},{1,1},wavelength);
    Matrix incident(4,1);
    incident(0,0)=1; incident(3,0)=1;
    const auto coeff=solveLinear(stack.modes()[0].vectors,incident);
    const std::vector<Complex> top{coeff(0,0),coeff(1,0)};
    const auto solved=stack.solve({height},top);
    const auto phase=std::exp(iu*twoPi/wavelength*index*height);
    const Complex r01=(Complex{1}-index)/(Complex{1}+index);
    const Complex denominator=Complex{1}-r01*r01*phase*phase;
    const Complex r=r01*(Complex{1}-phase*phase)/denominator;
    const Complex t=(Complex{1}-r01*r01)*phase/denominator;
    const auto ports=solved.fields({{0,0,0},{0,0,height}});
    REQUIRE(std::abs(ports(0,0)-(Complex{1}+r))<1e-12);
    REQUIRE(std::abs(ports(0,4)-(Complex{1}-r))<1e-12);
    REQUIRE(std::abs(ports(1,0)-t)<1e-12);
    const auto flux=solved.poynting({{0,0,0},{0,0,height}});
    REQUIRE(std::abs(flux[0][2]-.5*(1-std::norm(r)))<1e-12);
    REQUIRE(std::abs(flux[1][2]-.5*std::norm(t))<1e-12);
    const Real step=1e-7;
    const auto boundary=solved.fields({{0,0,-step},{0,0,step},{0,0,height-step},{0,0,height+step}});
    for (auto c : {0,1,3,4}) {
        REQUIRE(std::abs(boundary(0,c)-boundary(1,c))<1e-5);
        REQUIRE(std::abs(boundary(2,c)-boundary(3,c))<1e-5);
    }
    std::vector<Vec3> samples;
    const int count=1000;
    for (int i=0; i<count; ++i) samples.push_back({0,0,height*(Real(i)+.5)/count});
    const auto f=solved.fields(samples);
    Real loss=0;
    for (int i=0; i<count; ++i)
        loss += pi/wavelength*(index*index).imag()*(std::norm(f(i,0))+std::norm(f(i,1))+std::norm(f(i,2)))*height/count;
    REQUIRE(std::abs(loss-(flux[0][2]-flux[1][2]))<1e-7);
    const std::vector<Complex> bottom{{.2,.1},{-.3,.05}};
    auto both=stack.solve({height},top,bottom), below=stack.solve({height},{},bottom);
    REQUIRE(maxAbs(both.fields(samples)-f-below.fields(samples))<2e-12);
    const auto s=stack.scattering({height});
    REQUIRE(maxAbs(both.reflected()-s.S11*Matrix(2,1,top)-s.S12*Matrix(2,1,bottom))<1e-12);
    // Zero-height films and a stack without finite layers use the lower trace.
    REQUIRE(maxAbs(stack.solve({0},top).fields({{0,0,.1}})-
        MappedStack({vacuum,vacuum},{{0,0}},{1,1},wavelength).solve({},top).fields({{0,0,.1}}))<1e-12);
    // Propagating modes survive a thick layer; evanescent zero inputs must not overflow.
    REQUIRE(maxAbs(stack.solve({1000},top).fields({{0,0,500}}))<1e-100);
}

TEST_CASE("mapped field snapshots retain real coordinate maps and reject complex-coordinate power", "[mapped]") {
    const auto basis=makeHarmonicBasisOrders(1,1,LatticeTruncation::Parallelogramic);
    const auto vacuum=tensorFourierMatricesUniform(Tensor3::isotropic(1),Tensor3::isotropic(1),basis);
    for (Real strength : {0.,.6}) {
        const CoordinateMaps maps{CoordinateMap(1,.5,.25,strength),CoordinateMap(1,.5,.2,strength)};
        // Destroy the stack immediately: the solved snapshot owns its geometry and modes.
        auto solved=[&] {
            MappedStack stack({vacuum,vacuum,vacuum},basis.orders,{1,1},.73,{.13,.07},maps);
            std::vector<Complex> top(2*basis.size()); top[0]=1; top[3]={.2,.1};
            return stack.solve({.2},top);
        }();
        const std::vector<Vec3> physical{{-.9,-.7,.1},{.9,.7,.1},{.03,-.02,.2}};
        REQUIRE(maxAbs(solved.fields(physical))>0);
        if (strength==0) {
            auto numerical=physical;
            for (auto& p:numerical) { p.x=maps[0]->numerical(p.x); p.y=maps[1]->numerical(p.y); }
            REQUIRE(maxAbs(solved.fields(physical,true)-solved.fields(numerical))<1e-13);
            const auto power=solved.poynting(physical,true), reference=solved.poynting(numerical);
            for (std::size_t i=0;i<power.size();++i)
                for (int c=0;c<3;++c) REQUIRE(std::abs(power[i][c]-reference[i][c])<1e-13);
        } else {
            REQUIRE_THROWS(solved.fields(physical,true));
            REQUIRE_THROWS(solved.poynting(physical));
            REQUIRE_THROWS(solved.flux(physical,{1,1,1},{0,0,1}));
        }
    }
}

TEST_CASE("identity mapped tensor patterns reproduce ordinary RCWA Fourier fields", "[mapped]") {
    const Real wavelength=.83;
    const auto basis=makeHarmonicBasisOrders(1,1,LatticeTruncation::Parallelogramic);
    const auto n=basis.size();
    const auto vacuum=tensorFourierMatricesUniform(Tensor3::isotropic(1),Tensor3::isotropic(1),basis);
    auto eps=Tensor3::diagonal({3,.12},{2.5,.1},{2,.08});
    eps(0,2)=eps(2,0)=.21; eps(1,2)=eps(2,1)=-.19;
    eps(0,1)=Complex{.23,.07}; eps(1,0)=Complex{.23,-.07};
    auto mu=Tensor3::diagonal({1.3,.03},{1.2,.04},{1.1,.02});
    mu(0,2)=mu(2,0)=-.06; mu(1,2)=mu(2,1)=.05;
    PatternedLayer2D layer;
    layer.thicknessUm=.3;
    layer.regions.push_back(PatternRegion::rectangle(Material::anisotropic("tensor",eps,mu),
        {.03,-.02},0,{.225,.275}));
    const auto tensor=tensorFourierMatricesPatternedLayer2d(layer,basis,wavelength);
    MappedStack stack({vacuum,tensor,vacuum},basis.orders,{1,1},wavelength);
    Matrix input(4*n,1);
    std::size_t center=0;
    for (std::size_t i=0;i<n;++i) if (basis.orders[i].m==0 && basis.orders[i].n==0) center=i;
    input(n+center,0)=1; input(2*n+center,0)=-1; // y electric, -x magnetic
    const auto coeff=solveLinear(stack.modes()[0].vectors,input);
    std::vector<Complex> top(2*n);
    for (std::size_t i=0;i<top.size();++i) top[i]=coeff(i,0);
    const std::vector<Vec3> points{{.17,.22,-.03},{.07,.05,.13},{-.31,.11,.13},{.1,-.2,.35}};
    const auto actual=stack.solve({.3},top).fields(points);
    RcwaSolver solver;
    solver.setPeriod({1,1}); solver.setHarmonicOrders(1,1,LatticeTruncation::Parallelogramic);
    solver.setWavelength(wavelength); solver.addPatternedLayer2d(layer);
    FieldPlaneRequest request;
    request.plane=FieldPlane::XZ;
    request.samplePoints=points; request.uPoints=1; request.vPoints=static_cast<int>(points.size());
    request.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Ez,
                        FieldComponent::Hx,FieldComponent::Hy,FieldComponent::Hz};
    const auto reference=solver.solveFieldGrid(request);
    for (std::size_t i=0;i<points.size();++i)
        for (std::size_t c=0;c<6;++c)
            REQUIRE(std::abs(actual(i,c)-reference.values[c*points.size()+i])<2e-11);
    MappedStack continuous({vacuum,tensor,vacuum},basis.orders,{1,1},wavelength,{}, {},FieldReconstruction::Continuous);
    solver.setFieldReconstruction(FieldReconstruction::Continuous);
    const auto expected=solver.solveFieldGrid(request);
    const auto recovered=continuous.solve({.3},top).fields(points);
    for (std::size_t i=0;i<points.size();++i)
        for (std::size_t c=0;c<6;++c)
            REQUIRE(std::abs(recovered(i,c)-expected.values[c*points.size()+i])<2e-11);
}

TEST_CASE("real and complex mapped fields satisfy the discrete Maxwell curls", "[mapped]") {
    const auto basis=makeHarmonicBasisOrders(1,1,LatticeTruncation::Parallelogramic);
    const auto n=basis.size();
    const auto vacuum=tensorFourierMatricesUniform(Tensor3::isotropic(1),Tensor3::isotropic(1),basis);
    const Real wavelength=.73, dz=1e-6;
    const std::array<Complex,2> bloch{.13,.07};
    for (Real strength : {0.,.6}) {
        const CoordinateMaps maps{CoordinateMap(1,.5,.25,strength),CoordinateMap(1,.5,.2,strength)};
        MappedStack stack({vacuum,vacuum,vacuum},basis.orders,{1,1},wavelength,bloch,maps);
        std::vector<Complex> top(2*n); top[0]=1; top[3]=Complex{.2,.1};
        const auto solved=stack.solve({.2},top);
        const auto k=mappedWavevectors(basis.orders,{1,1},wavelength,bloch,maps);
        const auto coefficients=[&](Real z) {
            std::vector<Vec3> points;
            for (int y=0;y<3;++y) for (int x=0;x<3;++x) points.push_back({Real(x)/3,Real(y)/3,z});
            const auto fields=solved.fields(points);
            Matrix fourier(n,6);
            for (std::size_t h=0;h<n;++h)
                for (std::size_t p=0;p<points.size();++p) {
                    const auto phase=std::exp(-iu*twoPi*((Real(basis.orders[h].m)+bloch[0])*points[p].x +
                                                         (Real(basis.orders[h].n)+bloch[1])*points[p].y))/Real(n);
                    for (std::size_t c=0;c<6;++c) fourier(h,c)+=phase*fields(p,c);
                }
            return fourier;
        };
        const auto f=coefficients(.1);
        // Independent finite z derivative, normalized by i*k0.
        const auto derivative=Complex{0,-wavelength/(4*pi*dz)}*(coefficients(.1+dz)-coefficients(.1-dz));
        const auto dx=k.first*f, dy=k.second*f;
        Matrix curl(n,6);
        for (std::size_t i=0;i<n;++i) {
            curl(i,0)=dy(i,2)-derivative(i,1)-f(i,3);
            curl(i,1)=derivative(i,0)-dx(i,2)-f(i,4);
            curl(i,2)=dx(i,1)-dy(i,0)-f(i,5);
            curl(i,3)=dy(i,5)-derivative(i,4)+f(i,0);
            curl(i,4)=derivative(i,3)-dx(i,5)+f(i,1);
            curl(i,5)=dx(i,4)-dy(i,3)+f(i,2);
        }
        REQUIRE(maxAbs(curl)<2e-8);
    }
}

TEST_CASE("mapped electric and magnetic sheets reproduce outgoing waves and supplied work", "[mapped]") {
    const auto vacuum=tensorFourierMatricesUniform(Tensor3::isotropic(1),Tensor3::isotropic(1),1);
    MappedStack stack({vacuum,vacuum,vacuum},{{0,0}},{1,1},.73);
    for (int component=0;component<5;++component) {
        Matrix currents(1,4);
        for (int c=0;c<4;++c)
            if (component==c || component==4) currents(0,c)=Complex{.7+.1*c,.2-.3*c};
        const auto solved=stack.solve({.4},{},{},{{.17,currents}});
        const auto jx=currents(0,0), jy=currents(0,1), mx=currents(0,2), my=currents(0,3);
        const std::vector<Vec3> points{{0,0,-.1},{0,0,.07},{0,0,.17},{0,0,.27},{0,0,.5}};
        const auto f=solved.fields(points);
        for (std::size_t i=0;i<points.size();++i) {
            const bool below=points[i].z>=.17;
            const Complex ex=below ? -(jx+my)/Real{2} : (my-jx)/Real{2};
            const Complex ey=below ? (mx-jy)/Real{2} : -(mx+jy)/Real{2};
            const auto phase=std::exp(iu*twoPi/.73*std::abs(points[i].z-.17));
            const std::array<Complex,6> expected{ex,ey,0,below ? -ey : ey,below ? ex : -ex,0};
            for (std::size_t c=0;c<6;++c) REQUIRE(std::abs(f(i,c)-phase*expected[c])<2e-13);
        }
        const auto below=solved.fields({{0,0,.17}}), above=solved.fields({{0,0,.17}},false,true);
        Real supplied=0;
        for (std::size_t c=0;c<4;++c) {
            const auto column=c<2 ? c : c+1;
            supplied-=.25*std::real(currents(0,c)*std::conj(below(0,column)+above(0,column)));
        }
        const auto outward=solved.flux({{0,0,.5}},{1},{0,0,1})+
                           solved.flux({{0,0,-.1}},{1},{0,0,-1});
        REQUIRE(std::abs(outward-supplied)<2e-13);
        REQUIRE(std::abs(solved.flux({{0,0,.17}},{1},{0,0,1})-
                         solved.flux({{0,0,.17}},{1},{0,0,1},false,true)-supplied)<2e-13);
        REQUIRE(maxAbs(solved.fields({{0,0,.07}},false,true)-solved.fields({{0,0,.07}}))==0);
    }
}

TEST_CASE("mapped sheets on interfaces and zero thickness stacks obey admittance matching", "[mapped]") {
    const auto vacuum=tensorFourierMatricesUniform(Tensor3::isotropic(1),Tensor3::isotropic(1),1);
    const auto glass=tensorFourierMatricesUniform(Tensor3::isotropic(4),Tensor3::isotropic(1),1);
    Matrix current(1,4); current(0,0)=1;
    for (const auto& heights : std::vector<std::vector<Real>>{{},{0},{0,0},{.2,0}}) {
        std::vector<TensorFourierMatrices> tensors(heights.size()+2,vacuum);
        tensors.back()=glass;
        MappedStack stack(tensors,{{0,0}},{1,1},.73);
        const Real z=heights.empty() ? 0 : heights[0];
        const auto solved=stack.solve(heights,{},{},{{z,current}});
        const auto below=solved.fields({{0,0,z}}), above=solved.fields({{0,0,z}},false,true);
        REQUIRE(std::abs(below(0,0)+Real{1}/3)<2e-13);
        REQUIRE(std::abs(above(0,0)+Real{1}/3)<2e-13);
        REQUIRE(std::abs(below(0,4)+Real{2}/3)<2e-13);
        REQUIRE(std::abs(above(0,4)-Real{1}/3)<2e-13);
        REQUIRE(std::abs(solved.poynting({{0,0,z}})[0][2]-
                         solved.poynting({{0,0,z}},false,true)[0][2]-Real{1}/6)<2e-13);
    }
}

TEST_CASE("mapped sheet splits preserve coherent illumination and merge coincident sources", "[mapped]") {
    const auto vacuum=tensorFourierMatricesUniform(Tensor3::isotropic(1),Tensor3::isotropic(1),1);
    const auto glass=tensorFourierMatricesUniform(Tensor3::isotropic(Complex{3,.2}),Tensor3::isotropic(1),1);
    MappedStack stack({vacuum,glass,vacuum},{{0,0}},{1,1},.73);
    const std::vector<Complex> top{1,Complex{.2,.3}}, bottom{Complex{-.1,.3},.4};
    const std::vector<Vec3> points{{.1,0,-.1},{0,0,0},{0,0,.03},{0,0,.1},{0,0,.2},{0,0,.3},{0,0,.4},{0,0,.5}};
    Matrix current(1,4); current(0,0)={.2,.1}; current(0,3)={-.3,.4};
    const auto incident=stack.solve({.4},top,bottom);
    const auto zero=stack.solve({.4},top,bottom,{{.1,Matrix(1,4)},{.2,Matrix(1,4)},{.3,Matrix(1,4)}});
    REQUIRE(maxAbs(zero.fields(points)-incident.fields(points))<2e-13);
    REQUIRE(maxAbs(zero.reflected()-incident.reflected())<2e-13);
    REQUIRE(maxAbs(zero.transmitted()-incident.transmitted())<2e-13);
    const std::vector<MappedCurrentSheet> sheets{{.3,current},{0,current},{.1,current},{.4,current},{.2,current}};
    auto expected=incident.fields(points);
    for (const auto& sheet : sheets) expected=expected+stack.solve({.4},{},{},{sheet}).fields(points);
    const auto combined=stack.solve({.4},top,bottom,sheets);
    REQUIRE(maxAbs(combined.fields(points)-expected)<2e-12);
    const auto cancelled=stack.solve({.4},top,bottom,{{.1,current},{.1,Complex{-1}*current}});
    REQUIRE(maxAbs(cancelled.fields(points)-incident.fields(points))<2e-13);
    const auto doubled=stack.solve({.4},{},{},{{.1,current},{.1,current}});
    REQUIRE(maxAbs(doubled.fields(points)-Complex{2}*stack.solve({.4},{},{},{{.1,current}}).fields(points))<2e-13);
}

TEST_CASE("mapped Fourier sheets enforce finite basis jumps for real and complex maps", "[mapped]") {
    const auto basis=makeHarmonicBasisOrders(1,1,LatticeTruncation::Parallelogramic);
    const auto n=basis.size();
    const auto vacuum=tensorFourierMatricesUniform(Tensor3::isotropic(1),Tensor3::isotropic(1),basis);
    const std::array<Complex,2> bloch{.13,.07};
    Matrix currents(n,4);
    for (std::size_t h=0;h<n;++h) for (std::size_t c=0;c<4;++c)
        currents(h,c)=Complex{.03*Real(h+1),-.07*Real(c+1)}/Real(h+c+1);
    for (Real strength : {0.,.6}) {
        const CoordinateMaps maps{CoordinateMap(1,.5,.25,strength),CoordinateMap(1,.5,.2,strength)};
        const auto solved=MappedStack({vacuum,vacuum,vacuum},basis.orders,{1,1},.73,bloch,maps)
            .solve({.3},{},{},{{.13,currents}});
        std::vector<Vec3> points;
        for (int y=0;y<3;++y) for (int x=0;x<3;++x) points.push_back({Real(x)/3,Real(y)/3,.13});
        const auto difference=solved.fields(points)-solved.fields(points,false,true);
        for (std::size_t p=0;p<points.size();++p) {
            std::array<Complex,4> expected{};
            for (std::size_t h=0;h<n;++h) {
                const auto phase=std::exp(iu*twoPi*((Real(basis.orders[h].m)+bloch[0])*points[p].x+
                                                    (Real(basis.orders[h].n)+bloch[1])*points[p].y));
                expected[0]-=phase*currents(h,3); expected[1]+=phase*currents(h,2);
                expected[2]+=phase*currents(h,1); expected[3]-=phase*currents(h,0);
            }
            for (std::size_t c=0;c<4;++c)
                REQUIRE(std::abs(difference(p,c<2 ? c : c+1)-expected[c])<2e-12);
        }
        if (strength!=0) {
            REQUIRE_THROWS(solved.poynting(points,false,true));
            REQUIRE_THROWS(solved.fields(points,true,true));
        } else {
            auto numerical=points;
            for (auto& p : numerical) {
                p.x=maps[0]->numerical(p.x); p.y=maps[1]->numerical(p.y);
            }
            REQUIRE(maxAbs(solved.fields(points,true,true)-solved.fields(numerical,false,true))<2e-12);
        }
    }
}

TEST_CASE("mapped sheets reject malformed currents and positions", "[mapped]") {
    const auto vacuum=tensorFourierMatricesUniform(Tensor3::isotropic(1),Tensor3::isotropic(1),1);
    MappedStack stack({vacuum,vacuum,vacuum},{{0,0}},{1,1},.73);
    for (auto z : {-1.,.3,std::numeric_limits<Real>::quiet_NaN(),std::numeric_limits<Real>::infinity()})
        REQUIRE_THROWS_AS(stack.solve({.2},{},{},{{z,Matrix(1,4)}}),std::invalid_argument);
    for (const auto& m : {Matrix(1,5),Matrix(2,4),Matrix(),Matrix(4,1)})
        REQUIRE_THROWS_AS(stack.solve({.2},{},{},{{.1,m}}),std::invalid_argument);
    Matrix current(1,4); current(0,1)={0,std::numeric_limits<Real>::infinity()};
    REQUIRE_THROWS_AS(stack.solve({.2},{},{},{{.1,current}}),std::invalid_argument);
    current(0,1)=std::numeric_limits<Real>::max();
    REQUIRE_THROWS_AS(stack.solve({.2},{},{},{{.1,current},{.1,current}}),std::invalid_argument);
}

TEST_CASE("mapped normal currents use mapped derivatives and full host tensors", "[mapped]") {
    const auto basis=makeHarmonicBasisOrders(1,1,LatticeTruncation::Parallelogramic);
    const auto n=basis.size();
    auto eps=Tensor3::isotropic(Complex{2,.1}),mu=Tensor3::isotropic(Complex{1.2,.03});
    eps(0,2)=.2; eps(1,2)=-.1; mu(0,2)=.03; mu(1,2)=.04;
    const auto medium=tensorFourierMatricesUniform(eps,mu,basis);
    Matrix current(n,6);
    for (std::size_t i=0;i<n;++i) { current(i,2)=Complex{.1,.02}/Real(i+1); current(i,5)=Complex{-.03,.01}; }
    for (Real strength : {0.,.5}) {
        CoordinateMaps maps{CoordinateMap(1,.5,.2,strength),{}};
        MappedStack stack({medium,medium,medium},basis.orders,{1,1},.73,{.13,.07},maps);
        const auto solved=stack.solve({.3},{},{},{{.14,current,std::pair{eps,mu}}});
        const auto [kx,ky]=mappedWavevectors(basis.orders,{1,1},.73,{.13,.07},maps);
        auto jz=Complex{1}/eps(2,2)*current.block(0,2,n,1), mz=Complex{1}/mu(2,2)*current.block(0,5,n,1);
        Matrix jump(n,4);
        jump.setBlock(0,0,kx*jz+mu(1,2)*mz); jump.setBlock(0,1,ky*jz-mu(0,2)*mz);
        jump.setBlock(0,2,kx*mz-eps(1,2)*jz); jump.setBlock(0,3,ky*mz+eps(0,2)*jz);
        for (Real x : {-.2,.13}) for (Real y : {-.1,.17}) {
            const auto difference=solved.fields({{x,y,.14}})-solved.fields({{x,y,.14}},false,true);
            for (std::size_t c=0;c<4;++c) {
                Complex expected{};
                for (std::size_t i=0;i<n;++i) expected+=jump(i,c)*std::exp(iu*twoPi*((basis.orders[i].m+.13)*x+(basis.orders[i].n+.07)*y));
                REQUIRE(std::abs(difference(0,c<2 ? c : c+1)-expected)<2e-12);
            }
        }
        REQUIRE_THROWS(stack.solve({.3},{},{},{{.14,current}}));
    }
}

TEST_CASE("mapped incident and current projections recover resolved samples", "[mapped]") {
    const auto basis=makeHarmonicBasisOrders(1,0,LatticeTruncation::Parallelogramic);
    const auto n=basis.size();
    const auto vacuum=tensorFourierMatricesUniform(Tensor3::isotropic(1),Tensor3::isotropic(1),basis);
    const CoordinateMaps maps{CoordinateMap(1,.5,.2),{}};
    MappedStack stack({vacuum,vacuum,vacuum},basis.orders,{1,1},.73,{.13,0},maps);
    std::vector<Vec2> xy; std::vector<Vec3> points;
    for (int j=0;j<12;++j) { xy.push_back({-.4+.8*j/12,0}); points.push_back({xy.back().x,0,0}); }
    std::vector<Complex> amplitude(2*n); amplitude[0]=1; amplitude[2]=Complex{.2,.3};
    for (bool bottom : {false,true}) {
        auto solved=stack.solve({0},bottom ? std::vector<Complex>{} : amplitude,bottom ? amplitude : std::vector<Complex>{});
        const auto f=solved.fields(points,true);
        Matrix samples(points.size(),4);
        for (std::size_t p=0;p<points.size();++p) for (std::size_t c=0;c<4;++c) samples(p,c)=f(p,c<2 ? c : c+1);
        const auto projection=stack.projectIncident(xy,samples,bottom,true);
        REQUIRE(projection.relativeResidual<2e-13);
        for (std::size_t j=0;j<2*n;++j) REQUIRE(std::abs(projection.coefficients(j,0)-amplitude[j])<2e-12);
    }
    Matrix samples(xy.size(),6);
    for (std::size_t p=0;p<xy.size();++p) for (std::size_t c=0;c<6;++c)
        samples(p,c)=Real(c+1)*std::exp(iu*twoPi*(1+.13)*maps[0]->numerical(xy[p].x));
    const auto fit=stack.projectCurrents(xy,samples,true);
    REQUIRE(fit.relativeResidual<2e-13);
    for (std::size_t j=0;j<n;++j) for (std::size_t c=0;c<6;++c)
        REQUIRE(std::abs(fit.coefficients(j,c)-(basis.orders[j].m==1 ? Complex{Real(c+1)} : Complex{}))<2e-12);
    REQUIRE_THROWS(stack.projectIncident({{0,0}},Matrix(1,4)));
    const auto point=stack.pointSheet({.6,0,.1},{1,0,0,0,0,0},true);
    const Real derivative=maps[0]->numericalDerivative(.6), dx=1e-6;
    REQUIRE(std::abs(derivative-(maps[0]->numerical(.6+dx)-maps[0]->numerical(.6-dx))/(2*dx))<1e-9);
    for (std::size_t j=0;j<n;++j)
        REQUIRE(std::abs(point.currents(j,0)-derivative*std::exp(-iu*twoPi*(Real(basis.orders[j].m)+.13)*maps[0]->numerical(.6)))<2e-13);
}

TEST_CASE("mapped material power includes electric and magnetic losses", "[mapped]") {
    const auto vacuum=tensorFourierMatricesUniform(Tensor3::isotropic(1),Tensor3::isotropic(1),1);
    const Complex eps{2,.3},mu{1.2,.1};
    const auto material=tensorFourierMatricesUniform(Tensor3::isotropic(eps),Tensor3::isotropic(mu),1);
    MappedStack stack({vacuum,material,vacuum},{{0,0}},{1,1},.73,{}, {},FieldReconstruction::Continuous);
    const auto top=stack.projectIncident({{0,0}},Matrix(1,4,{1,0,0,1}));
    const auto solved=stack.solve({.3},{top.coefficients(0,0),top.coefficients(1,0)});
    Real integral=0;
    for (int i=0;i<1000;++i) {
        const Vec3 point{0,0,(Real(i)+.5)*.3/1000};
        const auto f=solved.fields({point});
        const auto p=solved.powerDensity({point})[0];
        Real e=0,h=0;
        for (int c=0;c<3;++c) { e+=std::norm(f(0,c)); h+=std::norm(f(0,c+3)); }
        REQUIRE(std::abs(p.electricLoss-pi/.73*eps.imag()*e)<2e-13);
        REQUIRE(std::abs(p.magneticLoss-pi/.73*mu.imag()*h)<2e-13);
        integral+=(p.electricLoss+p.magneticLoss)*.3/1000;
    }
    const auto flux=solved.flux({{0,0,0}},{1},{0,0,1})-solved.flux({{0,0,.3}},{1},{0,0,1},false,true);
    REQUIRE(std::abs(integral-flux)<2e-8);
    auto opaque=material; opaque.fieldGrid.reset();
    MappedStack noGeometry({vacuum,opaque,vacuum},{{0,0}},{1,1},.73);
    REQUIRE_THROWS(noGeometry.solve({.3},{1,0}).powerDensity({{0,0,.1}}));
    REQUIRE_THROWS(MappedStack({vacuum,opaque,vacuum},{{0,0}},{1,1},.73,{}, {},FieldReconstruction::Continuous));
}

TEST_CASE("disk interface solves reproduce mapped multisource fields and clean temporary files", "[mapped][disk]") {
    const auto basis=makeHarmonicBasisOrders(1,0,LatticeTruncation::Parallelogramic);
    const auto vacuum=tensorFourierMatricesUniform(Tensor3::isotropic(1),Tensor3::isotropic(1),basis);
    const auto glass=tensorFourierMatricesUniform(Tensor3::isotropic(Complex{2.5,.1}),Tensor3::isotropic(1),basis);
    MappedStack stack({vacuum,glass,vacuum},basis.orders,{1,1},.73,{.13,0});
    Matrix current(basis.size(),4); current(0,0)=.2; current(1,3)=.3;
    const std::vector<MappedCurrentSheet> sources{{.1,current},{.15,current},{.2,current}};
    const std::vector<Complex> top{1,0,0,0,0,0},bottom{0,.1,0,0,0,0};
    const std::vector<Vec3> points{{.1,0,-.1},{0,0,.1},{.2,0,.15},{.13,0,.25},{0,0,.4}};
    const auto reference=stack.solve({.3},top,bottom,sources);
    DiskWorkspace directory;
    ComputationOptions options;
    options.fieldMemory={32768,4,directory.directory()};
    options.statistics=std::make_shared<ComputationStatistics>();
    {
        const ComputationScope scope(options);
        const auto actual=stack.solve({.3},top,bottom,sources);
        REQUIRE(maxAbs(actual.fields(points)-reference.fields(points))<2e-12);
        REQUIRE(maxAbs(actual.reflected()-reference.reflected())<2e-12);
        REQUIRE(maxAbs(actual.transmitted()-reference.transmitted())<2e-12);
    }
    REQUIRE(options.statistics->diskFieldSolves==1);
    REQUIRE(std::filesystem::is_empty(directory.directory()));
}

TEST_CASE("two dimensional tilted propagation preserves uniform Cartesian fields", "[mapped][tilt]") {
    const auto basis=makeHarmonicBasisOrders(1,1,LatticeTruncation::Parallelogramic);
    const auto n=basis.size();
    const auto vacuum=tensorFourierMatricesUniform(Tensor3::isotropic(1),Tensor3::isotropic(1),basis);
    MappedStack straight({vacuum,vacuum,vacuum},basis.orders,{1,1},.73,{.13,.07});
    MappedStack tilted({vacuum,vacuum,vacuum},basis.orders,{1,1},.73,{.13,.07},{},FieldReconstruction::Fourier,{.37,-.23});
    const auto input=straight.modes()[0].vectors.block(0,0,4*n,1);
    const auto projected=solveLinear(tilted.modes()[0].vectors,input);
    std::vector<Complex> a(2*n),b(2*n); a[0]=1;
    for (std::size_t j=0;j<2*n;++j) b[j]=projected(j,0);
    const std::vector<Vec3> points{{.1,.17,-.1},{-.13,.27,.1},{.23,-.34,.3},{.11,.22,.4}};
    REQUIRE(maxAbs(straight.solve({.3},a).fields(points)-tilted.solve({.3},b).fields(points))<2e-11);
    REQUIRE_THROWS(MappedStack({vacuum,vacuum},basis.orders,{1,1},.73,{},
        {CoordinateMap(1,.5,.2),{}},FieldReconstruction::Fourier,{.2,.1}));
    REQUIRE_THROWS(MappedStack({vacuum,vacuum},basis.orders,{1,1},.73,{},
        {},FieldReconstruction::Continuous,{.2,.1}));
}

TEST_CASE("two dimensional tilted tensor pattern agrees with refined shifted slices", "[mapped][tilt]") {
    const auto basis=makeHarmonicBasisOrders(1,1,LatticeTruncation::Parallelogramic);
    const auto n=basis.size();
    const auto vacuum=tensorFourierMatricesUniform(Tensor3::isotropic(1),Tensor3::isotropic(1),basis);
    PatternedLayer2D layer;
    layer.thicknessUm=.3;
    layer.regions.push_back(PatternRegion::rectangle(Material::constant("glass",Complex{3,.1}),
        {.03,-.02},0,{.21,.27}));
    const auto tensor=tensorFourierMatricesPatternedLayer2d(layer,basis,.73);
    const Vec2 tilt{.37,-.23};
    MappedStack exact({vacuum,tensor,vacuum},basis.orders,{1,1},.73,{}, {},FieldReconstruction::Fourier,tilt);
    Matrix input(4*n,1);
    const auto center=static_cast<std::size_t>(basis.centerIndex());
    input(n+center,0)=1; input(2*n+center,0)=-1;
    const auto solve=[&](const MappedStack& stack,const std::vector<Real>& heights) {
        const auto a=solveLinear(stack.modes()[0].vectors,input);
        std::vector<Complex> top(2*n);
        for (std::size_t j=0;j<2*n;++j) top[j]=a(j,0);
        return stack.solve(heights,top).fields({{.12,.07,-.1},{-.21,.13,.4},{.32,-.17,.4}});
    };
    const auto target=solve(exact,{.3});
    Real previous=0;
    for (int count : {8,64}) {
        std::vector<TensorFourierMatrices> layers{vacuum};
        for (int j=0;j<count;++j) {
            const Real z=(Real(j)+.5)*.3/count;
            layers.push_back(translateTensorFourierMatrices(tensor,basis,{tilt.x*z,tilt.y*z}));
        }
        layers.push_back(vacuum);
        MappedStack sliced(layers,basis.orders,{1,1},.73);
        const auto error=maxAbs(solve(sliced,std::vector<Real>(count,.3/count))-target);
        if (count==8) { previous=error; REQUIRE(error>1e-6); }
        else { REQUIRE(error<previous/40); REQUIRE(error<2e-4); }
    }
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
    const auto unweighted = projectModes(b, a, 1, {});
    const auto unitWeighted = projectModes(b, a, 1, std::vector<Real>(6, 1));
    REQUIRE(maxAbs(unweighted.coefficients - fit.coefficients) < 1e-14);
    REQUIRE(maxAbs(unitWeighted.coefficients - fit.coefficients) < 1e-14);
    auto invalid = b;
    invalid(0, 0) = std::numeric_limits<Real>::quiet_NaN();
    REQUIRE_THROWS_AS(projectModes(invalid, a, 1, {}), std::invalid_argument);
    REQUIRE_THROWS_AS(projectModes(b, a, 1, {1}), std::invalid_argument);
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
TEST_CASE("a sub-ulp secant correction preserves a converged resonance seed", "[native]") {
    const auto f = [](Complex z) { return (z - Real{6}) + Real{1e-16}; };
    const auto root = findComplexRoot(f, {6});
    REQUIRE(root.converged);
    REQUIRE(root.root == Complex{6});
    REQUIRE(root.error > 0);
    REQUIRE(root.error < std::numeric_limits<Real>::epsilon());
    RootOptions strict;
    strict.residualTolerance = 0;
    REQUIRE_FALSE(findComplexRoot(f, {6}, strict).converged);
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
    // With no row permutations, every panel must still be factored and solved.
    const auto identitySolution = disk.solve(disk.identity(n), db);
    REQUIRE(maxAbs(identitySolution.read(0, 0, n, 3) - b) < 2e-13);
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
    const auto oldDirectory = workspace.directory() / "old-scan";
    std::filesystem::create_directory(oldDirectory);
    {
        std::ofstream identity(oldDirectory / "identity", std::ios::binary);
        identity << sha256Bytes("ASYRCWA checkpoint v2\n" + sha256Bytes("configuration") +
                                "\n" + sha256Bytes("solver"));
    }
    REQUIRE_THROWS_AS(ScanStore(oldDirectory, "configuration", "solver"), std::invalid_argument);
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
