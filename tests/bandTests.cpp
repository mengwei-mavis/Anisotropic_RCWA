#include <catch2/catch_test_macros.hpp>
#include "rcwa/bands.hpp"
#include "rcwa/solver.hpp"
#include <algorithm>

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
