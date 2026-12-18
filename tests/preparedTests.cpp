#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <fstream>
#include <thread>

#include "rcwa/solver.hpp"
#include "rcwa/sparse.hpp"
#include "rcwa/modal_cache.hpp"
#include "rcwa/engine.hpp"

using namespace rcwa;

TEST_CASE("prepared Mueller preserves thickness profiles archive and two-port metadata", "[prepared][polarization]") {
    RcwaSolver solver;
    solver.setHarmonicOrders(0,0,LatticeTruncation::Parallelogramic);
    solver.setWavelength(Real{.83}); solver.setIncidence(19,31);
    Tensor3 eps=Tensor3::diagonal(Real{2.2},Real{3.1},Real{2.6});
    eps(0,1)=eps(1,0)=Real{.3};
    solver.addUniformLayer(Material::anisotropic("film",eps),Real{.2});
    const auto prepared=solver.prepareStackSolver();
    DiskWorkspace temporary;
    const auto archive=temporary.directory()/"mueller.rcwa";
    prepared.save(archive);
    const auto restored=PreparedStackSolver::load(archive);
    for (const Real thickness:{Real{0},Real{.2},Real{.47}}) {
        auto changed=solver; changed.clearLayers();
        changed.addUniformLayer(Material::anisotropic("film",eps),thickness);
        const auto expected=changed.solveDiffractionMueller(std::nullopt);
        const auto actual=prepared.solveDiffractionMueller({thickness},std::nullopt);
        const auto reloaded=restored.solveDiffractionMueller({thickness},std::nullopt);
        REQUIRE(actual.size()==expected.size());
        for (std::size_t j=0;j<actual.size();++j) {
            REQUIRE(actual[j].reflected==expected[j].reflected);
            REQUIRE(actual[j].fromBottom==expected[j].fromBottom);
            for (std::size_t k=0;k<16;++k) {
                REQUIRE(std::abs(actual[j].mueller[k]-expected[j].mueller[k])<2e-12);
                REQUIRE(std::abs(reloaded[j].mueller[k]-expected[j].mueller[k])<2e-12);
            }
        }
    }
}

TEST_CASE("convergence scans require a stable window and fixed finite observables", "[convergence]") {
    auto stable=convergenceScan([](std::size_t i) {
        return std::vector<Complex>{{1+std::pow(.1,Real(i)),.2},Complex{2}};
    },8,1e-3,0,2);
    REQUIRE(stable.converged);
    REQUIRE(stable.history.size()==6);
    REQUIRE(stable.history.back().scaledChange<=1);
    REQUIRE_FALSE(stable.history[1].accepted);
    // Adjacent steps can be small while the window still drifts outside tolerance.
    const auto drift=convergenceScan([](std::size_t i) {
        return std::vector<Complex>{Real(i)*.06};
    },5,.1,0,2);
    REQUIRE_FALSE(drift.converged);
    REQUIRE(drift.history.size()==5);
    REQUIRE(drift.history.back().absoluteChange==Catch::Approx(.12));
    const auto laterFailure=convergenceScan([](std::size_t i) {
        return std::vector<Complex>{i<3?Complex{1}:Complex{2}};
    },4,0,0,2,false);
    REQUIRE(laterFailure.history[2].accepted);
    REQUIRE_FALSE(laterFailure.converged);
    REQUIRE_THROWS(convergenceScan([](std::size_t) { return std::vector<Complex>{}; },3));
    REQUIRE_THROWS(convergenceScan([](std::size_t i) { return std::vector<Complex>(i+1); },3));
    REQUIRE_THROWS(convergenceScan([](std::size_t) {
        return std::vector<Complex>{std::numeric_limits<Real>::quiet_NaN()};
    },3));
    REQUIRE_THROWS(convergenceScan([](std::size_t) {return std::vector<Complex>{1};},2));
    const auto huge=convergenceScan([](std::size_t i) {
        return std::vector<Complex>{(i%2?1:-1)*std::numeric_limits<Real>::max()};
    },3,0,.01);
    REQUIRE_FALSE(huge.converged);
    REQUIRE(std::isinf(huge.history.back().absoluteChange));
    REQUIRE(huge.history.back().scaledChange==Catch::Approx(200));
}

TEST_CASE("profile thickness updates reuse owned data and isolate shared tensors", "[prepared]") {
    PeriodicLayer2D sampled;
    sampled.cells.resize(1024, Material::constant("film", 4));
    const auto* cells = sampled.cells.data();
    LayerSpec owned = std::move(sampled);
    auto changed = layerWithThickness(std::move(owned), .7);
    REQUIRE(std::get<PeriodicLayer2D>(changed).cells.data() == cells);
    const auto copied = layerWithThickness(changed, .2);
    REQUIRE(std::get<PeriodicLayer2D>(changed).thicknessUm == .7);
    REQUIRE(std::get<PeriodicLayer2D>(copied).thicknessUm == .2);
    REQUIRE(std::get<PeriodicLayer2D>(copied).cells.size() == 1024);

    auto tensors = std::make_shared<PrecomputedPeriodicLayer2D>();
    tensors->thicknessUm = .3;
    tensors->tensors.eps[0][0] = Matrix::identity(3);
    LayerSpec shared = PrecomputedPeriodicLayer2DPtr(tensors);
    const auto same = layerWithThickness(shared, .3);
    REQUIRE(std::get<PrecomputedPeriodicLayer2DPtr>(same).get() == tensors.get());
    const auto detached = layerWithThickness(shared, .5);
    const auto& result = std::get<PrecomputedPeriodicLayer2DPtr>(detached);
    REQUIRE(result.get() != tensors.get());
    REQUIRE(result->thicknessUm == .5);
    REQUIRE(result->tensors.eps[0][0].data() == tensors->tensors.eps[0][0].data());
    REQUIRE(tensors->thicknessUm == .3);
    for (Real h : {Real{-1}, std::numeric_limits<Real>::infinity(), std::numeric_limits<Real>::quiet_NaN()}) {
        REQUIRE_THROWS_AS(layerWithThickness(shared, h), std::invalid_argument);
        REQUIRE(tensors->thicknessUm == .3);
    }
    REQUIRE_THROWS_AS(layerWithThickness(PrecomputedPeriodicLayer2DPtr{}, .2), std::invalid_argument);
}

TEST_CASE("persistent modal bases rebuild propagation for every thickness", "[cache]") {
    DiskWorkspace temporary;
    ComputationOptions options;
    options.cacheDirectory = temporary.directory();
    options.statistics = std::make_shared<ComputationStatistics>();
    ComputationScope scope(options);
    const auto eps = Tensor3::diagonal(Complex{3.4, -.02}, Complex{3.1, -.03}, Complex{2.8, -.01});
    const auto air = Tensor3::diagonal(1., 1., 1.);
    const DiagonalOperator kx({{-1.1, .01}, {.13, .01}, {1.3, .01}});
    const DiagonalOperator ky({{.21, -.02}, {.21, -.02}, {.21, -.02}});
    const auto tensors = tensorFourierMatricesBinaryGrating(.43, eps, air, air, air, 3);
    for (bool patterned : {false, true}) {
        const auto direct = [&](Real h) {
            return patterned ? computePeriodicModes(tensors, kx, ky, h, .83)
                             : computeUniformModes(eps, air, kx, ky, h, .83);
        };
        const auto cache = [&](Real h) {
            return ModalCache(patterned ? &tensors : nullptr, &eps, &air, kx, ky, .83, h);
        };
        REQUIRE_FALSE(cache(.3).load());
        cache(.3).save(direct(.3));
        for (Real h : {Real{0}, Real{.3}, Real{.67}, Real{10000}}) {
            const auto actual = cache(h).load();
            REQUIRE(actual);
            const auto expected = direct(h);
            REQUIRE(actual->gamma == expected.gamma);
            REQUIRE(actual->phase == expected.phase);
            REQUIRE(actual->propagationSubsteps == expected.propagationSubsteps);
            REQUIRE(materializeModeMatrix(*actual).data() == materializeModeMatrix(expected).data());
            REQUIRE(actual->kind == expected.kind);
            REQUIRE(actual->usesAnalyticScalarBasis == expected.usesAnalyticScalarBasis);
            REQUIRE(actual->usedYMirrorSymmetrySplit == expected.usedYMirrorSymmetrySplit);
            REQUIRE(actual->uniformBlocks.size() == expected.uniformBlocks.size());
            for (std::size_t i = 0; i < actual->uniformBlocks.size(); ++i) {
                REQUIRE(actual->uniformBlocks[i].inverse == expected.uniformBlocks[i].inverse);
                REQUIRE(actual->uniformBlocks[i].inverseReliable == expected.uniformBlocks[i].inverseReliable);
            }
        }
    }
    REQUIRE(options.statistics->cacheWrites == 2);
    REQUIRE(options.statistics->cacheMisses == 2);
    REQUIRE(options.statistics->cacheHits == 8);
    REQUIRE(options.statistics->cacheRejected == 0);
}

TEST_CASE("persistent modal keys retain exact operators and numerical policy", "[cache]") {
    DiskWorkspace temporary;
    ComputationOptions options;
    options.cacheDirectory = temporary.directory();
    ComputationScope scope(options);
    const auto air = Tensor3::diagonal(1., 1., 1.);
    const auto eps = Tensor3::diagonal(4., 3., 2.);
    const DiagonalOperator kx({-.7, .13, .9}), ky({.2, .2, .2});
    auto tensors = tensorFourierMatricesBinaryGrating(.4, eps, air, air, air, 3);
    const auto cache = [&] { return ModalCache(&tensors, nullptr, nullptr, kx, ky, .83, .3); };
    cache().save(computePeriodicModes(tensors, kx, ky, .3, .83));
    REQUIRE(cache().load());
    const auto changedBlockMisses = [&](Matrix& block) {
        const auto saved = block(0, 0);
        block(0, 0) += iu * Real{1e-20};
        REQUIRE_FALSE(cache().load());
        block(0, 0) = saved;
    };
    for (auto* blocks : {&tensors.eps, &tensors.mu, &tensors.liEpsQ, &tensors.liMuQ})
        for (auto& row : *blocks) for (auto& block : row) changedBlockMisses(block);
    changedBlockMisses(tensors.liEpsQZzInverse);
    changedBlockMisses(tensors.liMuQZzInverse);
    tensors.metadata.formulationResolution += 1;
    REQUIRE_FALSE(cache().load());
    tensors.metadata.formulationResolution -= 1;
    REQUIRE_FALSE(ModalCache(&tensors, nullptr, nullptr, kx, ky, .84, .3).load());
    REQUIRE_FALSE(ModalCache(&tensors, nullptr, nullptr, ky, kx, .83, .3).load());
    REQUIRE_FALSE(ModalCache(&tensors, nullptr, nullptr, DiagonalOperator({.13}),
                            DiagonalOperator({.2}), .83, .3).load());
    for (int policy = 0; policy < 4; ++policy) {
        auto changed = options;
        if (policy == 0) changed.symmetry.automatic = false;
        if (policy == 1) changed.symmetry.xUm = 0;
        if (policy == 2) changed.symmetry.yUm = 0;
        if (policy == 3) changed.sparseProducts = true;
        ComputationScope changedScope(changed);
        REQUIRE_FALSE(cache().load());
    }
    REQUIRE(cache().load());
    auto material = eps;
    ModalCache(nullptr, &material, &air, kx, ky, .83, .3).save(
        computeUniformModes(material, air, kx, ky, .3, .83));
    material(0, 1) = iu * Real{1e-20};
    REQUIRE_FALSE(ModalCache(nullptr, &material, &air, kx, ky, .83, .3).load());
}

TEST_CASE("persistent cache corruption falls back and read-only mode never repairs", "[cache]") {
    DiskWorkspace temporary;
    ComputationOptions options;
    options.cacheDirectory = temporary.directory() / "modes";
    options.statistics = std::make_shared<ComputationStatistics>();
    ComputationScope scope(options);
    const auto eps = Tensor3::diagonal(4., 4., 4.);
    const auto air = Tensor3::diagonal(1., 1., 1.);
    const DiagonalOperator kx({.1}), ky({.2});
    const auto modes = computeUniformModes(eps, air, kx, ky, .3, .83);
    ModalCache cache(nullptr, &eps, &air, kx, ky, .83, .3);
    {
        auto readOnly = options;
        readOnly.cacheReadOnly = true;
        ComputationScope readScope(readOnly);
        REQUIRE_FALSE(cache.load());
        cache.save(modes);
        REQUIRE_FALSE(std::filesystem::exists(options.cacheDirectory));
    }
    cache.save(modes);
    const auto path = std::filesystem::directory_iterator(options.cacheDirectory)->path();
    std::ifstream input(path, std::ios::binary);
    const std::string valid((std::istreambuf_iterator<char>(input)), {});
    input.close();
    for (int damage = 0; damage < 5; ++damage) {
        auto bytes = valid;
        if (damage == 0) bytes.clear();
        if (damage == 1) bytes.resize(bytes.size() / 2);
        if (damage == 2) bytes[0] ^= 1; // format marker
        if (damage == 3) bytes[20] ^= 1; // full input key
        if (damage == 4) bytes.back() ^= 1; // payload checksum
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        output.close();
        auto readOnly = options;
        readOnly.cacheReadOnly = true;
        {
            ComputationScope readScope(readOnly);
            REQUIRE_FALSE(cache.load());
            cache.save(modes);
            std::ifstream unchanged(path, std::ios::binary);
            REQUIRE(std::string((std::istreambuf_iterator<char>(unchanged)), {}) == bytes);
        }
        cache.save(modes);
        const auto repaired = cache.load();
        REQUIRE(repaired);
        REQUIRE(repaired->phase == modes.phase);
    }
    REQUIRE(options.statistics->cacheRejected == 5);
    REQUIRE(options.statistics->cacheWrites == 6);
    // An unwritable cache location must not interrupt the numerical path.
    auto blocked = options;
    blocked.cacheDirectory = path / "not-a-directory";
    ComputationScope blockedScope(blocked);
    ModalCache blockedCache(nullptr, &eps, &air, kx, ky, .83, .3);
    REQUIRE_FALSE(blockedCache.load());
    REQUIRE_NOTHROW(blockedCache.save(modes));
    REQUIRE(options.statistics->cacheWrites == 6);
    REQUIRE(options.statistics->cacheRejected > 5);
}

TEST_CASE("concurrent persistent cache writers publish complete modal bases", "[cache]") {
    DiskWorkspace temporary;
    ComputationOptions options;
    options.cacheDirectory = temporary.directory();
    options.statistics = std::make_shared<ComputationStatistics>();
    const auto eps = Tensor3::diagonal(4., 4., 4.);
    const auto air = Tensor3::diagonal(1., 1., 1.);
    const DiagonalOperator kx({.1}), ky({.2});
    const auto modes = computeUniformModes(eps, air, kx, ky, .3, .83);
    std::vector<std::thread> writers;
    for (int i = 0; i < 8; ++i) writers.emplace_back([&] {
        ComputationScope scope(options);
        ModalCache(nullptr, &eps, &air, kx, ky, .83, .3).save(modes);
    });
    for (auto& writer : writers) writer.join();
    ComputationScope scope(options);
    const auto hit = ModalCache(nullptr, &eps, &air, kx, ky, .83, .3).load();
    REQUIRE(hit);
    REQUIRE(hit->gamma == modes.gamma);
    REQUIRE(options.statistics->cacheWrites == 8);
    REQUIRE(options.statistics->cacheRejected == 0);
    REQUIRE(std::distance(std::filesystem::directory_iterator(temporary.directory()),
                          std::filesystem::directory_iterator{}) == 1);
}

TEST_CASE("sparse products preserve complex rectangular layouts on either side", "[matrix][sparse]") {
    Matrix a(3, 5), left(7, 3), right(5, 2);
    a(0, 1) = {2, 3}; a(1, 4) = {-.3, .7}; a(2, 0) = {1, -.4};
    for (std::size_t r = 0; r < left.rows(); ++r)
        for (std::size_t c = 0; c < left.cols(); ++c) left(r, c) = {Real(r + c), Real(r) - Real(c)};
    for (std::size_t r = 0; r < right.rows(); ++r)
        for (std::size_t c = 0; c < right.cols(); ++c) right(r, c) = {Real(r) - Real(c), Real(r + c)};
    const auto sparse = SparseMatrix::fromDense(a);
    REQUIRE(maxAbs(sparse.leftMultiply(left) - left * a) < 1e-12);
    REQUIRE(maxAbs(sparse.multiply(right) - a * right) < 1e-12);
    REQUIRE(sparse.leftMultiply(Matrix(0, 3)).cols() == 5);
    REQUIRE(sparse.multiply(Matrix(5, 0)).rows() == 3);
    REQUIRE_THROWS(sparse.leftMultiply(Matrix(2, 4)));
    REQUIRE_THROWS(sparse.multiply(Matrix(4, 2)));
}

TEST_CASE("rectangular cascades satisfy the unreduced internal continuity equations", "[prepared][ports]") {
    const auto matrix = [](std::size_t rows, std::size_t columns, Real seed) {
        Matrix out(rows, columns);
        for (std::size_t r = 0; r < rows; ++r) for (std::size_t c = 0; c < columns; ++c)
            out(r, c) = Real{.03} * Complex{std::sin(seed + r + 2*c), std::cos(seed + 2*r + c)};
        return out;
    };
    for (const auto [down, up] : {std::pair<std::size_t, std::size_t>{3, 7}, {7, 3}, {3, 3}, {0, 3}, {3, 0}}) {
        const SMatrix a{matrix(2, 4, 1), matrix(2, up, 2), matrix(down, 4, 3), matrix(down, up, 4)};
        const SMatrix b{matrix(up, down, 5), matrix(up, 6, 6), matrix(5, down, 7), matrix(5, 6, 8)};
        const auto top = matrix(4, 2, 9), bottom = matrix(6, 2, 10);
        Matrix continuity = Matrix::identity(down + up), rhs(down + up, 2);
        continuity.setBlock(0, down, -a.S22);
        continuity.setBlock(down, 0, -b.S11);
        rhs.setBlock(0, 0, a.S21 * top);
        rhs.setBlock(down, 0, b.S12 * bottom);
        const auto internal = solveLinear(continuity, rhs);
        const auto s = cascadeSelectedPorts(a, b);
        REQUIRE(maxAbs(s.S11 * top + s.S12 * bottom -
            (a.S11 * top + a.S12 * internal.block(down, 0, up, 2))) < 1e-12);
        REQUIRE(maxAbs(s.S21 * top + s.S22 * bottom -
            (b.S21 * internal.block(0, 0, down, 2) + b.S22 * bottom)) < 1e-12);
    }
}

namespace {
void requireScatteringClose(const SParameterResult& a, const SParameterResult& b) {
    REQUIRE(a.N == b.N);
    for (auto [x, y] : {std::pair{&a.S11, &b.S11}, {&a.S12, &b.S12},
                       {&a.S21, &b.S21}, {&a.S22, &b.S22}}) {
        REQUIRE(maxAbs(*x - *y) < Real{2e-9});
    }
}

RcwaSolver mixedStack(const std::vector<Real>& h, bool tensor, bool mirror) {
    RcwaSolver solver;
    solver.setWavelength(.83);
    solver.setHarmonicOrders(2, 1, LatticeTruncation::Parallelogramic);
    solver.setPeriod({1, 1});
    solver.setIncidence(mirror ? 0 : 17, mirror ? 0 : 23);
    if (mirror) {
        ComputationOptions options;
        options.symmetry.xUm = 0;
        options.symmetry.yUm = 0;
        solver.setComputationOptions(options);
    }
    auto eps = Tensor3::diagonal({3.1, .07}, {3.4, .06}, {2.9, .08});
    eps(0, 1) = {0, .12}; eps(1, 0) = {0, -.12};
    const auto ridge = tensor
        ? Material::anisotropic("tensor", eps, Tensor3::diagonal(1.1, 1.05, 1.02))
        : Material::constant("ridge", {4, .04});
    solver.setSubstrate(Material::constant("substrate", 2.25));
    PatternedLayer2D pattern;
    pattern.background = Material::air();
    pattern.periodXUm = pattern.periodYUm = 1;
    pattern.regions.push_back(PatternRegion::rectangle(ridge, {0, 0}, 0, {.225, .275}));
    const auto spacer = Material::constant("spacer", {1.7, .01});
    solver.addUniformLayer(spacer, h[0]);
    solver.addUniformLayer(Material::air(), h[1]);
    pattern.thicknessUm = h[2]; solver.addPatternedLayer2d(pattern);
    pattern.thicknessUm = h[3]; solver.addPatternedLayer2d(pattern);
    solver.addUniformLayer(Material::air(), h[4]);
    solver.addUniformLayer(spacer, h[5]);
    return solver;
}
}

TEST_CASE("persistent bases preserve mixed-stack scattering and mirror ports", "[cache]") {
    for (int route = 0; route < 3; ++route) {
        DiskWorkspace temporary;
        auto first = mixedStack({.1, .2, .3, .13, .4, .2}, route == 1, route == 2);
        const auto expected = first.solveSParameters();
        ComputationOptions options;
        if (route == 2) options.symmetry.xUm = options.symmetry.yUm = 0;
        options.cacheDirectory = temporary.directory();
        options.statistics = std::make_shared<ComputationStatistics>();
        first.setComputationOptions(options);
        requireScatteringClose(first.solveSParameters(), expected);
        REQUIRE(options.statistics->cacheWrites > 0);
        const auto writes = options.statistics->cacheWrites.load();
        const auto misses = options.statistics->cacheMisses.load();
        auto second = mixedStack({0, .4, .7, 0, .1, .8}, route == 1, route == 2);
        const auto changedThickness = second.solveSParameters();
        second.setComputationOptions(options);
        requireScatteringClose(second.solveSParameters(), changedThickness);
        requireScatteringClose(second.prepareStackSolver().solveSParameters(
            {0, .4, .7, 0, .1, .8}), changedThickness);
        REQUIRE(options.statistics->cacheHits > 0);
        REQUIRE(options.statistics->cacheWrites == writes);
        REQUIRE(options.statistics->cacheMisses == misses);
        REQUIRE(options.statistics->cacheRejected == 0);
        if (route == 2) REQUIRE(options.statistics->symmetryInterfaces > 0);
    }
}

TEST_CASE("complete prepared archives restore textures fields and loss without material callbacks", "[prepared][archive]") {
    DiskWorkspace temporary;
    const auto path=temporary.directory()/"prepared.rcwa";
    std::atomic<int> calls{};
    for (int route=0;route<8;++route) {
        INFO("archive route=" << route);
        RcwaSolver solver;
        solver.setWavelength(.83); solver.setPeriod({1,1.2});
        solver.setHarmonicOrders(1,1,LatticeTruncation::Parallelogramic);
        solver.setSubstrate(Material::constant("glass",2.25));
        if (route<3) solver=mixedStack({.1,.2,.3,.13,.4,.2},route==1,route==2);
        if (route==3) solver.addUniformLayer(Material::dispersive("frozen",[&](Real) {
            ++calls;return std::pair<Complex,Complex>{{3,.08},1};
        }),.2);
        if (route==4) {
            GratingLayer layer;layer.periodYUm=1.2;
            layer.materialRidge=Material::constant("ridge",{4,.1});
            layer.materialGroove=Material::air();
            solver.addGratingLayer(layer);
        }
        if (route==5) {
            PeriodicLayer2D layer;
            layer.periodYUm=1.2;layer.sampleCountX=layer.sampleCountY=5;
            layer.cells.resize(25,Material::air());
            layer.cells[6]=Material::constant("fill",{3,.1});
            solver.addPeriodicLayer2d(layer);
        }
        if (route==6) {
            PatternedLayer2D layer;layer.periodYUm=1.2;
            layer.background=Material::air();
            layer.regions={PatternRegion::rectangle(Material::constant("fill",{3,.1}),{},0,{.2,.3})};
            const auto geometry=makeStackBuilder(solver.state()).geometry();
            solver.addPrecomputedPeriodicLayer2d(precomputePatternedLayer2d(layer,geometry.basis,.83));
        }
        if (route==7) {
            ConductorLayer layer;layer.periodYUm=1.2;
            layer.apertures.push_back({Material::constant("fill",{2,.03}),{}, {.6,.7},2,2});
            solver.addConductorLayer(layer);solver.addConductorLayer(layer);
        }
        if (route!=1 && route!=7) solver.setFieldReconstruction(FieldReconstruction::Continuous);
        const auto prepared=solver.prepareStackSolver();
        const auto callbacks=calls.load();
        prepared.save(path,"metadata with spaces\nand unicode");
        std::string metadata;
        const auto restored=PreparedStackSolver::load(path,&metadata);
        REQUIRE(metadata=="metadata with spaces\nand unicode");
        REQUIRE(calls==callbacks);
        REQUIRE(restored.modalBasisBuilds()==prepared.modalBasisBuilds());
        REQUIRE(restored.thicknesses()==prepared.thicknesses());
        auto heights=prepared.thicknesses();
        for (auto& h:heights) h*=1.3;
        requireScatteringClose(restored.solveSParameters(heights),prepared.solveSParameters(heights));
        const PlaneWaveExcitation excitation{{.7,.2},{-.3,.4},false,{}};
        FieldPlaneRequest request;
        request.fixedUm=heights.front()/2;request.uPoints=request.vPoints=3;
        request.uMinUm=request.vMinUm=-.2;request.uMaxUm=request.vMaxUm=.2;
        request.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Ez,
                            FieldComponent::Hx,FieldComponent::Hy,FieldComponent::Hz};
        const auto expected=prepared.solveFieldGrid(heights,request,excitation);
        const auto actual=restored.solveFieldGrid(heights,request,excitation);
        REQUIRE(actual.values.size()==expected.values.size());
        for (std::size_t i=0;i<actual.values.size();++i)
            REQUIRE(std::abs(actual.values[i]-expected.values[i])<2e-9);
        const auto power=prepared.solvePowerFlux(heights,0,heights.front()/2,excitation);
        REQUIRE(restored.solvePowerFlux(heights,0,heights.front()/2,excitation).net==Catch::Approx(power.net).margin(2e-9));
        if (route==6) {
            // Persistence preserves opaque geometry's original sampling boundary.
            REQUIRE_THROWS(prepared.solveLayerAbsorption(heights,2,2,3,excitation));
            REQUIRE_THROWS(restored.solveLayerAbsorption(heights,2,2,3,excitation));
        } else {
            const auto loss=prepared.solveLayerAbsorption(heights,2,2,3,excitation);
            const auto restoredLoss=restored.solveLayerAbsorption(heights,2,2,3,excitation);
            REQUIRE(loss.size()==restoredLoss.size());
            for (std::size_t i=0;i<loss.size();++i) {
                REQUIRE(restoredLoss[i].absorbed==Catch::Approx(loss[i].absorbed).margin(2e-9));
                REQUIRE(restoredLoss[i].volumeIntegral==Catch::Approx(loss[i].volumeIntegral).margin(2e-9));
            }
        }
        const auto profile=prepared.withProfile({0},{.17},prepared.thicknesses().size()+1,prepared.thicknesses().size());
        const auto reprofile=restored.withProfile({0},{.17},restored.thicknesses().size()+1,restored.thicknesses().size());
        requireScatteringClose(profile.solveSParameters({.17}),reprofile.solveSParameters({.17}));
        REQUIRE(calls==callbacks);
    }
}

TEST_CASE("prepared archives reject truncation corruption and incompatible formats", "[prepared][archive]") {
    DiskWorkspace temporary;
    const auto path=temporary.directory()/"prepared.rcwa";
    RcwaSolver solver;
    solver.setSubstrate(Material::constant("glass",2.25));
    const auto prepared=solver.prepareStackSolver();
    prepared.save(path);
    requireScatteringClose(PreparedStackSolver::load(path).solveSParameters({}),prepared.solveSParameters({}));
    std::ifstream input(path,std::ios::binary);
    const std::string valid((std::istreambuf_iterator<char>(input)),{});
    input.close();
    // Only the current schema is accepted, even for a homogeneous profile.
    for (std::uint32_t version : {0u, 1u, 2u, 4u}) {
        auto legacy = valid;
        std::memcpy(legacy.data() + 8, &version, sizeof(version));
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        output.write(legacy.data(), legacy.size());
        output.close();
        REQUIRE_THROWS_AS(PreparedStackSolver::load(path), std::runtime_error);
    }
    for (int damage=0;damage<8;++damage) {
        auto bytes=valid;
        if (damage==0) bytes.clear();
        if (damage==1) bytes.resize(bytes.size()/2);
        if (damage==2) bytes[0]^=1;
        if (damage==3) bytes[8]^=1; // schema
        if (damage==4) bytes[12]^=1; // precision
        if (damage==5) bytes[16]^=1; // byte order
        if (damage==6) bytes.back()^=1;
        if (damage==7) bytes.push_back(0);
        std::ofstream output(path,std::ios::binary|std::ios::trunc);
        output.write(bytes.data(),bytes.size());output.close();
        REQUIRE_THROWS(PreparedStackSolver::load(path));
        prepared.save(path);
        requireScatteringClose(PreparedStackSolver::load(path).solveSParameters({}),prepared.solveSParameters({}));
    }
    REQUIRE_THROWS(prepared.save(temporary.directory())); // Failed publication must retain destination.
    REQUIRE(std::filesystem::is_directory(temporary.directory()));
    for (const auto& file:std::filesystem::directory_iterator(temporary.directory()))
        REQUIRE(file.path().extension()==".rcwa");
}

TEST_CASE("scattering memory policy automatically spills ordinary and prepared cascades", "[prepared][disk]") {
    DiskWorkspace temporary;
    const std::vector<Real> heights{.1,.2,.3,.13,.4,.2};
    auto solver=mixedStack(heights,true,false);
    const auto expected=solver.solveSParameters();
    ComputationOptions options;
    options.statistics=std::make_shared<ComputationStatistics>();
    options.symmetry.automatic=false;
    options.scatteringMemory={32768,8,temporary.directory()};
    solver.setComputationOptions(options);
    requireScatteringClose(solver.solveSParameters(),expected);
    REQUIRE(options.statistics->diskCascades>0);
    const auto first=options.statistics->diskCascades.load();
    const auto prepared=solver.prepareStackSolver();
    requireScatteringClose(prepared.solveSParameters(heights),expected);
    REQUIRE(options.statistics->diskCascades>first);
    REQUIRE(std::filesystem::is_empty(temporary.directory()));
    options.scatteringMemory.budgetBytes=1;
    REQUIRE_THROWS_AS(solver.setComputationOptions(options),std::invalid_argument);
    options.scatteringMemory.budgetBytes=4096;
    options.scatteringMemory.blockSize=0;
    REQUIRE_THROWS_AS(solver.setComputationOptions(options),std::invalid_argument);
}

TEST_CASE("prepared archives preserve the field workspace policy", "[prepared][archive][disk]") {
    RcwaSolver solver;
    solver.setPeriod({1,1}); solver.setWavelength(.73);
    solver.setHarmonicOrders(1,0,LatticeTruncation::Parallelogramic);
    solver.addUniformLayer(Material::constant("glass",Complex{2.5,.1}),.3);
    DiskWorkspace temporary;
    ComputationOptions options;
    options.fieldMemory={4096,2,temporary.directory()};
    options.statistics=std::make_shared<ComputationStatistics>();
    solver.setComputationOptions(options);
    const auto prepared=solver.prepareStackSolver();
    PlaneWaveExcitation excitation;
    const auto expected=prepared.solvePowerDensity({.3},{{0,0,.1}},excitation);
    REQUIRE(options.statistics->diskFieldSolves>0);
    const auto path=temporary.directory()/"field-policy.rcwa";
    prepared.save(path);
    std::ifstream file(path,std::ios::binary);
    file.seekg(8); std::uint32_t version{}; file.read(reinterpret_cast<char*>(&version),sizeof(version));
    REQUIRE(version==3);
    const auto restored=PreparedStackSolver::load(path);
    const auto actual=restored.solvePowerDensity({.3},{{0,0,.1}},excitation);
    REQUIRE(actual[0].electricLoss==Catch::Approx(expected[0].electricLoss).margin(1e-12));
    options.fieldMemory.budgetBytes=1;
    REQUIRE_THROWS(solver.setComputationOptions(options));
}

TEST_CASE("prepared profiles match full mixed-stack solves and concurrent batches", "[prepared]") {
    const std::vector<Polarization> pols{Polarization::TE, Polarization::TM,
                                       Polarization::LCP, Polarization::RCP};
    const std::vector<std::vector<Real>> profiles{
        {.1, .2, .3, .13, .4, .2}, {0, 0, 0, 0, 0, 0},
        {.05, 0, .6, 0, .02, .1}, {.03, .2, 30, .4, 0, .2}};
    for (int route = 0; route < 3; ++route) {
        INFO("route=" << route);
        const auto prepared = mixedStack(profiles.front(), route == 1, route == 2).prepareStackSolver();
        const auto batch = prepared.solveSpectrumBatch(profiles, pols, 3);
        REQUIRE(batch.size() == profiles.size() * pols.size());
        REQUIRE(prepared.modalBasisBuilds() < profiles.front().size());
        for (std::size_t i = 0; i < profiles.size(); ++i) {
            const auto direct = mixedStack(profiles[i], route == 1, route == 2);
            requireScatteringClose(prepared.solveSParameters(profiles[i]), direct.solveSParameters());
            const auto expected = direct.solveSpectrumOnlyForPolarizations(pols);
            for (std::size_t p = 0; p < pols.size(); ++p) {
                const auto& actual = batch[i * pols.size() + p];
                REQUIRE(actual.rTotal == Catch::Approx(expected[p].rTotal).margin(2e-10));
                REQUIRE(actual.tTotal == Catch::Approx(expected[p].tTotal).margin(2e-10));
                for (std::size_t j = 0; j < actual.rOrders.size(); ++j) {
                    REQUIRE(actual.rOrders[j] == Catch::Approx(expected[p].rOrders[j]).margin(2e-10));
                    REQUIRE(actual.tOrders[j] == Catch::Approx(expected[p].tOrders[j]).margin(2e-10));
                }
            }
        }
    }
}

TEST_CASE("prepared port selection preserves arbitrary exterior channels and internal modes", "[prepared][selected-ports]") {
    const Real tolerance=sizeof(Real)==sizeof(float)?Real{3e-4}:Real{2e-10};
    const std::vector<Real> heights{.1,.2,.3,.13,.4,.2};
    for (int route=0;route<4;++route) {
        // This fixture's mirror basis uses double-precision projection tolerances.
        // Mirror selection is checked in the double build; float checks dense and uniform routes.
        if (sizeof(Real)==sizeof(float) && route==2) continue;
        auto solver=mixedStack(heights,route==1,route==2);
        if (route==3) {
            solver.clearLayers();
            for (std::size_t i=0;i<heights.size();++i)
                solver.addUniformLayer(Material::constant("film",Complex{Real{1.8}+Real{.1}*i,Real{.04}}),heights[i]);
        }
        const auto stack=StackEngine(solver.state()).prepare();
        const ThicknessScatteringPlan plan(stack.media,solver.state().wavelengthUm);
        const auto n=2*stack.basis.size();
        const std::vector<std::size_t> topIn{n-1,0,2},bottomIn{1,n-2};
        const std::vector<std::size_t> topOut{2,0},bottomOut{n-1,1,0};
        for (const auto& profile:{heights,std::vector<Real>(heights.size(),0),std::vector<Real>(heights.size(),3)}) {
            for (bool bottom:{false,true}) {
                const auto inputs=bottom?bottomIn:std::vector<std::size_t>{};
                const auto actual=plan.tryEvaluateSelected(profile,topIn,inputs,topOut,bottomOut);
                REQUIRE(actual.has_value());
                const auto expected=selectScatteringPorts(plan.evaluate(profile),topIn,inputs,topOut,bottomOut);
                REQUIRE(maxAbs(actual->S11-expected.S11)<tolerance);
                REQUIRE(maxAbs(actual->S12-expected.S12)<tolerance);
                REQUIRE(maxAbs(actual->S21-expected.S21)<tolerance);
                REQUIRE(maxAbs(actual->S22-expected.S22)<tolerance);
            }
        }
        const auto empty=plan.tryEvaluateSelected(heights,{},{},{},{});
        REQUIRE(empty.has_value());REQUIRE(empty->S11.rows()==0);REQUIRE(empty->S22.cols()==0);
        REQUIRE_THROWS_AS(plan.tryEvaluateSelected(heights,{0,0},{},{0},{0}),std::invalid_argument);
        REQUIRE_THROWS_AS(plan.tryEvaluateSelected(heights,{n},{},{0},{0}),std::invalid_argument);
        REQUIRE_THROWS_AS(plan.tryEvaluateSelected({},topIn,bottomIn,topOut,bottomOut),std::invalid_argument);
        auto invalid=heights;invalid[0]=-1;
        REQUIRE_THROWS_AS(plan.tryEvaluateSelected(invalid,topIn,bottomIn,topOut,bottomOut),std::invalid_argument);
    }
}

TEST_CASE("compact spectra preserve independent output ordering and coherent incidence",
          "[prepared][selected-ports]") {
    const std::vector<Real> heights{.1,.2,.3,.13,.4,.2};
    const auto solver = mixedStack(heights,true,false);
    const auto stack = StackEngine(solver.state()).prepare();
    const auto full = ThicknessScatteringPlan(stack.media,solver.state().wavelengthUm).evaluate(heights);
    const auto n = stack.basis.size();
    const auto center = static_cast<std::size_t>(stack.centerIdx);
    std::vector<std::size_t> reflected, transmitted;
    for (std::size_t c=0; c<2*n; ++c) {
        if (propagatingFluxWeight(stack.media.front(),2*n+c)>0) reflected.push_back(c);
        if (propagatingFluxWeight(stack.media.back(),c)>0) transmitted.push_back(c);
    }
    std::reverse(reflected.begin(),reflected.end());
    const auto selected = selectScatteringPorts(full,{center,n+center},{},reflected,transmitted);
    const std::vector<Polarization> pols{Polarization::LCP,Polarization::TM,Polarization::RCP,Polarization::TE};
    const auto expected = computeStackEfficienciesForPolarizations(
        stack.media,stack.totalHarmonics,stack.centerIdx,pols,full);
    const auto actual = detail::selectedEfficiencies(
        stack.media,stack.totalHarmonics,stack.centerIdx,pols,selected,reflected,transmitted);
    REQUIRE(actual.size()==expected.size());
    for (std::size_t i=0; i<actual.size(); ++i) {
        REQUIRE(actual[i].R==expected[i].R);
        REQUIRE(actual[i].T==expected[i].T);
        REQUIRE(actual[i].R0==expected[i].R0);
        REQUIRE(actual[i].T0==expected[i].T0);
    }
}

TEST_CASE("Fourier grid rows agree with direct point synthesis on all planes", "[prepared][field]") {
    const std::vector<Real> heights{.1,.2,.3,.13,.4,.2};
    const auto prepared = mixedStack(heights,true,false).prepareStackSolver();
    const auto excitation = planeWavePolarization(Polarization::LCP);
    for (const auto plane : {FieldPlane::XY,FieldPlane::XZ,FieldPlane::YZ}) {
        FieldPlaneRequest grid;
        grid.plane=plane;
        grid.uMinUm=-.32; grid.uMaxUm=.48; grid.uPoints=11;
        grid.vMinUm=-.08; grid.vMaxUm=.57; grid.vPoints=7;
        grid.fixedUm=.42;
        grid.workers=2;
        grid.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Ez,FieldComponent::E,
                         FieldComponent::Hx,FieldComponent::Hy,FieldComponent::Hz,FieldComponent::H};
        const auto actual=prepared.solveFieldGrid(heights,grid,excitation);
        FieldPlaneRequest points;
        points.plane=FieldPlane::XZ;
        points.components=grid.components;
        points.vPoints=grid.uPoints*grid.vPoints;
        for (auto v : actual.vUm) for (auto u : actual.uUm) {
            if (plane==FieldPlane::XY) points.samplePoints.push_back({u,v,grid.fixedUm});
            if (plane==FieldPlane::XZ) points.samplePoints.push_back({u,grid.fixedUm,v});
            if (plane==FieldPlane::YZ) points.samplePoints.push_back({grid.fixedUm,u,v});
        }
        const auto expected=prepared.solveFieldGrid(heights,points,excitation);
        REQUIRE(actual.values.size()==expected.values.size());
        const Real tolerance=sizeof(Real)==sizeof(float) ? Real{3e-4} : Real{2e-11};
        for (std::size_t i=0; i<actual.values.size(); ++i)
            REQUIRE(std::abs(actual.values[i]-expected.values[i])<tolerance*(1+std::abs(expected.values[i])));
    }
}

TEST_CASE("prepared lossy slab matches independent Fresnel amplitudes", "[prepared]") {
    RcwaSolver solver;
    solver.setWavelength(.8);
    solver.setHarmonicOrders(0, 0);
    const Complex n{2.1, .07}, ns{1.5, 0};
    solver.setSubstrate(Material::fromIndex("substrate", ns));
    solver.addUniformLayer(Material::fromIndex("film", n), .2);
    const auto prepared = solver.prepareStackSolver();
    for (Real h : {Real{0}, Real{.1}, Real{.7}, Real{30}}) {
        const Complex phase = std::exp(iu * twoPi * n * h / Real{.8});
        const Complex r01 = (Complex{1} - n) / (Complex{1} + n);
        const Complex r12 = (n - ns) / (n + ns);
        const Complex denominator = Complex{1} + r01 * r12 * phase * phase;
        const Complex r = (r01 + r12 * phase * phase) / denominator;
        const Complex t = Real{4} * n * phase / ((Complex{1} + n) * (n + ns) * denominator);
        for (const auto& actual : prepared.solveSpectrum({h}, {Polarization::TE, Polarization::TM})) {
            REQUIRE(actual.rTotal == Catch::Approx(std::norm(r)).margin(2e-12));
            REQUIRE(actual.tTotal == Catch::Approx(ns.real() * std::norm(t)).margin(2e-12));
            REQUIRE(actual.rTotal + actual.tTotal <= 1 + 1e-12);
        }
    }
}

TEST_CASE("prepared snapshot never resamples materials and validates heights", "[prepared]") {
    auto calls = std::make_shared<std::atomic<int>>(0);
    auto enabled = std::make_shared<std::atomic<bool>>(true);
    RcwaSolver solver;
    solver.setWavelength(.8); solver.setHarmonicOrders(1, 0);
    solver.addUniformLayer(Material::dispersive("counted", [calls, enabled](Real) {
        if (!enabled->load()) throw std::runtime_error("material was re-evaluated");
        ++*calls;
        return std::pair{Complex{3.2, .03}, Complex{1, 0}};
    }), .2);
    const auto prepared = solver.prepareStackSolver();
    const int before = calls->load();
    REQUIRE(before > 0);
    enabled->store(false);
    solver.clearLayers(); solver.setWavelength(.9);
    const PlaneWaveExcitation excitation{{.8,.2}, {.1,.3}, true, {0,0}};
    REQUIRE(prepared.solvePowerDensity({.3}, {{0,0,.15}}, excitation).size() == 1);
    const auto loss = prepared.solveLayerAbsorption({.3}, 3, 3, 12, excitation);
    REQUIRE(loss.size() == 1);
    REQUIRE(std::abs(loss[0].integrationResidual) < 1e-10);
    REQUIRE(std::isfinite(prepared.solvePowerFlux({.3}, 0, .15, excitation).net));
    REQUIRE(prepared.solveSpectrumBatch({{.1}, {.2}, {.4}}, {Polarization::TE}, 3).size() == 3);
    REQUIRE_NOTHROW(prepared.solveModules({{{0}, {.2}, 3, {.13,-.17}}}));
    REQUIRE(prepared.solveObservablesBatch({{.1}, {.2}, {.4}}, excitation, 3).size() == 3);
    REQUIRE(std::isfinite(prepared.solveDirectionalThermalChannels({.3}).teEmissivity));
    REQUIRE(calls->load() == before);
    REQUIRE(prepared.thicknesses() == std::vector<Real>{.2});
    REQUIRE_THROWS_AS(prepared.solveSParameters({}), std::invalid_argument);
    REQUIRE_THROWS_AS(prepared.solveSParameters({.2, .3}), std::invalid_argument);
    for (Real h : {Real{-1}, std::numeric_limits<Real>::infinity(), std::numeric_limits<Real>::quiet_NaN()}) {
        REQUIRE_THROWS_AS(prepared.solveSParameters({h}), std::invalid_argument);
    }
    REQUIRE_THROWS_AS(prepared.solveSpectrumBatch({{.2}, {-1}}, {Polarization::TE}, 2), std::invalid_argument);
    REQUIRE(prepared.solveSpectrumBatch({}, {Polarization::TE}).empty());
    REQUIRE(prepared.solveSpectrum({.2}, {}).empty());
    solver.addConductorLayer(ConductorLayer{});
    REQUIRE_NOTHROW(solver.prepareStackSolver());
}

TEST_CASE("prepared coherent observables obey analytic slab absorption", "[prepared][thermal]") {
    RcwaSolver solver;
    solver.setWavelength(.8); solver.setHarmonicOrders(0, 0);
    const Complex n{2.1, .07}, ns{1.5, 0};
    solver.setSubstrate(Material::fromIndex("substrate", ns));
    solver.addUniformLayer(Material::fromIndex("film", n), .2);
    const auto prepared = solver.prepareStackSolver();
    const PlaneWaveExcitation excitation{{.8,.2}, {.1,.3}, false, {0,0}};
    const std::vector<std::vector<Real>> profiles{{0}, {.1}, {.7}, {30}};
    const auto results = prepared.solveObservablesBatch(profiles, excitation, 3);
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        const Complex phase = std::exp(iu * twoPi * n * profiles[i][0] / Real{.8});
        const Complex r01 = (Complex{1} - n) / (Complex{1} + n);
        const Complex r12 = (n - ns) / (n + ns);
        const Complex denominator = Complex{1} + r01 * r12 * phase * phase;
        const Complex r = (r01 + r12 * phase * phase) / denominator;
        const Complex t = Real{4} * n * phase / ((Complex{1} + n) * (n + ns) * denominator);
        const Real reflection = std::norm(r), transmission = ns.real() * std::norm(t);
        const auto& actual = results[i];
        REQUIRE(actual.spectrum.rTotal == Catch::Approx(reflection).margin(2e-12));
        REQUIRE(actual.spectrum.tTotal == Catch::Approx(transmission).margin(2e-12));
        for (Real value : {actual.thermal.teAbsorptivity, actual.thermal.tmAbsorptivity,
                actual.thermal.teEmissivity, actual.thermal.tmEmissivity,
                actual.thermal.lcpAbsorptivity, actual.thermal.rcpEmissivity})
            REQUIRE(value == Catch::Approx(1 - reflection - transmission).margin(2e-12));
    }
    REQUIRE(prepared.solveObservablesBatch({}, excitation, 0).empty());
    REQUIRE_THROWS_AS(prepared.solveObservablesBatch({}, excitation, -1), std::invalid_argument);
    REQUIRE_THROWS(prepared.solveObservablesBatch({{.2}, {-1}}, excitation, 2));
    REQUIRE_THROWS(prepared.solveIncidentSpectrum({.2}, PlaneWaveExcitation{0., 0., false, {0,0}}));
}

TEST_CASE("prepared thermal validation preserves active scattering and profile scope", "[prepared][thermal]") {
    RcwaSolver solver;
    solver.setWavelength(.8); solver.setHarmonicOrders(0, 0);
    solver.addUniformLayer(Material::constant("gain", {3., -.02}), .2);
    const auto prepared = solver.prepareStackSolver();
    const auto excitation = planeWavePolarization(Polarization::TE);
    REQUIRE(std::isfinite(prepared.solveIncidentSpectrum({.2}, excitation).rTotal));
    // A failed once-only validation must be rethrown on every thread and call.
    for (int i = 0; i < 2; ++i) {
        REQUIRE_THROWS_AS(prepared.solveObservablesBatch({{.1}, {.2}, {.3}}, excitation, 3), std::invalid_argument);
        REQUIRE_THROWS_AS(prepared.solveDirectionalThermalChannels({0}), std::invalid_argument);
    }
    REQUIRE(prepared.withProfile({}, {}).solveDirectionalThermalChannels({}).teEmissivity ==
            Catch::Approx(0).margin(1e-12));
}

TEST_CASE("prepared thermal precomputed material provenance is frozen", "[prepared][thermal]") {
    auto enabled = std::make_shared<std::atomic<bool>>(true);
    auto calls = std::make_shared<std::atomic<int>>(0);
    PatternedLayer2D layer;
    layer.background = Material::dispersive("film", [enabled, calls](Real) {
        if (!enabled->load()) throw std::runtime_error("material was re-evaluated");
        ++*calls;
        return std::pair{Complex{3.2, .03}, Complex{1, 0}};
    });
    layer.periodXUm = layer.periodYUm = 1;
    layer.thicknessUm = .2;
    const auto basis = makeHarmonicBasisOrders(1, 0, LatticeTruncation::Parallelogramic);
    auto cached = precomputePatternedLayer2d(layer, basis, .8);
    RcwaSolver solver;
    solver.setWavelength(.8); solver.setHarmonicOrders(1, 0);
    solver.addPrecomputedPeriodicLayer2d(cached);
    const auto expected = solver.solveDirectionalThermalChannels();
    const auto prepared = solver.prepareStackSolver();
    const int before = calls->load();
    enabled->store(false);
    const auto results = prepared.solveObservablesBatch({{.2}, {.2}, {.2}},
                                                       planeWavePolarization(Polarization::TE), 3);
    for (const auto& result : results)
        REQUIRE(result.thermal.teEmissivity == Catch::Approx(expected.teEmissivity).margin(1e-12));
    REQUIRE(calls->load() == before);
    // Fourier tensors alone cannot establish pointwise material passivity.
    cached.sourceMaterials.clear();
    solver.clearLayers(); solver.addPrecomputedPeriodicLayer2d(std::move(cached));
    const auto opaque = solver.prepareStackSolver();
    REQUIRE_NOTHROW(opaque.solveSParameters({.2}));
    REQUIRE_THROWS_AS(opaque.solveDirectionalThermalChannels({.2}), std::invalid_argument);
}

TEST_CASE("prepared power analysis reuses frozen modes for changed profiles and coherent ports", "[prepared][power]") {
    const std::vector<Real> original{.1,.2,.3,.13,.4,.2};
    auto source = mixedStack(original, false, false);
    source.setFieldReconstruction(FieldReconstruction::Continuous);
    const auto prepared = source.prepareStackSolver();
    for (const auto& heights : {original, std::vector<Real>{0,.1,.23,0,.2,.1}}) {
        auto direct = mixedStack(heights, false, false);
        direct.setFieldReconstruction(FieldReconstruction::Continuous);
        for (const bool bottom : {false, true}) {
            const PlaneWaveExcitation excitation{{.8,.2},{.1,.3},bottom,{0,0}};
            const auto expected = direct.solveLayerAbsorption(3,3,6,excitation);
            const auto actual = prepared.solveLayerAbsorption(heights,3,3,6,excitation);
            REQUIRE(actual.size() == expected.size());
            for (std::size_t i=0;i<actual.size();++i) {
                REQUIRE(std::abs(actual[i].absorbed-expected[i].absorbed) < 1e-10);
                REQUIRE(std::abs(actual[i].volumeIntegral-expected[i].volumeIntegral) < 1e-10);
                REQUIRE(actual[i].zUm == expected[i].zUm);
            }
            const std::vector<Vec3> points{{.04,-.03,-.1},{.04,-.03,.2},{.3,.2,1.6}};
            const auto power = prepared.solvePowerDensity(heights,points,excitation);
            const auto reference = direct.solvePowerDensity(points,excitation);
            for (std::size_t i=0;i<points.size();++i) {
                REQUIRE(std::abs(power[i].electricLoss-reference[i].electricLoss) < 1e-10);
                for (int j=0;j<3;++j)
                    REQUIRE(std::abs(power[i].poynting[j]-reference[i].poynting[j]) < 1e-10);
            }
            const auto flux = prepared.solvePowerFlux(heights,2,heights[2]/2,excitation);
            REQUIRE(std::abs(flux.net-direct.solvePowerFlux(2,heights[2]/2,excitation).net) < 1e-10);
        }
    }
    const auto excitation = planeWavePolarization(Polarization::TE);
    REQUIRE_THROWS(prepared.solveLayerAbsorption({},3,3,3,excitation));
    REQUIRE_THROWS(prepared.solveLayerAbsorption(original,0,3,3,excitation));
    REQUIRE_THROWS(prepared.solvePowerFlux(original,99,0,excitation));
    REQUIRE_THROWS(prepared.solvePowerDensity({-1,0,0,0,0,0},{{0,0,0}},excitation));
}

TEST_CASE("prepared empty stack and zero-height patterned layer retain Fresnel boundary", "[prepared]") {
    RcwaSolver solver;
    solver.setWavelength(.8); solver.setHarmonicOrders(2, 1, LatticeTruncation::Parallelogramic);
    solver.setSubstrate(Material::constant("glass", 2.25));
    const auto empty = solver.prepareStackSolver();
    requireScatteringClose(empty.solveSParameters({}), solver.solveSParameters());
    const auto result = mixedStack({.1,.2,.3,.1,.2,.3}, false, true).prepareStackSolver()
        .solveSpectrum({0,0,0,0,0,0}, {Polarization::TE, Polarization::TM});
    for (const auto& r : result) {
        REQUIRE(r.rTotal == Catch::Approx(.04).margin(2e-11));
        REQUIRE(r.tTotal == Catch::Approx(.96).margin(2e-11));
    }
}

TEST_CASE("prepared texture profiles and binary repeated modules match expansion including fields", "[prepared]") {
    const auto source = mixedStack({.1,.2,.3,.13,.4,.2}, false, false);
    const auto prepared = source.prepareStackSolver();
    const std::vector<ProfileModule> modules{{{2,0},{.12,.08},3},{{1},{.07},2},{{3},{.03},0}};
    const auto expanded = prepared.withModules(modules);
    REQUIRE(expanded.modalBasisBuilds() == 0);
    requireScatteringClose(prepared.solveModules(modules), expanded.solveSParameters(expanded.thicknesses()));
    RcwaSolver direct = source;
    direct.clearLayers();
    for (const auto& module : modules) for (std::uint64_t r=0; r<module.repetitions; ++r) {
        for (std::size_t i=0; i<module.textures.size(); ++i) {
            auto layer = source.state().layers[module.textures[i]];
            std::visit([&](auto& item) {
                if constexpr (requires { item.thicknessUm; }) item.thicknessUm = module.thicknessesUm[i];
            },layer);
            direct.addLayer(std::move(layer));
        }
    }
    requireScatteringClose(prepared.solveModules(modules), direct.solveSParameters());
    FieldPlaneRequest request;
    request.plane=FieldPlane::XZ; request.fixedUm=.1;
    request.uMinUm=-.3; request.uMaxUm=.3; request.uPoints=7;
    request.vMinUm=.02; request.vMaxUm=.73; request.vPoints=11;
    request.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Ez,FieldComponent::Hx,FieldComponent::Hy,FieldComponent::Hz};
    const auto actual=expanded.solveFieldGrid(expanded.thicknesses(),request,planeWavePolarization(Polarization::TM));
    const auto expected=direct.solveFieldGrid(request,planeWavePolarization(Polarization::TM));
    REQUIRE(actual.values.size()==expected.values.size());
    for(std::size_t i=0;i<actual.values.size();++i) REQUIRE(std::abs(actual.values[i]-expected.values[i])<2e-9);
    REQUIRE_THROWS(prepared.withProfile({99},{.1}));
    REQUIRE_THROWS(prepared.withProfile({1},{}));
    REQUIRE_THROWS(prepared.solveModules({{{2},{-.1},1}}));
    REQUIRE(prepared.withProfile({},{}).thicknesses().empty());
}

TEST_CASE("prepared texture pools reuse exterior and finite textures at fixed transverse wavevector", "[prepared]") {
    RcwaSolver solver;solver.setWavelength(.83);solver.setPeriod({1.1,1.3});solver.setHarmonicOrders(1,1);
    solver.setIncidence(17,23);
    const auto air=Material::vacuum(),glass=Material::constant("glass",2.25),film=Material::constant("film",Complex{3,.1});
    solver.setSuperstrate(air);solver.setSubstrate(air);
    solver.addUniformLayer(glass,.1);solver.addUniformLayer(film,.2);
    const auto prepared=solver.prepareStackSolver();
    const auto actual=prepared.withProfile({2,1,3},{.13,.27,.09},0,2);
    auto direct=solver;direct.clearLayers();direct.setSuperstrate(glass);
    direct.setIncidence(std::asin(std::sin(17*pi/180)/1.5)*180/pi,23);
    direct.addUniformLayer(air,.13);direct.addUniformLayer(film,.27);direct.addUniformLayer(air,.09);
    requireScatteringClose(actual.solveSParameters(actual.thicknesses()),direct.solveSParameters());
    REQUIRE(actual.modalBasisBuilds()==0);
    const auto excitation=planeWavePolarization(Polarization::TE);
    FieldPlaneRequest request;request.fixedUm=.22;request.uPoints=3;request.uMinUm=-.3;request.uMaxUm=.3;
    request.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Hz};
    const auto fields=actual.solveFieldGrid(actual.thicknesses(),request,excitation);
    const auto expected=direct.solveFieldGrid(request,excitation);
    for (std::size_t i=0;i<fields.values.size();++i) REQUIRE(std::abs(fields.values[i]-expected.values[i])<1e-10);
    REQUIRE_THROWS(prepared.withProfile({0},{.1},99,0));
}

TEST_CASE("per-layer composite loss quadrature preserves weighted volume and prepared results", "[prepared]") {
    RcwaSolver solver;solver.setWavelength(.91);solver.setPeriod({1.2,.8});solver.setHarmonicOrders(0,0);
    const auto loss=Material::constant("loss",Complex{2,.3});
    solver.addUniformLayer(loss,.2);solver.addUniformLayer(loss,.4);
    AbsorptionOptions options;options.storeDensity=true;
    options.layers={{{2,3,5},{2,1,3}},{{3,2,8},{1,2,2}}};
    const auto excitation=planeWavePolarization(Polarization::TM);
    const auto result=solver.solveLayerAbsorption(options,excitation);
    const auto prepared=solver.prepareStackSolver();
    const auto reused=prepared.solveLayerAbsorption(prepared.thicknesses(),options,excitation);
    REQUIRE(result[0].zUm.size()==15);REQUIRE(result[1].zUm.size()==16);
    for (std::size_t i=0;i<result.size();++i) {
        const auto& r=result[i];Real integral=0;
        for (std::size_t z=0;z<r.zUm.size();++z) for (std::size_t y=0;y<r.yUm.size();++y) for (std::size_t x=0;x<r.xUm.size();++x)
            integral+=r.lossDensity[(z*r.yUm.size()+y)*r.xUm.size()+x]*r.xWeightsUm[x]*r.yWeightsUm[y]*r.zWeightsUm[z]/(.8*1.2);
        REQUIRE(integral==Catch::Approx(r.volumeIntegral).margin(1e-12));
        REQUIRE(std::abs(r.integrationResidual)<1e-10);
        REQUIRE(reused[i].lossDensity==r.lossDensity);
    }
    options.layers[0].subdivisions[0]=0;
    REQUIRE_THROWS(solver.solveLayerAbsorption(options,excitation));
}

TEST_CASE("shifted repeated modules match displaced geometry with unequal exterior media", "[prepared][translation]") {
    const Vec2 period{1, 1.2};
    auto eps = Tensor3::diagonal({4,.1}, {3,.07}, {2.5,.03});
    eps(0,1) = {.12,.08}; eps(1,0) = {.12,-.08}; eps(0,2) = eps(2,0) = .09;
    const auto fill = Material::anisotropic("fill", eps, Tensor3::diagonal(1.4,1.3,1.2));
    for (int basis = 0; basis < 3; ++basis) {
        PatternedLayer2D layer;
        layer.periodXUm = period.x; layer.periodYUm = period.y; layer.thicknessUm = .13;
        layer.background = Material::air();
        layer.regions.push_back(PatternRegion::rectangle(
            basis == 2 ? Material::constant("symmetric", {4,.1}) : fill, {}, 0, {.19,.23}));
        RcwaSolver solver;
        solver.setWavelength(.91); solver.setIncidence(basis == 2 ? 0 : 17, 23);
        if (basis == 0) solver.setHarmonicRanges({-1,2,-2,1});
        else solver.setHarmonicOrders(2,1, basis == 1 ? LatticeTruncation::Circular : LatticeTruncation::Parallelogramic);
        ComputationOptions options;
        if (basis == 2) options.symmetry.xUm = options.symmetry.yUm = 0;
        solver.setComputationOptions(options);
        solver.setSuperstrate(Material::constant("superstrate", 1.21));
        solver.setSubstrate(basis == 2 ? Material::constant("substrate", 2.25) :
            Material::anisotropic("substrate", Tensor3::diagonal(2.1,2.2,2.3),
                Tensor3::diagonal(1.03,1.02,1.01)));
        solver.addPatternedLayer2d(layer);
        solver.addUniformLayer(Material::constant("gap", 1.21), .08);
        if (basis==2) solver.setFieldReconstruction(FieldReconstruction::Continuous);
        const auto prepared = solver.prepareStackSolver();
        const std::vector<ProfileModule> modules{
            {{0,1}, {.12,.08}, 3, {.13,-.17}}, {{0,0}, {.11,.19}, 2, {-.21,.11}},
            {{0}, {.04}, 0, {.3,.2}}, {{}, {}, 7, {.4,.1}}};
        auto direct = solver;
        direct.clearLayers();
        // Shifted objects no longer share the original mirror planes.
        options.symmetry = {}; options.symmetry.automatic = false;
        direct.setComputationOptions(options);
        for (const auto& module : modules) for (std::uint64_t r = 0; r < module.repetitions; ++r) {
            for (std::size_t i = 0; i < module.textures.size(); ++i) {
                if (module.textures[i] == 1) direct.addUniformLayer(Material::constant("gap", 1.21), module.thicknessesUm[i]);
                else {
                    auto moved = layer;
                    moved.thicknessUm = module.thicknessesUm[i];
                    moved.regions[0].center = module.shiftUm;
                    direct.addPatternedLayer2d(moved);
                }
            }
        }
        requireScatteringClose(prepared.solveModules(modules), direct.solveSParameters());
        const auto shifted=prepared.withModules(modules);
        requireScatteringClose(shifted.solveSParameters(shifted.thicknesses()),direct.solveSParameters());
        REQUIRE(shifted.modalBasisBuilds()==0);
        FieldPlaneRequest request;
        request.plane=FieldPlane::XZ; request.fixedUm=.03;
        request.uMinUm=-.37; request.uMaxUm=.32; request.uPoints=4;
        request.vMinUm=.03; request.vMaxUm=.95; request.vPoints=7;
        request.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Ez,
                            FieldComponent::Hx,FieldComponent::Hy,FieldComponent::Hz};
        const PlaneWaveExcitation excitation{{.8,.2},{-.1,.3},basis==2,{}};
        const auto actualField=shifted.solveFieldGrid(shifted.thicknesses(),request,excitation);
        const auto expectedField=direct.solveFieldGrid(request,excitation);
        for (std::size_t j=0;j<actualField.values.size();++j)
            REQUIRE(std::abs(actualField.values[j]-expectedField.values[j])<2e-8);
        const auto actualLoss=shifted.solveLayerAbsorption(shifted.thicknesses(),3,3,5,excitation);
        const auto expectedLoss=direct.solveLayerAbsorption(3,3,5,excitation);
        for (std::size_t j=0;j<actualLoss.size();++j) {
            REQUIRE(actualLoss[j].absorbed==Catch::Approx(expectedLoss[j].absorbed).margin(2e-8));
            REQUIRE(actualLoss[j].volumeIntegral==Catch::Approx(expectedLoss[j].volumeIntegral).margin(2e-8));
        }
        DiskWorkspace temporary;
        shifted.save(temporary.directory()/"shifted.rcwa");
        const auto restored=PreparedStackSolver::load(temporary.directory()/"shifted.rcwa");
        const auto restoredField=restored.solveFieldGrid(restored.thicknesses(),request,excitation);
        for (std::size_t j=0;j<actualField.values.size();++j)
            REQUIRE(std::abs(actualField.values[j]-restoredField.values[j])<2e-10);
        // Full-period shifts are exact no-ops, including profile expansion.
        const std::vector<ProfileModule> periodic{{{0,1}, {.12,.08}, 2, {period.x,-period.y}}};
        const auto expanded = prepared.withModules(periodic);
        requireScatteringClose(prepared.solveModules(periodic), expanded.solveSParameters(expanded.thicknesses()));
        requireScatteringClose(prepared.solveModules({{{0},{.1},0,{.2,.3}},{{},{},2,{.1,.4}}}),
            prepared.withProfile({},{}).solveSParameters({}));
        for (Real invalid : {std::numeric_limits<Real>::infinity(), std::numeric_limits<Real>::quiet_NaN()}) {
            REQUIRE_THROWS_AS(prepared.solveModules({{{0},{.1},0,{invalid,0}}}), std::invalid_argument);
            REQUIRE_THROWS_AS(prepared.withModules({{{},{},0,{0,invalid}}}), std::invalid_argument);
        }
    }
}

TEST_CASE("translated sampled and lamellar textures retain local coordinates and continuous fields", "[prepared][translation]") {
    const Vec2 shift{.23,-.17},period{1,1.2};
    auto eps=Tensor3::diagonal(Complex{3,.1},Complex{2.7,.08},Complex{2.3,.09});
    eps(0,1)=eps(1,0)=.17; eps(0,2)=eps(2,0)=.13; eps(1,2)=eps(2,1)=-.09;
    auto mu=Tensor3::diagonal(Complex{1.2,.01},Complex{1.1,.02},Complex{1.3,.03});
    mu(1,2)=mu(2,1)=.04;
    for (bool circular:{false,true}) for (bool tensor:{false,true}) for (bool sampled:{false,true}) {
        INFO("circular " << circular << ", tensor " << tensor << ", sampled " << sampled);
        const auto fill=tensor ? Material::anisotropic("fill",eps,mu) : Material::constant("fill",Complex{3,.1});
        RcwaSolver solver;solver.setWavelength(.83);solver.setPeriod(period);
        solver.setHarmonicOrders(1,1,circular ? LatticeTruncation::Circular : LatticeTruncation::Parallelogramic);
        solver.setFieldReconstruction(FieldReconstruction::Continuous);
        if (sampled) {
            PeriodicLayer2D layer;layer.periodYUm=period.y;
            layer.sampleCountX=layer.sampleCountY=5;layer.cells.resize(25,Material::air());
            layer.cells[6]=layer.cells[12]=fill;
            solver.addPeriodicLayer2d(layer);
        } else {
            GratingLayer layer;layer.periodYUm=period.y;
            layer.materialRidge=fill;layer.materialGroove=Material::air();
            solver.addGratingLayer(layer);
        }
        const auto prepared=solver.prepareStackSolver();
        const auto moved=prepared.withProfile({0},{.3},{},{},{shift});
        FieldPlaneRequest request;request.uPoints=request.vPoints=1;request.fixedUm=.13;
        request.uMinUm=request.uMaxUm=.04;request.vMinUm=request.vMaxUm=.03;
        request.components={FieldComponent::Ex,FieldComponent::Ey,FieldComponent::Ez,
                            FieldComponent::Hx,FieldComponent::Hy,FieldComponent::Hz};
        const auto excitation=planeWavePolarization(Polarization::LCP);
        const auto original=prepared.solveFieldGrid({.3},request,excitation);
        request.uMinUm+=shift.x;request.uMaxUm+=shift.x;
        request.vMinUm+=shift.y;request.vMaxUm+=shift.y;
        const auto translated=moved.solveFieldGrid({.3},request,excitation);
        for (std::size_t j=0;j<original.values.size();++j)
            REQUIRE(std::abs(original.values[j]-translated.values[j])<2e-9);
        DiskWorkspace temporary;
        moved.save(temporary.directory()/"sampled.rcwa");
        const auto loaded=PreparedStackSolver::load(temporary.directory()/"sampled.rcwa");
        const auto reloaded=loaded.solveFieldGrid({.3},request,excitation);
        for (std::size_t j=0;j<translated.values.size();++j)
            REQUIRE(std::abs(translated.values[j]-reloaded.values[j])<2e-10);
        const auto restored=moved.withProfile({0},{.3},{},{},{{-shift.x,-shift.y}});
        requireScatteringClose(restored.solveSParameters({.3}),prepared.solveSParameters({.3}));
        const auto expected=prepared.solveLayerAbsorption({.3},4,4,6,excitation);
        const auto actual=moved.solveLayerAbsorption({.3},4,4,6,excitation);
        REQUIRE(actual[0].absorbed==Catch::Approx(expected[0].absorbed).margin(2e-9));
        REQUIRE(actual[0].volumeIntegral==Catch::Approx(expected[0].volumeIntegral).margin(2e-6));
        REQUIRE_THROWS(prepared.withProfile({0},{.3},{},{},{{},{}}));
    }
}

TEST_CASE("internal decay truncation converges and exterior port selection is exact", "[prepared][ports]") {
    const std::vector<Real> heights{.1,.2,1.8,.4,.3,.1};
    const auto prepared=mixedStack(heights,false,false).prepareStackSolver();
    const auto full=prepared.solveSParameters(heights);
    const auto exact=prepared.solveTruncated(heights,0);
    REQUIRE(maxAbs(full.S11-exact.scattering.S11)<2e-10);
    REQUIRE(maxAbs(full.S21-exact.scattering.S21)<2e-10);
    const auto truncated=prepared.solveTruncated(heights,1e-10);
    REQUIRE(*std::min_element(truncated.retainedDown.begin(),truncated.retainedDown.end())<std::size_t(2*full.N));
    REQUIRE(maxAbs(full.S11-truncated.scattering.S11)<2e-8);
    REQUIRE(maxAbs(full.S21-truncated.scattering.S21)<2e-8);
    const auto selected=selectScatteringPorts(exact.scattering,{0,3},{2},{1,4,6},{5});
    REQUIRE(selected.S11.rows()==3); REQUIRE(selected.S11.cols()==2);
    REQUIRE(selected.S11(1,1)==exact.scattering.S11(4,3));
    REQUIRE(selected.S22(0,0)==exact.scattering.S22(5,2));
    REQUIRE_THROWS(selectScatteringPorts(exact.scattering,{0,0},{},{},{}));
    REQUIRE_THROWS(prepared.solveTruncated(heights,1));
}

TEST_CASE("mirror ports retain sector dimensions through interfaces and cascades", "[prepared][symmetry]") {
    for (int axes : {1,2,3}) {
        const std::vector<Real> heights{.1,.2,.3,.13,.4,.2};
        auto direct=mixedStack(heights,false,true);
        ComputationOptions fullOptions; fullOptions.symmetry.automatic=false;
        direct.setComputationOptions(fullOptions);
        const auto expected=direct.solveSParameters();
        auto reduced=direct;
        ComputationOptions options;
        if (axes&1) options.symmetry.xUm=0;
        if (axes&2) options.symmetry.yUm=0;
        options.statistics=std::make_shared<ComputationStatistics>();
        reduced.setComputationOptions(options);
        const auto prepared=reduced.prepareStackSolver();
        requireScatteringClose(prepared.solveSParameters(heights),expected);
        requireScatteringClose(reduced.solveSParameters(),expected);
        REQUIRE(options.statistics->symmetryInterfaces>0);
        REQUIRE(options.statistics->symmetryCascades>0);
        REQUIRE(options.statistics->symmetryMaxPort<std::size_t(2*expected.N));
        REQUIRE(maxAbs(prepared.solveTruncated(heights,1e-12).scattering.S11-expected.S11)<2e-9);
        const auto profile=prepared.withProfile({2,0,2},{.3,.1,.2});
        const auto reference=direct.prepareStackSolver().withProfile({2,0,2},{.3,.1,.2});
        requireScatteringClose(profile.solveSParameters(profile.thicknesses()),reference.solveSParameters(reference.thicknesses()));
    }
}

TEST_CASE("mirror scattering preserves the full-port solution at Rayleigh cutoff", "[prepared][symmetry]") {
    for (const Real wavelength : {Real{1}, Real{1}-Real{1e-10}, Real{1}+Real{1e-10}}) {
        INFO("wavelength=" << wavelength);
        RcwaSolver solver;
        solver.setWavelength(wavelength);
        solver.setPeriod({1, 1});
        solver.setHarmonicOrders(1, 1, LatticeTruncation::Parallelogramic);
        PatternedLayer2D pattern;
        pattern.background = Material::air();
        pattern.periodXUm = pattern.periodYUm = 1;
        pattern.thicknessUm = .2;
        pattern.regions.push_back(PatternRegion::rectangle(
            Material::constant("fill", {4, .01}), {0, 0}, 0, {.2, .25}));
        solver.addPatternedLayer2d(pattern);
        ComputationOptions options;
        options.symmetry.automatic = false;
        solver.setComputationOptions(options);
        const auto reference = solver.prepareStackSolver().solveSParameters({.2});
        options.symmetry.xUm = options.symmetry.yUm = 0;
        options.statistics = std::make_shared<ComputationStatistics>();
        solver.setComputationOptions(options);
        requireScatteringClose(solver.prepareStackSolver().solveSParameters({.2}), reference);
        requireScatteringClose(solver.solveSParameters(), reference);
        if (wavelength == Real{1}) {
            REQUIRE(options.statistics->symmetryInterfaces == 0);
        } else {
            REQUIRE(options.statistics->symmetryInterfaces > 0);
        }
    }
}
