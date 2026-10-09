#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <algorithm>
#include <limits>
#include <memory>
#include <fstream>
#include <thread>

#include "rcwa/solver.hpp"
#include "rcwa/sparse.hpp"
#include "rcwa/modal_cache.hpp"

using namespace rcwa;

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
    REQUIRE(prepared.solveSpectrumBatch({{.1}, {.2}, {.4}}, {Polarization::TE}, 3).size() == 3);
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
    REQUIRE_THROWS_AS(solver.prepareStackSolver(), std::invalid_argument);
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
