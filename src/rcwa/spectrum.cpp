#include "rcwa/computation.hpp"
#include "rcwa/spectrum.hpp"
#include "rcwa/engine.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <set>
#include "rcwa/solver.hpp"

#include <cstddef>
#include <map>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "rcwa/scalar_stack.hpp"

namespace rcwa {

ConvergenceResult convergenceScan(
    const std::function<std::vector<Complex>(std::size_t)>& evaluate, std::size_t levels,
    Real absoluteTolerance, Real relativeTolerance, std::size_t stableSteps, bool stopOnConvergence) {
    if (!evaluate || !stableSteps || levels <= stableSteps ||
        !std::isfinite(absoluteTolerance) || !std::isfinite(relativeTolerance) ||
        absoluteTolerance < 0 || relativeTolerance < 0) {
        throw std::invalid_argument("convergence requires finite nonnegative tolerances and levels > stableSteps >= 1");
    }
    ConvergenceResult result;
    const auto realMagnitude = [](long double value) {
        return value > std::numeric_limits<Real>::max() ? std::numeric_limits<Real>::infinity()
                                                       : static_cast<Real>(value);
    };
    for (std::size_t i = 0; i < levels; ++i) {
        ConvergenceStep step;
        step.values = evaluate(i);
        if (step.values.empty() || (i && step.values.size() != result.history.front().values.size())) {
            throw std::invalid_argument("convergence observables must be nonempty and retain their dimensions");
        }
        for (const auto value : step.values) requireFinite(value, "convergence observable");
        step.absoluteChange = step.scaledChange = i ? 0 : std::numeric_limits<Real>::infinity();
        const auto first = i > stableSteps ? i - stableSteps : 0;
        for (std::size_t previous = first; previous < i; ++previous) {
            for (std::size_t j = 0; j < step.values.size(); ++j) {
                const std::complex<long double> old = result.history[previous].values[j], current = step.values[j];
                auto change = std::abs(current - old);
                step.absoluteChange = std::max(step.absoluteChange, realMagnitude(change));
                auto tolerance = absoluteTolerance + static_cast<long double>(relativeTolerance) *
                    std::max(std::abs(old), std::abs(current));
                if (!std::isfinite(change) || !std::isfinite(tolerance)) {
                    // long double may have double precision/range (e.g. MSVC).
                    // Scale before subtracting or taking complex magnitudes.
                    const auto scale = std::max({std::abs(old.real()), std::abs(old.imag()),
                                                 std::abs(current.real()), std::abs(current.imag())});
                    const auto a = old / scale, b = current / scale;
                    change = std::abs(b - a);
                    tolerance = absoluteTolerance / scale + static_cast<long double>(relativeTolerance) *
                        std::max(std::abs(a), std::abs(b));
                }
                const auto scaled = tolerance > 0 ? change / tolerance :
                    change == 0 ? 0 : std::numeric_limits<long double>::infinity();
                step.scaledChange = std::max(step.scaledChange, realMagnitude(scaled));
            }
        }
        step.accepted = i >= stableSteps && step.scaledChange <= 1;
        result.converged = step.accepted;
        result.history.push_back(std::move(step));
        if (result.converged && stopOnConvergence) break;
    }
    return result;
}

namespace {

[[nodiscard]] const PeriodicTensorCache* cachePtrOrNull(
    const PeriodicTensorCache& cache) noexcept {
    return cache.empty() ? nullptr : &cache;
}

struct UniqueWavelengths {
    std::vector<Real> values;
    std::vector<std::size_t> sourceIndex;
};

[[nodiscard]] UniqueWavelengths uniqueWavelengths(
    const std::vector<Real>& wavelengths) {
    UniqueWavelengths out;
    out.values.reserve(wavelengths.size());
    out.sourceIndex.reserve(wavelengths.size());
    std::unordered_map<Real, std::size_t> firstIndex;
    firstIndex.reserve(wavelengths.size());
    for (const Real wavelength : wavelengths) {
        const auto [it, inserted] = firstIndex.emplace(wavelength, out.values.size());
        if (inserted) {
            out.values.push_back(wavelength);
        }
        out.sourceIndex.push_back(it->second);
    }
    return out;
}

template<class Result>
std::vector<Result> expandWavelengths(std::vector<Result> results, const UniqueWavelengths& unique,
                                      std::size_t groups, std::size_t stride) {
    if (unique.values.size() == unique.sourceIndex.size()) return results;
    std::vector<Result> out;
    out.reserve(checkedProduct(checkedProduct(groups, unique.sourceIndex.size(), "spectrum result"),
                               stride, "spectrum result"));
    for (std::size_t group = 0; group < groups; ++group) {
        for (auto index : unique.sourceIndex) {
            const auto first = results.begin() + (group * unique.values.size() + index) * stride;
            out.insert(out.end(), first, first + stride);
        }
    }
    return out;
}

struct AngleSolveGroup {
    std::size_t primaryIndex{};
    std::optional<std::size_t> mirrorIndex;
};

[[nodiscard]] std::vector<AngleSolveGroup> makeAngleSolveGroups(
    const std::vector<Real>& angles) {
    std::vector<AngleSolveGroup> groups;
    groups.reserve(angles.size());
    std::unordered_map<Real, std::vector<std::size_t>> unmatchedGroups;
    unmatchedGroups.reserve(angles.size());
    for (std::size_t index = 0; index < angles.size(); ++index) {
        const Real angle = angles[index];
        if (angle == Real{0}) {
            groups.push_back({index, std::nullopt});
            continue;
        }
        auto mirror = unmatchedGroups.find(-angle);
        if (mirror != unmatchedGroups.end() && !mirror->second.empty()) {
            groups[mirror->second.back()].mirrorIndex = index;
            mirror->second.pop_back();
            continue;
        }
        unmatchedGroups[angle].push_back(groups.size());
        groups.push_back({index, std::nullopt});
    }
    return groups;
}

struct AngleGrid {
    const SolverState& state;
    const StackBuilder& builder;
    const std::vector<Real>& angles;
    Real phiDeg;
    const std::vector<Real>& wavelengths;

    [[nodiscard]] std::size_t jobCount(const char* label) const {
        return checkedProduct(angles.size(), wavelengths.size(), label);
    }
};

template<class SolveGroup>
void runCachedJobs(const AngleGrid& grid, int workers, std::size_t jobs, SolveGroup solve) {
    const auto& builder = grid.builder;
    const auto& waves = grid.wavelengths;
    const bool periodic = builder.hasPeriodicLayers();
    const bool dynamic = builder.hasDynamicPeriodicLayers();
    const bool dispersive = builder.hasDispersiveMaterials() ||
        grid.state.superstrate.isDispersive() || grid.state.substrate.isDispersive();
    const auto staticCache = periodic ? builder.makeStaticPeriodicCache(waves.front()) : PeriodicTensorCache{};
    const auto* shared = cachePtrOrNull(staticCache);

    // Pair opposite angles only when a shared wavelength or a mirrored stack can be reused.
    const auto groups = grid.angles.size() > 1 && (periodic || dispersive)
        ? makeAngleSolveGroups(grid.angles) : std::vector<AngleSolveGroup>{};
    const bool paired = !groups.empty() && groups.size() < grid.angles.size();
    if (groups.empty() || (!dynamic && !dispersive && !paired)) {
        runIndexedJobs(jobs, workers, [&](std::size_t job) {
            solve(AngleSolveGroup{job / waves.size(), std::nullopt}, job % waves.size(), shared);
        });
        return;
    }

    if (!dynamic) {
        const auto count = checkedProduct(waves.size(), groups.size(), "wavelength-group solve");
        runIndexedJobs(count, workers, [&](std::size_t job) {
            solve(groups[job % groups.size()], job / groups.size(), shared);
        });
        return;
    }

    const auto makeCache = [&](std::size_t index) {
        return builder.makePeriodicTensorCache(waves[index], shared);
    };
    const int workerCount = boundedWorkerCount(workers, jobs);
    if (workerCount <= boundedWorkerCount(workers, waves.size())) {
        runIndexedJobs(waves.size(), workers, [&](std::size_t index) {
            const auto cache = makeCache(index);
            for (const auto& group : groups) solve(group, index, cachePtrOrNull(cache));
        });
        return;
    }

    // With more workers than wavelengths, prefetch just enough caches to parallelize angles.
    const auto tileSize = 1 + (workerCount - 1) / groups.size();
    for (std::size_t begin = 0; begin < waves.size(); begin += tileSize) {
        const auto size = std::min(tileSize, waves.size() - begin);
        std::vector<PeriodicTensorCache> caches(size);
        runIndexedJobs(size, workers, [&](std::size_t i) {
            caches[i] = makeCache(begin + i);
        });
        const auto count = checkedProduct(size, groups.size(), "cached wavelength-group solve");
        runIndexedJobs(count, workers, [&](std::size_t job) {
            const auto i = job / groups.size();
            solve(groups[job % groups.size()], begin + i, cachePtrOrNull(caches[i]));
        });
    }
}

struct AnglePoint {
    std::size_t angleIndex;
    std::size_t wavelengthIndex;
    Real thetaDeg;
    Real wavelengthUm;
};

template<class TryScalar, class ConsumePrepared>
void runAngleGrid(const AngleGrid& grid, int workers, std::size_t jobs,
                  TryScalar tryScalar, ConsumePrepared consumePrepared) {
    runCachedJobs(grid, workers, jobs, [&](const AngleSolveGroup& group, std::size_t w,
                                           const PeriodicTensorCache* cache) {
        const auto point = [&](std::size_t a) {
            return AnglePoint{a, w, grid.angles[a], grid.wavelengths[w]};
        };
        const auto prepare = [&](const AnglePoint& p, const PreparedStack* mirror) {
            return grid.builder.prepare(p.wavelengthUm, p.thetaDeg, grid.phiDeg,
                grid.state.superstrate, grid.state.substrate, cache, false, mirror);
        };

        const auto primary = point(group.primaryIndex);
        std::optional<PreparedStack> source;
        if (!tryScalar(primary)) {
            source = prepare(primary, nullptr);
            consumePrepared(primary, *source);
        }
        if (group.mirrorIndex) {
            const auto mirror = point(*group.mirrorIndex);
            if (!tryScalar(mirror))
                consumePrepared(mirror, prepare(mirror, source ? &*source : nullptr));
        }
    });
}

template<bool TotalsOnly>
using BatchResult = std::conditional_t<TotalsOnly, SpectrumTotalsResult, SpectrumResult>;

// Both layouts solve all polarizations of an angle together. Only their output indices differ.
template<bool TotalsOnly, class PolarizationsAt, class Store>
void runSpectrumJobs(const AngleGrid& grid, int workers, std::size_t jobs,
                     PolarizationsAt polarizationsAt, Store store) {
    const auto save = [&](const AnglePoint& point, const auto& geometry, auto&& diffraction) {
        for (std::size_t i = 0; i < diffraction.size(); ++i) {
            if constexpr (TotalsOnly) {
                store(point, i, makeSpectrumTotalsResult(geometry, std::move(diffraction[i]),
                    point.wavelengthUm, point.thetaDeg, grid.phiDeg));
            } else {
                store(point, i, makeSpectrumResult(geometry, std::move(diffraction[i]),
                    point.wavelengthUm, point.thetaDeg, grid.phiDeg));
            }
        }
    };
    const auto tryScalar = [&](const AnglePoint& point) {
        const auto& pols = polarizationsAt(point.angleIndex);
        const auto& geometry = grid.builder.geometry();
        if constexpr (TotalsOnly) {
            auto totals = solveUniformScalarTotals(grid.state, point.wavelengthUm,
                point.thetaDeg, grid.phiDeg, pols);
            if (!totals) return false;
            save(point, geometry, *totals);
        } else {
            auto spectra = solveUniformScalarSpectra(grid.state, geometry, point.wavelengthUm,
                point.thetaDeg, grid.phiDeg, pols);
            if (!spectra) return false;
            save(point, geometry, *spectra);
        }
        return true;
    };
    const auto solvePrepared = [&](const AnglePoint& point, const PreparedStack& stack) {
        const auto& pols = polarizationsAt(point.angleIndex);
        if constexpr (TotalsOnly) {
            save(point, stack, computeStackTotalsForPolarizations(
                stack.media, stack.totalHarmonics, stack.centerIdx, pols));
        } else {
            save(point, stack, computeStackEfficienciesForPolarizations(
                stack.media, stack.totalHarmonics, stack.centerIdx, pols));
        }
    };
    runAngleGrid(grid, workers, jobs, tryScalar, solvePrepared);
}

template<bool TotalsOnly>
std::vector<BatchResult<TotalsOnly>> runAngleSweep(
    const SolverState& state,
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) {
    const ComputationScope scope(state.computation);
    if (thetaDegs.empty() || wavelengthsUm.empty()) return {};

    const auto pols = polarizations.empty() ? std::vector<Polarization>{state.pol} : polarizations;
    const auto builder = makeStackBuilder(state);
    const auto unique = uniqueWavelengths(wavelengthsUm);
    const AngleGrid grid{state, builder, thetaDegs, phiDeg, unique.values};
    const auto jobs = grid.jobCount("spectrum job");
    std::vector<BatchResult<TotalsOnly>> out(checkedProduct(jobs, pols.size(), "spectrum result"));
    runSpectrumJobs<TotalsOnly>(grid, workers, jobs,
        [&](std::size_t) -> const auto& { return pols; },
        [&](const AnglePoint& point, std::size_t pol, auto result) {
            const auto job = point.angleIndex * grid.wavelengths.size() + point.wavelengthIndex;
            out[job * pols.size() + pol] = std::move(result);
        });
    return expandWavelengths(std::move(out), unique, thetaDegs.size(), pols.size());
}

struct AngleRequests {
    std::vector<Polarization> polarizations;
    std::vector<std::vector<std::size_t>> indicesByPol;
};

struct GroupedRequests {
    std::vector<Real> angles;
    std::vector<AngleRequests> byAngle;
};

GroupedRequests groupRequests(const std::vector<SpectrumAnglePolarization>& requests) {
    GroupedRequests groups;
    std::unordered_map<Real, std::size_t> angleIndex;
    angleIndex.reserve(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto& request = requests[i];
        const auto [it, inserted] = angleIndex.emplace(request.thetaDeg, groups.angles.size());
        if (inserted) {
            groups.angles.push_back(request.thetaDeg);
            groups.byAngle.emplace_back();
        }
        auto& group = groups.byAngle[it->second];
        auto& pols = group.polarizations;
        const auto found = std::find(pols.begin(), pols.end(), request.polarization);
        const auto index = static_cast<std::size_t>(found - pols.begin());
        if (found == pols.end()) {
            pols.push_back(request.polarization);
            group.indicesByPol.emplace_back();
        }
        group.indicesByPol[index].push_back(i);
    }
    return groups;
}

template<bool TotalsOnly>
std::vector<BatchResult<TotalsOnly>> runAnglePolarizationSweep(
    const SolverState& state,
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    int workers) {
    const ComputationScope scope(state.computation);
    if (requests.empty() || wavelengthsUm.empty()) return {};

    const auto builder = makeStackBuilder(state);
    const auto unique = uniqueWavelengths(wavelengthsUm);
    const auto groups = groupRequests(requests);
    const AngleGrid grid{state, builder, groups.angles, phiDeg, unique.values};
    const auto count = checkedProduct(requests.size(), unique.values.size(), "spectrum pair result");
    std::vector<BatchResult<TotalsOnly>> out(count);
    runSpectrumJobs<TotalsOnly>(grid, workers, grid.jobCount("spectrum pair job"),
        [&](std::size_t angle) -> const auto& { return groups.byAngle[angle].polarizations; },
        [&](const AnglePoint& point, std::size_t pol, auto result) {
            const auto& indices = groups.byAngle[point.angleIndex].indicesByPol[pol];
            for (std::size_t i = 1; i < indices.size(); ++i)
                out[indices[i] * grid.wavelengths.size() + point.wavelengthIndex] = result;
            out[indices.front() * grid.wavelengths.size() + point.wavelengthIndex] = std::move(result);
        });
    return expandWavelengths(std::move(out), unique, requests.size(), 1);
}

SpectrumThermalBatchResult runThermalSweep(
    const SolverState& state,
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) {
    const ComputationScope scope(state.computation);
    if (thetaDegs.empty() || wavelengthsUm.empty()) return {};

    const auto pols = polarizations.empty() ? std::vector<Polarization>{state.pol} : polarizations;
    const auto builder = makeStackBuilder(state);
    const auto unique = uniqueWavelengths(wavelengthsUm);
    runIndexedJobs(unique.values.size(), workers, [&](std::size_t index) {
        builder.validateThermalPassivity(unique.values[index], state.superstrate, state.substrate);
    });

    const AngleGrid grid{state, builder, thetaDegs, phiDeg, unique.values};
    const auto jobs = grid.jobCount("combined spectrum/thermal job");
    SpectrumThermalBatchResult out;
    out.spectra.resize(checkedProduct(jobs, pols.size(), "combined spectrum result"));
    out.thermalChannels.resize(jobs);
    runAngleGrid(grid, workers, jobs, [](const AnglePoint&) { return false; },
        [&](const AnglePoint& point, const PreparedStack& stack) {
            auto combined = computeStackTotalsAndTopDirectionalThermalChannels(
                stack.media, stack.totalHarmonics, stack.centerIdx, pols);
            const auto job = point.angleIndex * grid.wavelengths.size() + point.wavelengthIndex;
            for (std::size_t i = 0; i < combined.spectra.size(); ++i) {
                out.spectra[job * pols.size() + i] = makeSpectrumTotalsResult(
                    stack, std::move(combined.spectra[i]), point.wavelengthUm, point.thetaDeg, phiDeg);
            }
            out.thermalChannels[job] = makeDirectionalThermalChannelResult(
                projectThermalChannels(combined.thermal, stack.totalHarmonics, stack.centerIdx),
                stack, point.wavelengthUm, point.thetaDeg, phiDeg);
        });
    out.spectra = expandWavelengths(std::move(out.spectra), unique, thetaDegs.size(), pols.size());
    out.thermalChannels = expandWavelengths(std::move(out.thermalChannels), unique, thetaDegs.size(), 1);
    return out;
}

}

std::vector<SpectrumResult> RcwaSolver::solveSpectrumBatchOnly(
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    return runAngleSweep<false>(
        mState,
        {mState.thetaDeg},
        mState.phiDeg,
        wavelengthsUm,
        polarizations,
        workers);
}

std::vector<SpectrumResult> RcwaSolver::solveSpectrumBatchForAngles(
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    return runAngleSweep<false>(
        mState, thetaDegs, phiDeg, wavelengthsUm, polarizations, workers);
}

std::vector<SpectrumResult> RcwaSolver::solveSpectrumBatchForAnglePolarizations(
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    int workers) const {
    return runAnglePolarizationSweep<false>(
        mState, requests, phiDeg, wavelengthsUm, workers);
}

std::vector<SpectrumTotalsResult> RcwaSolver::solveSpectrumBatchTotalsOnly(
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    return runAngleSweep<true>(
        mState,
        {mState.thetaDeg},
        mState.phiDeg,
        wavelengthsUm,
        polarizations,
        workers);
}

std::vector<SpectrumTotalsResult> RcwaSolver::solveSpectrumBatchTotalsForAngles(
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    return runAngleSweep<true>(
        mState, thetaDegs, phiDeg, wavelengthsUm, polarizations, workers);
}

std::vector<SpectrumTotalsResult>
RcwaSolver::solveSpectrumBatchTotalsForAnglePolarizations(
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    int workers) const {
    return runAnglePolarizationSweep<true>(
        mState, requests, phiDeg, wavelengthsUm, workers);
}

SpectrumThermalBatchResult RcwaSolver::solveSpectrumThermalBatchForAngles(
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    return runThermalSweep(
        mState, thetaDegs, phiDeg, wavelengthsUm, polarizations, workers);
}

std::vector<PairedSpectrumRow>
combineDirectionalSpectra(const std::vector<DirectionalSpectrumRow> &spectrum,
                          const std::vector<DirectionalSpectrumRow> &forward,
                          const std::vector<DirectionalSpectrumRow> &reverse, Real forwardAngle,
                          Real reverseAngle) {
    requireFinite(forwardAngle, "forward angle");
    requireFinite(reverseAngle, "reverse angle");
    constexpr Real angleTolerance = 1e-10, powerTolerance = 1e-8;
    if (std::abs(forwardAngle - reverseAngle) <= 2 * angleTolerance)
        throw std::invalid_argument("directional angles must be distinct");
    using Key = std::pair<Real, std::string>;
    using Group = std::map<Key, const DirectionalSpectrumRow *>;
    Group f, r, fc, rc;
    const auto insert = [&](Group &group, const DirectionalSpectrumRow &row) {
        requirePositive(row.wavelength, "wavelength");
        requireFinite(row.theta, "angle");
        requireFinite(row.phi, "phi");
        if (row.harmonics <= 0)
            throw std::invalid_argument("positive harmonic count required");
        if (!group.emplace(Key{row.wavelength, row.polarization}, &row).second)
            throw std::invalid_argument("duplicate spectral channel");
    };
    for (const auto &row : spectrum) {
        if (std::abs(row.theta - forwardAngle) <= angleTolerance)
            insert(f, row);
        else if (std::abs(row.theta - reverseAngle) <= angleTolerance)
            insert(r, row);
        else
            throw std::invalid_argument("unexpected spectrum angle");
    }
    for (const auto &row : forward) {
        if (std::abs(row.theta - forwardAngle) > angleTolerance)
            throw std::invalid_argument("unexpected forward thermal angle");
        insert(fc, row);
    }
    for (const auto &row : reverse) {
        if (std::abs(row.theta - reverseAngle) > angleTolerance)
            throw std::invalid_argument("unexpected reverse thermal angle");
        insert(rc, row);
    }
    if (f.size() != r.size() || f.size() != fc.size() || f.size() != rc.size())
        throw std::invalid_argument("directional spectrum keys differ");
    const auto checked = [&](const DirectionalSpectrumRow &raw, const DirectionalSpectrumRow &thermal) {
        auto out = raw;
        for (auto v : {raw.reflection, raw.transmission, raw.absorption, thermal.absorption,
                       thermal.emissivity, thermal.incidentScattering})
            if (!std::isfinite(v) || v < -powerTolerance || v > 1 + powerTolerance)
                throw std::invalid_argument("spectral power outside [0,1]");
        if (std::abs(raw.reflection + raw.transmission + raw.absorption - 1) > powerTolerance)
            throw std::invalid_argument("raw energy balance failed");
        out.transmission = thermal.incidentScattering - raw.reflection;
        out.absorption = thermal.absorption;
        if (out.transmission < -powerTolerance || out.transmission > 1 + powerTolerance ||
            std::abs(out.absorption - (raw.absorption + raw.transmission - out.transmission)) >
                powerTolerance)
            throw std::invalid_argument("radiative power partition mismatch");
        if (raw.harmonics != thermal.harmonics || std::abs(raw.phi - thermal.phi) > angleTolerance)
            throw std::invalid_argument("spectrum and thermal geometry differ");
        return out;
    };
    std::vector<PairedSpectrumRow> out;
    out.reserve(f.size());
    for (auto [key, row] : f) {
        if (!r.count(key) || !fc.count(key) || !rc.count(key))
            throw std::invalid_argument("missing spectral channel");
        const auto &back = *r.at(key);
        if (row->harmonics != back.harmonics || std::abs(row->phi - back.phi) > angleTolerance)
            throw std::invalid_argument("forward/reverse geometry differs");
        PairedSpectrumRow p;
        p.forward = checked(*row, *fc.at(key));
        p.reverse = checked(back, *rc.at(key));
        p.emissivitySame = rc.at(key)->emissivity;
        p.emissivityReverse = fc.at(key)->emissivity;
        p.contrast = std::abs(p.forward.absorption - p.emissivitySame);
        p.conservation = p.forward.reflection + p.forward.transmission + p.forward.absorption;
        p.reverseConservation = p.reverse.reflection + p.reverse.transmission + p.reverse.absorption;
        out.push_back(std::move(p));
    }
    return out;
}

namespace {
void validateBounds(const std::array<Real, 4> &b) {
    for (auto v : b)
        requireFinite(v, "bound");
    if (b[0] >= b[1] || b[2] >= b[3])
        throw std::invalid_argument("bounds must define a finite rectangle");
}
bool inside(Complex z, const std::optional<std::array<Real, 4>> &b) {
    return !b ||
           (z.real() >= (*b)[0] && z.real() <= (*b)[1] && z.imag() >= (*b)[2] && z.imag() <= (*b)[3]);
}
}
void validateRootOptions(const RootOptions& o) {
    requirePositive(o.tolerance, "root tolerance");
    requireFinite(o.residualTolerance, "residual tolerance");
    if (o.residualTolerance < 0 || o.maxIterations < 1)
        throw std::invalid_argument("invalid root options");
    if (o.bounds)
        validateBounds(*o.bounds);
}
RootResult findComplexRoot(const ComplexFunction &f, std::vector<Complex> seeds, const RootOptions &o) {
    validateRootOptions(o);
    if (seeds.empty() || seeds.size() > 3)
        throw std::invalid_argument("invalid root seeds");
    for (std::size_t j = 0; j < seeds.size(); ++j) {
        requireFinite(seeds[j], "seed");
        if (!inside(seeds[j], o.bounds))
            throw std::invalid_argument("seed outside bounds");
        for (std::size_t k = 0; k < j; ++k)
            if (seeds[j] == seeds[k])
                throw std::invalid_argument("duplicate seed");
    }
    RootResult out;
    out.error = std::numeric_limits<Real>::infinity();
    out.root = seeds.front();
    out.value = {out.error, 0};
    out.status = "iteration_limit";
    Complex z = seeds.front();
    std::size_t nextSeed = 1;
    std::vector<std::pair<Complex, Complex>> samples;
    for (int iteration = 1; iteration <= o.maxIterations; ++iteration) {
        Complex value = f(z);
        out.history.emplace_back(z, value);
        out.iterations = iteration;
        if (!isFinite(value)) {
            out.status = "nonfinite_function";
            break;
        }
        if (std::abs(value) < std::abs(out.value)) {
            out.root = z;
            out.value = value;
        }
        if (value == Complex{} || (std::abs(value) <= o.residualTolerance &&
                                   out.error <= o.tolerance * std::max(Real{1}, std::abs(z)))) {
            out.root = z;
            out.value = value;
            out.residual = std::abs(value);
            if (value == Complex{})
                out.error = 0;
            out.converged = true;
            out.status = "converged";
            return out;
        }
        samples.emplace_back(z, value);
        std::stable_sort(samples.begin(), samples.end(),
                         [](auto a, auto b) { return std::abs(a.second) < std::abs(b.second); });
        if (samples.size() > 3)
            samples.resize(3);
        Complex next;
        std::optional<Real> secantError;
        if (nextSeed < seeds.size())
            next = seeds[nextSeed++];
        else if (samples.size() == 1)
            next = z + Real{1e-4} * std::max(Real{1}, std::abs(z)) *
                           (o.analytic ? Complex{1} : Complex{1, 1});
        else {
            Real scale = 0;
            Complex center{};
            for (auto [zz, ff] : samples) {
                scale = std::max(scale, std::abs(ff));
                center += zz;
            }
            center /= Real(samples.size());
            Real span = 0;
            for (auto [zz, ff] : samples)
                span = std::max(span, std::abs(zz - center));
            next = {std::numeric_limits<Real>::quiet_NaN(), 0};
            if (samples.size() == 3 && span > 0) {
                Matrix a(3, 3), rhs(3, 1);
                for (int j = 0; j < 3; ++j) {
                    const auto u = (samples[j].first - center) / span, ff = samples[j].second / scale;
                    a(j, 0) = 1;
                    a(j, 1) = o.analytic ? ff : Complex{u.real()};
                    a(j, 2) = o.analytic ? ff * u : Complex{u.imag()};
                    rhs(j, 0) = o.analytic ? u : ff;
                }
                if (conditionNumber(a) < Real{1e13}) {
                    auto c = solveLinear(a, rhs);
                    if (o.analytic)
                        next = center + span * c(0, 0);
                    else {
                        Matrix jac(2, 2), b(2, 1);
                        jac(0, 0) = c(1, 0).real();
                        jac(0, 1) = c(2, 0).real();
                        jac(1, 0) = c(1, 0).imag();
                        jac(1, 1) = c(2, 0).imag();
                        b(0, 0) = -c(0, 0).real();
                        b(1, 0) = -c(0, 0).imag();
                        if (conditionNumber(jac) < Real{1e13}) {
                            auto d = solveLinear(jac, b);
                            next = center + span * Complex{d(0, 0).real(), d(1, 0).real()};
                        }
                    }
                }
            }
            if (!isFinite(next)) {
                const auto [z0, f0] = samples[0];
                const auto [z1, f1] = samples[1];
                if (!o.analytic && samples.size() < 3)
                    next = z0 + Real{1e-4} * std::max(Real{1}, std::abs(z0)) * Complex{1, -1};
                else if (f1 != f0) {
                    // The secant starts at the best sample, not necessarily the last probe.
                    const auto correction = (f0 / scale) * (z1 - z0) / (f1 / scale - f0 / scale);
                    next = z0 - correction;
                    secantError = std::abs(correction);
                } else {
                    out.status = "singular_interpolation";
                    break;
                }
            }
            if (samples.size() == 3)
                samples.resize(2);
        }
        out.error = secantError.value_or(std::abs(next - z));
        if (!isFinite(next) || !inside(next, o.bounds)) {
            out.status = isFinite(next) ? "outside_bounds" : "nonfinite_step";
            break;
        }
        z = next;
    }
    out.residual = std::abs(out.value);
    return out;
}
ZerosPolesResult findZerosPoles(const ComplexFunction &f, std::array<Real, 4> bounds, int nz, int np,
                                unsigned seed, RootOptions options) {
    validateBounds(bounds);
    if (nz < 0 || np < 0)
        throw std::invalid_argument("attempt counts must be nonnegative");
    options.bounds = bounds;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<Real> real(bounds[0], bounds[1]), imag(bounds[2], bounds[3]);
    ZerosPolesResult out;
    for (int j = 0; j < std::max(nz, np); ++j)
        for (bool pole : {false, true}) {
            if (j >= (pole ? np : nz))
                continue;
            auto deflated = [&](Complex z) {
                auto value = f(z);
                if (pole) {
                    if (!isFinite(value) && !std::isnan(value.real()) && !std::isnan(value.imag()))
                        value = 0;
                    else
                        value = value == Complex{} ? Complex{std::numeric_limits<Real>::infinity()}
                                                   : Complex{1} / value;
                }
                for (auto r : pole ? out.zeros : out.poles)
                    value *= z - r;
                for (auto r : pole ? out.poles : out.zeros) {
                    if (z == r)
                        return Complex{std::numeric_limits<Real>::infinity()};
                    value /= z - r;
                }
                return value;
            };
            auto result = findComplexRoot(deflated, {Complex{real(rng), imag(rng)}}, options);
            bool accepted = result.converged;
            if (accepted) {
                auto raw = f(result.root);
                Real residual = pole ? (raw == Complex{} ? std::numeric_limits<Real>::infinity()
                                                         : std::abs(Complex{1} / raw))
                                     : std::abs(raw);
                accepted = residual <= options.residualTolerance;
            }
            if (accepted)
                (pole ? out.poles : out.zeros).push_back(result.root);
            out.attempts.push_back({pole, accepted, std::move(result)});
        }
    const auto less = [](Complex a, Complex b) {
        return a.real() < b.real() || (a.real() == b.real() && a.imag() < b.imag());
    };
    std::sort(out.zeros.begin(), out.zeros.end(), less);
    std::sort(out.poles.begin(), out.poles.end(), less);
    return out;
}
int contourCount(const ComplexFunction &f, const std::vector<Complex> &contour, Real maxStep) {
    if (!std::isfinite(maxStep) || maxStep <= 0 || maxStep >= pi || contour.size() < 4 ||
        contour.front() != contour.back())
        throw std::invalid_argument("invalid closed contour or phase limit");
    Real total = 0, previous = 0;
    for (std::size_t j = 0; j < contour.size(); ++j) {
        requireFinite(contour[j], "contour");
        const auto value = f(contour[j]);
        if (!isFinite(value) || value == Complex{})
            throw std::invalid_argument("contour intersects zero, pole or invalid value");
        const Real angle = std::arg(value);
        if (j) {
            const Real step = std::remainder(angle - previous, twoPi);
            if (std::abs(step) >= maxStep)
                throw std::invalid_argument("contour undersampled");
            total += step;
        }
        previous = angle;
    }
    const Real winding = total / twoPi;
    if (std::abs(winding - std::round(winding)) > Real{1e-8})
        throw std::invalid_argument("contour winding did not close");
    return static_cast<int>(std::round(winding));
}
Real qualityFactor(Complex pole, bool wavelength) {
    requireFinite(pole, "pole");
    const Real decay = wavelength ? pole.imag() : -pole.imag();
    if (pole.real() <= 0 || decay <= 0)
        throw std::invalid_argument("Q requires a positive real part and decaying pole");
    return pole.real() / (2 * decay);
}
std::pair<Complex, Real> qualityFromThicknessPoles(const std::vector<Complex> &waves,
                                                   const std::vector<Complex> &poles,
                                                   std::optional<Real> height) {
    if (waves.size() != poles.size() || (poles.size() != 2 && poles.size() != 3))
        throw std::invalid_argument("two or three thickness poles required");
    Real h = 0;
    for (std::size_t j = 0; j < poles.size(); ++j) {
        requireFinite(waves[j], "wavelength");
        requireFinite(poles[j], "thickness pole");
        h += poles[j].real() / Real(poles.size());
        for (std::size_t k = 0; k < j; ++k)
            if (poles[j] == poles[k])
                throw std::invalid_argument("duplicate poles");
    }
    h = height.value_or(h);
    requireFinite(h, "target height");
    Complex wave{};
    for (std::size_t j = 0; j < poles.size(); ++j) {
        Complex term = waves[j];
        for (std::size_t k = 0; k < poles.size(); ++k)
            if (j != k)
                term *= (h - poles[k]) / (poles[j] - poles[k]);
        wave += term;
    }
    return {wave, h};
}
PeakMetrics measurePeak(const std::vector<Real> &x, const std::vector<Real> &y,
                        std::optional<std::array<Real, 2>> window) {
    if (x.size() != y.size() || x.size() < 3)
        throw std::invalid_argument("peak inputs must have equal length >=3");
    for (std::size_t j = 0; j < x.size(); ++j) {
        requireFinite(x[j], "wavelength");
        requireFinite(y[j], "observable");
        if (j && x[j] <= x[j - 1])
            throw std::invalid_argument("wavelengths must increase");
    }
    std::size_t first = 0, last = x.size() - 1;
    if (window) {
        requireFinite((*window)[0], "window");
        requireFinite((*window)[1], "window");
        if ((*window)[0] >= (*window)[1])
            throw std::invalid_argument("invalid peak window");
        first = std::lower_bound(x.begin(), x.end(), (*window)[0]) - x.begin();
        const auto end = std::upper_bound(x.begin(), x.end(), (*window)[1]) - x.begin();
        if (end < 3 || static_cast<std::size_t>(end) < first + 3)
            throw std::invalid_argument("window must contain >=3 points");
        last = end - 1;
    }
    const auto peak =
        static_cast<std::size_t>(std::max_element(y.begin() + first, y.begin() + last + 1) - y.begin());
    if (peak == first || peak == last)
        throw std::invalid_argument("peak lies on window boundary");
    const Real l = x[peak - 1] - x[peak], r = x[peak + 1] - x[peak];
    const Real q = ((y[peak - 1] - y[peak]) / l - (y[peak + 1] - y[peak]) / r) / (l - r),
               slope = (y[peak + 1] - y[peak]) / r - q * r;
    PeakMetrics out;
    out.wavelengthUm = x[peak];
    out.value = y[peak];
    if (q < 0) {
        const Real off = -slope / (2 * q), value = y[peak] + slope * off + q * off * off;
        if (off >= l && off <= r && value >= out.value) {
            out.wavelengthUm += off;
            out.value = value;
        }
    }
    if (out.value <= 0)
        throw std::invalid_argument("peak must be positive");
    const Real half = out.value / 2;
    auto left = peak, right = peak;
    while (left > first && y[left] > half)
        --left;
    while (right < last && y[right] > half)
        ++right;
    if (left == peak || right == peak || y[left] > half || y[right] > half)
        throw std::invalid_argument("half maximum is not bracketed");
    const auto crossing = [&](std::size_t a, std::size_t b) {
        if (y[a] == y[b])
            throw std::invalid_argument("flat half crossing");
        const Real t = (half - y[a]) / (y[b] - y[a]);
        if (t < -Real{1e-12} || t > 1 + Real{1e-12})
            throw std::invalid_argument("half crossing not bracketed");
        return x[a] + t * (x[b] - x[a]);
    };
    out.leftHalfMaxUm = crossing(left, left + 1);
    out.rightHalfMaxUm = crossing(right, right - 1);
    out.fwhmUm = out.rightHalfMaxUm - out.leftHalfMaxUm;
    requirePositive(out.fwhmUm, "FWHM");
    return out;
}

namespace {

template <typename Result, typename SolveFn>
std::vector<Result> runPreparedWavelengthBatchWithBuilder(
    const SolverState& state,
    const StackBuilder& builder,
    const std::vector<Real>& wavelengthsUm,
    int workers,
    SolveFn&& solveFn) {
    const ComputationScope scope(state.computation);
    if (wavelengthsUm.empty()) {
        return {};
    }
    const auto unique = uniqueWavelengths(wavelengthsUm);
    const PeriodicTensorCache staticCache = builder.hasPeriodicLayers()
        ? builder.makeStaticPeriodicCache(unique.values.front())
        : PeriodicTensorCache{};
    const auto* staticCachePtr = cachePtrOrNull(staticCache);
    const bool hasDynamicPeriodicLayers = builder.hasDynamicPeriodicLayers();

    std::vector<Result> out(unique.values.size());
    runIndexedJobs(out.size(), workers, [&](std::size_t index) {
        const Real wavelengthUm = unique.values[index];
        PeriodicTensorCache dynamicCache;
        const auto* cache = staticCachePtr;
        if (hasDynamicPeriodicLayers) {
            dynamicCache = builder.makePeriodicTensorCache(wavelengthUm, staticCachePtr);
            cache = cachePtrOrNull(dynamicCache);
        }
        PreparedStack stack = prepareStackFromState(
            state,
            builder,
            wavelengthUm,
            state.thetaDeg,
            state.phiDeg,
            cache);
        out[index] = solveFn(stack, wavelengthUm);
    });
    return expandWavelengths(std::move(out), unique, 1, 1);
}

template <typename Result, typename SolveFn>
std::vector<Result> runPreparedWavelengthBatch(
    const SolverState& state,
    const std::vector<Real>& wavelengthsUm,
    int workers,
    SolveFn&& solveFn) {
    if (wavelengthsUm.empty()) {
        return {};
    }
    const StackBuilder builder = makeStackBuilder(state);
    return runPreparedWavelengthBatchWithBuilder<Result>(
        state, builder, wavelengthsUm, workers, std::forward<SolveFn>(solveFn));
}

template <typename Result>
Real absorptivity(const Result& result) {
    return Real{1.0} - result.rTotal - result.tTotal;
}

std::vector<SpectrumResult> solveCurrentSpectra(
    const SolverState& state,
    const std::vector<Polarization>& polarizations) {
    if (polarizations.empty()) {
        return {};
    }

    const StackEngine engine(state);
    auto diffraction = engine.uniformScalarSpectra(polarizations);
    if (!diffraction) {
        diffraction = engine.efficiencies(engine.prepare(), polarizations);
    }

    std::vector<SpectrumResult> results;
    results.reserve(diffraction->size());
    for (auto& item : *diffraction) {
        results.push_back(makeSpectrumResult(
                engine.builder().geometry(),
                std::move(item),
                state.wavelengthUm,
                state.thetaDeg,
                state.phiDeg));
    }
    return results;
}

}

SpectrumResult RcwaSolver::solveSpectrumOnly() const {
    auto results = solveCurrentSpectra(mState, {mState.pol});
    return std::move(results.front());
}

std::vector<SpectrumResult> RcwaSolver::solveSpectrumOnlyForPolarizations(
    const std::vector<Polarization>& polarizations) const {
    return solveCurrentSpectra(mState, polarizations);
}

SpectrumResult RcwaSolver::findAbsorptivityPeak(
    Real wavelengthMinUm,
    Real wavelengthMaxUm,
    Polarization polarization,
    int gridPoints,
    int refinements,
    int workers) const {
    if (!std::isfinite(wavelengthMinUm) || !std::isfinite(wavelengthMaxUm) ||
        wavelengthMinUm <= Real{0.0} || wavelengthMaxUm <= wavelengthMinUm) {
        throw std::invalid_argument(
            "absorptivity peak wavelength bracket must be finite, positive, and increasing");
    }
    if (polarization != Polarization::TE && polarization != Polarization::TM) {
        throw std::invalid_argument(
            "absorptivity peak search requires TE or TM polarization");
    }
    if (gridPoints < 5 || gridPoints > 1001) {
        throw std::invalid_argument(
            "absorptivity peak grid points must lie in [5, 1001]");
    }
    if (refinements < 1 || refinements > 10) {
        throw std::invalid_argument(
            "absorptivity peak refinements must lie in [1, 10]");
    }

    // Refine the entire bracket so a narrow peak missed by the initial grid can still be found.
    std::vector<Real> wavelengths;
    std::vector<const SpectrumTotalsResult*> spectra;
    std::map<Real, SpectrumTotalsResult> evaluated;
    std::size_t peakIndex{};
    for (int refinement = 0; refinement < refinements; ++refinement) {
        const std::size_t pointCount = static_cast<std::size_t>(gridPoints - 1) *
            (std::size_t{1} << refinement) + 1;
        wavelengths.resize(pointCount);
        const Real step = (wavelengthMaxUm - wavelengthMinUm) /
            static_cast<Real>(pointCount - 1);
        for (std::size_t point = 0; point < pointCount; ++point) {
            wavelengths[point] = wavelengthMinUm +
                static_cast<Real>(point) * step;
        }
        wavelengths.front() = wavelengthMinUm;
        wavelengths.back() = wavelengthMaxUm;

        std::vector<Real> missingWavelengths;
        missingWavelengths.reserve(wavelengths.size());
        for (const Real wavelengthUm : wavelengths) {
            if (evaluated.find(wavelengthUm) == evaluated.end()) {
                missingWavelengths.push_back(wavelengthUm);
            }
        }
        if (!missingWavelengths.empty()) {
            auto missingSpectra = solveSpectrumBatchTotalsOnly(
                missingWavelengths,
                std::vector<Polarization>{polarization},
                workers);
            for (std::size_t index = 0; index < missingWavelengths.size(); ++index) {
                evaluated.emplace(
                    missingWavelengths[index],
                    std::move(missingSpectra[index]));
            }
        }

        spectra.clear();
        spectra.reserve(wavelengths.size());
        for (const Real wavelengthUm : wavelengths) {
            spectra.push_back(&evaluated.at(wavelengthUm));
        }
        peakIndex = 0;
        Real peakValue = -std::numeric_limits<Real>::infinity();
        for (std::size_t index = 0; index < spectra.size(); ++index) {
            const Real value = absorptivity(*spectra[index]);
            if (value > peakValue) {
                peakValue = value;
                peakIndex = index;
            }
        }
    }

    // A clipped resonance may peak at the bracket boundary; return that sample.
    Real peakWavelength = wavelengths[peakIndex];
    if (peakIndex == 0 || peakIndex + 1 == spectra.size()) {
        RcwaSolver peakSolver = *this;
        peakSolver.setWavelength(peakWavelength);
        peakSolver.setPolarization(polarization);
        return peakSolver.solveSpectrumOnly();
    }

    const Real xMinus = wavelengths[peakIndex - 1];
    const Real xZero = wavelengths[peakIndex];
    const Real xPlus = wavelengths[peakIndex + 1];
    const Real yMinus = absorptivity(*spectra[peakIndex - 1]);
    const Real yZero = absorptivity(*spectra[peakIndex]);
    const Real yPlus = absorptivity(*spectra[peakIndex + 1]);
    const Real leftSpacing = xZero - xMinus;
    const Real rightSpacing = xPlus - xZero;
    peakWavelength = xZero;
    if (leftSpacing > Real{0.0} && rightSpacing > Real{0.0} &&
        std::isfinite(yMinus) && std::isfinite(yZero) && std::isfinite(yPlus)) {
        const Real leftSlope = (yZero - yMinus) / leftSpacing;
        const Real rightSlope = (yPlus - yZero) / rightSpacing;
        const Real quadratic = (rightSlope - leftSlope) /
            (leftSpacing + rightSpacing);
        const Real linear = leftSlope + quadratic * leftSpacing;
        if (quadratic < Real{0.0} && linear != Real{0.0}) {
            const Real candidate = xZero - linear / (Real{2.0} * quadratic);
            if (candidate >= xMinus && candidate <= xPlus) {
                peakWavelength = candidate;
            }
        }
    }
    RcwaSolver peakSolver = *this;
    peakSolver.setWavelength(peakWavelength);
    peakSolver.setPolarization(polarization);
    return peakSolver.solveSpectrumOnly();
}

ZeroOrderAmplitudeResult RcwaSolver::solveZeroOrderAmplitudes() const {
    const ComputationScope scope(mState.computation);
    const SolverState& s = mState;
    PreparedStack stack = prepareStackFromState(s);
    return makeZeroOrderAmplitudeResult(
        stack,
        computeZeroOrderAmplitudes(
            stack.media,
            stack.totalHarmonics,
            stack.centerIdx),
        s.wavelengthUm,
        s.thetaDeg,
        s.phiDeg);
}

std::vector<ZeroOrderAmplitudeResult> RcwaSolver::solveZeroOrderAmplitudesBatchOnly(
    const std::vector<Real>& wavelengthsUm,
    int workers) const {
    const SolverState& s = mState;
    return runPreparedWavelengthBatch<ZeroOrderAmplitudeResult>(
        s,
        wavelengthsUm,
        workers,
        [&](const PreparedStack& stack, Real wavelengthUm) {
            return makeZeroOrderAmplitudeResult(
                stack,
                computeZeroOrderAmplitudes(
                    stack.media,
                    stack.totalHarmonics,
                    stack.centerIdx),
                wavelengthUm,
                s.thetaDeg,
                s.phiDeg);
        });
}

DirectionalThermalChannelResult RcwaSolver::solveDirectionalThermalChannels() const {
    const ComputationScope scope(mState.computation);
    const SolverState& s = mState;
    const StackBuilder builder = makeStackBuilder(s);
    builder.validateThermalPassivity(
        s.wavelengthUm, s.superstrate, s.substrate);
    PreparedStack stack = prepareStackFromState(
        s,
        builder,
        s.wavelengthUm,
        s.thetaDeg,
        s.phiDeg);
    TopDirectionalThermalChannels channel =
        computeStackTotalsAndTopDirectionalThermalChannels(
            stack.media,
            stack.totalHarmonics,
            stack.centerIdx,
            {}).thermal;
    return makeDirectionalThermalChannelResult(
        projectThermalChannels(channel, stack.totalHarmonics, stack.centerIdx),
        stack,
        s.wavelengthUm,
        s.thetaDeg,
        s.phiDeg);
}

std::vector<DirectionalThermalChannelResult>
RcwaSolver::solveDirectionalThermalChannelsBatchOnly(
    const std::vector<Real>& wavelengthsUm,
    int workers) const {
    const SolverState& s = mState;
    const StackBuilder passivityBuilder = makeStackBuilder(s);
    for (const Real wavelengthUm : wavelengthsUm) {
        passivityBuilder.validateThermalPassivity(
            wavelengthUm, s.superstrate, s.substrate);
    }
    return runPreparedWavelengthBatchWithBuilder<DirectionalThermalChannelResult>(
        s,
        passivityBuilder,
        wavelengthsUm,
        workers,
        [&](const PreparedStack& stack, Real wavelengthUm) {
            TopDirectionalThermalChannels channel =
                computeStackTotalsAndTopDirectionalThermalChannels(
                    stack.media,
                    stack.totalHarmonics,
                    stack.centerIdx,
                    {}).thermal;
            return makeDirectionalThermalChannelResult(
                projectThermalChannels(channel, stack.totalHarmonics, stack.centerIdx),
                stack,
                wavelengthUm,
                s.thetaDeg,
                s.phiDeg);
        });
}

std::vector<PairedSpectrumRow> RcwaSolver::solveForwardReverseSpectrum(
    const std::vector<Real>& wavelengths, const std::vector<Polarization>& polarizations,
    const std::vector<Real>& angles, Real phiDeg, int workersPerAngle) const {
    if (wavelengths.empty() || polarizations.empty())
        throw std::invalid_argument("wavelengths and polarizations must be nonempty");
    std::set<Real> uniqueWavelengths;
    for (Real wavelength : wavelengths) {
        requirePositive(wavelength, "wavelength");
        if (!uniqueWavelengths.insert(wavelength).second)
            throw std::invalid_argument("wavelengths must be unique");
    }
    std::set<Polarization> uniquePolarizations;
    for (auto polarization : polarizations) {
        if (polarization == Polarization::Both || !uniquePolarizations.insert(polarization).second)
            throw std::invalid_argument("use unique TE/TM/LCP/RCP channels");
        (void)polarizationAmplitudes(polarization);
    }
    if (angles.size() != 2 || !std::isfinite(angles[0]) || !std::isfinite(angles[1]) ||
        angles[0] == 0 || angles[1] == 0 || std::signbit(angles[0]) == std::signbit(angles[1]) ||
        std::abs(angles[0] + angles[1]) > Real{1e-12} ||
        std::abs(angles[0] - angles[1]) <= Real{2e-10})
        throw std::invalid_argument("angles must be distinct, nonzero opposite angles");
    requireFinite(phiDeg, "phi");
    if (workersPerAngle < 0) throw std::invalid_argument("workers must be nonnegative");
    const int workers = workersPerAngle == 0 ? 0 :
        2 * std::min(workersPerAngle, std::numeric_limits<int>::max() / 2);
    const auto batch = solveSpectrumThermalBatchForAngles(
        angles, phiDeg, wavelengths, polarizations, workers);
    std::vector<DirectionalSpectrumRow> raw, forward, reverse;
    raw.reserve(batch.spectra.size());
    forward.reserve(wavelengths.size() * polarizations.size());
    reverse.reserve(forward.capacity());
    for (std::size_t angle = 0; angle < 2; ++angle)
        for (std::size_t w = 0; w < wavelengths.size(); ++w) {
            const auto job = angle * wavelengths.size() + w;
            const auto& channel = batch.thermalChannels[job];
            for (std::size_t p = 0; p < polarizations.size(); ++p) {
                const auto& spectrum = batch.spectra[job * polarizations.size() + p];
                DirectionalSpectrumRow row{wavelengths[w], angles[angle], phiDeg,
                    spectrum.N, toString(polarizations[p]), spectrum.rTotal, spectrum.tTotal,
                    Real{1} - spectrum.rTotal - spectrum.tTotal};
                raw.push_back(row);
                switch (polarizations[p]) {
                case Polarization::TE:
                    row.absorption = channel.teAbsorptivity; row.emissivity = channel.teEmissivity;
                    row.incidentScattering = channel.teIncidentScattering; break;
                case Polarization::TM:
                    row.absorption = channel.tmAbsorptivity; row.emissivity = channel.tmEmissivity;
                    row.incidentScattering = channel.tmIncidentScattering; break;
                case Polarization::LCP:
                    row.absorption = channel.lcpAbsorptivity; row.emissivity = channel.lcpEmissivity;
                    row.incidentScattering = channel.lcpIncidentScattering; break;
                case Polarization::RCP:
                    row.absorption = channel.rcpAbsorptivity; row.emissivity = channel.rcpEmissivity;
                    row.incidentScattering = channel.rcpIncidentScattering; break;
                default: throw std::invalid_argument("unsupported thermal polarization");
                }
                (angle == 0 ? forward : reverse).push_back(std::move(row));
            }
        }
    return combineDirectionalSpectra(raw, forward, reverse, angles[0], angles[1]);
}

}
