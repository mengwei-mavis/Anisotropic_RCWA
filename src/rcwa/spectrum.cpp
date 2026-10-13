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

template <bool TotalsOnly>
struct SpectrumBatchTraits;

template <>
struct SpectrumBatchTraits<false> {
    using Result = SpectrumResult;
    using Diffraction = DiffractionResult;

    [[nodiscard]] static std::vector<Diffraction> compute(
        const PreparedStack& stack,
        const std::vector<Polarization>& pols) {
        return computeStackEfficienciesForPolarizations(
            stack.media,
            stack.totalHarmonics,
            stack.centerIdx,
            pols);
    }

    [[nodiscard]] static Result make(const PreparedStack& stack,
                                     Diffraction d,
                                     Real wavelengthUm,
                                     Real thetaDeg,
                                     Real phiDeg) {
        return makeSpectrumResult(
            stack,
            std::move(d),
            wavelengthUm,
            thetaDeg,
            phiDeg);
    }

    [[nodiscard]] static std::optional<std::vector<Diffraction>> computeScalar(
        const SolverState& state,
        const StackGeometry& geometry,
        Real wavelengthUm,
        Real thetaDeg,
        Real phiDeg,
        const std::vector<Polarization>& pols) {
        return solveUniformScalarSpectra(
            state, geometry, wavelengthUm, thetaDeg, phiDeg, pols);
    }

    [[nodiscard]] static Result make(const StackGeometry& geometry,
                                     Diffraction d,
                                     Real wavelengthUm,
                                     Real thetaDeg,
                                     Real phiDeg) {
        return makeSpectrumResult(
            geometry,
            std::move(d),
            wavelengthUm,
            thetaDeg,
            phiDeg);
    }
};

template <>
struct SpectrumBatchTraits<true> {
    using Result = SpectrumTotalsResult;
    using Diffraction = DiffractionTotals;

    [[nodiscard]] static std::vector<Diffraction> compute(
        const PreparedStack& stack,
        const std::vector<Polarization>& pols) {
        return computeStackTotalsForPolarizations(
            stack.media,
            stack.totalHarmonics,
            stack.centerIdx,
            pols);
    }

    [[nodiscard]] static Result make(const PreparedStack& stack,
                                     Diffraction d,
                                     Real wavelengthUm,
                                     Real thetaDeg,
                                     Real phiDeg) {
        return makeSpectrumTotalsResult(
            stack,
            std::move(d),
            wavelengthUm,
            thetaDeg,
            phiDeg);
    }

    [[nodiscard]] static std::optional<std::vector<Diffraction>> computeScalar(
        const SolverState& state,
        const StackGeometry&,
        Real wavelengthUm,
        Real thetaDeg,
        Real phiDeg,
        const std::vector<Polarization>& pols) {
        return solveUniformScalarTotals(
            state, wavelengthUm, thetaDeg, phiDeg, pols);
    }

    [[nodiscard]] static Result make(const StackGeometry& geometry,
                                     Diffraction d,
                                     Real wavelengthUm,
                                     Real thetaDeg,
                                     Real phiDeg) {
        return makeSpectrumTotalsResult(
            geometry,
            std::move(d),
            wavelengthUm,
            thetaDeg,
            phiDeg);
    }
};

class WavelengthCacheScheduler {
public:
    WavelengthCacheScheduler(const StackBuilder& builder,
                             const std::vector<Real>& wavelengthsUm,
                             std::size_t groupedAxisSize,
                             std::size_t jobCount,
                             bool hasDispersiveMaterials,
                             bool hasAnglePairs)
        : mBuilder(builder),
          mWavelengthsUm(wavelengthsUm),
          mGroupedAxisSize(groupedAxisSize),
          mJobCount(jobCount),
          mHasPeriodicLayers(builder.hasPeriodicLayers()),
          mHasDynamicPeriodicLayers(builder.hasDynamicPeriodicLayers()),
          mHasDispersiveMaterials(hasDispersiveMaterials),
          mHasAnglePairs(hasAnglePairs) {}

    [[nodiscard]] PeriodicTensorCache makeStaticCache() const {
        if (!mHasPeriodicLayers || mWavelengthsUm.empty()) {
            return {};
        }
        return mBuilder.makeStaticPeriodicCache(mWavelengthsUm.front());
    }

    [[nodiscard]] bool shouldGroupByWavelength() const {
        return mGroupedAxisSize > 1 &&
               (mHasDynamicPeriodicLayers || mHasDispersiveMaterials ||
                (mHasPeriodicLayers && mHasAnglePairs));
    }

    [[nodiscard]] bool shouldPrefetchCaches(int workers) const {
        return mHasDynamicPeriodicLayers &&
               boundedWorkerCount(workers, mJobCount) >
               boundedWorkerCount(workers, mWavelengthsUm.size());
    }

    [[nodiscard]] bool hasDynamicPeriodicLayers() const noexcept {
        return mHasDynamicPeriodicLayers;
    }

    [[nodiscard]] PeriodicTensorCache makeCacheForWavelength(
        std::size_t wavelengthIndex,
        const PeriodicTensorCache* staticCache) const {
        if (!mHasPeriodicLayers) {
            return {};
        }
        if (!mHasDynamicPeriodicLayers && staticCache != nullptr) {
            return *staticCache;
        }
        return mBuilder.makePeriodicTensorCache(
            mWavelengthsUm[wavelengthIndex],
            staticCache);
    }

private:
    const StackBuilder& mBuilder;
    const std::vector<Real>& mWavelengthsUm;
    std::size_t mGroupedAxisSize{};
    std::size_t mJobCount{};
    bool mHasPeriodicLayers{};
    bool mHasDynamicPeriodicLayers{};
    bool mHasDispersiveMaterials{};
    bool mHasAnglePairs{};
};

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

template <typename Plan>
void runCachedJobs(const Plan& plan,
                     int workers,
                     const WavelengthCacheScheduler& scheduler,
                     const PeriodicTensorCache* staticCache) {
    if (scheduler.shouldGroupByWavelength()) {
        const std::size_t solveGroupCount = plan.wavelengthSolveGroupCount();
        if (scheduler.shouldPrefetchCaches(workers)) {
            const std::size_t workerCount = static_cast<std::size_t>(
                boundedWorkerCount(workers, plan.jobCount()));
            const std::size_t cacheTileSize = std::min(
                plan.wavelengthCount(),
                std::size_t{1} +
                    (workerCount - 1) / std::max<std::size_t>(solveGroupCount, 1));
            for (std::size_t tileBegin = 0;
                 tileBegin < plan.wavelengthCount();
                 tileBegin += cacheTileSize) {
                const std::size_t tileCount = std::min(
                    cacheTileSize,
                    plan.wavelengthCount() - tileBegin);
                std::vector<PeriodicTensorCache> caches(tileCount);
                runIndexedJobs(tileCount, workers, [&](std::size_t tileIndex) {
                    caches[tileIndex] = scheduler.makeCacheForWavelength(
                        tileBegin + tileIndex,
                        staticCache);
                });

                runIndexedJobs(
                    checkedProduct(
                        tileCount,
                        solveGroupCount,
                        "cached wavelength-group solve"),
                    workers,
                    [&](std::size_t taskIndex) {
                        const std::size_t tileIndex = taskIndex / solveGroupCount;
                        plan.solveWavelengthGroupItem(
                            tileBegin + tileIndex,
                            taskIndex % solveGroupCount,
                            cachePtrOrNull(caches[tileIndex]));
                    });
            }
            return;
        }

        if (!scheduler.hasDynamicPeriodicLayers()) {
            runIndexedJobs(
                checkedProduct(
                    plan.wavelengthCount(),
                    solveGroupCount,
                    "wavelength-group solve"),
                workers,
                [&](std::size_t taskIndex) {
                    plan.solveWavelengthGroupItem(
                        taskIndex / solveGroupCount,
                        taskIndex % solveGroupCount,
                        staticCache);
                });
            return;
        }

        runIndexedJobs(plan.wavelengthCount(), workers, [&](std::size_t wavelengthIndex) {
            PeriodicTensorCache cache =
                scheduler.makeCacheForWavelength(wavelengthIndex, staticCache);
            plan.solveWavelengthGroup(wavelengthIndex, cachePtrOrNull(cache));
        });
        return;
    }

    runIndexedJobs(plan.jobCount(), workers, [&](std::size_t jobIndex) {
        plan.solveFlat(jobIndex, staticCache);
    });
}

template <typename Plan>
[[nodiscard]] auto runSpectrumPlan(const Plan& plan, int workers) {
    using Result = typename Plan::Result;
    if (plan.empty()) {
        return std::vector<Result>{};
    }

    std::vector<Result> out(plan.outputCount());
    plan.bindOutput(out);

    const WavelengthCacheScheduler scheduler(
        plan.builder(),
        plan.wavelengths(),
        plan.groupedAxisSize(),
        plan.jobCount(),
        plan.hasDispersiveMaterials(),
        plan.hasAnglePairs());
    const PeriodicTensorCache staticCache = scheduler.makeStaticCache();
    runCachedJobs(plan, workers, scheduler, cachePtrOrNull(staticCache));
    return out;
}

template <typename Items, typename Predicate>
[[nodiscard]] std::size_t findIndex(const Items& items, Predicate&& predicate) {
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (predicate(items[i])) {
            return i;
        }
    }
    return items.size();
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
        if (angle != Real{0.0}) {
            auto mirrorIt = unmatchedGroups.find(-angle);
            if (mirrorIt != unmatchedGroups.end() && !mirrorIt->second.empty()) {
                groups[mirrorIt->second.back()].mirrorIndex = index;
                mirrorIt->second.pop_back();
                continue;
            }
        }
        groups.push_back({index, std::nullopt});
        if (angle != Real{0.0}) {
            unmatchedGroups[angle].push_back(groups.size() - 1);
        }
    }
    return groups;
}

[[nodiscard]] bool hasAnglePairs(
    const std::vector<AngleSolveGroup>& groups) noexcept {
    for (const AngleSolveGroup& group : groups) {
        if (group.mirrorIndex) {
            return true;
        }
    }
    return false;
}

template <typename ThetaAt, typename TryScalar, typename ConsumePrepared>
void executeAngleSolveGroup(
    const AngleSolveGroup& group,
    Real wavelengthUm,
    Real phiDeg,
    const SolverState& state,
    const StackBuilder& builder,
    const PeriodicTensorCache* periodicCache,
    ThetaAt&& thetaAt,
    TryScalar&& tryScalar,
    ConsumePrepared&& consumePrepared) {
    const auto prepare = [&](std::size_t index, const PreparedStack* mirrorSource) {
        return builder.prepare(
            wavelengthUm,
            thetaAt(index),
            phiDeg,
            state.superstrate,
            state.substrate,
            periodicCache,
            false,
            mirrorSource);
    };
    const auto solveWithoutMirror = [&](std::size_t index) {
        if (tryScalar(index)) {
            return;
        }
        PreparedStack stack = prepare(index, nullptr);
        consumePrepared(index, stack);
    };

    if (tryScalar(group.primaryIndex)) {
        if (group.mirrorIndex) {
            solveWithoutMirror(*group.mirrorIndex);
        }
        return;
    }

    PreparedStack primary = prepare(group.primaryIndex, nullptr);
    consumePrepared(group.primaryIndex, primary);
    if (group.mirrorIndex && !tryScalar(*group.mirrorIndex)) {
        PreparedStack mirrored = prepare(*group.mirrorIndex, &primary);
        consumePrepared(*group.mirrorIndex, mirrored);
    }
}

class AngleGridPlanBase {
public:
    AngleGridPlanBase(const SolverState& state,
                      const StackBuilder& builder,
                      const std::vector<Real>& thetaDegs,
                      Real phiDeg,
                      const std::vector<Real>& wavelengthsUm,
                      const char* jobLabel)
        : mState(state),
          mBuilder(builder),
          mThetaDegs(thetaDegs),
          mPhiDeg(phiDeg),
          mWavelengthsUm(wavelengthsUm),
          mAngleSolveGroups(makeAngleSolveGroups(thetaDegs)),
          mJobLabel(jobLabel) {}

    virtual ~AngleGridPlanBase() = default;

    [[nodiscard]] bool empty() const {
        return mThetaDegs.empty() || mWavelengthsUm.empty();
    }

    [[nodiscard]] const StackBuilder& builder() const { return mBuilder; }
    [[nodiscard]] const std::vector<Real>& wavelengths() const {
        return mWavelengthsUm;
    }
    [[nodiscard]] std::size_t wavelengthCount() const {
        return mWavelengthsUm.size();
    }
    [[nodiscard]] std::size_t groupedAxisSize() const {
        return mThetaDegs.size();
    }
    [[nodiscard]] std::size_t wavelengthSolveGroupCount() const {
        return mAngleSolveGroups.size();
    }
    [[nodiscard]] std::size_t jobCount() const {
        return checkedProduct(mThetaDegs.size(), mWavelengthsUm.size(), mJobLabel);
    }
    [[nodiscard]] bool hasDispersiveMaterials() const {
        return mBuilder.hasDispersiveMaterials() ||
               mState.superstrate.isDispersive() ||
               mState.substrate.isDispersive();
    }
    [[nodiscard]] bool hasAnglePairs() const noexcept {
        return rcwa::hasAnglePairs(mAngleSolveGroups);
    }

    void solveFlat(std::size_t jobIndex,
                   const PeriodicTensorCache* periodicCache) const {
        executeGroup(
            AngleSolveGroup{
                jobIndex / mWavelengthsUm.size(),
                std::nullopt},
            jobIndex % mWavelengthsUm.size(),
            periodicCache);
    }

    void solveWavelengthGroup(
        std::size_t wavelengthIndex,
        const PeriodicTensorCache* periodicCache) const {
        for (const AngleSolveGroup& solveGroup : mAngleSolveGroups) {
            executeGroup(solveGroup, wavelengthIndex, periodicCache);
        }
    }

    void solveWavelengthGroupItem(
        std::size_t wavelengthIndex,
        std::size_t solveGroupIndex,
        const PeriodicTensorCache* periodicCache) const {
        if (solveGroupIndex >= mAngleSolveGroups.size()) {
            throw std::out_of_range("wavelength solve group index is outside the angle plan");
        }
        executeGroup(
            mAngleSolveGroups[solveGroupIndex],
            wavelengthIndex,
            periodicCache);
    }

protected:
    virtual void executeGroup(const AngleSolveGroup& group,
                              std::size_t wavelengthIndex,
                              const PeriodicTensorCache* periodicCache) const = 0;

    const SolverState& mState;
    const StackBuilder& mBuilder;
    const std::vector<Real>& mThetaDegs;
    Real mPhiDeg{};
    const std::vector<Real>& mWavelengthsUm;
    std::vector<AngleSolveGroup> mAngleSolveGroups;

private:
    const char* mJobLabel{};
};

template <bool TotalsOnly>
class AngleSweepPlan final : public AngleGridPlanBase {
public:
    using Traits = SpectrumBatchTraits<TotalsOnly>;
    using Result = typename Traits::Result;

    AngleSweepPlan(const SolverState& state,
                   const StackBuilder& builder,
                   const std::vector<Real>& thetaDegs,
                   Real phiDeg,
                   const std::vector<Real>& wavelengthsUm,
                   std::vector<Polarization> polarizations)
        : AngleGridPlanBase(
              state,
              builder,
              thetaDegs,
              phiDeg,
              wavelengthsUm,
              "spectrum job"),
          mPolarizations(std::move(polarizations)) {}

    [[nodiscard]] std::size_t outputCount() const {
        return checkedProduct(jobCount(), mPolarizations.size(), "spectrum result");
    }

    void bindOutput(std::vector<Result>& out) const {
        mOut = &out;
    }

private:
    void executeGroup(const AngleSolveGroup& group,
                      std::size_t wavelengthIndex,
                      const PeriodicTensorCache* periodicCache) const override {
        const Real wavelengthUm = mWavelengthsUm[wavelengthIndex];
        const auto jobIndex = [&](std::size_t angleIndex) {
            return angleIndex * mWavelengthsUm.size() + wavelengthIndex;
        };
        executeAngleSolveGroup(
            group,
            wavelengthUm,
            mPhiDeg,
            mState,
            mBuilder,
            periodicCache,
            [&](std::size_t angleIndex) { return mThetaDegs[angleIndex]; },
            [&](std::size_t angleIndex) {
                return solveScalar(
                    wavelengthUm,
                    mThetaDegs[angleIndex],
                    jobIndex(angleIndex));
            },
            [&](std::size_t angleIndex, const PreparedStack& stack) {
                solvePrepared(
                    stack,
                    wavelengthUm,
                    mThetaDegs[angleIndex],
                    jobIndex(angleIndex));
            });
    }

    void solvePrepared(const PreparedStack& stack,
                       Real wavelengthUm,
                       Real thetaDeg,
                       std::size_t jobIndex) const {
        auto diffraction = Traits::compute(
            stack,
            mPolarizations);
        storeResults(stack, std::move(diffraction), wavelengthUm, thetaDeg, jobIndex);
    }

    template <typename Geometry>
    void storeResults(const Geometry& geometry,
                      std::vector<typename Traits::Diffraction> diffraction,
                      Real wavelengthUm,
                      Real thetaDeg,
                      std::size_t jobIndex) const {
        const std::size_t offset = jobIndex * mPolarizations.size();
        for (std::size_t polIndex = 0; polIndex < diffraction.size(); ++polIndex) {
            (*mOut)[offset + polIndex] = Traits::make(
                geometry,
                std::move(diffraction[polIndex]),
                wavelengthUm,
                thetaDeg,
                mPhiDeg);
        }
    }

    [[nodiscard]] bool solveScalar(Real wavelengthUm,
                                   Real thetaDeg,
                                   std::size_t jobIndex) const {
        auto diffraction = Traits::computeScalar(
            mState,
            mBuilder.geometry(),
            wavelengthUm,
            thetaDeg,
            mPhiDeg,
            mPolarizations);
        if (!diffraction) {
            return false;
        }
        storeResults(
            mBuilder.geometry(),
            std::move(*diffraction),
            wavelengthUm,
            thetaDeg,
            jobIndex);
        return true;
    }

    std::vector<Polarization> mPolarizations;
    mutable std::vector<Result>* mOut{};
};

class AngleSweepThermalPlan final : public AngleGridPlanBase {
public:
    AngleSweepThermalPlan(const SolverState& state,
                          const StackBuilder& builder,
                          const std::vector<Real>& thetaDegs,
                          Real phiDeg,
                          const std::vector<Real>& wavelengthsUm,
                          std::vector<Polarization> polarizations)
        : AngleGridPlanBase(
              state,
              builder,
              thetaDegs,
              phiDeg,
              wavelengthsUm,
              "combined spectrum/thermal job"),
          mPolarizations(std::move(polarizations)) {}

    void bindOutput(SpectrumThermalBatchResult& out) const { mOut = &out; }

private:
    void executeGroup(const AngleSolveGroup& group,
                      std::size_t wavelengthIndex,
                      const PeriodicTensorCache* periodicCache) const override {
        const Real wavelengthUm = mWavelengthsUm[wavelengthIndex];
        const auto jobIndex = [&](std::size_t angleIndex) {
            return angleIndex * mWavelengthsUm.size() + wavelengthIndex;
        };
        executeAngleSolveGroup(
            group,
            wavelengthUm,
            mPhiDeg,
            mState,
            mBuilder,
            periodicCache,
            [&](std::size_t angleIndex) { return mThetaDegs[angleIndex]; },
            [](std::size_t) { return false; },
            [&](std::size_t angleIndex, const PreparedStack& stack) {
                solvePrepared(
                    stack,
                    wavelengthUm,
                    mThetaDegs[angleIndex],
                    jobIndex(angleIndex));
            });
    }

    void solvePrepared(const PreparedStack& stack,
                       Real wavelengthUm,
                       Real thetaDeg,
                       std::size_t jobIndex) const {
        auto combined = computeStackTotalsAndTopDirectionalThermalChannels(
            stack.media,
            stack.totalHarmonics,
            stack.centerIdx,
            mPolarizations);
        const std::size_t offset = jobIndex * mPolarizations.size();
        for (std::size_t polIndex = 0; polIndex < combined.spectra.size(); ++polIndex) {
            mOut->spectra[offset + polIndex] = makeSpectrumTotalsResult(
                stack,
                std::move(combined.spectra[polIndex]),
                wavelengthUm,
                thetaDeg,
                mPhiDeg);
        }
        mOut->thermalChannels[jobIndex] = makeDirectionalThermalChannelResult(
            projectThermalChannels(combined.thermal, stack.totalHarmonics, stack.centerIdx),
            stack,
            wavelengthUm,
            thetaDeg,
            mPhiDeg);
    }

    std::vector<Polarization> mPolarizations;
    mutable SpectrumThermalBatchResult* mOut{};
};

template <bool TotalsOnly>
class AnglePolarizationPlan {
public:
    using Traits = SpectrumBatchTraits<TotalsOnly>;
    using Result = typename Traits::Result;

    struct AngleGroup {
        Real thetaDeg{};
        std::vector<Polarization> polarizations;
        std::vector<std::vector<std::size_t>> requestIndicesByPol;
    };

    AnglePolarizationPlan(const SolverState& state,
                          const StackBuilder& builder,
                          const std::vector<SpectrumAnglePolarization>& requests,
                          Real phiDeg,
                          const std::vector<Real>& wavelengthsUm)
        : mState(state),
          mBuilder(builder),
          mRequestCount(requests.size()),
          mGroups(makeGroups(requests)),
          mAngleSolveGroups(makeAngleSolveGroups(groupAngles(mGroups))),
          mPhiDeg(phiDeg),
          mWavelengthsUm(wavelengthsUm) {}

    [[nodiscard]] bool empty() const {
        return mRequestCount == 0 || mWavelengthsUm.empty();
    }

    [[nodiscard]] const StackBuilder& builder() const { return mBuilder; }
    [[nodiscard]] const std::vector<Real>& wavelengths() const { return mWavelengthsUm; }
    [[nodiscard]] std::size_t wavelengthCount() const { return mWavelengthsUm.size(); }
    [[nodiscard]] std::size_t groupedAxisSize() const { return mGroups.size(); }
    [[nodiscard]] std::size_t wavelengthSolveGroupCount() const {
        return mAngleSolveGroups.size();
    }
    [[nodiscard]] std::size_t jobCount() const {
        return checkedProduct(mGroups.size(), mWavelengthsUm.size(), "spectrum pair job");
    }
    [[nodiscard]] std::size_t outputCount() const {
        return checkedProduct(
            mRequestCount,
            mWavelengthsUm.size(),
            "spectrum pair result");
    }
    [[nodiscard]] bool hasDispersiveMaterials() const {
        return mBuilder.hasDispersiveMaterials() ||
               mState.superstrate.isDispersive() ||
               mState.substrate.isDispersive();
    }

    [[nodiscard]] bool hasAnglePairs() const noexcept {
        return rcwa::hasAnglePairs(mAngleSolveGroups);
    }

    void bindOutput(std::vector<Result>& out) const {
        mOut = &out;
    }

    void solveFlat(std::size_t jobIndex, const PeriodicTensorCache* periodicCache) const {
        executeGroup(
            AngleSolveGroup{
                jobIndex / mWavelengthsUm.size(),
                std::nullopt},
            jobIndex % mWavelengthsUm.size(),
            periodicCache);
    }

    void solveWavelengthGroup(std::size_t wavelengthIndex,
                                const PeriodicTensorCache* periodicCache) const {
        for (const AngleSolveGroup& solveGroup : mAngleSolveGroups) {
            executeGroup(solveGroup, wavelengthIndex, periodicCache);
        }
    }

    void solveWavelengthGroupItem(
        std::size_t wavelengthIndex,
        std::size_t solveGroupIndex,
        const PeriodicTensorCache* periodicCache) const {
        if (solveGroupIndex >= mAngleSolveGroups.size()) {
            throw std::out_of_range("wavelength solve group index is outside the angle/polarization plan");
        }
        executeGroup(
            mAngleSolveGroups[solveGroupIndex],
            wavelengthIndex,
            periodicCache);
    }

private:
    void executeGroup(const AngleSolveGroup& group,
                      std::size_t wavelengthIndex,
                      const PeriodicTensorCache* periodicCache) const {
        const Real wavelengthUm = mWavelengthsUm[wavelengthIndex];
        executeAngleSolveGroup(
            group,
            wavelengthUm,
            mPhiDeg,
            mState,
            mBuilder,
            periodicCache,
            [&](std::size_t groupIndex) { return mGroups[groupIndex].thetaDeg; },
            [&](std::size_t groupIndex) {
                return solveScalar(groupIndex, wavelengthIndex);
            },
            [&](std::size_t groupIndex, const PreparedStack& stack) {
                solvePrepared(groupIndex, wavelengthIndex, stack);
            });
    }

    [[nodiscard]] static std::vector<AngleGroup> makeGroups(
        const std::vector<SpectrumAnglePolarization>& requests) {
        std::vector<AngleGroup> groups;
        groups.reserve(requests.size());
        // Angle requests are commonly generated from dense sweeps.  Keep the
        // insertion order (which defines the public result ordering) while
        // using an index for O(1) angle lookup instead of rescanning every
        // previously seen group for each request.
        std::unordered_map<Real, std::size_t> groupByTheta;
        groupByTheta.reserve(requests.size());
        for (std::size_t requestIndex = 0; requestIndex < requests.size(); ++requestIndex) {
            const auto& request = requests[requestIndex];
            const auto [groupIt, inserted] = groupByTheta.emplace(
                request.thetaDeg,
                groups.size());
            const std::size_t groupIndex = groupIt->second;
            if (inserted) {
                groups.push_back(AngleGroup{request.thetaDeg, {}, {}});
            }

            AngleGroup& group = groups[groupIndex];
            const std::size_t polIndex = findIndex(
                group.polarizations,
                [&](Polarization pol) { return pol == request.polarization; });
            if (polIndex == group.polarizations.size()) {
                group.polarizations.push_back(request.polarization);
                group.requestIndicesByPol.emplace_back();
            }
            group.requestIndicesByPol[polIndex].push_back(requestIndex);
        }
        return groups;
    }

    [[nodiscard]] static std::vector<Real> groupAngles(
        const std::vector<AngleGroup>& groups) {
        std::vector<Real> angles;
        angles.reserve(groups.size());
        for (const AngleGroup& group : groups) {
            angles.push_back(group.thetaDeg);
        }
        return angles;
    }

    void solvePrepared(std::size_t groupIndex,
                       std::size_t wavelengthIndex,
                       const PreparedStack& stack) const {
        const AngleGroup& group = mGroups[groupIndex];
        auto diffraction = Traits::compute(
            stack,
            group.polarizations);
        storeResults(groupIndex, wavelengthIndex, stack, std::move(diffraction));
    }

    template <typename Geometry>
    void storeResults(
        std::size_t groupIndex,
        std::size_t wavelengthIndex,
        const Geometry& geometry,
        std::vector<typename Traits::Diffraction> diffraction) const {
        const AngleGroup& group = mGroups[groupIndex];
        const Real wavelengthUm = mWavelengthsUm[wavelengthIndex];
        for (std::size_t polIndex = 0; polIndex < diffraction.size(); ++polIndex) {
            auto result = Traits::make(
                geometry,
                std::move(diffraction[polIndex]),
                wavelengthUm,
                group.thetaDeg,
                mPhiDeg);
            for (std::size_t requestIndex : group.requestIndicesByPol[polIndex]) {
                (*mOut)[requestIndex * mWavelengthsUm.size() + wavelengthIndex] = result;
            }
        }
    }

    [[nodiscard]] bool solveScalar(std::size_t groupIndex,
                                   std::size_t wavelengthIndex) const {
        const AngleGroup& group = mGroups[groupIndex];
        auto diffraction = Traits::computeScalar(
            mState,
            mBuilder.geometry(),
            mWavelengthsUm[wavelengthIndex],
            group.thetaDeg,
            mPhiDeg,
            group.polarizations);
        if (!diffraction) {
            return false;
        }
        storeResults(
            groupIndex,
            wavelengthIndex,
            mBuilder.geometry(),
            std::move(*diffraction));
        return true;
    }

    const SolverState& mState;
    const StackBuilder& mBuilder;
    std::size_t mRequestCount{};
    std::vector<AngleGroup> mGroups;
    std::vector<AngleSolveGroup> mAngleSolveGroups;
    Real mPhiDeg{};
    const std::vector<Real>& mWavelengthsUm;
    mutable std::vector<Result>* mOut{};
};

template <bool TotalsOnly>
using BatchResult = typename SpectrumBatchTraits<TotalsOnly>::Result;

template <bool TotalsOnly>
std::vector<BatchResult<TotalsOnly>> runAngleSweep(
    const SolverState& state,
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) {
    const ComputationScope scope(state.computation);
    if (thetaDegs.empty() || wavelengthsUm.empty()) {
        return {};
    }
    std::vector<Polarization> pols = polarizations.empty()
        ? std::vector<Polarization>{state.pol}
        : polarizations;
    const StackBuilder builder = makeStackBuilder(state);
    const UniqueWavelengths unique = uniqueWavelengths(wavelengthsUm);
    auto uniqueResults = runSpectrumPlan(
        AngleSweepPlan<TotalsOnly>(
            state,
            builder,
            thetaDegs,
            phiDeg,
            unique.values,
            std::move(pols)),
        workers);
    if (unique.values.size() == wavelengthsUm.size()) {
        return uniqueResults;
    }
    const std::size_t polarizationCount = polarizations.empty()
        ? std::size_t{1}
        : polarizations.size();
    std::vector<BatchResult<TotalsOnly>> out;
    out.resize(checkedProduct(
        checkedProduct(thetaDegs.size(), wavelengthsUm.size(), "spectrum result"),
        polarizationCount,
        "spectrum result"));
    for (std::size_t angle = 0; angle < thetaDegs.size(); ++angle) {
        for (std::size_t wavelength = 0; wavelength < wavelengthsUm.size(); ++wavelength) {
            const std::size_t uniqueWavelength = unique.sourceIndex[wavelength];
            const std::size_t sourceBase =
                (angle * unique.values.size() + uniqueWavelength) * polarizationCount;
            const std::size_t targetBase =
                (angle * wavelengthsUm.size() + wavelength) * polarizationCount;
            for (std::size_t pol = 0; pol < polarizationCount; ++pol) {
                out[targetBase + pol] = uniqueResults[sourceBase + pol];
            }
        }
    }
    return out;
}

template <bool TotalsOnly>
std::vector<BatchResult<TotalsOnly>> runAnglePolarizationSweep(
    const SolverState& state,
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    int workers) {
    const ComputationScope scope(state.computation);
    if (requests.empty() || wavelengthsUm.empty()) {
        return {};
    }
    const StackBuilder builder = makeStackBuilder(state);
    const UniqueWavelengths unique = uniqueWavelengths(wavelengthsUm);
    auto uniqueResults = runSpectrumPlan(
        AnglePolarizationPlan<TotalsOnly>(
            state,
            builder,
            requests,
            phiDeg,
            unique.values),
        workers);
    if (unique.values.size() == wavelengthsUm.size()) {
        return uniqueResults;
    }
    std::vector<BatchResult<TotalsOnly>> out;
    out.resize(checkedProduct(
        requests.size(), wavelengthsUm.size(), "spectrum pair result"));
    for (std::size_t request = 0; request < requests.size(); ++request) {
        for (std::size_t wavelength = 0; wavelength < wavelengthsUm.size(); ++wavelength) {
            out[request * wavelengthsUm.size() + wavelength] =
                uniqueResults[request * unique.values.size() + unique.sourceIndex[wavelength]];
        }
    }
    return out;
}

SpectrumThermalBatchResult runThermalSweep(
    const SolverState& state,
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) {
    const ComputationScope scope(state.computation);
    if (thetaDegs.empty() || wavelengthsUm.empty()) {
        return {};
    }
    std::vector<Polarization> pols = polarizations.empty()
        ? std::vector<Polarization>{state.pol}
        : polarizations;
    const StackBuilder builder = makeStackBuilder(state);
    runIndexedJobs(wavelengthsUm.size(), workers, [&](std::size_t index) {
        builder.validateThermalPassivity(
            wavelengthsUm[index], state.superstrate, state.substrate);
    });
    const std::size_t polarizationCount = pols.size();
    AngleSweepThermalPlan plan(
        state,
        builder,
        thetaDegs,
        phiDeg,
        wavelengthsUm,
        std::move(pols));
    SpectrumThermalBatchResult out;
    out.spectra.resize(checkedProduct(
        plan.jobCount(),
        polarizationCount,
        "combined spectrum result"));
    out.thermalChannels.resize(plan.jobCount());
    plan.bindOutput(out);

    const WavelengthCacheScheduler scheduler(
        plan.builder(),
        plan.wavelengths(),
        plan.groupedAxisSize(),
        plan.jobCount(),
        plan.hasDispersiveMaterials(),
        plan.hasAnglePairs());
    const PeriodicTensorCache staticCache = scheduler.makeStaticCache();
    runCachedJobs(plan, workers, scheduler, cachePtrOrNull(staticCache));
    return out;
}

} // namespace

std::vector<SpectrumResult> RcwaSolver::solveSpectrumBatchOnly(
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations) const {
    return solveSpectrumBatchOnly(wavelengthsUm, polarizations, 1);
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
    const std::vector<Polarization>& polarizations) const {
    return solveSpectrumBatchForAngles(thetaDegs, phiDeg, wavelengthsUm, polarizations, 1);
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
    const std::vector<Real>& wavelengthsUm) const {
    return solveSpectrumBatchForAnglePolarizations(requests, phiDeg, wavelengthsUm, 1);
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
    const std::vector<Polarization>& polarizations) const {
    return solveSpectrumBatchTotalsOnly(wavelengthsUm, polarizations, 1);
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
    const std::vector<Polarization>& polarizations) const {
    return solveSpectrumBatchTotalsForAngles(
        thetaDegs, phiDeg, wavelengthsUm, polarizations, 1);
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
    const std::vector<Real>& wavelengthsUm) const {
    return solveSpectrumBatchTotalsForAnglePolarizations(
        requests, phiDeg, wavelengthsUm, 1);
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
} // namespace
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
                else if (f1 != f0)
                    next = z0 - (f0 / scale) * (z1 - z0) / (f1 / scale - f0 / scale);
                else {
                    out.status = "singular_interpolation";
                    break;
                }
            }
            if (samples.size() == 3)
                samples.resize(2);
        }
        out.error = std::abs(next - z);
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
    const PeriodicTensorCache staticCache = builder.hasPeriodicLayers()
        ? builder.makeStaticPeriodicCache(wavelengthsUm.front())
        : PeriodicTensorCache{};
    const PeriodicTensorCache* staticCachePtr = staticCache.empty()
        ? nullptr
        : &staticCache;
    const bool hasDynamicPeriodicLayers = builder.hasDynamicPeriodicLayers();

    std::vector<Result> out(wavelengthsUm.size());
    runIndexedJobs(wavelengthsUm.size(), workers, [&](std::size_t index) {
        const Real wavelengthUm = wavelengthsUm[index];
        PeriodicTensorCache dynamicCache = hasDynamicPeriodicLayers
            ? builder.makePeriodicTensorCache(wavelengthUm, staticCachePtr)
            : PeriodicTensorCache{};
        const PeriodicTensorCache* cache = hasDynamicPeriodicLayers
            ? (dynamicCache.empty() ? nullptr : &dynamicCache)
            : staticCachePtr;
        PreparedStack stack = prepareStackFromState(
            state,
            builder,
            wavelengthUm,
            state.thetaDeg,
            state.phiDeg,
            cache);
        out[index] = solveFn(stack, wavelengthUm);
    });
    return out;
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

} // namespace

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

    // Refine the complete bracket at every level.  The former implementation
    // refined only the three points around the current maximum; that is fast
    // for broad, unimodal responses but can permanently miss a narrow peak if
    // the initial grid happens to fall between its samples.  Keeping all
    // sampled points in the cache makes the search deterministic and allows
    // multiple resonances to compete at the final level.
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

    // A bracket boundary can be the true maximum when the requested interval
    // clips a resonance.  Return the sampled boundary rather than throwing;
    // callers can enlarge the bracket when an interior resonance is required.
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
    const std::vector<Real>& wavelengthsUm) const {
    return solveZeroOrderAmplitudesBatchOnly(wavelengthsUm, 1);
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
    const std::vector<Real>& wavelengthsUm) const {
    return solveDirectionalThermalChannelsBatchOnly(wavelengthsUm, 1);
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

} // namespace rcwa
