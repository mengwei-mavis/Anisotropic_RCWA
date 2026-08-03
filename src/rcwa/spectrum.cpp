#include "rcwa/solver.hpp"

#include <cstddef>
#include <optional>
#include <utility>

#include "rcwa/scalar_stack.hpp"

namespace rcwa {
namespace {

template <bool TotalsOnly>
struct SpectrumBatchTraits;

template <>
struct SpectrumBatchTraits<false> {
    using Result = SpectrumResult;
    using Diffraction = DiffractionResult;

    [[nodiscard]] static std::vector<Diffraction> compute(
        const PreparedStack& stack,
        const std::vector<Polarization>& pols,
        StackingAlgorithm algorithm) {
        return computeStackEfficienciesForPolarizations(
            stack.media,
            stack.totalHarmonics,
            stack.centerIdx,
            pols,
            algorithm);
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
        const std::vector<Polarization>& pols,
        StackingAlgorithm algorithm) {
        return computeStackTotalsForPolarizations(
            stack.media,
            stack.totalHarmonics,
            stack.centerIdx,
            pols,
            algorithm);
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
                             bool hasDispersiveMaterials)
        : mBuilder(builder),
          mWavelengthsUm(wavelengthsUm),
          mGroupedAxisSize(groupedAxisSize),
          mJobCount(jobCount),
          mHasPeriodicLayers(builder.hasPeriodicLayers()),
          mHasDynamicPeriodicLayers(builder.hasDynamicPeriodicLayers()),
          mHasDispersiveMaterials(hasDispersiveMaterials) {}

    [[nodiscard]] PeriodicTensorCache makeStaticCache() const {
        if (!mHasPeriodicLayers || mWavelengthsUm.empty()) {
            return {};
        }
        return mBuilder.makeStaticPeriodicCache(mWavelengthsUm.front());
    }

    [[nodiscard]] bool shouldGroupByWavelength() const {
        return mGroupedAxisSize > 1 &&
               (mHasDynamicPeriodicLayers || mHasDispersiveMaterials);
    }

    [[nodiscard]] bool shouldPrefetchCaches(int workers) const {
        return mHasDynamicPeriodicLayers &&
               boundedWorkerCount(workers, mJobCount) >
               boundedWorkerCount(workers, mWavelengthsUm.size());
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
};

[[nodiscard]] const PeriodicTensorCache* cachePtrOrNull(
    const PeriodicTensorCache& cache) noexcept {
    return cache.empty() ? nullptr : &cache;
}

template <typename Plan>
void runCachedJobs(const Plan& plan,
                     int workers,
                     const WavelengthCacheScheduler& scheduler,
                     const PeriodicTensorCache* staticCache) {
    if (scheduler.shouldGroupByWavelength()) {
        if (scheduler.shouldPrefetchCaches(workers)) {
            const std::size_t groupedAxisSize = plan.groupedAxisSize();
            const std::size_t workerCount = static_cast<std::size_t>(
                boundedWorkerCount(workers, plan.jobCount()));
            const std::size_t cacheTileSize = std::min(
                plan.wavelengthCount(),
                std::size_t{1} + (workerCount - 1) / groupedAxisSize);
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

                const std::size_t tileJobCount = checkedProduct(
                    groupedAxisSize,
                    tileCount,
                    "spectrum cache tile job");
                runIndexedJobs(tileJobCount, workers, [&](std::size_t tileJobIndex) {
                    const std::size_t groupedIndex = tileJobIndex / tileCount;
                    const std::size_t tileIndex = tileJobIndex % tileCount;
                    const std::size_t wavelengthIndex = tileBegin + tileIndex;
                    const std::size_t jobIndex =
                        groupedIndex * plan.wavelengthCount() + wavelengthIndex;
                    plan.solveFlat(jobIndex, cachePtrOrNull(caches[tileIndex]));
                });
            }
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
        plan.hasDispersiveMaterials());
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

template <bool TotalsOnly>
class AngleSweepPlan {
public:
    using Traits = SpectrumBatchTraits<TotalsOnly>;
    using Result = typename Traits::Result;

    AngleSweepPlan(const SolverState& state,
                   const StackBuilder& builder,
                   const std::vector<Real>& thetaDegs,
                   Real phiDeg,
                   const std::vector<Real>& wavelengthsUm,
                   std::vector<Polarization> polarizations)
        : mState(state),
          mBuilder(builder),
          mThetaDegs(thetaDegs),
          mPhiDeg(phiDeg),
          mWavelengthsUm(wavelengthsUm),
          mPolarizations(std::move(polarizations)) {}

    [[nodiscard]] bool empty() const {
        return mThetaDegs.empty() || mWavelengthsUm.empty();
    }

    [[nodiscard]] const StackBuilder& builder() const { return mBuilder; }
    [[nodiscard]] const std::vector<Real>& wavelengths() const { return mWavelengthsUm; }
    [[nodiscard]] std::size_t wavelengthCount() const { return mWavelengthsUm.size(); }
    [[nodiscard]] std::size_t groupedAxisSize() const { return mThetaDegs.size(); }
    [[nodiscard]] std::size_t jobCount() const {
        return checkedProduct(mThetaDegs.size(), mWavelengthsUm.size(), "spectrum job");
    }
    [[nodiscard]] std::size_t outputCount() const {
        return checkedProduct(jobCount(), mPolarizations.size(), "spectrum result");
    }
    [[nodiscard]] bool hasDispersiveMaterials() const {
        return mBuilder.hasDispersiveMaterials() ||
               mState.superstrate.isDispersive() ||
               mState.substrate.isDispersive();
    }

    void bindOutput(std::vector<Result>& out) const {
        mOut = &out;
    }

    void solveFlat(std::size_t jobIndex, const PeriodicTensorCache* periodicCache) const {
        const std::size_t angleIndex = jobIndex / mWavelengthsUm.size();
        const std::size_t wavelengthIndex = jobIndex % mWavelengthsUm.size();
        solveOne(angleIndex, wavelengthIndex, jobIndex, periodicCache);
    }

    void solveWavelengthGroup(std::size_t wavelengthIndex,
                                const PeriodicTensorCache* periodicCache) const {
        std::optional<PreparedStack> previousStack;
        for (std::size_t angleIndex = 0; angleIndex < mThetaDegs.size(); ++angleIndex) {
            const std::size_t jobIndex = angleIndex * mWavelengthsUm.size() + wavelengthIndex;
            const Real thetaDeg = mThetaDegs[angleIndex];
            const Real wavelengthUm = mWavelengthsUm[wavelengthIndex];
            if (solveScalar(wavelengthUm, thetaDeg, jobIndex)) {
                previousStack.reset();
                continue;
            }
            PreparedStack stack = mBuilder.prepare(
                wavelengthUm,
                thetaDeg,
                mPhiDeg,
                mState.superstrate,
                mState.substrate,
                periodicCache,
                false,
                previousStack ? &*previousStack : nullptr);
            solvePrepared(
                stack,
                wavelengthUm,
                thetaDeg,
                jobIndex);
            previousStack = std::move(stack);
        }
    }

private:
    void solvePrepared(const PreparedStack& stack,
                       Real wavelengthUm,
                       Real thetaDeg,
                       std::size_t jobIndex) const {
        auto diffraction = Traits::compute(
            stack,
            mPolarizations,
            mState.stackingAlgorithm);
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

    void solveOne(std::size_t angleIndex,
                   std::size_t wavelengthIndex,
                   std::size_t jobIndex,
                   const PeriodicTensorCache* periodicCache) const {
        const Real thetaDeg = mThetaDegs[angleIndex];
        const Real wavelengthUm = mWavelengthsUm[wavelengthIndex];
        if (solveScalar(wavelengthUm, thetaDeg, jobIndex)) {
            return;
        }
        PreparedStack stack = mBuilder.prepare(
            wavelengthUm,
            thetaDeg,
            mPhiDeg,
            mState.superstrate,
            mState.substrate,
            periodicCache);
        solvePrepared(stack, wavelengthUm, thetaDeg, jobIndex);
    }

    const SolverState& mState;
    const StackBuilder& mBuilder;
    const std::vector<Real>& mThetaDegs;
    Real mPhiDeg{};
    const std::vector<Real>& mWavelengthsUm;
    std::vector<Polarization> mPolarizations;
    mutable std::vector<Result>* mOut{};
};

class AngleSweepThermalPlan {
public:
    AngleSweepThermalPlan(const SolverState& state,
                          const StackBuilder& builder,
                          const std::vector<Real>& thetaDegs,
                          Real phiDeg,
                          const std::vector<Real>& wavelengthsUm,
                          std::vector<Polarization> polarizations)
        : mState(state),
          mBuilder(builder),
          mThetaDegs(thetaDegs),
          mPhiDeg(phiDeg),
          mWavelengthsUm(wavelengthsUm),
          mPolarizations(std::move(polarizations)) {}

    [[nodiscard]] const StackBuilder& builder() const { return mBuilder; }
    [[nodiscard]] const std::vector<Real>& wavelengths() const { return mWavelengthsUm; }
    [[nodiscard]] std::size_t wavelengthCount() const { return mWavelengthsUm.size(); }
    [[nodiscard]] std::size_t groupedAxisSize() const { return mThetaDegs.size(); }
    [[nodiscard]] std::size_t jobCount() const {
        return checkedProduct(
            mThetaDegs.size(),
            mWavelengthsUm.size(),
            "combined spectrum/thermal job");
    }
    [[nodiscard]] bool hasDispersiveMaterials() const {
        return mBuilder.hasDispersiveMaterials() ||
               mState.superstrate.isDispersive() ||
               mState.substrate.isDispersive();
    }

    void bindOutput(SpectrumThermalBatchResult& out) const { mOut = &out; }

    void solveFlat(std::size_t jobIndex,
                   const PeriodicTensorCache* periodicCache) const {
        solveOne(
            jobIndex / mWavelengthsUm.size(),
            jobIndex % mWavelengthsUm.size(),
            jobIndex,
            periodicCache);
    }

    void solveWavelengthGroup(std::size_t wavelengthIndex,
                              const PeriodicTensorCache* periodicCache) const {
        std::optional<PreparedStack> previousStack;
        for (std::size_t angleIndex = 0; angleIndex < mThetaDegs.size(); ++angleIndex) {
            const std::size_t jobIndex =
                angleIndex * mWavelengthsUm.size() + wavelengthIndex;
            const Real wavelengthUm = mWavelengthsUm[wavelengthIndex];
            const Real thetaDeg = mThetaDegs[angleIndex];
            PreparedStack stack = mBuilder.prepare(
                wavelengthUm,
                thetaDeg,
                mPhiDeg,
                mState.superstrate,
                mState.substrate,
                periodicCache,
                false,
                previousStack ? &*previousStack : nullptr);
            solvePrepared(stack, wavelengthUm, thetaDeg, jobIndex);
            previousStack = std::move(stack);
        }
    }

private:
    void solvePrepared(const PreparedStack& stack,
                       Real wavelengthUm,
                       Real thetaDeg,
                       std::size_t jobIndex) const {
        auto combined = computeStackTotalsAndTopDirectionalThermalChannels(
            stack.media,
            stack.totalHarmonics,
            stack.centerIdx,
            mPolarizations,
            mState.stackingAlgorithm);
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
            std::move(combined.thermal),
            stack,
            wavelengthUm,
            thetaDeg,
            mPhiDeg);
    }

    void solveOne(std::size_t angleIndex,
                  std::size_t wavelengthIndex,
                  std::size_t jobIndex,
                  const PeriodicTensorCache* periodicCache) const {
        const Real wavelengthUm = mWavelengthsUm[wavelengthIndex];
        const Real thetaDeg = mThetaDegs[angleIndex];
        PreparedStack stack = mBuilder.prepare(
            wavelengthUm,
            thetaDeg,
            mPhiDeg,
            mState.superstrate,
            mState.substrate,
            periodicCache);
        solvePrepared(stack, wavelengthUm, thetaDeg, jobIndex);
    }

    const SolverState& mState;
    const StackBuilder& mBuilder;
    const std::vector<Real>& mThetaDegs;
    Real mPhiDeg{};
    const std::vector<Real>& mWavelengthsUm;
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
          mPhiDeg(phiDeg),
          mWavelengthsUm(wavelengthsUm) {}

    [[nodiscard]] bool empty() const {
        return mRequestCount == 0 || mWavelengthsUm.empty();
    }

    [[nodiscard]] const StackBuilder& builder() const { return mBuilder; }
    [[nodiscard]] const std::vector<Real>& wavelengths() const { return mWavelengthsUm; }
    [[nodiscard]] std::size_t wavelengthCount() const { return mWavelengthsUm.size(); }
    [[nodiscard]] std::size_t groupedAxisSize() const { return mGroups.size(); }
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

    void bindOutput(std::vector<Result>& out) const {
        mOut = &out;
    }

    void solveFlat(std::size_t jobIndex, const PeriodicTensorCache* periodicCache) const {
        solveOne(
            jobIndex / mWavelengthsUm.size(),
            jobIndex % mWavelengthsUm.size(),
            periodicCache);
    }

    void solveWavelengthGroup(std::size_t wavelengthIndex,
                                const PeriodicTensorCache* periodicCache) const {
        std::optional<PreparedStack> previousStack;
        for (std::size_t groupIndex = 0; groupIndex < mGroups.size(); ++groupIndex) {
            const AngleGroup& group = mGroups[groupIndex];
            const Real wavelengthUm = mWavelengthsUm[wavelengthIndex];
            if (solveScalar(groupIndex, wavelengthIndex)) {
                previousStack.reset();
                continue;
            }
            PreparedStack stack = mBuilder.prepare(
                wavelengthUm,
                group.thetaDeg,
                mPhiDeg,
                mState.superstrate,
                mState.substrate,
                periodicCache,
                false,
                previousStack ? &*previousStack : nullptr);
            solvePrepared(groupIndex, wavelengthIndex, stack);
            previousStack = std::move(stack);
        }
    }

private:
    [[nodiscard]] static std::vector<AngleGroup> makeGroups(
        const std::vector<SpectrumAnglePolarization>& requests) {
        std::vector<AngleGroup> groups;
        groups.reserve(requests.size());
        for (std::size_t requestIndex = 0; requestIndex < requests.size(); ++requestIndex) {
            const auto& request = requests[requestIndex];
            const std::size_t groupIndex = findIndex(
                groups,
                [&](const AngleGroup& group) { return group.thetaDeg == request.thetaDeg; });
            if (groupIndex == groups.size()) {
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

    void solvePrepared(std::size_t groupIndex,
                       std::size_t wavelengthIndex,
                       const PreparedStack& stack) const {
        const AngleGroup& group = mGroups[groupIndex];
        const Real wavelengthUm = mWavelengthsUm[wavelengthIndex];
        auto diffraction = Traits::compute(
            stack,
            group.polarizations,
            mState.stackingAlgorithm);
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

    void solveOne(std::size_t groupIndex,
                  std::size_t wavelengthIndex,
                  const PeriodicTensorCache* periodicCache) const {
        const AngleGroup& group = mGroups[groupIndex];
        const Real wavelengthUm = mWavelengthsUm[wavelengthIndex];
        if (solveScalar(groupIndex, wavelengthIndex)) {
            return;
        }
        PreparedStack stack = mBuilder.prepare(
            wavelengthUm,
            group.thetaDeg,
            mPhiDeg,
            mState.superstrate,
            mState.substrate,
            periodicCache);
        solvePrepared(groupIndex, wavelengthIndex, stack);
    }

    const SolverState& mState;
    const StackBuilder& mBuilder;
    std::size_t mRequestCount{};
    std::vector<AngleGroup> mGroups;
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
    if (thetaDegs.empty() || wavelengthsUm.empty()) {
        return {};
    }
    std::vector<Polarization> pols = polarizations.empty()
        ? std::vector<Polarization>{state.pol}
        : polarizations;
    const StackBuilder builder = makeStackBuilder(state);
    return runSpectrumPlan(
        AngleSweepPlan<TotalsOnly>(
            state,
            builder,
            thetaDegs,
            phiDeg,
            wavelengthsUm,
            std::move(pols)),
        workers);
}

template <bool TotalsOnly>
std::vector<BatchResult<TotalsOnly>> runAnglePolarizationSweep(
    const SolverState& state,
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    int workers) {
    if (requests.empty() || wavelengthsUm.empty()) {
        return {};
    }
    const StackBuilder builder = makeStackBuilder(state);
    return runSpectrumPlan(
        AnglePolarizationPlan<TotalsOnly>(
            state,
            builder,
            requests,
            phiDeg,
            wavelengthsUm),
        workers);
}

SpectrumThermalBatchResult runThermalSweep(
    const SolverState& state,
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    const std::vector<Polarization>& polarizations,
    int workers) {
    if (thetaDegs.empty() || wavelengthsUm.empty()) {
        return {};
    }
    std::vector<Polarization> pols = polarizations.empty()
        ? std::vector<Polarization>{state.pol}
        : polarizations;
    const StackBuilder builder = makeStackBuilder(state);
    for (const Real wavelengthUm : wavelengthsUm) {
        builder.validateThermalPassivity(
            wavelengthUm, state.superstrate, state.substrate);
    }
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
        plan.hasDispersiveMaterials());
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

} // namespace rcwa
