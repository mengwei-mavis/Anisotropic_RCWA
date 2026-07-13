#include "rcwa/solver.hpp"

#include <cstddef>
#include <utility>

namespace rcwa {
namespace {

template <bool TotalsOnly>
struct SpectrumBatchTraits;

template <>
struct SpectrumBatchTraits<false> {
    using Result = SpectrumResult;
    using Diffraction = DiffractionResult;

    [[nodiscard]] static std::vector<Diffraction> compute(const PreparedStack& stack,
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
};

template <>
struct SpectrumBatchTraits<true> {
    using Result = SpectrumTotalsResult;
    using Diffraction = DiffractionTotals;

    [[nodiscard]] static std::vector<Diffraction> compute(const PreparedStack& stack,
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
            std::vector<PeriodicTensorCache> caches(plan.wavelengthCount());
            runIndexedJobs(plan.wavelengthCount(), workers, [&](std::size_t wavelengthIndex) {
                caches[wavelengthIndex] =
                    scheduler.makeCacheForWavelength(wavelengthIndex, staticCache);
            });
            runIndexedJobs(plan.jobCount(), workers, [&](std::size_t jobIndex) {
                const std::size_t wavelengthIndex = jobIndex % plan.wavelengthCount();
                plan.solveFlat(jobIndex, cachePtrOrNull(caches[wavelengthIndex]));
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

    AngleSweepPlan(const StackBuilder& builder,
                   const Material& superstrate,
                   const Material& substrate,
                   const std::vector<Real>& thetaDegs,
                   Real phiDeg,
                   const std::vector<Real>& wavelengthsUm,
                   std::vector<Polarization> polarizations)
        : mBuilder(builder),
          mSuperstrate(superstrate),
          mSubstrate(substrate),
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
               mSuperstrate.isDispersive() ||
               mSubstrate.isDispersive();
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
        for (std::size_t angleIndex = 0; angleIndex < mThetaDegs.size(); ++angleIndex) {
            const std::size_t jobIndex = angleIndex * mWavelengthsUm.size() + wavelengthIndex;
            solveOne(angleIndex, wavelengthIndex, jobIndex, periodicCache);
        }
    }

private:
    void solveOne(std::size_t angleIndex,
                   std::size_t wavelengthIndex,
                   std::size_t jobIndex,
                   const PeriodicTensorCache* periodicCache) const {
        const Real thetaDeg = mThetaDegs[angleIndex];
        const Real wavelengthUm = mWavelengthsUm[wavelengthIndex];
        PreparedStack stack = mBuilder.prepare(
            wavelengthUm,
            thetaDeg,
            mPhiDeg,
            mSuperstrate,
            mSubstrate,
            periodicCache);
        auto diffraction = Traits::compute(stack, mPolarizations);
        const std::size_t offset = jobIndex * mPolarizations.size();
        for (std::size_t polIndex = 0; polIndex < diffraction.size(); ++polIndex) {
            (*mOut)[offset + polIndex] = Traits::make(
                stack,
                std::move(diffraction[polIndex]),
                wavelengthUm,
                thetaDeg,
                mPhiDeg);
        }
    }

    const StackBuilder& mBuilder;
    const Material& mSuperstrate;
    const Material& mSubstrate;
    const std::vector<Real>& mThetaDegs;
    Real mPhiDeg{};
    const std::vector<Real>& mWavelengthsUm;
    std::vector<Polarization> mPolarizations;
    mutable std::vector<Result>* mOut{};
};

class AngleSweepThermalPlan {
public:
    AngleSweepThermalPlan(const StackBuilder& builder,
                          const Material& superstrate,
                          const Material& substrate,
                          const std::vector<Real>& thetaDegs,
                          Real phiDeg,
                          const std::vector<Real>& wavelengthsUm,
                          std::vector<Polarization> polarizations)
        : mBuilder(builder),
          mSuperstrate(superstrate),
          mSubstrate(substrate),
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
               mSuperstrate.isDispersive() ||
               mSubstrate.isDispersive();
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
        for (std::size_t angleIndex = 0; angleIndex < mThetaDegs.size(); ++angleIndex) {
            const std::size_t jobIndex =
                angleIndex * mWavelengthsUm.size() + wavelengthIndex;
            solveOne(angleIndex, wavelengthIndex, jobIndex, periodicCache);
        }
    }

private:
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
            mSuperstrate,
            mSubstrate,
            periodicCache);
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
            std::move(combined.thermal),
            stack,
            wavelengthUm,
            thetaDeg,
            mPhiDeg);
    }

    const StackBuilder& mBuilder;
    const Material& mSuperstrate;
    const Material& mSubstrate;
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

    AnglePolarizationPlan(const StackBuilder& builder,
                          const Material& superstrate,
                          const Material& substrate,
                          const std::vector<SpectrumAnglePolarization>& requests,
                          Real phiDeg,
                          const std::vector<Real>& wavelengthsUm)
        : mBuilder(builder),
          mSuperstrate(superstrate),
          mSubstrate(substrate),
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
               mSuperstrate.isDispersive() ||
               mSubstrate.isDispersive();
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
        for (std::size_t groupIndex = 0; groupIndex < mGroups.size(); ++groupIndex) {
            solveOne(groupIndex, wavelengthIndex, periodicCache);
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

    void solveOne(std::size_t groupIndex,
                   std::size_t wavelengthIndex,
                   const PeriodicTensorCache* periodicCache) const {
        const AngleGroup& group = mGroups[groupIndex];
        const Real wavelengthUm = mWavelengthsUm[wavelengthIndex];
        PreparedStack stack = mBuilder.prepare(
            wavelengthUm,
            group.thetaDeg,
            mPhiDeg,
            mSuperstrate,
            mSubstrate,
            periodicCache);
        auto diffraction = Traits::compute(stack, group.polarizations);
        for (std::size_t polIndex = 0; polIndex < diffraction.size(); ++polIndex) {
            auto result = Traits::make(
                stack,
                std::move(diffraction[polIndex]),
                wavelengthUm,
                group.thetaDeg,
                mPhiDeg);
            for (std::size_t requestIndex : group.requestIndicesByPol[polIndex]) {
                (*mOut)[requestIndex * mWavelengthsUm.size() + wavelengthIndex] = result;
            }
        }
    }

    const StackBuilder& mBuilder;
    const Material& mSuperstrate;
    const Material& mSubstrate;
    std::size_t mRequestCount{};
    std::vector<AngleGroup> mGroups;
    Real mPhiDeg{};
    const std::vector<Real>& mWavelengthsUm;
    mutable std::vector<Result>* mOut{};
};

} // namespace

std::vector<SpectrumResult> runSpectrumBatch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    std::vector<Polarization> polarizations,
    int workers) {
    return runSpectrumPlan(
        AngleSweepPlan<false>(
            builder,
            superstrate,
            substrate,
            thetaDegs,
            phiDeg,
            wavelengthsUm,
            std::move(polarizations)),
        workers);
}

std::vector<SpectrumResult> runAnglePolBatch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    int workers) {
    return runSpectrumPlan(
        AnglePolarizationPlan<false>(
            builder,
            superstrate,
            substrate,
            requests,
            phiDeg,
            wavelengthsUm),
        workers);
}

std::vector<SpectrumTotalsResult> runSpectrumTotalsBatch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    std::vector<Polarization> polarizations,
    int workers) {
    return runSpectrumPlan(
        AngleSweepPlan<true>(
            builder,
            superstrate,
            substrate,
            thetaDegs,
            phiDeg,
            wavelengthsUm,
            std::move(polarizations)),
        workers);
}

std::vector<SpectrumTotalsResult> runAnglePolTotalsBatch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    int workers) {
    return runSpectrumPlan(
        AnglePolarizationPlan<true>(
            builder,
            superstrate,
            substrate,
            requests,
            phiDeg,
            wavelengthsUm),
        workers);
}

SpectrumThermalBatchResult runSpectrumThermalBatch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<Real>& thetaDegs,
    Real phiDeg,
    const std::vector<Real>& wavelengthsUm,
    std::vector<Polarization> polarizations,
    int workers) {
    const std::size_t polarizationCount = polarizations.size();
    AngleSweepThermalPlan plan(
        builder,
        superstrate,
        substrate,
        thetaDegs,
        phiDeg,
        wavelengthsUm,
        std::move(polarizations));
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

} // namespace rcwa
