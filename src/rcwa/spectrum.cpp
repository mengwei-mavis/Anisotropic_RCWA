#include "rcwa/solver_internal.hpp"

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
        return compute_stack_efficiencies_for_polarizations(
            stack.media,
            stack.total_harmonics,
            stack.center_idx,
            pols);
    }

    [[nodiscard]] static Result make(const PreparedStack& stack,
                                     Diffraction d,
                                     Real wavelength_um,
                                     Real theta_deg,
                                     Real phi_deg) {
        return make_spectrum_result(
            stack,
            std::move(d),
            wavelength_um,
            theta_deg,
            phi_deg);
    }
};

template <>
struct SpectrumBatchTraits<true> {
    using Result = SpectrumTotalsResult;
    using Diffraction = DiffractionTotals;

    [[nodiscard]] static std::vector<Diffraction> compute(const PreparedStack& stack,
                                                          const std::vector<Polarization>& pols) {
        return compute_stack_totals_for_polarizations(
            stack.media,
            stack.total_harmonics,
            stack.center_idx,
            pols);
    }

    [[nodiscard]] static Result make(const PreparedStack& stack,
                                     Diffraction d,
                                     Real wavelength_um,
                                     Real theta_deg,
                                     Real phi_deg) {
        return make_spectrum_totals_result(
            stack,
            std::move(d),
            wavelength_um,
            theta_deg,
            phi_deg);
    }
};

class WavelengthCacheScheduler {
public:
    WavelengthCacheScheduler(const StackBuilder& builder,
                             const std::vector<Real>& wavelengths_um,
                             std::size_t grouped_axis_size,
                             std::size_t job_count)
        : builder_(builder),
          wavelengths_um_(wavelengths_um),
          grouped_axis_size_(grouped_axis_size),
          job_count_(job_count),
          has_periodic_layers_(builder.has_periodic_layers()) {}

    [[nodiscard]] PeriodicTensorCache make_static_cache() const {
        if (!has_periodic_layers_ || wavelengths_um_.empty()) {
            return {};
        }
        return builder_.make_static_periodic_cache(wavelengths_um_.front());
    }

    [[nodiscard]] bool should_group_by_wavelength() const {
        return grouped_axis_size_ > 1 && has_periodic_layers_;
    }

    [[nodiscard]] bool should_prefetch_caches(int workers) const {
        return bounded_worker_count(workers, job_count_) >
               bounded_worker_count(workers, wavelengths_um_.size());
    }

    [[nodiscard]] PeriodicTensorCache make_cache_for_wavelength(
        std::size_t wavelength_index,
        const PeriodicTensorCache* static_cache) const {
        if (!has_periodic_layers_) {
            return {};
        }
        return builder_.make_periodic_tensor_cache(
            wavelengths_um_[wavelength_index],
            static_cache);
    }

private:
    const StackBuilder& builder_;
    const std::vector<Real>& wavelengths_um_;
    std::size_t grouped_axis_size_{};
    std::size_t job_count_{};
    bool has_periodic_layers_{};
};

template <bool TotalsOnly>
class SpectrumBatchRunner {
public:
    SpectrumBatchRunner(const StackBuilder& builder,
                        const Material& superstrate,
                        const Material& substrate,
                        const std::vector<Real>& theta_degs,
                        Real phi_deg,
                        const std::vector<Real>& wavelengths_um,
                        std::vector<Polarization> polarizations)
        : builder_(builder),
          superstrate_(superstrate),
          substrate_(substrate),
          theta_degs_(theta_degs),
          phi_deg_(phi_deg),
          wavelengths_um_(wavelengths_um),
          polarizations_(std::move(polarizations)) {}

    [[nodiscard]] std::vector<typename SpectrumBatchTraits<TotalsOnly>::Result> run(
        int workers) const {
        if (theta_degs_.empty() || wavelengths_um_.empty()) {
            return {};
        }

        const std::size_t jobs = job_count();
        std::vector<typename SpectrumBatchTraits<TotalsOnly>::Result> out(
            checked_product(jobs, polarizations_.size(), "spectrum result"));

        const WavelengthCacheScheduler scheduler(
            builder_,
            wavelengths_um_,
            theta_degs_.size(),
            jobs);
        const PeriodicTensorCache static_cache = scheduler.make_static_cache();
        const PeriodicTensorCache* static_cache_ptr =
            static_cache.empty() ? nullptr : &static_cache;
        if (scheduler.should_group_by_wavelength()) {
            if (scheduler.should_prefetch_caches(workers)) {
                run_cached_flat_jobs(workers, scheduler, static_cache_ptr, out);
                return out;
            }
            run_wavelength_grouped_jobs(workers, scheduler, static_cache_ptr, out);
            return out;
        }

        run_flat_jobs(workers, static_cache_ptr, out);
        return out;
    }

private:
    [[nodiscard]] std::size_t job_count() const {
        return checked_product(theta_degs_.size(), wavelengths_um_.size(), "spectrum job");
    }

    void solve_job(std::size_t angle_index,
                   std::size_t wavelength_index,
                   const PeriodicTensorCache* periodic_cache,
                   std::size_t result_job_index,
                   std::vector<typename SpectrumBatchTraits<TotalsOnly>::Result>& out) const {
        const Real theta_deg = theta_degs_[angle_index];
        const Real wavelength_um = wavelengths_um_[wavelength_index];
        PreparedStack stack = builder_.prepare(
            wavelength_um,
            theta_deg,
            phi_deg_,
            superstrate_,
            substrate_,
            periodic_cache);
        auto diffraction = SpectrumBatchTraits<TotalsOnly>::compute(stack, polarizations_);
        const std::size_t offset = result_job_index * polarizations_.size();
        for (std::size_t pol_index = 0; pol_index < diffraction.size(); ++pol_index) {
            out[offset + pol_index] = SpectrumBatchTraits<TotalsOnly>::make(
                stack,
                std::move(diffraction[pol_index]),
                wavelength_um,
                theta_deg,
                phi_deg_);
        }
    }

    void run_flat_jobs(int workers,
                       const PeriodicTensorCache* static_cache,
                       std::vector<typename SpectrumBatchTraits<TotalsOnly>::Result>& out) const {
        run_indexed_jobs(job_count(), workers, [&](std::size_t index) {
            const std::size_t angle_index = index / wavelengths_um_.size();
            const std::size_t wavelength_index = index % wavelengths_um_.size();
            solve_job(angle_index, wavelength_index, static_cache, index, out);
        });
    }

    void run_cached_flat_jobs(
        int workers,
        const WavelengthCacheScheduler& scheduler,
        const PeriodicTensorCache* static_cache,
        std::vector<typename SpectrumBatchTraits<TotalsOnly>::Result>& out) const {
        std::vector<PeriodicTensorCache> caches(wavelengths_um_.size());
        run_indexed_jobs(wavelengths_um_.size(), workers, [&](std::size_t wavelength_index) {
            caches[wavelength_index] =
                scheduler.make_cache_for_wavelength(wavelength_index, static_cache);
        });
        run_indexed_jobs(job_count(), workers, [&](std::size_t index) {
            const std::size_t angle_index = index / wavelengths_um_.size();
            const std::size_t wavelength_index = index % wavelengths_um_.size();
            const PeriodicTensorCache* cache_ptr = caches[wavelength_index].empty()
                ? nullptr
                : &caches[wavelength_index];
            solve_job(angle_index, wavelength_index, cache_ptr, index, out);
        });
    }

    void run_wavelength_grouped_jobs(
        int workers,
        const WavelengthCacheScheduler& scheduler,
        const PeriodicTensorCache* static_cache,
        std::vector<typename SpectrumBatchTraits<TotalsOnly>::Result>& out) const {
        run_indexed_jobs(wavelengths_um_.size(), workers, [&](std::size_t wavelength_index) {
            PeriodicTensorCache cache =
                scheduler.make_cache_for_wavelength(wavelength_index, static_cache);
            const PeriodicTensorCache* cache_ptr = cache.empty() ? nullptr : &cache;
            for (std::size_t angle_index = 0; angle_index < theta_degs_.size(); ++angle_index) {
                const std::size_t result_job_index =
                    angle_index * wavelengths_um_.size() + wavelength_index;
                solve_job(angle_index, wavelength_index, cache_ptr, result_job_index, out);
            }
        });
    }

    const StackBuilder& builder_;
    const Material& superstrate_;
    const Material& substrate_;
    const std::vector<Real>& theta_degs_;
    Real phi_deg_{};
    const std::vector<Real>& wavelengths_um_;
    std::vector<Polarization> polarizations_;
};

template <bool TotalsOnly>
class AnglePolBatchRunner {
public:
    AnglePolBatchRunner(
        const StackBuilder& builder,
        const Material& superstrate,
        const Material& substrate,
        const std::vector<SpectrumAnglePolarization>& requests,
        Real phi_deg,
        const std::vector<Real>& wavelengths_um)
        : builder_(builder),
          superstrate_(superstrate),
          substrate_(substrate),
          request_count_(requests.size()),
          groups_(make_groups(requests)),
          phi_deg_(phi_deg),
          wavelengths_um_(wavelengths_um) {}

    [[nodiscard]] std::vector<typename SpectrumBatchTraits<TotalsOnly>::Result> run(
        int workers) const {
        if (request_count_ == 0 || wavelengths_um_.empty()) {
            return {};
        }

        const std::size_t jobs = job_count();
        std::vector<typename SpectrumBatchTraits<TotalsOnly>::Result> out(
            checked_product(request_count_, wavelengths_um_.size(), "spectrum pair result"));

        const WavelengthCacheScheduler scheduler(
            builder_,
            wavelengths_um_,
            groups_.size(),
            jobs);
        const PeriodicTensorCache static_cache = scheduler.make_static_cache();
        const PeriodicTensorCache* static_cache_ptr =
            static_cache.empty() ? nullptr : &static_cache;
        if (scheduler.should_group_by_wavelength()) {
            if (scheduler.should_prefetch_caches(workers)) {
                run_cached_flat_jobs(workers, scheduler, static_cache_ptr, out);
                return out;
            }
            run_wavelength_grouped_jobs(workers, scheduler, static_cache_ptr, out);
            return out;
        }

        run_flat_jobs(workers, static_cache_ptr, out);
        return out;
    }

private:
    struct AngleGroup {
        Real theta_deg{};
        std::vector<Polarization> polarizations;
        std::vector<std::vector<std::size_t>> request_indices_by_pol;
    };

    [[nodiscard]] static std::size_t find_group(const std::vector<AngleGroup>& groups,
                                                Real theta_deg) {
        for (std::size_t i = 0; i < groups.size(); ++i) {
            if (groups[i].theta_deg == theta_deg) {
                return i;
            }
        }
        return groups.size();
    }

    [[nodiscard]] static std::size_t find_polarization(const std::vector<Polarization>& pols,
                                                       Polarization pol) {
        for (std::size_t i = 0; i < pols.size(); ++i) {
            if (pols[i] == pol) {
                return i;
            }
        }
        return pols.size();
    }

    [[nodiscard]] static std::vector<AngleGroup> make_groups(
        const std::vector<SpectrumAnglePolarization>& requests) {
        std::vector<AngleGroup> groups;
        groups.reserve(requests.size());
        for (std::size_t request_index = 0; request_index < requests.size(); ++request_index) {
            const auto& request = requests[request_index];
            std::size_t group_index = find_group(groups, request.theta_deg);
            if (group_index == groups.size()) {
                AngleGroup group;
                group.theta_deg = request.theta_deg;
                groups.push_back(std::move(group));
            }

            AngleGroup& group = groups[group_index];
            std::size_t pol_index = find_polarization(group.polarizations, request.polarization);
            if (pol_index == group.polarizations.size()) {
                group.polarizations.push_back(request.polarization);
                group.request_indices_by_pol.emplace_back();
            }
            group.request_indices_by_pol[pol_index].push_back(request_index);
        }
        return groups;
    }

    [[nodiscard]] std::size_t job_count() const {
        return checked_product(groups_.size(), wavelengths_um_.size(), "spectrum pair job");
    }

    void solve_job(std::size_t group_index,
                   std::size_t wavelength_index,
                   const PeriodicTensorCache* periodic_cache,
                   std::vector<typename SpectrumBatchTraits<TotalsOnly>::Result>& out) const {
        const AngleGroup& group = groups_[group_index];
        const Real wavelength_um = wavelengths_um_[wavelength_index];
        PreparedStack stack = builder_.prepare(
            wavelength_um,
            group.theta_deg,
            phi_deg_,
            superstrate_,
            substrate_,
            periodic_cache);
        auto diffraction = SpectrumBatchTraits<TotalsOnly>::compute(stack, group.polarizations);
        for (std::size_t pol_index = 0; pol_index < diffraction.size(); ++pol_index) {
            auto result = SpectrumBatchTraits<TotalsOnly>::make(
                stack,
                std::move(diffraction[pol_index]),
                wavelength_um,
                group.theta_deg,
                phi_deg_);
            for (std::size_t request_index : group.request_indices_by_pol[pol_index]) {
                out[request_index * wavelengths_um_.size() + wavelength_index] = result;
            }
        }
    }

    void run_flat_jobs(
        int workers,
        const PeriodicTensorCache* static_cache,
        std::vector<typename SpectrumBatchTraits<TotalsOnly>::Result>& out) const {
        run_indexed_jobs(job_count(), workers, [&](std::size_t index) {
            const std::size_t group_index = index / wavelengths_um_.size();
            const std::size_t wavelength_index = index % wavelengths_um_.size();
            solve_job(group_index, wavelength_index, static_cache, out);
        });
    }

    void run_cached_flat_jobs(
        int workers,
        const WavelengthCacheScheduler& scheduler,
        const PeriodicTensorCache* static_cache,
        std::vector<typename SpectrumBatchTraits<TotalsOnly>::Result>& out) const {
        std::vector<PeriodicTensorCache> caches(wavelengths_um_.size());
        run_indexed_jobs(wavelengths_um_.size(), workers, [&](std::size_t wavelength_index) {
            caches[wavelength_index] =
                scheduler.make_cache_for_wavelength(wavelength_index, static_cache);
        });
        run_indexed_jobs(job_count(), workers, [&](std::size_t index) {
            const std::size_t group_index = index / wavelengths_um_.size();
            const std::size_t wavelength_index = index % wavelengths_um_.size();
            const PeriodicTensorCache* cache_ptr = caches[wavelength_index].empty()
                ? nullptr
                : &caches[wavelength_index];
            solve_job(group_index, wavelength_index, cache_ptr, out);
        });
    }

    void run_wavelength_grouped_jobs(
        int workers,
        const WavelengthCacheScheduler& scheduler,
        const PeriodicTensorCache* static_cache,
        std::vector<typename SpectrumBatchTraits<TotalsOnly>::Result>& out) const {
        run_indexed_jobs(wavelengths_um_.size(), workers, [&](std::size_t wavelength_index) {
            PeriodicTensorCache cache =
                scheduler.make_cache_for_wavelength(wavelength_index, static_cache);
            const PeriodicTensorCache* cache_ptr = cache.empty() ? nullptr : &cache;
            for (std::size_t group_index = 0; group_index < groups_.size(); ++group_index) {
                solve_job(group_index, wavelength_index, cache_ptr, out);
            }
        });
    }

    const StackBuilder& builder_;
    const Material& superstrate_;
    const Material& substrate_;
    std::size_t request_count_{};
    std::vector<AngleGroup> groups_;
    Real phi_deg_{};
    const std::vector<Real>& wavelengths_um_;
};

} // namespace

std::vector<SpectrumResult> run_spectrum_batch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    std::vector<Polarization> polarizations,
    int workers) {
    return SpectrumBatchRunner<false>(
        builder,
        superstrate,
        substrate,
        theta_degs,
        phi_deg,
        wavelengths_um,
        std::move(polarizations))
        .run(workers);
}

std::vector<SpectrumResult> run_angle_pol_batch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    int workers) {
    return AnglePolBatchRunner<false>(
        builder,
        superstrate,
        substrate,
        requests,
        phi_deg,
        wavelengths_um)
        .run(workers);
}

std::vector<SpectrumTotalsResult> run_spectrum_totals_batch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    std::vector<Polarization> polarizations,
    int workers) {
    return SpectrumBatchRunner<true>(
        builder,
        superstrate,
        substrate,
        theta_degs,
        phi_deg,
        wavelengths_um,
        std::move(polarizations))
        .run(workers);
}

std::vector<SpectrumTotalsResult> run_angle_pol_totals_batch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    int workers) {
    return AnglePolBatchRunner<true>(
        builder,
        superstrate,
        substrate,
        requests,
        phi_deg,
        wavelengths_um)
        .run(workers);
}

} // namespace rcwa
