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

[[nodiscard]] const PeriodicTensorCache* cache_ptr_or_null(
    const PeriodicTensorCache& cache) noexcept {
    return cache.empty() ? nullptr : &cache;
}

template <typename Plan>
void run_cached_jobs(const Plan& plan,
                     int workers,
                     const WavelengthCacheScheduler& scheduler,
                     const PeriodicTensorCache* static_cache) {
    if (scheduler.should_group_by_wavelength()) {
        if (scheduler.should_prefetch_caches(workers)) {
            std::vector<PeriodicTensorCache> caches(plan.wavelength_count());
            run_indexed_jobs(plan.wavelength_count(), workers, [&](std::size_t wavelength_index) {
                caches[wavelength_index] =
                    scheduler.make_cache_for_wavelength(wavelength_index, static_cache);
            });
            run_indexed_jobs(plan.job_count(), workers, [&](std::size_t job_index) {
                const std::size_t wavelength_index = job_index % plan.wavelength_count();
                plan.solve_flat(job_index, cache_ptr_or_null(caches[wavelength_index]));
            });
            return;
        }

        run_indexed_jobs(plan.wavelength_count(), workers, [&](std::size_t wavelength_index) {
            PeriodicTensorCache cache =
                scheduler.make_cache_for_wavelength(wavelength_index, static_cache);
            plan.solve_wavelength_group(wavelength_index, cache_ptr_or_null(cache));
        });
        return;
    }

    run_indexed_jobs(plan.job_count(), workers, [&](std::size_t job_index) {
        plan.solve_flat(job_index, static_cache);
    });
}

template <typename Plan>
[[nodiscard]] auto run_spectrum_plan(const Plan& plan, int workers) {
    using Result = typename Plan::Result;
    if (plan.empty()) {
        return std::vector<Result>{};
    }

    std::vector<Result> out(plan.output_count());
    plan.bind_output(out);

    const WavelengthCacheScheduler scheduler(
        plan.builder(),
        plan.wavelengths(),
        plan.grouped_axis_size(),
        plan.job_count());
    const PeriodicTensorCache static_cache = scheduler.make_static_cache();
    run_cached_jobs(plan, workers, scheduler, cache_ptr_or_null(static_cache));
    return out;
}

template <typename Items, typename Predicate>
[[nodiscard]] std::size_t find_index(const Items& items, Predicate&& predicate) {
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

    [[nodiscard]] bool empty() const {
        return theta_degs_.empty() || wavelengths_um_.empty();
    }

    [[nodiscard]] const StackBuilder& builder() const { return builder_; }
    [[nodiscard]] const std::vector<Real>& wavelengths() const { return wavelengths_um_; }
    [[nodiscard]] std::size_t wavelength_count() const { return wavelengths_um_.size(); }
    [[nodiscard]] std::size_t grouped_axis_size() const { return theta_degs_.size(); }
    [[nodiscard]] std::size_t job_count() const {
        return checked_product(theta_degs_.size(), wavelengths_um_.size(), "spectrum job");
    }
    [[nodiscard]] std::size_t output_count() const {
        return checked_product(job_count(), polarizations_.size(), "spectrum result");
    }

    void bind_output(std::vector<Result>& out) const {
        out_ = &out;
    }

    void solve_flat(std::size_t job_index, const PeriodicTensorCache* periodic_cache) const {
        const std::size_t angle_index = job_index / wavelengths_um_.size();
        const std::size_t wavelength_index = job_index % wavelengths_um_.size();
        solve_one(angle_index, wavelength_index, job_index, periodic_cache);
    }

    void solve_wavelength_group(std::size_t wavelength_index,
                                const PeriodicTensorCache* periodic_cache) const {
        for (std::size_t angle_index = 0; angle_index < theta_degs_.size(); ++angle_index) {
            const std::size_t job_index = angle_index * wavelengths_um_.size() + wavelength_index;
            solve_one(angle_index, wavelength_index, job_index, periodic_cache);
        }
    }

private:
    void solve_one(std::size_t angle_index,
                   std::size_t wavelength_index,
                   std::size_t job_index,
                   const PeriodicTensorCache* periodic_cache) const {
        const Real theta_deg = theta_degs_[angle_index];
        const Real wavelength_um = wavelengths_um_[wavelength_index];
        PreparedStack stack = builder_.prepare(
            wavelength_um,
            theta_deg,
            phi_deg_,
            superstrate_,
            substrate_,
            periodic_cache);
        auto diffraction = Traits::compute(stack, polarizations_);
        const std::size_t offset = job_index * polarizations_.size();
        for (std::size_t pol_index = 0; pol_index < diffraction.size(); ++pol_index) {
            (*out_)[offset + pol_index] = Traits::make(
                stack,
                std::move(diffraction[pol_index]),
                wavelength_um,
                theta_deg,
                phi_deg_);
        }
    }

    const StackBuilder& builder_;
    const Material& superstrate_;
    const Material& substrate_;
    const std::vector<Real>& theta_degs_;
    Real phi_deg_{};
    const std::vector<Real>& wavelengths_um_;
    std::vector<Polarization> polarizations_;
    mutable std::vector<Result>* out_{};
};

template <bool TotalsOnly>
class AnglePolarizationPlan {
public:
    using Traits = SpectrumBatchTraits<TotalsOnly>;
    using Result = typename Traits::Result;

    struct AngleGroup {
        Real theta_deg{};
        std::vector<Polarization> polarizations;
        std::vector<std::vector<std::size_t>> request_indices_by_pol;
    };

    AnglePolarizationPlan(const StackBuilder& builder,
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

    [[nodiscard]] bool empty() const {
        return request_count_ == 0 || wavelengths_um_.empty();
    }

    [[nodiscard]] const StackBuilder& builder() const { return builder_; }
    [[nodiscard]] const std::vector<Real>& wavelengths() const { return wavelengths_um_; }
    [[nodiscard]] std::size_t wavelength_count() const { return wavelengths_um_.size(); }
    [[nodiscard]] std::size_t grouped_axis_size() const { return groups_.size(); }
    [[nodiscard]] std::size_t job_count() const {
        return checked_product(groups_.size(), wavelengths_um_.size(), "spectrum pair job");
    }
    [[nodiscard]] std::size_t output_count() const {
        return checked_product(
            request_count_,
            wavelengths_um_.size(),
            "spectrum pair result");
    }

    void bind_output(std::vector<Result>& out) const {
        out_ = &out;
    }

    void solve_flat(std::size_t job_index, const PeriodicTensorCache* periodic_cache) const {
        solve_one(
            job_index / wavelengths_um_.size(),
            job_index % wavelengths_um_.size(),
            periodic_cache);
    }

    void solve_wavelength_group(std::size_t wavelength_index,
                                const PeriodicTensorCache* periodic_cache) const {
        for (std::size_t group_index = 0; group_index < groups_.size(); ++group_index) {
            solve_one(group_index, wavelength_index, periodic_cache);
        }
    }

private:
    [[nodiscard]] static std::vector<AngleGroup> make_groups(
        const std::vector<SpectrumAnglePolarization>& requests) {
        std::vector<AngleGroup> groups;
        groups.reserve(requests.size());
        for (std::size_t request_index = 0; request_index < requests.size(); ++request_index) {
            const auto& request = requests[request_index];
            const std::size_t group_index = find_index(
                groups,
                [&](const AngleGroup& group) { return group.theta_deg == request.theta_deg; });
            if (group_index == groups.size()) {
                groups.push_back(AngleGroup{request.theta_deg});
            }

            AngleGroup& group = groups[group_index];
            const std::size_t pol_index = find_index(
                group.polarizations,
                [&](Polarization pol) { return pol == request.polarization; });
            if (pol_index == group.polarizations.size()) {
                group.polarizations.push_back(request.polarization);
                group.request_indices_by_pol.emplace_back();
            }
            group.request_indices_by_pol[pol_index].push_back(request_index);
        }
        return groups;
    }

    void solve_one(std::size_t group_index,
                   std::size_t wavelength_index,
                   const PeriodicTensorCache* periodic_cache) const {
        const AngleGroup& group = groups_[group_index];
        const Real wavelength_um = wavelengths_um_[wavelength_index];
        PreparedStack stack = builder_.prepare(
            wavelength_um,
            group.theta_deg,
            phi_deg_,
            superstrate_,
            substrate_,
            periodic_cache);
        auto diffraction = Traits::compute(stack, group.polarizations);
        for (std::size_t pol_index = 0; pol_index < diffraction.size(); ++pol_index) {
            auto result = Traits::make(
                stack,
                std::move(diffraction[pol_index]),
                wavelength_um,
                group.theta_deg,
                phi_deg_);
            for (std::size_t request_index : group.request_indices_by_pol[pol_index]) {
                (*out_)[request_index * wavelengths_um_.size() + wavelength_index] = result;
            }
        }
    }

    const StackBuilder& builder_;
    const Material& superstrate_;
    const Material& substrate_;
    std::size_t request_count_{};
    std::vector<AngleGroup> groups_;
    Real phi_deg_{};
    const std::vector<Real>& wavelengths_um_;
    mutable std::vector<Result>* out_{};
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
    return run_spectrum_plan(
        AngleSweepPlan<false>(
            builder,
            superstrate,
            substrate,
            theta_degs,
            phi_deg,
            wavelengths_um,
            std::move(polarizations)),
        workers);
}

std::vector<SpectrumResult> run_angle_pol_batch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    int workers) {
    return run_spectrum_plan(
        AnglePolarizationPlan<false>(
            builder,
            superstrate,
            substrate,
            requests,
            phi_deg,
            wavelengths_um),
        workers);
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
    return run_spectrum_plan(
        AngleSweepPlan<true>(
            builder,
            superstrate,
            substrate,
            theta_degs,
            phi_deg,
            wavelengths_um,
            std::move(polarizations)),
        workers);
}

std::vector<SpectrumTotalsResult> run_angle_pol_totals_batch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    int workers) {
    return run_spectrum_plan(
        AnglePolarizationPlan<true>(
            builder,
            superstrate,
            substrate,
            requests,
            phi_deg,
            wavelengths_um),
        workers);
}

} // namespace rcwa
