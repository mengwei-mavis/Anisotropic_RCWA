#include "rcwa/solver_internal.hpp"

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace rcwa {
namespace {

std::size_t checked_product(std::size_t a, std::size_t b, const char* context) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(std::string(context) + " count is too large");
    }
    return a * b;
}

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

        if (should_group_by_wavelength()) {
            run_wavelength_grouped_jobs(workers, out);
            return out;
        }

        run_flat_jobs(workers, out);
        return out;
    }

private:
    [[nodiscard]] std::size_t job_count() const {
        return checked_product(theta_degs_.size(), wavelengths_um_.size(), "spectrum job");
    }

    [[nodiscard]] bool should_group_by_wavelength() const {
        return theta_degs_.size() > 1 && builder_.has_cacheable_periodic_layers();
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
                       std::vector<typename SpectrumBatchTraits<TotalsOnly>::Result>& out) const {
        run_indexed_jobs(job_count(), workers, [&](std::size_t index) {
            const std::size_t angle_index = index / wavelengths_um_.size();
            const std::size_t wavelength_index = index % wavelengths_um_.size();
            solve_job(angle_index, wavelength_index, nullptr, index, out);
        });
    }

    void run_wavelength_grouped_jobs(
        int workers,
        std::vector<typename SpectrumBatchTraits<TotalsOnly>::Result>& out) const {
        run_indexed_jobs(wavelengths_um_.size(), workers, [&](std::size_t wavelength_index) {
            PeriodicTensorCache cache =
                builder_.make_periodic_tensor_cache(wavelengths_um_[wavelength_index]);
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

} // namespace rcwa
