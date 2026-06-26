#include "rcwa/solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "rcwa/fourier.hpp"
#include "rcwa/layer.hpp"

namespace rcwa {

namespace {

template <typename Result>
struct SpectrumBatchDispatch;

template <>
struct SpectrumBatchDispatch<SpectrumResult> {
    [[nodiscard]] static std::vector<SpectrumResult> run_angles(
        const StackBuilder& builder,
        const Material& superstrate,
        const Material& substrate,
        const std::vector<Real>& theta_degs,
        Real phi_deg,
        const std::vector<Real>& wavelengths_um,
        std::vector<Polarization> polarizations,
        int workers) {
        return run_spectrum_batch(
            builder,
            superstrate,
            substrate,
            theta_degs,
            phi_deg,
            wavelengths_um,
            std::move(polarizations),
            workers);
    }

    [[nodiscard]] static std::vector<SpectrumResult> run_angle_polarizations(
        const StackBuilder& builder,
        const Material& superstrate,
        const Material& substrate,
        const std::vector<SpectrumAnglePolarization>& requests,
        Real phi_deg,
        const std::vector<Real>& wavelengths_um,
        int workers) {
        return run_angle_pol_batch(
            builder,
            superstrate,
            substrate,
            requests,
            phi_deg,
            wavelengths_um,
            workers);
    }
};

template <>
struct SpectrumBatchDispatch<SpectrumTotalsResult> {
    [[nodiscard]] static std::vector<SpectrumTotalsResult> run_angles(
        const StackBuilder& builder,
        const Material& superstrate,
        const Material& substrate,
        const std::vector<Real>& theta_degs,
        Real phi_deg,
        const std::vector<Real>& wavelengths_um,
        std::vector<Polarization> polarizations,
        int workers) {
        return run_spectrum_totals_batch(
            builder,
            superstrate,
            substrate,
            theta_degs,
            phi_deg,
            wavelengths_um,
            std::move(polarizations),
            workers);
    }

    [[nodiscard]] static std::vector<SpectrumTotalsResult> run_angle_polarizations(
        const StackBuilder& builder,
        const Material& superstrate,
        const Material& substrate,
        const std::vector<SpectrumAnglePolarization>& requests,
        Real phi_deg,
        const std::vector<Real>& wavelengths_um,
        int workers) {
        return run_angle_pol_totals_batch(
            builder,
            superstrate,
            substrate,
            requests,
            phi_deg,
            wavelengths_um,
            workers);
    }
};

} // namespace

RcwaSolver::RcwaSolver()
    : state_(std::make_unique<SolverState>()) {}

RcwaSolver::RcwaSolver(const RcwaSolver& other)
    : state_(std::make_unique<SolverState>(
          other.state_ ? *other.state_ : SolverState{})) {}

RcwaSolver& RcwaSolver::operator=(const RcwaSolver& other) {
    if (this == &other) {
        return *this;
    }
    if (!state_) {
        state_ = std::make_unique<SolverState>(
            other.state_ ? *other.state_ : SolverState{});
    } else if (other.state_) {
        *state_ = *other.state_;
    } else {
        *state_ = SolverState{};
    }
    return *this;
}

RcwaSolver::RcwaSolver(RcwaSolver&& other) noexcept
    : state_(std::move(other.state_)) {
    if (!state_) {
        state_ = std::make_unique<SolverState>();
    }
    if (!other.state_) {
        other.state_ = std::make_unique<SolverState>();
    }
}

RcwaSolver& RcwaSolver::operator=(RcwaSolver&& other) noexcept {
    if (this != &other) {
        state_ = std::move(other.state_);
        if (!state_) {
            state_ = std::make_unique<SolverState>();
        }
        if (!other.state_) {
            other.state_ = std::make_unique<SolverState>();
        }
    }
    return *this;
}

RcwaSolver::~RcwaSolver() = default;

SolverState& RcwaSolver::state() {
    if (!state_) {
        state_ = std::make_unique<SolverState>();
    }
    return *state_;
}

const SolverState& RcwaSolver::state() const {
    return *state_;
}

void RcwaSolver::set_wavelength(Real lambda_um) {
    state().wavelength_um = lambda_um;
}

void RcwaSolver::set_incidence(Real theta_deg, Real phi_deg) {
    SolverState& s = state();
    s.theta_deg = theta_deg;
    s.phi_deg = phi_deg;
}

void RcwaSolver::set_harmonic_count(int harmonic_count, LatticeTruncation truncation) {
    SolverState& s = state();
    s.harmonic_count = harmonic_count;
    s.order_x = 0;
    s.order_y = 0;
    s.harmonic_count_mode = true;
    s.truncation = truncation;
}

void RcwaSolver::set_harmonic_orders(int order_x,
                                     int order_y,
                                     LatticeTruncation truncation) {
    SolverState& s = state();
    s.harmonic_count = 0;
    s.order_x = order_x;
    s.order_y = order_y;
    s.harmonic_count_mode = false;
    s.truncation = truncation;
}

void RcwaSolver::set_polarization(Polarization pol) {
    state().pol = pol;
}

void RcwaSolver::set_superstrate(Material m) {
    state().superstrate = std::move(m);
}

void RcwaSolver::set_substrate(Material m) {
    state().substrate = std::move(m);
}

void RcwaSolver::add_layer(LayerSpec layer) {
    state().layers.push_back(std::move(layer));
}

void RcwaSolver::add_uniform_layer(Material mat, Real thickness_um) {
    state().layers.push_back(UniformLayer{std::move(mat), thickness_um});
}

void RcwaSolver::add_grating_layer(GratingLayer g) {
    state().layers.push_back(std::move(g));
}

void RcwaSolver::add_adaptive_tapered_grating_layer(AdaptiveTaperedGratingLayer layer) {
    for (auto& slice : expand_adaptive_tapered_grating_layer(layer)) {
        state().layers.push_back(std::move(slice));
    }
}

void RcwaSolver::add_adaptive_profiled_grating_layer(AdaptiveProfiledGratingLayer layer) {
    for (auto& slice : expand_adaptive_profiled_grating_layer(layer)) {
        state().layers.push_back(std::move(slice));
    }
}

void RcwaSolver::add_periodic_layer_2d(PeriodicLayer2D layer) {
    state().layers.push_back(std::move(layer));
}

void RcwaSolver::add_patterned_layer_2d(PatternedLayer2D layer) {
    state().layers.push_back(std::move(layer));
}

void RcwaSolver::add_precomputed_periodic_layer_2d(PrecomputedPeriodicLayer2D layer) {
    state().layers.push_back(
        std::make_shared<const PrecomputedPeriodicLayer2D>(std::move(layer)));
}

void RcwaSolver::add_precomputed_periodic_layer_2d(PrecomputedPeriodicLayer2DPtr layer) {
    state().layers.push_back(std::move(layer));
}

void RcwaSolver::clear_layers() {
    state().layers.clear();
}

SpectrumResult RcwaSolver::solve() const {
    return solve_spectrum_only();
}

SpectrumResult RcwaSolver::solve_spectrum_only() const {
    const SolverState& s = state();
    PreparedStack stack = prepare_stack_from_state(s);
    auto results = compute_stack_efficiencies_for_polarizations(
        stack.media,
        stack.total_harmonics,
        stack.center_idx,
        {s.pol});
    return make_spectrum_result(
        stack,
        std::move(results.front()),
        s.wavelength_um,
        s.theta_deg,
        s.phi_deg);
}

std::vector<SpectrumResult> RcwaSolver::solve_spectrum_only_for_polarizations(
    const std::vector<Polarization>& polarizations) const {
    if (polarizations.empty()) {
        return {};
    }
    const SolverState& s = state();
    PreparedStack stack = prepare_stack_from_state(s);
    auto diffraction = compute_stack_efficiencies_for_polarizations(
        stack.media,
        stack.total_harmonics,
        stack.center_idx,
        polarizations);

    std::vector<SpectrumResult> results;
    results.reserve(polarizations.size());
    for (auto& d : diffraction) {
        results.push_back(
            make_spectrum_result(stack, std::move(d), s.wavelength_um, s.theta_deg, s.phi_deg));
    }
    return results;
}

template <typename Result>
std::vector<Result> RcwaSolver::solve_spectrum_batch_only_with(
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    const SolverState& s = state();
    return solve_spectrum_batch_for_angles_with<Result>(
        std::vector<Real>{s.theta_deg},
        s.phi_deg,
        wavelengths_um,
        polarizations,
        workers);
}

template <typename Result>
std::vector<Result> RcwaSolver::solve_spectrum_batch_for_angles_with(
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    if (theta_degs.empty() || wavelengths_um.empty()) {
        return {};
    }
    const SolverState& s = state();
    std::vector<Polarization> pols =
        polarizations.empty() ? std::vector<Polarization>{s.pol} : polarizations;
    const StackBuilder builder(
        s.harmonic_count,
        s.order_x,
        s.order_y,
        s.harmonic_count_mode,
        s.truncation,
        s.layers);
    return SpectrumBatchDispatch<Result>::run_angles(
        builder,
        s.superstrate,
        s.substrate,
        theta_degs,
        phi_deg,
        wavelengths_um,
        std::move(pols),
        workers);
}

template <typename Result>
std::vector<Result> RcwaSolver::solve_spectrum_batch_for_angle_polarizations_with(
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    int workers) const {
    if (requests.empty() || wavelengths_um.empty()) {
        return {};
    }
    const SolverState& s = state();
    const StackBuilder builder = make_stack_builder(s);
    return SpectrumBatchDispatch<Result>::run_angle_polarizations(
        builder,
        s.superstrate,
        s.substrate,
        requests,
        phi_deg,
        wavelengths_um,
        workers);
}

std::vector<SpectrumResult> RcwaSolver::solve_spectrum_batch_only(
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations) const {
    return solve_spectrum_batch_only(wavelengths_um, polarizations, 1);
}

std::vector<SpectrumResult> RcwaSolver::solve_spectrum_batch_only(
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    return solve_spectrum_batch_only_with<SpectrumResult>(
        wavelengths_um,
        polarizations,
        workers);
}

std::vector<SpectrumResult> RcwaSolver::solve_spectrum_batch_for_angles(
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations) const {
    return solve_spectrum_batch_for_angles(theta_degs, phi_deg, wavelengths_um, polarizations, 1);
}

std::vector<SpectrumResult> RcwaSolver::solve_spectrum_batch_for_angles(
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    return solve_spectrum_batch_for_angles_with<SpectrumResult>(
        theta_degs,
        phi_deg,
        wavelengths_um,
        polarizations,
        workers);
}

std::vector<SpectrumResult> RcwaSolver::solve_spectrum_batch_for_angle_polarizations(
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um) const {
    return solve_spectrum_batch_for_angle_polarizations(requests, phi_deg, wavelengths_um, 1);
}

std::vector<SpectrumResult> RcwaSolver::solve_spectrum_batch_for_angle_polarizations(
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    int workers) const {
    return solve_spectrum_batch_for_angle_polarizations_with<SpectrumResult>(
        requests,
        phi_deg,
        wavelengths_um,
        workers);
}

std::vector<SpectrumTotalsResult> RcwaSolver::solve_spectrum_batch_totals_only(
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations) const {
    return solve_spectrum_batch_totals_only(wavelengths_um, polarizations, 1);
}

std::vector<SpectrumTotalsResult> RcwaSolver::solve_spectrum_batch_totals_only(
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    return solve_spectrum_batch_only_with<SpectrumTotalsResult>(
        wavelengths_um,
        polarizations,
        workers);
}

std::vector<SpectrumTotalsResult> RcwaSolver::solve_spectrum_batch_totals_for_angles(
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations) const {
    return solve_spectrum_batch_totals_for_angles(
        theta_degs,
        phi_deg,
        wavelengths_um,
        polarizations,
        1);
}

std::vector<SpectrumTotalsResult> RcwaSolver::solve_spectrum_batch_totals_for_angles(
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    return solve_spectrum_batch_for_angles_with<SpectrumTotalsResult>(
        theta_degs,
        phi_deg,
        wavelengths_um,
        polarizations,
        workers);
}

std::vector<SpectrumTotalsResult>
RcwaSolver::solve_spectrum_batch_totals_for_angle_polarizations(
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um) const {
    return solve_spectrum_batch_totals_for_angle_polarizations(
        requests,
        phi_deg,
        wavelengths_um,
        1);
}

std::vector<SpectrumTotalsResult>
RcwaSolver::solve_spectrum_batch_totals_for_angle_polarizations(
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    int workers) const {
    return solve_spectrum_batch_for_angle_polarizations_with<SpectrumTotalsResult>(
        requests,
        phi_deg,
        wavelengths_um,
        workers);
}

SParameterResult RcwaSolver::solve_s_parameters() const {
    const SolverState& s = state();
    PreparedStack stack = prepare_stack_from_state(s);
    SMatrix smatrix = compute_stack_smatrix(stack.media);

    SParameterResult result;
    result.S11 = std::move(smatrix.S11);
    result.S12 = std::move(smatrix.S12);
    result.S21 = std::move(smatrix.S21);
    result.S22 = std::move(smatrix.S22);
    result.orders = stack.basis.orders;
    result.center_idx = stack.center_idx;
    result.wavelength_um = s.wavelength_um;
    result.theta_deg = s.theta_deg;
    result.phi_deg = s.phi_deg;
    result.N = stack.total_harmonics;
    return result;
}

ZeroOrderAmplitudeResult RcwaSolver::solve_zero_order_amplitudes() const {
    const SolverState& s = state();
    PreparedStack stack = prepare_stack_from_state(s);
    return make_zero_order_amplitude_result(
        stack,
        compute_zero_order_amplitudes(stack.media, stack.total_harmonics, stack.center_idx),
        s.wavelength_um,
        s.theta_deg,
        s.phi_deg);
}

std::vector<ZeroOrderAmplitudeResult> RcwaSolver::solve_zero_order_amplitudes_batch_only(
    const std::vector<Real>& wavelengths_um) const {
    return solve_zero_order_amplitudes_batch_only(wavelengths_um, 1);
}

std::vector<ZeroOrderAmplitudeResult> RcwaSolver::solve_zero_order_amplitudes_batch_only(
    const std::vector<Real>& wavelengths_um,
    int workers) const {
    if (wavelengths_um.empty()) {
        return {};
    }
    const SolverState& s = state();
    const StackBuilder builder = make_stack_builder(s);
    const PeriodicTensorCache static_cache = builder.has_periodic_layers()
        ? builder.make_static_periodic_cache(wavelengths_um.front())
        : PeriodicTensorCache{};
    const PeriodicTensorCache* static_cache_ptr = static_cache.empty()
        ? nullptr
        : &static_cache;
    std::vector<ZeroOrderAmplitudeResult> out(wavelengths_um.size());
    run_indexed_jobs(wavelengths_um.size(), workers, [&](std::size_t index) {
        const Real wavelength_um = wavelengths_um[index];
        PeriodicTensorCache cache = builder.has_periodic_layers()
            ? builder.make_periodic_tensor_cache(wavelength_um, static_cache_ptr)
            : PeriodicTensorCache{};
        const PeriodicTensorCache* cache_ptr = cache.empty() ? nullptr : &cache;
        PreparedStack stack = prepare_stack_from_state(
            s,
            builder,
            wavelength_um,
            s.theta_deg,
            s.phi_deg,
            cache_ptr);
        out[index] = make_zero_order_amplitude_result(
            stack,
            compute_zero_order_amplitudes(stack.media, stack.total_harmonics, stack.center_idx),
            wavelength_um,
            s.theta_deg,
            s.phi_deg);
    });
    return out;
}

} // namespace rcwa
