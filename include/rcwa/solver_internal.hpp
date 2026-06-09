#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "rcwa/fourier.hpp"
#include "rcwa/layer.hpp"
#include "rcwa/material.hpp"
#include "rcwa/matrix.hpp"
#include "rcwa/rcwa_solver.hpp"
#include "rcwa/smatrix.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

struct StackLattice;
struct PreparedStack;
struct StackAmplitudes;
struct LocatedDepth;
struct StackGeometry;
struct SolverState;
class StackBuilder;
class StackAmplitudeSolver;

struct StackLattice {
    Real period_x_um{1.0};
    Real period_y_um{1.0};
    bool has_periodic_layer{false};
};

struct PreparedStack {
    Matrix Kx;
    Matrix Ky;
    std::vector<LayerModes> media;
    HarmonicBasis basis;
    int total_harmonics{};
    int center_idx{};
    StackLattice lattice;
};

struct StackAmplitudes {
    Matrix reflected;
    Matrix transmitted;
    std::vector<Matrix> layer_down_top;
    std::vector<Matrix> layer_up_bottom;
};

struct LocatedDepth {
    int layer_index{};
    Real z_local_um{};
};

using PeriodicTensorCache = std::vector<std::shared_ptr<const TensorFourierMatrices>>;

struct StackGeometry {
    HarmonicBasis basis;
    StackLattice lattice;
    int total_harmonics{};
    int center_idx{};
};

struct SolverState {
    Real wavelength_um{0.633};
    Real theta_deg{0.0};
    Real phi_deg{0.0};
    int harmonic_count{11};
    int order_x{0};
    int order_y{0};
    bool harmonic_count_mode{true};
    LatticeTruncation truncation{LatticeTruncation::Circular};
    Polarization pol{Polarization::TE};
    Material superstrate{Material::air()};
    Material substrate{Material::air()};
    std::vector<LayerSpec> layers;
};

inline constexpr Real matrix_scalar_check_tol =
#ifdef RCWA_SINGLE_PRECISION
    Real{1e-5f};
#else
    Real{1e-12};
#endif

inline bool matrix_is_zero(const Matrix& m, Real tol = matrix_scalar_check_tol) {
    for (const auto& v : m.data()) {
        if (std::abs(v) > tol) {
            return false;
        }
    }
    return true;
}

inline bool matrix_is_scalar_identity(const Matrix& m,
                                      Complex* value,
                                      Real tol = matrix_scalar_check_tol) {
    if (m.rows() != m.cols()) {
        return false;
    }
    const std::size_t n = m.rows();
    const Complex v = n == 0 ? Complex{} : m.data().front();
    const auto& data = m.data();
    for (std::size_t r = 0; r < n; ++r) {
        const std::size_t base = r * n;
        for (std::size_t c = 0; c < n; ++c) {
            const Complex expected = (r == c) ? v : Complex{};
            if (std::abs(data[base + c] - expected) > tol) {
                return false;
            }
        }
    }
    if (value != nullptr) {
        *value = v;
    }
    return true;
}

inline Complex scalar_mu_from_tensor_blocks(const TensorFourierMatrices& tensors,
                                            const char* scalar_error,
                                            const char* common_error,
                                            const char* diagonal_error) {
    Complex mu_x{};
    Complex mu_y{};
    Complex mu_z{};
    if (!matrix_is_scalar_identity(tensors.mu[0][0], &mu_x) ||
        !matrix_is_scalar_identity(tensors.mu[1][1], &mu_y) ||
        !matrix_is_scalar_identity(tensors.mu[2][2], &mu_z)) {
        throw std::runtime_error(scalar_error);
    }
    if (std::abs(mu_x - mu_y) > matrix_scalar_check_tol ||
        std::abs(mu_x - mu_z) > matrix_scalar_check_tol) {
        throw std::runtime_error(common_error);
    }
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            if (r != c && !matrix_is_zero(tensors.mu[r][c])) {
                throw std::runtime_error(diagonal_error);
            }
        }
    }
    return mu_x;
}

inline int bounded_worker_count(int workers, std::size_t jobs) {
    workers = std::max(workers, 1);
    if (jobs == 0) {
        return 1;
    }
    if (jobs < static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return std::min(workers, static_cast<int>(jobs));
    }
    return workers;
}

class WorkerErrorState {
public:
    void capture_current_exception() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!first_error_) {
            first_error_ = std::current_exception();
            has_error_.store(true, std::memory_order_release);
        }
    }

    [[nodiscard]] bool has_error() const noexcept {
        return has_error_.load(std::memory_order_acquire);
    }

    void rethrow_if_set() const {
        if (first_error_) {
            std::rethrow_exception(first_error_);
        }
    }

private:
    std::exception_ptr first_error_;
    std::atomic<bool> has_error_{false};
    mutable std::mutex mutex_;
};

template <typename JobFn>
void run_indexed_jobs(std::size_t job_count, int workers, JobFn&& job_fn) {
    if (job_count == 0) {
        return;
    }

    const int worker_count = bounded_worker_count(workers, job_count);
    auto&& fn = job_fn;
    if (worker_count == 1) {
        for (std::size_t index = 0; index < job_count; ++index) {
            fn(index);
        }
        return;
    }

    WorkerErrorState errors;
    std::atomic<std::size_t> next{0};
    const auto work = [&] {
        while (!errors.has_error()) {
            const std::size_t index = next.fetch_add(1, std::memory_order_relaxed);
            if (index >= job_count) {
                break;
            }
            fn(index);
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(worker_count));
    for (int worker = 0; worker < worker_count; ++worker) {
        pool.emplace_back([&] {
            try {
                work();
            } catch (...) {
                errors.capture_current_exception();
            }
        });
    }
    for (auto& worker : pool) {
        worker.join();
    }
    errors.rethrow_if_set();
}

class StackBuilder {
public:
    StackBuilder(int harmonic_count,
                 int order_x,
                 int order_y,
                 bool harmonic_count_mode,
                 LatticeTruncation truncation,
                 const std::vector<LayerSpec>& layers);

    [[nodiscard]] const StackGeometry& geometry() const noexcept { return geometry_; }
    [[nodiscard]] bool has_periodic_layers() const;
    [[nodiscard]] PeriodicTensorCache make_periodic_tensor_cache(Real wavelength_um) const;
    [[nodiscard]] PeriodicTensorCache make_periodic_tensor_cache(
        Real wavelength_um,
        const PeriodicTensorCache* static_cache) const;
    [[nodiscard]] PeriodicTensorCache make_static_periodic_cache(
        Real reference_wavelength_um) const;
    [[nodiscard]] PreparedStack prepare(Real wavelength_um,
                                        Real theta_deg,
                                        Real phi_deg,
                                        const Material& superstrate,
                                        const Material& substrate,
                                        const PeriodicTensorCache* periodic_cache = nullptr) const;

private:
    const std::vector<LayerSpec>& layers_;
    StackGeometry geometry_;
};

class StackAmplitudeSolver {
public:
    explicit StackAmplitudeSolver(const PreparedStack& stack);

    [[nodiscard]] StackAmplitudes solve(const Matrix& incident_amplitudes) const;
    [[nodiscard]] StackAmplitudes solve(Polarization pol) const;

private:
    [[nodiscard]] Matrix mode_block_product(const LayerModes& modes,
                                            bool down,
                                            const Matrix& rhs,
                                            Complex scale = {1.0, 0.0}) const;
    [[nodiscard]] std::size_t layer_down_offset(std::size_t layer_index) const;
    [[nodiscard]] std::size_t layer_up_offset(std::size_t layer_index) const;
    void set_mode_block(Matrix& target,
                        std::size_t row,
                        std::size_t col,
                        const LayerModes& modes,
                        bool down,
                        Complex scale = {1.0, 0.0}) const;
    void set_propagated_mode_block(Matrix& target,
                                   std::size_t row,
                                   std::size_t col,
                                   const LayerModes& modes,
                                   bool down,
                                   Complex scale = {1.0, 0.0}) const;

    const PreparedStack& stack_;
    std::size_t layer_count_{};
    std::size_t state_size_{};
    std::size_t mode_count_{};
};

[[nodiscard]] PreparedStack prepare_stack(Real wavelength_um,
                                          Real theta_deg,
                                          Real phi_deg,
                                          int harmonic_count,
                                          int order_x,
                                          int order_y,
                                          bool harmonic_count_mode,
                                          LatticeTruncation truncation,
                                          const Material& superstrate,
                                          const Material& substrate,
                                          const std::vector<LayerSpec>& layers);

[[nodiscard]] TensorFourierMatrices tensor_matrices_for_layer(const LayerSpec& spec,
                                                              const HarmonicBasis& basis,
                                                              Real wavelength_um);

[[nodiscard]] std::vector<Real> finite_layer_thicknesses(const std::vector<LayerSpec>& layers);
[[nodiscard]] LocatedDepth locate_depth_in_finite_stack(const std::vector<Real>& thicknesses,
                                                        Real z_um);
[[nodiscard]] StackAmplitudes solve_stack_amplitudes(const PreparedStack& stack,
                                                     Polarization pol);
[[nodiscard]] StackAmplitudes solve_stack_amplitudes(const PreparedStack& stack,
                                                     const Matrix& incident_amplitudes);
[[nodiscard]] std::vector<Complex> diagonal_entries(const Matrix& m);
[[nodiscard]] Matrix make_incident_amplitudes(std::size_t total_harmonics,
                                              int center_idx,
                                              Polarization pol);

[[nodiscard]] SpectrumResult make_spectrum_result(const PreparedStack& stack,
                                                  DiffractionResult d,
                                                  Real wavelength_um,
                                                  Real theta_deg,
                                                  Real phi_deg);
[[nodiscard]] SpectrumTotalsResult make_spectrum_totals_result(const PreparedStack& stack,
                                                               DiffractionTotals d,
                                                               Real wavelength_um,
                                                               Real theta_deg,
                                                               Real phi_deg);

[[nodiscard]] std::vector<SpectrumResult> run_spectrum_batch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    std::vector<Polarization> polarizations,
    int workers);

[[nodiscard]] std::vector<SpectrumResult> run_angle_pol_batch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    int workers);

[[nodiscard]] std::vector<SpectrumTotalsResult> run_spectrum_totals_batch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    std::vector<Polarization> polarizations,
    int workers);

[[nodiscard]] std::vector<SpectrumTotalsResult> run_angle_pol_totals_batch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    int workers);

} // namespace rcwa
