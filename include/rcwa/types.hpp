#pragma once

#include <algorithm>
#include <atomic>
#include <complex>
#include <cstddef>
#include <cmath>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace rcwa {

#ifdef RCWA_SINGLE_PRECISION
using Real = float;
#else
using Real = double;
#endif
using Complex = std::complex<Real>;

inline constexpr Complex iu{Real{0.0}, Real{1.0}};
inline constexpr Real pi = static_cast<Real>(3.141592653589793238462643383279502884);
inline constexpr Real two_pi = Real{2.0} * pi;

inline constexpr Real deg_to_rad(Real deg) {
    return deg * pi / Real{180.0};
}

inline Complex bounded_exp(Complex exponent) {
    const Real real = std::real(exponent);
    const Real imag = std::imag(exponent);
    if (real > Real{0.0}) {
        return {std::cos(imag), std::sin(imag)};
    }
    if (real < std::log(std::numeric_limits<Real>::min())) {
        return {};
    }
    return std::exp(exponent);
}

inline void require_positive(Real value, const char* name) {
    if (!(value > Real{0.0}) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be a positive finite value");
    }
}

inline void require_finite(Real value, const char* name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be finite");
    }
}

inline std::size_t checked_product(std::size_t a, std::size_t b, const char* context) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(std::string(context) + " count is too large");
    }
    return a * b;
}

// Shared indexed work scheduler for spectra, fields, and binding utilities.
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
    const std::size_t chunk_size = std::max<std::size_t>(
        1,
        job_count / (static_cast<std::size_t>(worker_count) * 8));
    const auto work = [&] {
        while (!errors.has_error()) {
            const std::size_t begin = next.fetch_add(chunk_size, std::memory_order_relaxed);
            if (begin >= job_count) {
                break;
            }
            const std::size_t end = std::min(job_count, begin + chunk_size);
            for (std::size_t index = begin; index < end; ++index) {
                fn(index);
            }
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

struct Vec2 {
    Real x{};
    Real y{};

    constexpr Vec2() = default;
    constexpr Vec2(Real x_, Real y_) : x(x_), y(y_) {}
};

struct Vec3 {
    Real x{};
    Real y{};
    Real z{};

    constexpr Vec3() = default;
    constexpr Vec3(Real x_, Real y_, Real z_) : x(x_), y(y_), z(z_) {}
};

struct HarmonicIndex {
    int m{};
    int n{};
};

enum class Polarization {
    TE,
    TM,
    Both,
    LCP,
    RCP,
};

enum class LatticeTruncation {
    Circular,
    Parallelogramic,
};

inline std::string to_string(Polarization p) {
    switch (p) {
        case Polarization::TE: return "TE";
        case Polarization::TM: return "TM";
        case Polarization::Both: return "Both";
        case Polarization::LCP: return "LCP";
        case Polarization::RCP: return "RCP";
    }
    return "Unknown";
}

} // namespace rcwa
