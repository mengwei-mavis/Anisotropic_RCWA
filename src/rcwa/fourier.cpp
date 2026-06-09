#include "rcwa/fourier.hpp"

#include <cassert>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#ifdef RCWA_HAS_FFTW
#include <fftw3.h>
#endif

#ifdef RCWA_HAS_FFTW
#ifdef RCWA_SINGLE_PRECISION
#define RCWA_FFTW_COMPLEX fftwf_complex
#define RCWA_FFTW_MALLOC fftwf_malloc
#define RCWA_FFTW_FREE fftwf_free
#define RCWA_FFTW_PLAN fftwf_plan
#define RCWA_FFTW_PLAN_DFT_1D fftwf_plan_dft_1d
#define RCWA_FFTW_PLAN_DFT_2D fftwf_plan_dft_2d
#define RCWA_FFTW_EXECUTE fftwf_execute
#define RCWA_FFTW_EXECUTE_DFT fftwf_execute_dft
#define RCWA_FFTW_DESTROY_PLAN fftwf_destroy_plan
#else
#define RCWA_FFTW_COMPLEX fftw_complex
#define RCWA_FFTW_MALLOC fftw_malloc
#define RCWA_FFTW_FREE fftw_free
#define RCWA_FFTW_PLAN fftw_plan
#define RCWA_FFTW_PLAN_DFT_1D fftw_plan_dft_1d
#define RCWA_FFTW_PLAN_DFT_2D fftw_plan_dft_2d
#define RCWA_FFTW_EXECUTE fftw_execute
#define RCWA_FFTW_EXECUTE_DFT fftw_execute_dft
#define RCWA_FFTW_DESTROY_PLAN fftw_destroy_plan
#endif
#endif

namespace rcwa {

namespace {

int half_order(int N) {
    if (N <= 0 || N % 2 == 0) {
        throw std::invalid_argument("RCWA harmonic count N must be a positive odd integer");
    }
    return N / 2;
}

std::size_t coeff_index_2d(int p, int q, int Nx, int Ny) {
    const int Mx = half_order(Nx);
    const int My = half_order(Ny);
    return static_cast<std::size_t>((q + My) * Nx + (p + Mx));
}

std::size_t harmonic_index_2d(int ix, int iy, int Nx) {
    return static_cast<std::size_t>(iy * Nx + ix);
}

std::size_t checked_grid_size(int sample_count_x,
                              int sample_count_y,
                              const char* context) {
    if (sample_count_x <= 0 || sample_count_y <= 0) {
        throw std::invalid_argument(std::string(context) + " sample counts must be positive");
    }
    const auto sx = static_cast<std::size_t>(sample_count_x);
    const auto sy = static_cast<std::size_t>(sample_count_y);
    if (sx > std::numeric_limits<std::size_t>::max() / sy) {
        throw std::invalid_argument(std::string(context) + " sample grid is too large");
    }
    return sx * sy;
}

std::size_t checked_square_size(std::size_t n, const char* context) {
    if (n != 0 && n > std::numeric_limits<std::size_t>::max() / n) {
        throw std::invalid_argument(std::string(context) + " matrix is too large");
    }
    return n * n;
}

Matrix scalar_identity_matrix(Complex value, std::size_t n) {
    Matrix out(n, n);
    for (std::size_t i = 0; i < n; ++i) {
        out.data()[i * n + i] = value;
    }
    return out;
}

Matrix reciprocal_scalar_identity_matrix(Complex value,
                                         std::size_t n,
                                         const char* context) {
    if (std::abs(value) == Real{0.0}) {
        throw std::runtime_error(std::string(context) + " is singular");
    }
    return scalar_identity_matrix(Complex{1.0, 0.0} / value, n);
}

void fill_uniform_tensor_blocks(std::array<std::array<Matrix, 3>, 3>& blocks,
                                const Tensor3& tensor,
                                std::size_t n) {
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            blocks[r][c] = scalar_identity_matrix(tensor(r, c), n);
        }
    }
}

std::vector<Complex> coeffs_for_binary(Real fill_factor,
                                       Complex ridge,
                                       Complex groove,
                                       int N,
                                       Real center_offset_fraction) {
    if (fill_factor < 0.0 || fill_factor > 1.0) {
        throw std::invalid_argument("fill_factor must be in [0, 1]");
    }
    if (!std::isfinite(center_offset_fraction)) {
        throw std::invalid_argument("binary grating center offset must be finite");
    }
    const int M = half_order(N);
    std::vector<Complex> coeffs(static_cast<std::size_t>(N));
    for (int p = -M; p <= M; ++p) {
        Complex value{};
        if (p == 0) {
            value = groove + (ridge - groove) * fill_factor;
        } else {
            const Real x = pi * static_cast<Real>(p) * fill_factor;
            const Real sinc = std::sin(x) / (pi * static_cast<Real>(p));
            value = (ridge - groove) * sinc;
            const Real phase = -two_pi * static_cast<Real>(p) * center_offset_fraction;
            value *= std::exp(Complex{0.0, phase});
        }
        coeffs[static_cast<std::size_t>(p + M)] = value;
    }
    return coeffs;
}

void fill_li_q_uniform(std::array<std::array<Matrix, 3>, 3>& q,
                       Matrix& zz_inverse,
                       const Tensor3& tensor,
                       std::size_t n,
                       const char* zz_name) {
    fill_uniform_tensor_blocks(q, tensor, n);
    zz_inverse = reciprocal_scalar_identity_matrix(tensor(2, 2), n, zz_name);
}

void fill_li_eps_q_uniform(TensorFourierMatrices& out, const Tensor3& eps, int N) {
    fill_li_q_uniform(
        out.li_eps_q,
        out.li_eps_q_zz_inverse,
        eps,
        static_cast<std::size_t>(N),
        "epsilon_zz");
}

void fill_li_eps_q_uniform(TensorFourierMatrices& out,
                           const Tensor3& eps,
                           const HarmonicBasis& basis) {
    fill_li_q_uniform(out.li_eps_q, out.li_eps_q_zz_inverse, eps, basis.size(), "epsilon_zz");
}

void fill_li_mu_q_uniform(TensorFourierMatrices& out, const Tensor3& mu, int N) {
    fill_li_q_uniform(
        out.li_mu_q,
        out.li_mu_q_zz_inverse,
        mu,
        static_cast<std::size_t>(N),
        "mu_zz");
}

void fill_li_mu_q_uniform(TensorFourierMatrices& out,
                          const Tensor3& mu,
                          const HarmonicBasis& basis) {
    fill_li_q_uniform(out.li_mu_q, out.li_mu_q_zz_inverse, mu, basis.size(), "mu_zz");
}

int convolution_coeff_count(int retained_count) {
    half_order(retained_count);
    return 2 * retained_count - 1;
}

int coeff_count_for_span(int span) {
    if (span < 0) {
        throw std::invalid_argument("harmonic basis span must be non-negative");
    }
    return 2 * span + 1;
}

void update_basis_orders(HarmonicBasis& basis) {
    basis.order_x = 0;
    basis.order_y = 0;
    for (const auto& order : basis.orders) {
        basis.order_x = std::max(basis.order_x, std::abs(order.m));
        basis.order_y = std::max(basis.order_y, std::abs(order.n));
    }
}

std::vector<Complex> binary_composite(Real fill_factor,
                                      const Tensor3& a,
                                      const Tensor3& b,
                                      Complex (*fn)(const Tensor3&),
                                      int N,
                                      Real center_offset_fraction) {
    return fourier_coeffs_binary_grating(
        fill_factor, fn(a), fn(b), N, center_offset_fraction);
}

std::vector<Complex> lift_1d_coeffs_to_2d(const std::vector<Complex>& coeffs_1d,
                                          int coeff_count_x,
                                          int coeff_count_y) {
    const int Mx = coeff_count_x / 2;
    const int My = coeff_count_y / 2;
    if (coeffs_1d.size() != static_cast<std::size_t>(coeff_count_x)) {
        throw std::invalid_argument("1D coefficient count must match x coefficient grid");
    }
    std::vector<Complex> out(checked_grid_size(
        coeff_count_x,
        coeff_count_y,
        "2D Fourier coefficient"));
    for (int p = -Mx; p <= Mx; ++p) {
        out[static_cast<std::size_t>(My * coeff_count_x + (p + Mx))] =
            coeffs_1d[static_cast<std::size_t>(p + Mx)];
    }
    return out;
}

Matrix lifted_binary_conv_matrix(Real fill_factor,
                                 const Tensor3& ridge,
                                 const Tensor3& groove,
                                 Complex (*component)(const Tensor3&),
                                 int coeff_count_x,
                                 int coeff_count_y,
                                 int retained_count_x,
                                 int retained_count_y,
                                 Real center_offset_fraction) {
    const auto coeffs = lift_1d_coeffs_to_2d(
        fourier_coeffs_binary_grating(
            fill_factor,
            component(ridge),
            component(groove),
            coeff_count_x,
            center_offset_fraction),
        coeff_count_x,
        coeff_count_y);
    return conv_matrix_2d(
        coeffs, coeff_count_x, coeff_count_y, retained_count_x, retained_count_y);
}

template <typename Conv>
void fill_li_q_from_convolution(std::array<std::array<Matrix, 3>, 3>& q,
                                Matrix& zz_inverse,
                                Conv&& conv) {
    q[0][0] = inverse(conv([](const Tensor3& e) {
        return Complex{1.0, 0.0} / e(0, 0);
    }));
    q[0][1] = q[0][0] * conv([](const Tensor3& e) {
        return e(0, 1) / e(0, 0);
    });
    q[0][2] = q[0][0] * conv([](const Tensor3& e) {
        return e(0, 2) / e(0, 0);
    });
    q[1][0] = conv([](const Tensor3& e) {
        return e(1, 0) / e(0, 0);
    }) * q[0][0];
    q[2][0] = conv([](const Tensor3& e) {
        return e(2, 0) / e(0, 0);
    }) * q[0][0];

    const Matrix c21 = conv([](const Tensor3& e) { return e(1, 0) / e(0, 0); });
    const Matrix c31 = conv([](const Tensor3& e) { return e(2, 0) / e(0, 0); });
    const Matrix c12 = conv([](const Tensor3& e) { return e(0, 1) / e(0, 0); });
    const Matrix c13 = conv([](const Tensor3& e) { return e(0, 2) / e(0, 0); });

    q[1][1] = c21 * q[0][0] * c12 + conv([](const Tensor3& e) {
        return e(1, 1) - e(1, 0) * e(0, 1) / e(0, 0);
    });
    q[1][2] = c21 * q[0][0] * c13 + conv([](const Tensor3& e) {
        return e(1, 2) - e(1, 0) * e(0, 2) / e(0, 0);
    });
    q[2][1] = c31 * q[0][0] * c12 + conv([](const Tensor3& e) {
        return e(2, 1) - e(2, 0) * e(0, 1) / e(0, 0);
    });
    q[2][2] = c31 * q[0][0] * c13 + conv([](const Tensor3& e) {
        return e(2, 2) - e(2, 0) * e(0, 2) / e(0, 0);
    });
    zz_inverse = inverse(q[2][2]);
}

template <typename Conv>
void fill_li_eps_q_from_convolution(TensorFourierMatrices& out, Conv&& conv) {
    fill_li_q_from_convolution(out.li_eps_q, out.li_eps_q_zz_inverse, std::forward<Conv>(conv));
}

template <typename Conv>
void fill_li_mu_q_from_convolution(TensorFourierMatrices& out, Conv&& conv) {
    fill_li_q_from_convolution(out.li_mu_q, out.li_mu_q_zz_inverse, std::forward<Conv>(conv));
}

void fill_li_eps_q_binary(TensorFourierMatrices& out,
                          Real fill_factor,
                          const Tensor3& ridge,
                          const Tensor3& groove,
                          int N,
                          Real center_offset_fraction) {
    const int Nc = convolution_coeff_count(N);
    auto conv = [&](Complex (*fn)(const Tensor3&)) {
        return toeplitz_conv_matrix(
            binary_composite(fill_factor, ridge, groove, fn, Nc, center_offset_fraction), N);
    };
    fill_li_eps_q_from_convolution(out, conv);
}

void fill_li_mu_q_binary(TensorFourierMatrices& out,
                         Real fill_factor,
                         const Tensor3& ridge,
                         const Tensor3& groove,
                         int N,
                         Real center_offset_fraction) {
    const int Nc = convolution_coeff_count(N);
    auto conv = [&](Complex (*fn)(const Tensor3&)) {
        return toeplitz_conv_matrix(
            binary_composite(fill_factor, ridge, groove, fn, Nc, center_offset_fraction), N);
    };
    fill_li_mu_q_from_convolution(out, conv);
}

void fill_li_eps_q_binary_2d(TensorFourierMatrices& out,
                             Real fill_factor,
                             const Tensor3& ridge,
                             const Tensor3& groove,
                             int retained_count_x,
                             int retained_count_y,
                             Real center_offset_fraction) {
    const int coeff_count_x = convolution_coeff_count(retained_count_x);
    const int coeff_count_y = convolution_coeff_count(retained_count_y);
    auto conv = [&](Complex (*component)(const Tensor3&)) {
        return lifted_binary_conv_matrix(
            fill_factor,
            ridge,
            groove,
            component,
            coeff_count_x,
            coeff_count_y,
            retained_count_x,
            retained_count_y,
            center_offset_fraction);
    };
    fill_li_eps_q_from_convolution(out, conv);
}

void fill_li_mu_q_binary_2d(TensorFourierMatrices& out,
                            Real fill_factor,
                            const Tensor3& ridge,
                            const Tensor3& groove,
                            int retained_count_x,
                            int retained_count_y,
                            Real center_offset_fraction) {
    const int coeff_count_x = convolution_coeff_count(retained_count_x);
    const int coeff_count_y = convolution_coeff_count(retained_count_y);
    auto conv = [&](Complex (*component)(const Tensor3&)) {
        return lifted_binary_conv_matrix(
            fill_factor,
            ridge,
            groove,
            component,
            coeff_count_x,
            coeff_count_y,
            retained_count_x,
            retained_count_y,
            center_offset_fraction);
    };
    fill_li_mu_q_from_convolution(out, conv);
}

std::vector<Complex> tensor_component_samples(const std::vector<Tensor3>& samples,
                                              std::size_t r,
                                              std::size_t c) {
    std::vector<Complex> out(samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i) out[i] = samples[i](r, c);
    return out;
}

bool all_scalar_tensors(const std::vector<Tensor3>& samples,
                        std::vector<Complex>* values = nullptr) {
    if (values != nullptr) {
        values->clear();
        values->reserve(samples.size());
    }
    for (const auto& t : samples) {
        Complex value{};
        if (!tensor_is_scalar(t, &value)) {
            if (values != nullptr) {
                values->clear();
            }
            return false;
        }
        if (values != nullptr) {
            values->push_back(value);
        }
    }
    return true;
}

bool tensor_samples_are_constant(const std::vector<Tensor3>& samples, Tensor3* value) {
    if (samples.empty()) {
        return false;
    }
    const Tensor3 first = samples.front();
    for (const auto& sample : samples) {
        if (sample.v != first.v) {
            return false;
        }
    }
    if (value != nullptr) {
        *value = first;
    }
    return true;
}

bool scalar_samples_are_constant(const std::vector<Complex>& samples, Complex* value) {
    if (samples.empty()) {
        return false;
    }
    const Complex first = samples.front();
    for (const auto& sample : samples) {
        if (sample != first) {
            return false;
        }
    }
    if (value != nullptr) {
        *value = first;
    }
    return true;
}

void fill_isotropic_tensor_blocks(std::array<std::array<Matrix, 3>, 3>& blocks,
                                  const Matrix& scalar,
                                  std::size_t n) {
    const Matrix zero(n, n);
    blocks[0][0] = scalar;
    blocks[0][1] = zero;
    blocks[0][2] = zero;
    blocks[1][0] = zero;
    blocks[1][1] = scalar;
    blocks[1][2] = zero;
    blocks[2][0] = zero;
    blocks[2][1] = zero;
    blocks[2][2] = scalar;
}

template <typename ConvMatrix>
TensorFourierMatrices tensor_fourier_matrices_from_samples_2d_impl(
    const std::vector<Tensor3>& eps_samples,
    const std::vector<Tensor3>& mu_samples,
    int sample_count_x,
    int sample_count_y,
    int coeff_count_x,
    int coeff_count_y,
    std::size_t retained_size,
    ConvMatrix&& conv_matrix) {
    if (eps_samples.empty() || mu_samples.empty()) {
        throw std::invalid_argument("2D tensor samples must not be empty");
    }
    const auto expected = checked_grid_size(sample_count_x, sample_count_y, "2D tensor");
    if (eps_samples.size() != expected || mu_samples.size() != expected) {
        throw std::invalid_argument(
            "2D tensor sample sizes must equal sample_count_x * sample_count_y");
    }

    Tensor3 eps_uniform;
    Tensor3 mu_uniform;
    if (tensor_samples_are_constant(eps_samples, &eps_uniform) &&
        tensor_samples_are_constant(mu_samples, &mu_uniform)) {
        TensorFourierMatrices out;
        fill_uniform_tensor_blocks(out.eps, eps_uniform, retained_size);
        fill_uniform_tensor_blocks(out.mu, mu_uniform, retained_size);
        fill_li_q_uniform(
            out.li_eps_q, out.li_eps_q_zz_inverse, eps_uniform, retained_size, "epsilon_zz");
        fill_li_q_uniform(
            out.li_mu_q, out.li_mu_q_zz_inverse, mu_uniform, retained_size, "mu_zz");
        return out;
    }

    std::vector<Complex> eps_scalar_samples;
    std::vector<Complex> mu_scalar_samples;
    if (all_scalar_tensors(eps_samples, &eps_scalar_samples) &&
        all_scalar_tensors(mu_samples, &mu_scalar_samples)) {
        Complex mu_uniform{};
        const bool has_uniform_mu = scalar_samples_are_constant(mu_scalar_samples, &mu_uniform);
        const auto eps_coeffs = fourier_coeffs_from_samples_2d(
            eps_scalar_samples,
            sample_count_x,
            sample_count_y,
            coeff_count_x,
            coeff_count_y);
        const Matrix eps_conv = conv_matrix(eps_coeffs);
        TensorFourierMatrices out;
        fill_isotropic_tensor_blocks(out.eps, eps_conv, retained_size);
        fill_isotropic_tensor_blocks(out.li_eps_q, eps_conv, retained_size);
        out.li_eps_q_zz_inverse = inverse(eps_conv);
        if (has_uniform_mu) {
            const Matrix mu_identity = scalar_identity_matrix(mu_uniform, retained_size);
            fill_isotropic_tensor_blocks(out.mu, mu_identity, retained_size);
            fill_isotropic_tensor_blocks(out.li_mu_q, mu_identity, retained_size);
            out.li_mu_q_zz_inverse =
                reciprocal_scalar_identity_matrix(mu_uniform, retained_size, "mu_zz");
        } else {
            const auto mu_coeffs = fourier_coeffs_from_samples_2d(
                mu_scalar_samples,
                sample_count_x,
                sample_count_y,
                coeff_count_x,
                coeff_count_y);
            const Matrix mu_conv = conv_matrix(mu_coeffs);
            fill_isotropic_tensor_blocks(out.mu, mu_conv, retained_size);
            fill_isotropic_tensor_blocks(out.li_mu_q, mu_conv, retained_size);
            out.li_mu_q_zz_inverse = inverse(mu_conv);
        }
        return out;
    }

    TensorFourierMatrices out;
    Tensor3 sampled_mu_uniform;
    const bool has_uniform_mu = tensor_samples_are_constant(mu_samples, &sampled_mu_uniform);
    if (has_uniform_mu) {
        fill_uniform_tensor_blocks(out.mu, sampled_mu_uniform, retained_size);
        fill_li_q_uniform(
            out.li_mu_q, out.li_mu_q_zz_inverse, sampled_mu_uniform, retained_size, "mu_zz");
    }
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            const auto eps_coeffs = fourier_coeffs_from_samples_2d(
                tensor_component_samples(eps_samples, r, c),
                sample_count_x,
                sample_count_y,
                coeff_count_x,
                coeff_count_y);
            out.eps[r][c] = conv_matrix(eps_coeffs);
            out.li_eps_q[r][c] = out.eps[r][c];
            if (!has_uniform_mu) {
                const auto mu_coeffs = fourier_coeffs_from_samples_2d(
                    tensor_component_samples(mu_samples, r, c),
                    sample_count_x,
                    sample_count_y,
                    coeff_count_x,
                    coeff_count_y);
                out.mu[r][c] = conv_matrix(mu_coeffs);
                out.li_mu_q[r][c] = out.mu[r][c];
            }
        }
    }
    out.li_eps_q_zz_inverse = inverse(out.li_eps_q[2][2]);
    if (!has_uniform_mu) {
        out.li_mu_q_zz_inverse = inverse(out.li_mu_q[2][2]);
    }
    return out;
}

std::size_t periodic_index(int k, int size) {
    const int wrapped = ((k % size) + size) % size;
    return static_cast<std::size_t>(wrapped);
}

#ifdef RCWA_HAS_FFTW

struct FftwComplexDeleter {
    void operator()(RCWA_FFTW_COMPLEX* ptr) const {
        RCWA_FFTW_FREE(ptr);
    }
};

using FftwBuffer = std::unique_ptr<RCWA_FFTW_COMPLEX, FftwComplexDeleter>;

FftwBuffer make_fftw_buffer(std::size_t size) {
    FftwBuffer buffer(reinterpret_cast<RCWA_FFTW_COMPLEX*>(
        RCWA_FFTW_MALLOC(sizeof(RCWA_FFTW_COMPLEX) * size)));
    if (!buffer) {
        throw std::runtime_error("FFTW allocation failed");
    }
    return buffer;
}

struct FftwPlanKey {
    bool two_dimensional{};
    int x{};
    int y{};

    bool operator<(const FftwPlanKey& other) const {
        return std::tie(two_dimensional, x, y) <
            std::tie(other.two_dimensional, other.x, other.y);
    }
};

class CachedFftwPlan {
public:
    CachedFftwPlan(bool two_dimensional, int x, int y)
        : scratch_in_(make_fftw_buffer(static_cast<std::size_t>(x) * static_cast<std::size_t>(y))),
          scratch_out_(make_fftw_buffer(static_cast<std::size_t>(x) * static_cast<std::size_t>(y))) {
        if (two_dimensional) {
            plan_ = RCWA_FFTW_PLAN_DFT_2D(
                y, x, scratch_in_.get(), scratch_out_.get(), FFTW_FORWARD, FFTW_ESTIMATE);
        } else {
            plan_ = RCWA_FFTW_PLAN_DFT_1D(
                x, scratch_in_.get(), scratch_out_.get(), FFTW_FORWARD, FFTW_ESTIMATE);
        }
        if (plan_ == nullptr) {
            throw std::runtime_error(two_dimensional
                ? "FFTW 2D plan creation failed"
                : "FFTW 1D plan creation failed");
        }
    }

    ~CachedFftwPlan() {
        if (plan_ != nullptr) {
            RCWA_FFTW_DESTROY_PLAN(plan_);
        }
    }

    CachedFftwPlan(const CachedFftwPlan&) = delete;
    CachedFftwPlan& operator=(const CachedFftwPlan&) = delete;

    void execute(RCWA_FFTW_COMPLEX* in, RCWA_FFTW_COMPLEX* out) const {
        RCWA_FFTW_EXECUTE_DFT(plan_, in, out);
    }

private:
    FftwBuffer scratch_in_;
    FftwBuffer scratch_out_;
    RCWA_FFTW_PLAN plan_{};
};

std::mutex& fftw_plan_cache_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::map<FftwPlanKey, std::unique_ptr<CachedFftwPlan>>& fftw_plan_cache() {
    // Keep FFTW plans alive until process teardown.  When rcwa is loaded as a
    // Python extension on Windows, DLL unload order can otherwise destroy FFTW
    // before this static cache runs its destructors.
    static auto* cache = new std::map<FftwPlanKey, std::unique_ptr<CachedFftwPlan>>();
    return *cache;
}

const CachedFftwPlan& cached_fftw_plan(bool two_dimensional, int x, int y = 1) {
    const FftwPlanKey key{two_dimensional, x, y};
    std::lock_guard<std::mutex> lock(fftw_plan_cache_mutex());
    auto& cache = fftw_plan_cache();
    const auto found = cache.find(key);
    if (found != cache.end()) {
        return *found->second;
    }
    auto inserted = cache.emplace(key, std::make_unique<CachedFftwPlan>(two_dimensional, x, y));
    return *inserted.first->second;
}

std::vector<Complex> fftw_coeffs_from_samples(
    const std::vector<Complex>& samples,
    int sample_count,
    int harmonic_count) {
    const int M = half_order(harmonic_count);
    const std::size_t S = static_cast<std::size_t>(sample_count);
    std::vector<Complex> coeffs(static_cast<std::size_t>(harmonic_count));
    FftwBuffer in = make_fftw_buffer(S);
    FftwBuffer out = make_fftw_buffer(S);
    for (std::size_t s = 0; s < S; ++s) {
        in.get()[s][0] = std::real(samples[s]);
        in.get()[s][1] = std::imag(samples[s]);
    }
    cached_fftw_plan(false, sample_count).execute(in.get(), out.get());
    const Complex norm{static_cast<Real>(sample_count), 0.0};
    for (int p = -M; p <= M; ++p) {
        const auto k = periodic_index(p, sample_count);
        coeffs[static_cast<std::size_t>(p + M)] =
            Complex{out.get()[k][0], out.get()[k][1]} / norm;
    }
    return coeffs;
}

std::vector<Complex> fftw_coeffs_from_samples_2d(
    const std::vector<Complex>& samples,
    int sample_count_x,
    int sample_count_y,
    int Nx,
    int Ny) {
    const int Mx = half_order(Nx);
    const int My = half_order(Ny);
    const auto S = checked_grid_size(sample_count_x, sample_count_y, "2D FFTW");
    std::vector<Complex> coeffs(checked_grid_size(Nx, Ny, "2D harmonic"));
    FftwBuffer in = make_fftw_buffer(S);
    FftwBuffer out = make_fftw_buffer(S);
    for (std::size_t s = 0; s < S; ++s) {
        in.get()[s][0] = std::real(samples[s]);
        in.get()[s][1] = std::imag(samples[s]);
    }
    cached_fftw_plan(true, sample_count_x, sample_count_y).execute(in.get(), out.get());
    const Complex norm{static_cast<Real>(S), 0.0};
    for (int q = -My; q <= My; ++q) {
        const auto ky = periodic_index(q, sample_count_y);
        for (int p = -Mx; p <= Mx; ++p) {
            const auto kx = periodic_index(p, sample_count_x);
            const auto sample_idx = ky * static_cast<std::size_t>(sample_count_x) + kx;
            const Real shift_phase = two_pi * (
                static_cast<Real>(p) *
                    (Real{0.5} - Real{0.5} / static_cast<Real>(sample_count_x)) +
                static_cast<Real>(q) *
                    (Real{0.5} - Real{0.5} / static_cast<Real>(sample_count_y)));
            const Complex shift{
                std::cos(shift_phase),
                std::sin(shift_phase)};
            coeffs[coeff_index_2d(p, q, Nx, Ny)] =
                shift * Complex{out.get()[sample_idx][0], out.get()[sample_idx][1]} / norm;
        }
    }
    return coeffs;
}

#endif

constexpr std::size_t missing_conv_index = std::numeric_limits<std::size_t>::max();

struct RectangularConvIndexKey {
    int coeff_count_x{};
    int coeff_count_y{};
    int retained_count_x{};
    int retained_count_y{};

    bool operator<(const RectangularConvIndexKey& other) const {
        return std::tie(coeff_count_x, coeff_count_y, retained_count_x, retained_count_y) <
            std::tie(
                other.coeff_count_x,
                other.coeff_count_y,
                other.retained_count_x,
                other.retained_count_y);
    }
};

struct BasisConvIndexKey {
    int coeff_count_x{};
    int coeff_count_y{};
    std::vector<int> order_pairs;

    bool operator<(const BasisConvIndexKey& other) const {
        return std::tie(coeff_count_x, coeff_count_y, order_pairs) <
            std::tie(other.coeff_count_x, other.coeff_count_y, other.order_pairs);
    }
};

std::mutex& conv_index_cache_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::map<RectangularConvIndexKey, std::shared_ptr<const std::vector<std::size_t>>>&
rectangular_conv_index_cache() {
    static std::map<RectangularConvIndexKey, std::shared_ptr<const std::vector<std::size_t>>> cache;
    return cache;
}

std::map<BasisConvIndexKey, std::shared_ptr<const std::vector<std::size_t>>>&
basis_conv_index_cache() {
    static std::map<BasisConvIndexKey, std::shared_ptr<const std::vector<std::size_t>>> cache;
    return cache;
}

std::shared_ptr<const std::vector<std::size_t>> cached_rectangular_conv_indices(
    int coeff_count_x,
    int coeff_count_y,
    int retained_count_x,
    int retained_count_y) {
    const RectangularConvIndexKey key{
        coeff_count_x,
        coeff_count_y,
        retained_count_x,
        retained_count_y};
    std::lock_guard<std::mutex> lock(conv_index_cache_mutex());
    auto& cache = rectangular_conv_index_cache();
    const auto found = cache.find(key);
    if (found != cache.end()) {
        return found->second;
    }

    const auto indices = harmonic_indices_2d(retained_count_x, retained_count_y);
    const auto total = checked_grid_size(retained_count_x, retained_count_y, "retained harmonic");
    auto map = std::make_shared<std::vector<std::size_t>>(
        checked_square_size(total, "convolution index"),
        missing_conv_index);
    for (std::size_t r = 0; r < total; ++r) {
        for (std::size_t c = 0; c < total; ++c) {
            const int dp = indices[r].m - indices[c].m;
            const int dq = indices[r].n - indices[c].n;
            if (std::abs(dp) <= coeff_count_x / 2 && std::abs(dq) <= coeff_count_y / 2) {
                (*map)[r * total + c] = coeff_index_2d(dp, dq, coeff_count_x, coeff_count_y);
            }
        }
    }
    cache.emplace(key, map);
    return map;
}

BasisConvIndexKey basis_conv_index_key(int coeff_count_x,
                                       int coeff_count_y,
                                       const HarmonicBasis& basis) {
    BasisConvIndexKey key;
    key.coeff_count_x = coeff_count_x;
    key.coeff_count_y = coeff_count_y;
    key.order_pairs.reserve(2 * basis.orders.size());
    for (const auto& order : basis.orders) {
        key.order_pairs.push_back(order.m);
        key.order_pairs.push_back(order.n);
    }
    return key;
}

std::shared_ptr<const std::vector<std::size_t>> cached_basis_conv_indices(
    int coeff_count_x,
    int coeff_count_y,
    const HarmonicBasis& basis) {
    const BasisConvIndexKey key = basis_conv_index_key(coeff_count_x, coeff_count_y, basis);
    std::lock_guard<std::mutex> lock(conv_index_cache_mutex());
    auto& cache = basis_conv_index_cache();
    const auto found = cache.find(key);
    if (found != cache.end()) {
        return found->second;
    }

    const auto total = basis.orders.size();
    auto map = std::make_shared<std::vector<std::size_t>>(
        checked_square_size(total, "convolution index"),
        missing_conv_index);
    for (std::size_t r = 0; r < total; ++r) {
        for (std::size_t c = 0; c < total; ++c) {
            const int dp = basis.orders[r].m - basis.orders[c].m;
            const int dq = basis.orders[r].n - basis.orders[c].n;
            if (std::abs(dp) <= coeff_count_x / 2 && std::abs(dq) <= coeff_count_y / 2) {
                (*map)[r * total + c] = coeff_index_2d(dp, dq, coeff_count_x, coeff_count_y);
            }
        }
    }
    cache.emplace(key, map);
    return map;
}

} // namespace

bool fourier_uses_fftw() {
#ifdef RCWA_HAS_FFTW
    return true;
#else
    return false;
#endif
}

std::vector<Complex> fourier_coeffs_uniform(Complex eps, int num_harmonics) {
    const int M = half_order(num_harmonics);
    std::vector<Complex> coeffs(static_cast<std::size_t>(num_harmonics), Complex{});
    coeffs[static_cast<std::size_t>(M)] = eps;
    return coeffs;
}

std::vector<Complex> fourier_coeffs_binary_grating(
    Real fill_factor,
    Complex eps_ridge,
    Complex eps_groove,
    int num_harmonics,
    Real center_offset_fraction) {
    return coeffs_for_binary(
        fill_factor,
        eps_ridge,
        eps_groove,
        num_harmonics,
        center_offset_fraction);
}

std::vector<Complex> fourier_coeffs_from_samples(
    const std::vector<Complex>& eps_samples,
    int num_harmonics) {
    if (eps_samples.empty()) {
        throw std::invalid_argument("eps_samples must not be empty");
    }
#ifdef RCWA_HAS_FFTW
    return fftw_coeffs_from_samples(
        eps_samples, static_cast<int>(eps_samples.size()), num_harmonics);
#else
    const int M = half_order(num_harmonics);
    const std::size_t S = eps_samples.size();
    std::vector<Complex> coeffs(static_cast<std::size_t>(num_harmonics));
    for (int p = -M; p <= M; ++p) {
        Complex sum{};
        for (std::size_t s = 0; s < S; ++s) {
            const Real x = static_cast<Real>(s) / static_cast<Real>(S);
            sum += eps_samples[s] * std::exp(Complex{0.0, -two_pi * p * x});
        }
        coeffs[static_cast<std::size_t>(p + M)] = sum / Complex{static_cast<Real>(S), 0.0};
    }
    return coeffs;
#endif
}

std::vector<HarmonicIndex> harmonic_indices_2d(int Nx, int Ny) {
    const int Mx = half_order(Nx);
    const int My = half_order(Ny);
    std::vector<HarmonicIndex> out;
    out.reserve(checked_grid_size(Nx, Ny, "2D harmonic"));
    for (int ny = -My; ny <= My; ++ny) {
        for (int mx = -Mx; mx <= Mx; ++mx) {
            out.push_back({mx, ny});
        }
    }
    return out;
}

bool HarmonicBasis::is_1d_x() const noexcept {
    if (orders.empty()) {
        return false;
    }
    for (const auto& order : orders) {
        if (order.n != 0) {
            return false;
        }
    }
    return true;
}

int HarmonicBasis::center_index() const {
    for (std::size_t i = 0; i < orders.size(); ++i) {
        if (orders[i].m == 0 && orders[i].n == 0) {
            return static_cast<int>(i);
        }
    }
    throw std::invalid_argument("harmonic basis must include the zero order");
}

HarmonicBasis make_harmonic_basis_orders(
    int order_x,
    int order_y,
    LatticeTruncation truncation) {
    if (order_x < 0 || order_y < 0) {
        throw std::invalid_argument("harmonic orders must be non-negative");
    }
    if (order_x == 0 && order_y == 0) {
        HarmonicBasis basis;
        basis.orders.push_back({0, 0});
        basis.truncation = truncation;
        return basis;
    }

    HarmonicBasis basis;
    basis.truncation = truncation;
    basis.orders.reserve(
        static_cast<std::size_t>((2 * order_x + 1) * (2 * order_y + 1)));

    for (int n = -order_y; n <= order_y; ++n) {
        for (int m = -order_x; m <= order_x; ++m) {
            bool keep = true;
            if (truncation == LatticeTruncation::Circular) {
                const Real mx = order_x == 0 ? Real{0.0}
                                             : static_cast<Real>(m) / static_cast<Real>(order_x);
                const Real ny = order_y == 0 ? Real{0.0}
                                             : static_cast<Real>(n) / static_cast<Real>(order_y);
                keep = mx * mx + ny * ny <= Real{1.0} + Real{1e-12};
            }
            if (keep) {
                basis.orders.push_back({m, n});
            }
        }
    }

    update_basis_orders(basis);
    (void)basis.center_index();
    return basis;
}

HarmonicBasis make_harmonic_basis_count(
    int harmonic_count,
    LatticeTruncation truncation) {
    if (harmonic_count <= 0) {
        throw std::invalid_argument("harmonic count must be positive");
    }
    if (harmonic_count == 1) {
        return make_harmonic_basis_orders(0, 0, truncation);
    }

    std::vector<HarmonicIndex> candidates;
    int order = 0;
    while (static_cast<int>(candidates.size()) < harmonic_count) {
        ++order;
        candidates.clear();
        candidates.reserve(static_cast<std::size_t>((2 * order + 1) * (2 * order + 1)));
        for (int n = -order; n <= order; ++n) {
            for (int m = -order; m <= order; ++m) {
                if (truncation == LatticeTruncation::Parallelogramic ||
                    m * m + n * n <= order * order) {
                    candidates.push_back({m, n});
                }
            }
        }
    }

    std::stable_sort(
        candidates.begin(),
        candidates.end(),
        [truncation](const HarmonicIndex& a, const HarmonicIndex& b) {
            const int ra = truncation == LatticeTruncation::Circular
                ? a.m * a.m + a.n * a.n
                : std::max(std::abs(a.m), std::abs(a.n));
            const int rb = truncation == LatticeTruncation::Circular
                ? b.m * b.m + b.n * b.n
                : std::max(std::abs(b.m), std::abs(b.n));
            if (ra != rb) {
                return ra < rb;
            }
            if (a.n != b.n) {
                return a.n < b.n;
            }
            return a.m < b.m;
        });
    candidates.resize(static_cast<std::size_t>(harmonic_count));
    std::stable_sort(candidates.begin(), candidates.end(), [](const HarmonicIndex& a,
                                                              const HarmonicIndex& b) {
        if (a.n != b.n) {
            return a.n < b.n;
        }
        return a.m < b.m;
    });

    HarmonicBasis basis;
    basis.orders = std::move(candidates);
    basis.truncation = truncation;
    update_basis_orders(basis);
    (void)basis.center_index();
    return basis;
}

std::vector<Complex> fourier_coeffs_from_samples_2d(
    const std::vector<Complex>& samples,
    int sample_count_x,
    int sample_count_y,
    int Nx,
    int Ny) {
    if (sample_count_x <= 0 || sample_count_y <= 0) {
        throw std::invalid_argument("2D sample counts must be positive");
    }
    const auto expected = checked_grid_size(sample_count_x, sample_count_y, "2D");
    if (samples.size() != expected) {
        throw std::invalid_argument("2D sample array size must equal sample_count_x * sample_count_y");
    }
#ifdef RCWA_HAS_FFTW
    return fftw_coeffs_from_samples_2d(samples, sample_count_x, sample_count_y, Nx, Ny);
#else
    const int Mx = half_order(Nx);
    const int My = half_order(Ny);
    std::vector<Complex> coeffs(checked_grid_size(Nx, Ny, "2D harmonic"));
    for (int q = -My; q <= My; ++q) {
        for (int p = -Mx; p <= Mx; ++p) {
            Complex sum{};
            for (int sy = 0; sy < sample_count_y; ++sy) {
                const Real y =
                    (static_cast<Real>(sy) + Real{0.5}) /
                        static_cast<Real>(sample_count_y) -
                    Real{0.5};
                for (int sx = 0; sx < sample_count_x; ++sx) {
                    const Real x =
                        (static_cast<Real>(sx) + Real{0.5}) /
                            static_cast<Real>(sample_count_x) -
                        Real{0.5};
                    const auto sample_idx = static_cast<std::size_t>(sy) *
                        static_cast<std::size_t>(sample_count_x) +
                        static_cast<std::size_t>(sx);
                    const Real phase = -two_pi * (static_cast<Real>(p) * x + static_cast<Real>(q) * y);
                    sum += samples[sample_idx] * std::exp(Complex{0.0, phase});
                }
            }
            coeffs[coeff_index_2d(p, q, Nx, Ny)] =
                sum / Complex{static_cast<Real>(expected), 0.0};
        }
    }
    return coeffs;
#endif
}

Matrix toeplitz_conv_matrix(const std::vector<Complex>& coeffs) {
    return toeplitz_conv_matrix(coeffs, static_cast<int>(coeffs.size()));
}

Matrix toeplitz_conv_matrix(const std::vector<Complex>& coeffs, int retained_harmonic_count) {
    const int Nc = static_cast<int>(coeffs.size());
    const int Mc = half_order(Nc);
    const int N = retained_harmonic_count;
    half_order(N);
    Matrix out(static_cast<std::size_t>(N), static_cast<std::size_t>(N));
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) {
            const int idx = r - c + Mc;
            if (idx >= 0 && idx < Nc) {
                out(static_cast<std::size_t>(r), static_cast<std::size_t>(c)) =
                    coeffs[static_cast<std::size_t>(idx)];
            }
        }
    }
    return out;
}

Matrix conv_matrix_2d(const std::vector<Complex>& coeffs, int Nx, int Ny) {
    return conv_matrix_2d(coeffs, Nx, Ny, Nx, Ny);
}

Matrix conv_matrix_2d(
    const std::vector<Complex>& coeffs,
    int coeff_count_x,
    int coeff_count_y,
    int retained_count_x,
    int retained_count_y) {
    half_order(coeff_count_x);
    half_order(coeff_count_y);
    half_order(retained_count_x);
    half_order(retained_count_y);
    const auto expected = checked_grid_size(
        coeff_count_x,
        coeff_count_y,
        "2D Fourier coefficient");
    if (coeffs.size() != expected) {
        throw std::invalid_argument("2D Fourier coefficient count must match coefficient grid");
    }
    const auto total = checked_grid_size(
        retained_count_x,
        retained_count_y,
        "retained harmonic");
    const auto index_map = cached_rectangular_conv_indices(
        coeff_count_x,
        coeff_count_y,
        retained_count_x,
        retained_count_y);
    Matrix out(total, total);
    for (std::size_t i = 0; i < index_map->size(); ++i) {
        const std::size_t coeff_index = (*index_map)[i];
        if (coeff_index != missing_conv_index) {
            out.data()[i] = coeffs[coeff_index];
        }
    }
    return out;
}

Matrix conv_matrix_2d(
    const std::vector<Complex>& coeffs,
    int coeff_count_x,
    int coeff_count_y,
    const HarmonicBasis& basis) {
    half_order(coeff_count_x);
    half_order(coeff_count_y);
    const auto expected = checked_grid_size(
        coeff_count_x,
        coeff_count_y,
        "2D Fourier coefficient");
    if (coeffs.size() != expected) {
        throw std::invalid_argument("2D Fourier coefficient count must match coefficient grid");
    }
    const auto total = basis.orders.size();
    const auto index_map = cached_basis_conv_indices(coeff_count_x, coeff_count_y, basis);
    Matrix out(total, total);
    for (std::size_t i = 0; i < index_map->size(); ++i) {
        const std::size_t coeff_index = (*index_map)[i];
        if (coeff_index != missing_conv_index) {
            out.data()[i] = coeffs[coeff_index];
        }
    }
    return out;
}

TensorFourierMatrices tensor_fourier_matrices_uniform(
    const Tensor3& eps,
    const Tensor3& mu,
    int N) {
    TensorFourierMatrices out;
    const auto size = static_cast<std::size_t>(N);
    fill_uniform_tensor_blocks(out.eps, eps, size);
    fill_uniform_tensor_blocks(out.mu, mu, size);
    fill_li_eps_q_uniform(out, eps, N);
    fill_li_mu_q_uniform(out, mu, N);
    return out;
}

TensorFourierMatrices tensor_fourier_matrices_uniform(
    const Tensor3& eps,
    const Tensor3& mu,
    const HarmonicBasis& basis) {
    TensorFourierMatrices out;
    fill_uniform_tensor_blocks(out.eps, eps, basis.size());
    fill_uniform_tensor_blocks(out.mu, mu, basis.size());
    fill_li_eps_q_uniform(out, eps, basis);
    fill_li_mu_q_uniform(out, mu, basis);
    return out;
}

TensorFourierMatrices tensor_fourier_matrices_binary_grating(
    Real fill_factor,
    const Tensor3& eps_ridge,
    const Tensor3& eps_groove,
    const Tensor3& mu_ridge,
    const Tensor3& mu_groove,
    int N,
    Real center_offset_fraction) {
    TensorFourierMatrices out;
    const int Nc = convolution_coeff_count(N);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            out.eps[r][c] = toeplitz_conv_matrix(
                fourier_coeffs_binary_grating(
                    fill_factor,
                    eps_ridge(r, c),
                    eps_groove(r, c),
                    Nc,
                    center_offset_fraction),
                N);
            out.mu[r][c] = toeplitz_conv_matrix(
                fourier_coeffs_binary_grating(
                    fill_factor,
                    mu_ridge(r, c),
                    mu_groove(r, c),
                    Nc,
                    center_offset_fraction),
                N);
        }
    }
    fill_li_eps_q_binary(out, fill_factor, eps_ridge, eps_groove, N, center_offset_fraction);
    fill_li_mu_q_binary(out, fill_factor, mu_ridge, mu_groove, N, center_offset_fraction);
    return out;
}

TensorFourierMatrices tensor_fourier_matrices_binary_grating_2d(
    Real fill_factor,
    const Tensor3& eps_ridge,
    const Tensor3& eps_groove,
    const Tensor3& mu_ridge,
    const Tensor3& mu_groove,
    int retained_count_x,
    int retained_count_y,
    Real center_offset_fraction) {
    const int coeff_count_x = convolution_coeff_count(retained_count_x);
    const int coeff_count_y = convolution_coeff_count(retained_count_y);

    TensorFourierMatrices out;
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            const auto eps_coeffs = lift_1d_coeffs_to_2d(
                fourier_coeffs_binary_grating(
                    fill_factor,
                    eps_ridge(r, c),
                    eps_groove(r, c),
                    coeff_count_x,
                    center_offset_fraction),
                coeff_count_x,
                coeff_count_y);
            const auto mu_coeffs = lift_1d_coeffs_to_2d(
                fourier_coeffs_binary_grating(
                    fill_factor,
                    mu_ridge(r, c),
                    mu_groove(r, c),
                    coeff_count_x,
                    center_offset_fraction),
                coeff_count_x,
                coeff_count_y);
            out.eps[r][c] = conv_matrix_2d(
                eps_coeffs,
                coeff_count_x,
                coeff_count_y,
                retained_count_x,
                retained_count_y);
            out.mu[r][c] = conv_matrix_2d(
                mu_coeffs,
                coeff_count_x,
                coeff_count_y,
                retained_count_x,
                retained_count_y);
            out.li_eps_q[r][c] = out.eps[r][c];
            out.li_mu_q[r][c] = out.mu[r][c];
        }
    }
    fill_li_eps_q_binary_2d(
        out,
        fill_factor,
        eps_ridge,
        eps_groove,
        retained_count_x,
        retained_count_y,
        center_offset_fraction);
    fill_li_mu_q_binary_2d(
        out,
        fill_factor,
        mu_ridge,
        mu_groove,
        retained_count_x,
        retained_count_y,
        center_offset_fraction);
    return out;
}

void fill_li_eps_q_binary(TensorFourierMatrices& out,
                          Real fill_factor,
                          const Tensor3& ridge,
                          const Tensor3& groove,
                          const HarmonicBasis& basis,
                          Real center_offset_fraction) {
    const int coeff_count_x = coeff_count_for_span(2 * basis.order_x);
    const int coeff_count_y = coeff_count_for_span(2 * basis.order_y);
    auto conv = [&](Complex (*component)(const Tensor3&)) {
        const auto coeffs = lift_1d_coeffs_to_2d(
            fourier_coeffs_binary_grating(
                fill_factor,
                component(ridge),
                component(groove),
                coeff_count_x,
                center_offset_fraction),
            coeff_count_x,
            coeff_count_y);
        return conv_matrix_2d(coeffs, coeff_count_x, coeff_count_y, basis);
    };
    fill_li_eps_q_from_convolution(out, conv);
}

void fill_li_mu_q_binary(TensorFourierMatrices& out,
                         Real fill_factor,
                         const Tensor3& ridge,
                         const Tensor3& groove,
                         const HarmonicBasis& basis,
                         Real center_offset_fraction) {
    const int coeff_count_x = coeff_count_for_span(2 * basis.order_x);
    const int coeff_count_y = coeff_count_for_span(2 * basis.order_y);
    auto conv = [&](Complex (*component)(const Tensor3&)) {
        const auto coeffs = lift_1d_coeffs_to_2d(
            fourier_coeffs_binary_grating(
                fill_factor,
                component(ridge),
                component(groove),
                coeff_count_x,
                center_offset_fraction),
            coeff_count_x,
            coeff_count_y);
        return conv_matrix_2d(coeffs, coeff_count_x, coeff_count_y, basis);
    };
    fill_li_mu_q_from_convolution(out, conv);
}

TensorFourierMatrices tensor_fourier_matrices_binary_grating(
    Real fill_factor,
    const Tensor3& eps_ridge,
    const Tensor3& eps_groove,
    const Tensor3& mu_ridge,
    const Tensor3& mu_groove,
    const HarmonicBasis& basis,
    Real center_offset_fraction) {
    const int coeff_count_x = coeff_count_for_span(2 * basis.order_x);
    const int coeff_count_y = coeff_count_for_span(2 * basis.order_y);

    TensorFourierMatrices out;
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            const auto eps_coeffs = lift_1d_coeffs_to_2d(
                fourier_coeffs_binary_grating(
                    fill_factor,
                    eps_ridge(r, c),
                    eps_groove(r, c),
                    coeff_count_x,
                    center_offset_fraction),
                coeff_count_x,
                coeff_count_y);
            const auto mu_coeffs = lift_1d_coeffs_to_2d(
                fourier_coeffs_binary_grating(
                    fill_factor,
                    mu_ridge(r, c),
                    mu_groove(r, c),
                    coeff_count_x,
                    center_offset_fraction),
                coeff_count_x,
                coeff_count_y);
            out.eps[r][c] = conv_matrix_2d(eps_coeffs, coeff_count_x, coeff_count_y, basis);
            out.mu[r][c] = conv_matrix_2d(mu_coeffs, coeff_count_x, coeff_count_y, basis);
            out.li_eps_q[r][c] = out.eps[r][c];
            out.li_mu_q[r][c] = out.mu[r][c];
        }
    }
    fill_li_eps_q_binary(
        out, fill_factor, eps_ridge, eps_groove, basis, center_offset_fraction);
    fill_li_mu_q_binary(
        out, fill_factor, mu_ridge, mu_groove, basis, center_offset_fraction);
    return out;
}

TensorFourierMatrices tensor_fourier_matrices_from_samples_2d(
    const std::vector<Tensor3>& eps_samples,
    const std::vector<Tensor3>& mu_samples,
    int sample_count_x,
    int sample_count_y,
    int Nx,
    int Ny) {
    const int coeff_count_x = convolution_coeff_count(Nx);
    const int coeff_count_y = convolution_coeff_count(Ny);
    return tensor_fourier_matrices_from_samples_2d_impl(
        eps_samples,
        mu_samples,
        sample_count_x,
        sample_count_y,
        coeff_count_x,
        coeff_count_y,
        checked_grid_size(Nx, Ny, "2D harmonic"),
        [&](const std::vector<Complex>& coeffs) {
            return conv_matrix_2d(coeffs, coeff_count_x, coeff_count_y, Nx, Ny);
        });
}

TensorFourierMatrices tensor_fourier_matrices_from_samples_2d(
    const std::vector<Tensor3>& eps_samples,
    const std::vector<Tensor3>& mu_samples,
    int sample_count_x,
    int sample_count_y,
    const HarmonicBasis& basis) {
    const int coeff_count_x = coeff_count_for_span(2 * basis.order_x);
    const int coeff_count_y = coeff_count_for_span(2 * basis.order_y);
    return tensor_fourier_matrices_from_samples_2d_impl(
        eps_samples,
        mu_samples,
        sample_count_x,
        sample_count_y,
        coeff_count_x,
        coeff_count_y,
        basis.size(),
        [&](const std::vector<Complex>& coeffs) {
            return conv_matrix_2d(coeffs, coeff_count_x, coeff_count_y, basis);
        });
}

Matrix make_kx_matrix(Real kx0_normalized, Real Gx_normalized, int N) {
    const int M = half_order(N);
    std::vector<Complex> d(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        const int m = i - M;
        d[static_cast<std::size_t>(i)] = Complex{kx0_normalized + m * Gx_normalized, 0.0};
    }
    return Matrix::diagonal(d);
}

Matrix make_ky_matrix(Real ky0_normalized, int N) {
    half_order(N);
    std::vector<Complex> d(static_cast<std::size_t>(N), Complex{ky0_normalized, 0.0});
    return Matrix::diagonal(d);
}

Matrix make_kx_matrix_2d(Real kx0_normalized, Real Gx_normalized, int Nx, int Ny) {
    const auto indices = harmonic_indices_2d(Nx, Ny);
    std::vector<Complex> d(indices.size());
    for (std::size_t i = 0; i < indices.size(); ++i) {
        d[i] = Complex{kx0_normalized + indices[i].m * Gx_normalized, 0.0};
    }
    return Matrix::diagonal(d);
}

Matrix make_ky_matrix_2d(Real ky0_normalized, Real Gy_normalized, int Nx, int Ny) {
    const auto indices = harmonic_indices_2d(Nx, Ny);
    std::vector<Complex> d(indices.size());
    for (std::size_t i = 0; i < indices.size(); ++i) {
        d[i] = Complex{ky0_normalized + indices[i].n * Gy_normalized, 0.0};
    }
    return Matrix::diagonal(d);
}

Matrix make_kx_matrix(Real kx0_normalized, Real Gx_normalized, const HarmonicBasis& basis) {
    std::vector<Complex> d(basis.orders.size());
    for (std::size_t i = 0; i < basis.orders.size(); ++i) {
        d[i] = Complex{kx0_normalized + basis.orders[i].m * Gx_normalized, 0.0};
    }
    return Matrix::diagonal(d);
}

Matrix make_ky_matrix(Real ky0_normalized, Real Gy_normalized, const HarmonicBasis& basis) {
    std::vector<Complex> d(basis.orders.size());
    for (std::size_t i = 0; i < basis.orders.size(); ++i) {
        d[i] = Complex{ky0_normalized + basis.orders[i].n * Gy_normalized, 0.0};
    }
    return Matrix::diagonal(d);
}

} // namespace rcwa
