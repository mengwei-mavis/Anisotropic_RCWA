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
    const Matrix c12 = conv([](const Tensor3& e) { return e(0, 1) / e(0, 0); });
    const Matrix c13 = conv([](const Tensor3& e) { return e(0, 2) / e(0, 0); });
    const Matrix c21 = conv([](const Tensor3& e) { return e(1, 0) / e(0, 0); });
    const Matrix c31 = conv([](const Tensor3& e) { return e(2, 0) / e(0, 0); });

    q[0][1] = q[0][0] * c12;
    q[0][2] = q[0][0] * c13;
    q[1][0] = c21 * q[0][0];
    q[2][0] = c31 * q[0][0];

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
void fill_y_normal_li_q_from_convolution(std::array<std::array<Matrix, 3>, 3>& q,
                                         Matrix& zz_inverse,
                                         Conv&& conv) {
    q[1][1] = inverse(conv([](const Tensor3& e) {
        return Complex{1.0, 0.0} / e(1, 1);
    }));
    const Matrix c10 = conv([](const Tensor3& e) { return e(1, 0) / e(1, 1); });
    const Matrix c12 = conv([](const Tensor3& e) { return e(1, 2) / e(1, 1); });
    const Matrix c01 = conv([](const Tensor3& e) { return e(0, 1) / e(1, 1); });
    const Matrix c21 = conv([](const Tensor3& e) { return e(2, 1) / e(1, 1); });

    q[1][0] = q[1][1] * c10;
    q[1][2] = q[1][1] * c12;
    q[0][1] = c01 * q[1][1];
    q[2][1] = c21 * q[1][1];

    q[0][0] = c01 * q[1][1] * c10 + conv([](const Tensor3& e) {
        return e(0, 0) - e(0, 1) * e(1, 0) / e(1, 1);
    });
    q[0][2] = c01 * q[1][1] * c12 + conv([](const Tensor3& e) {
        return e(0, 2) - e(0, 1) * e(1, 2) / e(1, 1);
    });
    q[2][0] = c21 * q[1][1] * c10 + conv([](const Tensor3& e) {
        return e(2, 0) - e(2, 1) * e(1, 0) / e(1, 1);
    });
    q[2][2] = c21 * q[1][1] * c12 + conv([](const Tensor3& e) {
        return e(2, 2) - e(2, 1) * e(1, 2) / e(1, 1);
    });
    zz_inverse = inverse(q[2][2]);
}

template <typename Conv>
void fill_li_eps_q_from_convolution(TensorFourierMatrices& out, Conv&& conv) {
    fill_li_q_from_convolution(out.li_eps_q, out.li_eps_q_zz_inverse, std::forward<Conv>(conv));
}

template <typename Conv>
void fill_y_normal_li_eps_q_from_convolution(TensorFourierMatrices& out, Conv&& conv) {
    fill_y_normal_li_q_from_convolution(
        out.li_eps_q, out.li_eps_q_zz_inverse, std::forward<Conv>(conv));
}

template <typename Conv>
void fill_li_mu_q_from_convolution(TensorFourierMatrices& out, Conv&& conv) {
    fill_li_q_from_convolution(out.li_mu_q, out.li_mu_q_zz_inverse, std::forward<Conv>(conv));
}

template <typename Conv>
void fill_y_normal_li_mu_q_from_convolution(TensorFourierMatrices& out, Conv&& conv) {
    fill_y_normal_li_q_from_convolution(
        out.li_mu_q, out.li_mu_q_zz_inverse, std::forward<Conv>(conv));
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

std::vector<Complex> tensor_function_samples(const std::vector<Tensor3>& samples,
                                             Complex (*fn)(const Tensor3&)) {
    std::vector<Complex> out(samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i) {
        out[i] = fn(samples[i]);
    }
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

bool complex_dependency_close(Complex a, Complex b) {
    const Real scale = std::max({Real{1.0}, std::abs(a), std::abs(b)});
    return std::abs(a - b) <= Real{1e-12} * scale;
}

bool scalar_samples_depend_only_on_x(const std::vector<Complex>& samples,
                                     int sample_count_x,
                                     int sample_count_y) {
    for (int y = 1; y < sample_count_y; ++y) {
        for (int x = 0; x < sample_count_x; ++x) {
            const auto idx = static_cast<std::size_t>(y) *
                static_cast<std::size_t>(sample_count_x) +
                static_cast<std::size_t>(x);
            if (!complex_dependency_close(samples[idx], samples[static_cast<std::size_t>(x)])) {
                return false;
            }
        }
    }
    return true;
}

bool scalar_samples_depend_only_on_y(const std::vector<Complex>& samples,
                                     int sample_count_x,
                                     int sample_count_y) {
    for (int y = 0; y < sample_count_y; ++y) {
        const auto row0 = static_cast<std::size_t>(y) *
            static_cast<std::size_t>(sample_count_x);
        for (int x = 1; x < sample_count_x; ++x) {
            if (!complex_dependency_close(samples[row0 + static_cast<std::size_t>(x)],
                                          samples[row0])) {
                return false;
            }
        }
    }
    return true;
}

bool tensor_samples_depend_only_on_x(const std::vector<Tensor3>& samples,
                                     int sample_count_x,
                                     int sample_count_y) {
    for (int y = 1; y < sample_count_y; ++y) {
        for (int x = 0; x < sample_count_x; ++x) {
            const auto idx = static_cast<std::size_t>(y) *
                static_cast<std::size_t>(sample_count_x) +
                static_cast<std::size_t>(x);
            if (samples[idx].v != samples[static_cast<std::size_t>(x)].v) {
                return false;
            }
        }
    }
    return true;
}

bool tensor_samples_depend_only_on_y(const std::vector<Tensor3>& samples,
                                     int sample_count_x,
                                     int sample_count_y) {
    for (int y = 0; y < sample_count_y; ++y) {
        const auto row0 = static_cast<std::size_t>(y) *
            static_cast<std::size_t>(sample_count_x);
        for (int x = 1; x < sample_count_x; ++x) {
            if (samples[row0 + static_cast<std::size_t>(x)].v != samples[row0].v) {
                return false;
            }
        }
    }
    return true;
}

void fill_direct_li_q_from_tensor_blocks(std::array<std::array<Matrix, 3>, 3>& q,
                                         Matrix& zz_inverse,
                                         const std::array<std::array<Matrix, 3>, 3>& direct) {
    q = direct;
    zz_inverse = inverse(q[2][2]);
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

void fill_scalar_li_2d_blocks(std::array<std::array<Matrix, 3>, 3>& q,
                              Matrix& zz_inverse,
                              const Matrix& direct_conv,
                              const Matrix& inverse_conv,
                              bool factorize_x,
                              bool factorize_y,
                              std::size_t n) {
    const Matrix inverse_rule = (factorize_x || factorize_y)
        ? inverse(inverse_conv)
        : direct_conv;
    const Matrix zero(n, n);
    q[0][0] = factorize_x ? inverse_rule : direct_conv;
    q[0][1] = zero;
    q[0][2] = zero;
    q[1][0] = zero;
    q[1][1] = factorize_y ? inverse_rule : direct_conv;
    q[1][2] = zero;
    q[2][0] = zero;
    q[2][1] = zero;
    q[2][2] = direct_conv;
    zz_inverse = inverse(direct_conv);
}

struct TangentProjectionSamples {
    std::vector<Complex> xx;
    std::vector<Complex> xy;
    std::vector<Complex> yx;
    std::vector<Complex> yy;
    bool has_interface{};
};

struct TangentVectorSamples {
    std::vector<Real> tx;
    std::vector<Real> ty;
    bool has_interface{};
};

std::size_t sample_index_2d(int x, int y, int sample_count_x) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(sample_count_x) +
        static_cast<std::size_t>(x);
}

int wrap_sample_index(int value, int count) {
    const int wrapped = value % count;
    return wrapped < 0 ? wrapped + count : wrapped;
}

int pol_tangent_smoothing_iterations(int sample_count_x, int sample_count_y) {
    return std::max(20, std::min(128, (sample_count_x + sample_count_y) / 2));
}

Real blurred_sample_component(const std::vector<Real>& values,
                              int x,
                              int y,
                              int sample_count_x,
                              int sample_count_y) {
    Real sum{};
    for (int dy = -1; dy <= 1; ++dy) {
        const int yy = wrap_sample_index(y + dy, sample_count_y);
        const Real wy = dy == 0 ? Real{2.0} : Real{1.0};
        for (int dx = -1; dx <= 1; ++dx) {
            const int xx = wrap_sample_index(x + dx, sample_count_x);
            const Real wx = dx == 0 ? Real{2.0} : Real{1.0};
            sum += wx * wy * values[sample_index_2d(xx, yy, sample_count_x)];
        }
    }
    return sum / Real{16.0};
}

TangentVectorSamples tangent_vector_from_metric_samples(const std::vector<Real>& metric_a,
                                                        const std::vector<Real>& metric_b,
                                                        const std::vector<Real>& metric_c,
                                                        Real metric_scale,
                                                        int sample_count_x,
                                                        int sample_count_y) {
    const auto expected = checked_grid_size(sample_count_x, sample_count_y, "tangent-vector");
    if (metric_a.size() != expected || metric_b.size() != expected ||
        metric_c.size() != expected) {
        throw std::invalid_argument("tangent-vector metric samples must match sample grid");
    }

    const Real interface_tol = Real{1e-24} * std::max(Real{1.0}, metric_scale);
    std::vector<Real> raw_tx(expected, Real{0.0});
    std::vector<Real> raw_ty(expected, Real{0.0});
    std::vector<unsigned char> interface_mask(expected, 0);
    bool has_interface = false;

    for (std::size_t idx = 0; idx < expected; ++idx) {
        const Real a = metric_a[idx];
        const Real b = metric_b[idx];
        const Real c = metric_c[idx];
        const Real trace = a + c;
        if (trace <= interface_tol) {
            continue;
        }

        const Real disc = std::sqrt(std::max(
            Real{0.0},
            (a - c) * (a - c) + Real{4.0} * b * b));
        const Real lambda = Real{0.5} * (trace + disc);
        Real nx = b;
        Real ny = lambda - a;
        Real normal_norm = std::hypot(nx, ny);
        if (normal_norm <= Real{1e-30}) {
            nx = lambda - c;
            ny = b;
            normal_norm = std::hypot(nx, ny);
        }
        if (normal_norm <= Real{1e-30}) {
            nx = a >= c ? Real{1.0} : Real{0.0};
            ny = a >= c ? Real{0.0} : Real{1.0};
            normal_norm = Real{1.0};
        }
        nx /= normal_norm;
        ny /= normal_norm;
        raw_tx[idx] = -ny;
        raw_ty[idx] = nx;
        interface_mask[idx] = 1;
        has_interface = true;
    }

    TangentVectorSamples out;
    out.tx.assign(expected, Real{0.0});
    out.ty.assign(expected, Real{0.0});
    out.has_interface = has_interface;
    if (!has_interface) {
        return out;
    }

    std::vector<Real> tx = raw_tx;
    std::vector<Real> ty = raw_ty;
    std::vector<Real> next_tx(expected);
    std::vector<Real> next_ty(expected);
    const int iterations = pol_tangent_smoothing_iterations(sample_count_x, sample_count_y);
    for (int iter = 0; iter < iterations; ++iter) {
        for (int y = 0; y < sample_count_y; ++y) {
            for (int x = 0; x < sample_count_x; ++x) {
                const std::size_t idx = sample_index_2d(x, y, sample_count_x);
                if (interface_mask[idx] != 0) {
                    next_tx[idx] = raw_tx[idx];
                    next_ty[idx] = raw_ty[idx];
                } else {
                    next_tx[idx] =
                        blurred_sample_component(tx, x, y, sample_count_x, sample_count_y);
                    next_ty[idx] =
                        blurred_sample_component(ty, x, y, sample_count_x, sample_count_y);
                }
            }
        }
        tx.swap(next_tx);
        ty.swap(next_ty);
    }

    Real max_tangent_sq{};
    for (std::size_t i = 0; i < expected; ++i) {
        max_tangent_sq = std::max(max_tangent_sq, tx[i] * tx[i] + ty[i] * ty[i]);
    }
    if (max_tangent_sq <= interface_tol) {
        return out;
    }
    const Real scale = Real{1.0} / std::sqrt(max_tangent_sq);
    for (std::size_t i = 0; i < expected; ++i) {
        out.tx[i] = tx[i] * scale;
        out.ty[i] = ty[i] * scale;
    }
    return out;
}

TangentProjectionSamples pol_tangent_projection_samples(
    const std::vector<Complex>& samples,
    int sample_count_x,
    int sample_count_y) {
    const auto expected = checked_grid_size(sample_count_x, sample_count_y, "Pol/NVF");
    if (samples.size() != expected) {
        throw std::invalid_argument("Pol/NVF samples must match sample_count_x * sample_count_y");
    }

    Real sample_scale = Real{1.0};
    for (const Complex value : samples) {
        sample_scale = std::max(sample_scale, std::abs(value));
    }
    const Real interface_tol_sq = Real{1e-24} * sample_scale * sample_scale;

    std::vector<Real> metric_a(expected, Real{0.0});
    std::vector<Real> metric_b(expected, Real{0.0});
    std::vector<Real> metric_c(expected, Real{0.0});

    for (int y = 0; y < sample_count_y; ++y) {
        const int yp = wrap_sample_index(y + 1, sample_count_y);
        for (int x = 0; x < sample_count_x; ++x) {
            const int xp = wrap_sample_index(x + 1, sample_count_x);
            const std::size_t idx = sample_index_2d(x, y, sample_count_x);
            const Complex gx = samples[sample_index_2d(xp, y, sample_count_x)] - samples[idx];
            const Complex gy = samples[sample_index_2d(x, yp, sample_count_x)] - samples[idx];
            const Real a = std::norm(gx);
            const Real c = std::norm(gy);
            const Real b = std::real(gx * std::conj(gy));
            metric_a[idx] = a;
            metric_b[idx] = b;
            metric_c[idx] = c;
        }
    }

    const TangentVectorSamples tangent = tangent_vector_from_metric_samples(
        metric_a,
        metric_b,
        metric_c,
        interface_tol_sq / Real{1e-24},
        sample_count_x,
        sample_count_y);

    TangentProjectionSamples out;
    out.xx.assign(expected, Complex{});
    out.xy.assign(expected, Complex{});
    out.yx.assign(expected, Complex{});
    out.yy.assign(expected, Complex{});
    out.has_interface = tangent.has_interface;
    if (!tangent.has_interface) {
        return out;
    }

    for (std::size_t i = 0; i < expected; ++i) {
        const Real tx_i = tangent.tx[i];
        const Real ty_i = tangent.ty[i];
        out.xx[i] = Complex{tx_i * tx_i, 0.0};
        out.xy[i] = Complex{tx_i * ty_i, 0.0};
        out.yx[i] = out.xy[i];
        out.yy[i] = Complex{ty_i * ty_i, 0.0};
    }
    return out;
}

template <typename ConvMatrix>
void fill_scalar_pol_2d_blocks(std::array<std::array<Matrix, 3>, 3>& q,
                               Matrix& zz_inverse,
                               const Matrix& direct_conv,
                               const Matrix& reciprocal_conv,
                               const std::vector<Complex>& samples,
                               int sample_count_x,
                               int sample_count_y,
                               int coeff_count_x,
                               int coeff_count_y,
                               std::size_t n,
                               ConvMatrix&& conv_matrix) {
    const TangentProjectionSamples projection =
        pol_tangent_projection_samples(samples, sample_count_x, sample_count_y);
    if (!projection.has_interface) {
        fill_scalar_li_2d_blocks(q, zz_inverse, direct_conv, direct_conv, false, false, n);
        return;
    }

    auto projection_conv = [&](const std::vector<Complex>& projection_samples) {
        const auto coeffs = fourier_coeffs_from_samples_2d(
            projection_samples,
            sample_count_x,
            sample_count_y,
            coeff_count_x,
            coeff_count_y);
        return conv_matrix(coeffs);
    };

    const Matrix Pxx = projection_conv(projection.xx);
    const Matrix Pxy = projection_conv(projection.xy);
    const Matrix Pyx = projection_conv(projection.yx);
    const Matrix Pyy = projection_conv(projection.yy);
    const Matrix inverse_rule = inverse(reciprocal_conv);
    const Matrix delta = inverse_rule - direct_conv;

    const Matrix e2_xx = direct_conv + delta * Pxx;
    const Matrix e2_xy = delta * Pxy;
    const Matrix e2_yx = delta * Pyx;
    const Matrix e2_yy = direct_conv + delta * Pyy;
    const Matrix zero(n, n);

    q[0][0] = e2_yy;
    q[0][1] = -e2_yx;
    q[0][2] = zero;
    q[1][0] = -e2_xy;
    q[1][1] = e2_xx;
    q[1][2] = zero;
    q[2][0] = zero;
    q[2][1] = zero;
    q[2][2] = direct_conv;
    zz_inverse = reciprocal_conv;
}

std::vector<Complex> reciprocal_samples(const std::vector<Complex>& samples,
                                        const char* context) {
    std::vector<Complex> out;
    out.reserve(samples.size());
    for (const Complex value : samples) {
        if (std::abs(value) == Real{0.0}) {
            throw std::runtime_error(std::string(context) + " contains a singular scalar value");
        }
        out.push_back(Complex{1.0, 0.0} / value);
    }
    return out;
}

class IndexedSampleCoeffBuilder {
public:
    IndexedSampleCoeffBuilder(const std::vector<std::size_t>& sample_material_indices,
                              const std::vector<std::vector<Complex>>& material_indicator_coeffs)
        : sample_material_indices_(sample_material_indices),
          material_indicator_coeffs_(material_indicator_coeffs) {
        if (material_indicator_coeffs_.empty()) {
            throw std::invalid_argument("indexed 2D samples require material indicator coefficients");
        }
        coeff_count_ = material_indicator_coeffs_.front().size();
        for (const auto& coeffs : material_indicator_coeffs_) {
            if (coeffs.size() != coeff_count_) {
                throw std::invalid_argument(
                    "indexed 2D material indicators must share one coefficient grid");
            }
        }
        for (const std::size_t slot : sample_material_indices_) {
            if (slot >= material_indicator_coeffs_.size()) {
                throw std::invalid_argument("indexed 2D sample material index is out of range");
            }
        }
    }

    [[nodiscard]] std::vector<Complex> operator()(const std::vector<Complex>& samples) const {
        const auto values = slot_values(samples);
        std::vector<Complex> coeffs(coeff_count_);
        for (std::size_t slot = 0; slot < material_indicator_coeffs_.size(); ++slot) {
            if (values.seen[slot] == 0 || values.values[slot] == Complex{}) {
                continue;
            }
            const auto& indicator = material_indicator_coeffs_[slot];
            const Complex value = values.values[slot];
            for (std::size_t i = 0; i < coeff_count_; ++i) {
                coeffs[i] += value * indicator[i];
            }
        }
        return coeffs;
    }

private:
    struct SlotValues {
        std::vector<Complex> values;
        std::vector<unsigned char> seen;
    };

    [[nodiscard]] SlotValues slot_values(const std::vector<Complex>& samples) const {
        if (samples.size() != sample_material_indices_.size()) {
            throw std::invalid_argument("indexed 2D coefficient samples have wrong size");
        }
        SlotValues out{
            std::vector<Complex>(material_indicator_coeffs_.size()),
            std::vector<unsigned char>(material_indicator_coeffs_.size(), 0)};
        for (std::size_t i = 0; i < samples.size(); ++i) {
            const std::size_t slot = sample_material_indices_[i];
            if (out.seen[slot] == 0) {
                out.values[slot] = samples[i];
                out.seen[slot] = 1;
            } else if (!complex_dependency_close(out.values[slot], samples[i])) {
                throw std::invalid_argument(
                    "indexed 2D sample values must be constant inside each material slot");
            }
        }
        return out;
    }

    const std::vector<std::size_t>& sample_material_indices_;
    const std::vector<std::vector<Complex>>& material_indicator_coeffs_;
    std::size_t coeff_count_{};
};

std::vector<Tensor3> expand_indexed_tensors(const std::vector<Tensor3>& tensors_by_material,
                                            const std::vector<std::size_t>& indices) {
    if (tensors_by_material.empty()) {
        throw std::invalid_argument("indexed 2D tensor material table must not be empty");
    }
    std::vector<Tensor3> out;
    out.reserve(indices.size());
    for (const std::size_t slot : indices) {
        if (slot >= tensors_by_material.size()) {
            throw std::invalid_argument("indexed 2D tensor sample index is out of range");
        }
        out.push_back(tensors_by_material[slot]);
    }
    return out;
}

template <typename ConvMatrix, typename ConvFromSamples>
TensorFourierMatrices tensor_fourier_matrices_from_samples_2d_impl(
    const std::vector<Tensor3>& eps_samples,
    const std::vector<Tensor3>& mu_samples,
    int sample_count_x,
    int sample_count_y,
    int coeff_count_x,
    int coeff_count_y,
    std::size_t retained_size,
    bool factorize_x,
    bool factorize_y,
    ConvMatrix&& conv_matrix,
    ConvFromSamples&& conv_from_samples) {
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
        const Matrix eps_conv = conv_from_samples(eps_scalar_samples);
        const bool eps_depends_only_on_x =
            scalar_samples_depend_only_on_x(eps_scalar_samples, sample_count_x, sample_count_y);
        const bool eps_depends_only_on_y =
            scalar_samples_depend_only_on_y(eps_scalar_samples, sample_count_x, sample_count_y);
        const bool eps_x_only =
            factorize_x && eps_depends_only_on_x && !eps_depends_only_on_y;
        const bool eps_y_only =
            factorize_y && eps_depends_only_on_y && !eps_depends_only_on_x;
        const bool eps_pol_2d =
            factorize_x && factorize_y && !eps_depends_only_on_x && !eps_depends_only_on_y;
        Matrix inv_eps_conv = eps_conv;
        if (eps_x_only || eps_y_only || eps_pol_2d) {
            inv_eps_conv = conv_from_samples(reciprocal_samples(eps_scalar_samples, "epsilon"));
        }
        TensorFourierMatrices out;
        fill_isotropic_tensor_blocks(out.eps, eps_conv, retained_size);
        if (eps_pol_2d) {
            fill_scalar_pol_2d_blocks(
                out.li_eps_q,
                out.li_eps_q_zz_inverse,
                eps_conv,
                inv_eps_conv,
                eps_scalar_samples,
                sample_count_x,
                sample_count_y,
                coeff_count_x,
                coeff_count_y,
                retained_size,
                conv_matrix);
        } else {
            fill_scalar_li_2d_blocks(
                out.li_eps_q,
                out.li_eps_q_zz_inverse,
                eps_conv,
                inv_eps_conv,
                eps_x_only,
                eps_y_only,
                retained_size);
        }
        if (has_uniform_mu) {
            const Matrix mu_identity = scalar_identity_matrix(mu_uniform, retained_size);
            fill_isotropic_tensor_blocks(out.mu, mu_identity, retained_size);
            fill_isotropic_tensor_blocks(out.li_mu_q, mu_identity, retained_size);
            out.li_mu_q_zz_inverse =
                reciprocal_scalar_identity_matrix(mu_uniform, retained_size, "mu_zz");
        } else {
            const Matrix mu_conv = conv_from_samples(mu_scalar_samples);
            fill_isotropic_tensor_blocks(out.mu, mu_conv, retained_size);
            const bool mu_depends_only_on_x =
                scalar_samples_depend_only_on_x(mu_scalar_samples, sample_count_x, sample_count_y);
            const bool mu_depends_only_on_y =
                scalar_samples_depend_only_on_y(mu_scalar_samples, sample_count_x, sample_count_y);
            const bool mu_x_only =
                factorize_x && mu_depends_only_on_x && !mu_depends_only_on_y;
            const bool mu_y_only =
                factorize_y && mu_depends_only_on_y && !mu_depends_only_on_x;
            const bool mu_pol_2d =
                factorize_x && factorize_y && !mu_depends_only_on_x && !mu_depends_only_on_y;
            Matrix inv_mu_conv = mu_conv;
            if (mu_x_only || mu_y_only || mu_pol_2d) {
                inv_mu_conv = conv_from_samples(reciprocal_samples(mu_scalar_samples, "mu"));
            }
            if (mu_pol_2d) {
                fill_scalar_pol_2d_blocks(
                    out.li_mu_q,
                    out.li_mu_q_zz_inverse,
                    mu_conv,
                    inv_mu_conv,
                    mu_scalar_samples,
                    sample_count_x,
                    sample_count_y,
                    coeff_count_x,
                    coeff_count_y,
                    retained_size,
                    conv_matrix);
            } else {
                fill_scalar_li_2d_blocks(
                    out.li_mu_q,
                    out.li_mu_q_zz_inverse,
                    mu_conv,
                    inv_mu_conv,
                    mu_x_only,
                    mu_y_only,
                    retained_size);
            }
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
            out.eps[r][c] = conv_from_samples(tensor_component_samples(eps_samples, r, c));
            if (!has_uniform_mu) {
                out.mu[r][c] = conv_from_samples(tensor_component_samples(mu_samples, r, c));
            }
        }
    }

    auto eps_conv = [&](Complex (*fn)(const Tensor3&)) {
        return conv_from_samples(tensor_function_samples(eps_samples, fn));
    };
    const bool eps_x_only =
        factorize_x &&
        tensor_samples_depend_only_on_x(eps_samples, sample_count_x, sample_count_y) &&
        !tensor_samples_depend_only_on_y(eps_samples, sample_count_x, sample_count_y);
    const bool eps_y_only =
        factorize_y &&
        tensor_samples_depend_only_on_y(eps_samples, sample_count_x, sample_count_y) &&
        !tensor_samples_depend_only_on_x(eps_samples, sample_count_x, sample_count_y);
    if (eps_x_only) {
        fill_li_eps_q_from_convolution(out, eps_conv);
    } else if (eps_y_only) {
        fill_y_normal_li_eps_q_from_convolution(out, eps_conv);
    } else {
        fill_direct_li_q_from_tensor_blocks(out.li_eps_q, out.li_eps_q_zz_inverse, out.eps);
    }
    if (!has_uniform_mu) {
        auto mu_conv = [&](Complex (*fn)(const Tensor3&)) {
            return conv_from_samples(tensor_function_samples(mu_samples, fn));
        };
        const bool mu_x_only =
            factorize_x &&
            tensor_samples_depend_only_on_x(mu_samples, sample_count_x, sample_count_y) &&
            !tensor_samples_depend_only_on_y(mu_samples, sample_count_x, sample_count_y);
        const bool mu_y_only =
            factorize_y &&
            tensor_samples_depend_only_on_y(mu_samples, sample_count_x, sample_count_y) &&
            !tensor_samples_depend_only_on_x(mu_samples, sample_count_x, sample_count_y);
        if (mu_x_only) {
            fill_li_mu_q_from_convolution(out, mu_conv);
        } else if (mu_y_only) {
            fill_y_normal_li_mu_q_from_convolution(out, mu_conv);
        } else {
            fill_direct_li_q_from_tensor_blocks(out.li_mu_q, out.li_mu_q_zz_inverse, out.mu);
        }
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

struct FftwCoeffMap1D {
    std::vector<std::size_t> fft_indices;
};

struct FftwCoeffMap2D {
    std::vector<std::size_t> fft_indices;
    std::vector<Complex> shifts;
};

struct FftwCoeffMap1DKey {
    int sample_count{};
    int harmonic_count{};

    bool operator<(const FftwCoeffMap1DKey& other) const {
        return std::tie(sample_count, harmonic_count) <
            std::tie(other.sample_count, other.harmonic_count);
    }
};

struct FftwCoeffMap2DKey {
    int sample_count_x{};
    int sample_count_y{};
    int harmonic_count_x{};
    int harmonic_count_y{};

    bool operator<(const FftwCoeffMap2DKey& other) const {
        return std::tie(sample_count_x, sample_count_y, harmonic_count_x, harmonic_count_y) <
            std::tie(
                other.sample_count_x,
                other.sample_count_y,
                other.harmonic_count_x,
                other.harmonic_count_y);
    }
};

std::mutex& fftw_plan_cache_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::mutex& fftw_coeff_map_cache_mutex() {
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

std::map<FftwCoeffMap1DKey, std::shared_ptr<const FftwCoeffMap1D>>&
fftw_coeff_map_1d_cache() {
    static auto* cache =
        new std::map<FftwCoeffMap1DKey, std::shared_ptr<const FftwCoeffMap1D>>();
    return *cache;
}

std::map<FftwCoeffMap2DKey, std::shared_ptr<const FftwCoeffMap2D>>&
fftw_coeff_map_2d_cache() {
    static auto* cache =
        new std::map<FftwCoeffMap2DKey, std::shared_ptr<const FftwCoeffMap2D>>();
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

std::shared_ptr<const FftwCoeffMap1D> make_fftw_coeff_map_1d(int sample_count,
                                                             int harmonic_count) {
    const int M = half_order(harmonic_count);
    auto map = std::make_shared<FftwCoeffMap1D>();
    map->fft_indices.reserve(static_cast<std::size_t>(harmonic_count));
    for (int p = -M; p <= M; ++p) {
        map->fft_indices.push_back(periodic_index(p, sample_count));
    }
    return map;
}

std::shared_ptr<const FftwCoeffMap2D> make_fftw_coeff_map_2d(int sample_count_x,
                                                             int sample_count_y,
                                                             int harmonic_count_x,
                                                             int harmonic_count_y) {
    const int Mx = half_order(harmonic_count_x);
    const int My = half_order(harmonic_count_y);
    const auto total = checked_grid_size(harmonic_count_x, harmonic_count_y, "2D harmonic");
    auto map = std::make_shared<FftwCoeffMap2D>();
    map->fft_indices.resize(total);
    map->shifts.resize(total);
    for (int q = -My; q <= My; ++q) {
        const auto ky = periodic_index(q, sample_count_y);
        for (int p = -Mx; p <= Mx; ++p) {
            const auto kx = periodic_index(p, sample_count_x);
            const auto fft_index = ky * static_cast<std::size_t>(sample_count_x) + kx;
            const Real shift_phase = two_pi * (
                static_cast<Real>(p) *
                    (Real{0.5} - Real{0.5} / static_cast<Real>(sample_count_x)) +
                static_cast<Real>(q) *
                    (Real{0.5} - Real{0.5} / static_cast<Real>(sample_count_y)));
            const std::size_t coeff_index =
                coeff_index_2d(p, q, harmonic_count_x, harmonic_count_y);
            map->fft_indices[coeff_index] = fft_index;
            map->shifts[coeff_index] = Complex{std::cos(shift_phase), std::sin(shift_phase)};
        }
    }
    return map;
}

std::shared_ptr<const FftwCoeffMap1D> cached_fftw_coeff_map_1d(int sample_count,
                                                               int harmonic_count) {
    const FftwCoeffMap1DKey key{sample_count, harmonic_count};
    {
        std::lock_guard<std::mutex> lock(fftw_coeff_map_cache_mutex());
        auto& cache = fftw_coeff_map_1d_cache();
        const auto found = cache.find(key);
        if (found != cache.end()) {
            return found->second;
        }
    }

    auto map = make_fftw_coeff_map_1d(sample_count, harmonic_count);
    std::lock_guard<std::mutex> lock(fftw_coeff_map_cache_mutex());
    auto& cache = fftw_coeff_map_1d_cache();
    const auto found = cache.find(key);
    if (found != cache.end()) {
        return found->second;
    }
    cache.emplace(key, map);
    return map;
}

std::shared_ptr<const FftwCoeffMap2D> cached_fftw_coeff_map_2d(int sample_count_x,
                                                               int sample_count_y,
                                                               int harmonic_count_x,
                                                               int harmonic_count_y) {
    const FftwCoeffMap2DKey key{
        sample_count_x,
        sample_count_y,
        harmonic_count_x,
        harmonic_count_y};
    {
        std::lock_guard<std::mutex> lock(fftw_coeff_map_cache_mutex());
        auto& cache = fftw_coeff_map_2d_cache();
        const auto found = cache.find(key);
        if (found != cache.end()) {
            return found->second;
        }
    }

    auto map = make_fftw_coeff_map_2d(
        sample_count_x,
        sample_count_y,
        harmonic_count_x,
        harmonic_count_y);
    std::lock_guard<std::mutex> lock(fftw_coeff_map_cache_mutex());
    auto& cache = fftw_coeff_map_2d_cache();
    const auto found = cache.find(key);
    if (found != cache.end()) {
        return found->second;
    }
    cache.emplace(key, map);
    return map;
}

std::vector<Complex> fftw_coeffs_from_samples(
    const std::vector<Complex>& samples,
    int sample_count,
    int harmonic_count) {
    half_order(harmonic_count);
    const std::size_t S = static_cast<std::size_t>(sample_count);
    std::vector<Complex> coeffs(static_cast<std::size_t>(harmonic_count));
    FftwBuffer in = make_fftw_buffer(S);
    FftwBuffer out = make_fftw_buffer(S);
    auto* in_data = in.get();
    auto* out_data = out.get();
    for (std::size_t s = 0; s < S; ++s) {
        in_data[s][0] = std::real(samples[s]);
        in_data[s][1] = std::imag(samples[s]);
    }
    cached_fftw_plan(false, sample_count).execute(in_data, out_data);
    const Complex norm{static_cast<Real>(sample_count), 0.0};
    const auto coeff_map = cached_fftw_coeff_map_1d(sample_count, harmonic_count);
    for (std::size_t i = 0; i < coeff_map->fft_indices.size(); ++i) {
        const auto k = coeff_map->fft_indices[i];
        coeffs[i] = Complex{out_data[k][0], out_data[k][1]} / norm;
    }
    return coeffs;
}

std::vector<Complex> fftw_coeffs_from_samples_2d(
    const std::vector<Complex>& samples,
    int sample_count_x,
    int sample_count_y,
    int Nx,
    int Ny) {
    half_order(Nx);
    half_order(Ny);
    const auto S = checked_grid_size(sample_count_x, sample_count_y, "2D FFTW");
    std::vector<Complex> coeffs(checked_grid_size(Nx, Ny, "2D harmonic"));
    FftwBuffer in = make_fftw_buffer(S);
    FftwBuffer out = make_fftw_buffer(S);
    auto* in_data = in.get();
    auto* out_data = out.get();
    for (std::size_t s = 0; s < S; ++s) {
        in_data[s][0] = std::real(samples[s]);
        in_data[s][1] = std::imag(samples[s]);
    }
    cached_fftw_plan(true, sample_count_x, sample_count_y).execute(in_data, out_data);
    const Complex norm{static_cast<Real>(S), 0.0};
    const auto coeff_map = cached_fftw_coeff_map_2d(sample_count_x, sample_count_y, Nx, Ny);
    for (std::size_t i = 0; i < coeff_map->fft_indices.size(); ++i) {
        const auto sample_idx = coeff_map->fft_indices[i];
        coeffs[i] =
            coeff_map->shifts[i] * Complex{out_data[sample_idx][0], out_data[sample_idx][1]} /
            norm;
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
    {
        std::lock_guard<std::mutex> lock(conv_index_cache_mutex());
        auto& cache = rectangular_conv_index_cache();
        const auto found = cache.find(key);
        if (found != cache.end()) {
            return found->second;
        }
    }

    const int coeff_half_x = half_order(coeff_count_x);
    const int coeff_half_y = half_order(coeff_count_y);
    const int retained_half_x = half_order(retained_count_x);
    const int retained_half_y = half_order(retained_count_y);
    const auto total = checked_grid_size(retained_count_x, retained_count_y, "retained harmonic");
    auto map = std::make_shared<std::vector<std::size_t>>(
        checked_square_size(total, "convolution index"),
        missing_conv_index);
    for (int ry = 0; ry < retained_count_y; ++ry) {
        const int rn = ry - retained_half_y;
        for (int rx = 0; rx < retained_count_x; ++rx) {
            const int rm = rx - retained_half_x;
            const auto r = harmonic_index_2d(rx, ry, retained_count_x);
            const auto row_base = r * total;
            for (int cy = 0; cy < retained_count_y; ++cy) {
                const int cn = cy - retained_half_y;
                for (int cx = 0; cx < retained_count_x; ++cx) {
                    const int cm = cx - retained_half_x;
                    const int dp = rm - cm;
                    const int dq = rn - cn;
                    if (std::abs(dp) <= coeff_half_x && std::abs(dq) <= coeff_half_y) {
                        const auto c = harmonic_index_2d(cx, cy, retained_count_x);
                        (*map)[row_base + c] = static_cast<std::size_t>(
                            (dq + coeff_half_y) * coeff_count_x + (dp + coeff_half_x));
                    }
                }
            }
        }
    }

    std::lock_guard<std::mutex> lock(conv_index_cache_mutex());
    auto& cache = rectangular_conv_index_cache();
    const auto found = cache.find(key);
    if (found != cache.end()) {
        return found->second;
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
    {
        std::lock_guard<std::mutex> lock(conv_index_cache_mutex());
        auto& cache = basis_conv_index_cache();
        const auto found = cache.find(key);
        if (found != cache.end()) {
            return found->second;
        }
    }

    const int coeff_half_x = half_order(coeff_count_x);
    const int coeff_half_y = half_order(coeff_count_y);
    const auto total = basis.orders.size();
    auto map = std::make_shared<std::vector<std::size_t>>(
        checked_square_size(total, "convolution index"),
        missing_conv_index);
    for (std::size_t r = 0; r < total; ++r) {
        const auto row_base = r * total;
        for (std::size_t c = 0; c < total; ++c) {
            const int dp = basis.orders[r].m - basis.orders[c].m;
            const int dq = basis.orders[r].n - basis.orders[c].n;
            if (std::abs(dp) <= coeff_half_x && std::abs(dq) <= coeff_half_y) {
                (*map)[row_base + c] = static_cast<std::size_t>(
                    (dq + coeff_half_y) * coeff_count_x + (dp + coeff_half_x));
            }
        }
    }

    std::lock_guard<std::mutex> lock(conv_index_cache_mutex());
    auto& cache = basis_conv_index_cache();
    const auto found = cache.find(key);
    if (found != cache.end()) {
        return found->second;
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
    auto& dst = out.data();
    for (int r = 0; r < N; ++r) {
        const auto row_base = static_cast<std::size_t>(r) * static_cast<std::size_t>(N);
        for (int c = 0; c < N; ++c) {
            const int idx = r - c + Mc;
            if (idx >= 0 && idx < Nc) {
                dst[row_base + static_cast<std::size_t>(c)] =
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
    const auto& indices = *index_map;
    auto& dst = out.data();
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const std::size_t coeff_index = indices[i];
        if (coeff_index != missing_conv_index) {
            dst[i] = coeffs[coeff_index];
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
    const auto& indices = *index_map;
    auto& dst = out.data();
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const std::size_t coeff_index = indices[i];
        if (coeff_index != missing_conv_index) {
            dst[i] = coeffs[coeff_index];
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
        Nx > 1,
        Ny > 1,
        [&](const std::vector<Complex>& coeffs) {
            return conv_matrix_2d(coeffs, coeff_count_x, coeff_count_y, Nx, Ny);
        },
        [&](const std::vector<Complex>& samples) {
            return conv_matrix_2d(
                fourier_coeffs_from_samples_2d(
                    samples,
                    sample_count_x,
                    sample_count_y,
                    coeff_count_x,
                    coeff_count_y),
                coeff_count_x,
                coeff_count_y,
                Nx,
                Ny);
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
        basis.order_x > 0,
        basis.order_y > 0,
        [&](const std::vector<Complex>& coeffs) {
            return conv_matrix_2d(coeffs, coeff_count_x, coeff_count_y, basis);
        },
        [&](const std::vector<Complex>& samples) {
            return conv_matrix_2d(
                fourier_coeffs_from_samples_2d(
                    samples,
                    sample_count_x,
                    sample_count_y,
                    coeff_count_x,
                    coeff_count_y),
                coeff_count_x,
                coeff_count_y,
                basis);
        });
}

TensorFourierMatrices tensor_fourier_matrices_from_indexed_samples_2d(
    const std::vector<Tensor3>& eps_by_material,
    const std::vector<Tensor3>& mu_by_material,
    const std::vector<std::size_t>& sample_material_indices,
    const std::vector<std::vector<Complex>>& material_indicator_coeffs,
    int sample_count_x,
    int sample_count_y,
    int coeff_count_x,
    int coeff_count_y,
    const HarmonicBasis& basis) {
    const auto expected = checked_grid_size(sample_count_x, sample_count_y, "indexed 2D tensor");
    if (sample_material_indices.size() != expected) {
        throw std::invalid_argument(
            "indexed 2D material index size must equal sample_count_x * sample_count_y");
    }
    if (eps_by_material.size() != material_indicator_coeffs.size() ||
        mu_by_material.size() != material_indicator_coeffs.size()) {
        throw std::invalid_argument(
            "indexed 2D material tensor tables must match the indicator slot count");
    }
    const auto coeff_total = checked_grid_size(coeff_count_x, coeff_count_y, "indexed 2D Fourier");
    for (const auto& coeffs : material_indicator_coeffs) {
        if (coeffs.size() != coeff_total) {
            throw std::invalid_argument(
                "indexed 2D material indicators must match the coefficient grid");
        }
    }

    IndexedSampleCoeffBuilder coeff_builder(
        sample_material_indices,
        material_indicator_coeffs);
    return tensor_fourier_matrices_from_samples_2d_impl(
        expand_indexed_tensors(eps_by_material, sample_material_indices),
        expand_indexed_tensors(mu_by_material, sample_material_indices),
        sample_count_x,
        sample_count_y,
        coeff_count_x,
        coeff_count_y,
        basis.size(),
        basis.order_x > 0,
        basis.order_y > 0,
        [&](const std::vector<Complex>& coeffs) {
            return conv_matrix_2d(coeffs, coeff_count_x, coeff_count_y, basis);
        },
        [&](const std::vector<Complex>& samples) {
            return conv_matrix_2d(
                coeff_builder(samples),
                coeff_count_x,
                coeff_count_y,
                basis);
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
