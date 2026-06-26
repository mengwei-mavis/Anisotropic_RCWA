#include "rcwa/layer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "rcwa/geometry.hpp"

namespace rcwa {

namespace {

inline constexpr Real matrix_scalar_check_tol =
#ifdef RCWA_SINGLE_PRECISION
    Real{1e-5f};
#else
    Real{1e-12};
#endif

bool matrix_is_zero(const Matrix& m, Real tol = matrix_scalar_check_tol) {
    for (const auto& v : m.data()) {
        if (std::abs(v) > tol) {
            return false;
        }
    }
    return true;
}

bool matrix_is_scalar_identity(const Matrix& m,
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

Complex scalar_mu_from_tensor_blocks(const TensorFourierMatrices& tensors,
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

Matrix block4(const Matrix& a00, const Matrix& a01, const Matrix& a02, const Matrix& a03,
              const Matrix& a10, const Matrix& a11, const Matrix& a12, const Matrix& a13,
              const Matrix& a20, const Matrix& a21, const Matrix& a22, const Matrix& a23,
              const Matrix& a30, const Matrix& a31, const Matrix& a32, const Matrix& a33) {
    const std::size_t n = a00.rows();
    Matrix out(4 * n, 4 * n);
    out.set_block(0, 0, a00);         out.set_block(0, n, a01);
    out.set_block(0, 2 * n, a02);     out.set_block(0, 3 * n, a03);
    out.set_block(n, 0, a10);         out.set_block(n, n, a11);
    out.set_block(n, 2 * n, a12);     out.set_block(n, 3 * n, a13);
    out.set_block(2 * n, 0, a20);     out.set_block(2 * n, n, a21);
    out.set_block(2 * n, 2 * n, a22); out.set_block(2 * n, 3 * n, a23);
    out.set_block(3 * n, 0, a30);     out.set_block(3 * n, n, a31);
    out.set_block(3 * n, 2 * n, a32); out.set_block(3 * n, 3 * n, a33);
    return out;
}

Matrix block2(const Matrix& a00, const Matrix& a01, const Matrix& a10, const Matrix& a11) {
    const std::size_t n = a00.rows();
    Matrix out(2 * n, 2 * n);
    out.set_block(0, 0, a00);
    out.set_block(0, n, a01);
    out.set_block(n, 0, a10);
    out.set_block(n, n, a11);
    return out;
}

Matrix left_scale_rows(const std::vector<Complex>& diag, const Matrix& m) {
    if (diag.size() != m.rows()) {
        throw std::invalid_argument("left diagonal scale size must match matrix rows");
    }
    Matrix out(m.rows(), m.cols());
    const auto& src = m.data();
    auto& dst = out.data();
    const std::size_t cols = m.cols();
    for (std::size_t r = 0; r < m.rows(); ++r) {
        const Complex scale = diag[r];
        const std::size_t base = r * cols;
        for (std::size_t c = 0; c < cols; ++c) {
            dst[base + c] = scale * src[base + c];
        }
    }
    return out;
}

Matrix right_scale_columns(const Matrix& m, const std::vector<Complex>& diag) {
    if (diag.size() != m.cols()) {
        throw std::invalid_argument("right diagonal scale size must match matrix columns");
    }
    Matrix out(m.rows(), m.cols());
    const auto& src = m.data();
    auto& dst = out.data();
    const std::size_t cols = m.cols();
    for (std::size_t r = 0; r < m.rows(); ++r) {
        const std::size_t base = r * cols;
        for (std::size_t c = 0; c < cols; ++c) {
            dst[base + c] = src[base + c] * diag[c];
        }
    }
    return out;
}

void require_diagonal_product_size(const std::vector<Complex>& a,
                                   const std::vector<Complex>& b,
                                   const char* op) {
    if (a.size() != b.size()) {
        throw std::invalid_argument(std::string(op) + " diagonal product sizes must match");
    }
}

void require_square_size(const Matrix& m, std::size_t n, const char* op) {
    if (m.rows() != n || m.cols() != n) {
        throw std::invalid_argument(std::string(op) + " matrix size must match diagonal size");
    }
}

void add_diagonal_product_in_place(Matrix& m,
                                   const std::vector<Complex>& a,
                                   const std::vector<Complex>& b,
                                   Complex scale = {1.0, 0.0}) {
    require_diagonal_product_size(a, b, "matrix diagonal update");
    require_square_size(m, a.size(), "matrix diagonal update");
    const std::size_t n = a.size();
    for (std::size_t i = 0; i < a.size(); ++i) {
        m.data()[i * n + i] += scale * a[i] * b[i];
    }
}

void subtract_diagonal_product_in_place(Matrix& m,
                                        const std::vector<Complex>& a,
                                        const std::vector<Complex>& b,
                                        Complex scale = {1.0, 0.0}) {
    add_diagonal_product_in_place(m, a, b, -scale);
}

Matrix diagonal_product_matrix(const std::vector<Complex>& a,
                               const std::vector<Complex>& b,
                               Complex scale = {1.0, 0.0}) {
    require_diagonal_product_size(a, b, "diagonal matrix");
    const std::size_t n = a.size();
    Matrix out(n, n);
    for (std::size_t i = 0; i < n; ++i) {
        out.data()[i * n + i] = scale * a[i] * b[i];
    }
    return out;
}

Matrix diagonal_product_minus_matrix(const std::vector<Complex>& a,
                                     const std::vector<Complex>& b,
                                     const Matrix& m,
                                     Complex scale = {1.0, 0.0}) {
    require_diagonal_product_size(a, b, "diagonal-minus-matrix");
    require_square_size(m, a.size(), "diagonal-minus-matrix");
    Matrix out(m.rows(), m.cols());
    const auto& src = m.data();
    auto& dst = out.data();
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = -src[i];
    }
    const std::size_t n = a.size();
    for (std::size_t i = 0; i < n; ++i) {
        dst[i * n + i] += scale * a[i] * b[i];
    }
    return out;
}

Matrix matrix_minus_diagonal_product(const Matrix& m,
                                     const std::vector<Complex>& a,
                                     const std::vector<Complex>& b,
                                     Complex scale = {1.0, 0.0}) {
    Matrix out = m;
    subtract_diagonal_product_in_place(out, a, b, scale);
    return out;
}

Matrix select_columns(const Matrix& m, const std::vector<std::size_t>& cols) {
    Matrix out(m.rows(), cols.size());
    const auto& src = m.data();
    auto& dst = out.data();
    const std::size_t src_cols = m.cols();
    const std::size_t dst_cols = out.cols();
    for (std::size_t c = 0; c < cols.size(); ++c) {
        const std::size_t source_col = cols[c];
        if (source_col >= src_cols) {
            throw std::invalid_argument("selected matrix column is outside source bounds");
        }
        for (std::size_t r = 0; r < m.rows(); ++r) {
            dst[r * dst_cols + c] = src[r * src_cols + source_col];
        }
    }
    return out;
}

std::vector<Complex> select_values(const std::vector<Complex>& values,
                                   const std::vector<std::size_t>& idx) {
    std::vector<Complex> out;
    out.reserve(idx.size());
    for (const auto i : idx) {
        if (i >= values.size()) {
            throw std::invalid_argument("selected value index is outside source bounds");
        }
        out.push_back(values[i]);
    }
    return out;
}

void normalize_columns(Matrix& m) {
    auto& data = m.data();
    const std::size_t cols = m.cols();
    for (std::size_t c = 0; c < m.cols(); ++c) {
        Real norm = 0.0;
        for (std::size_t r = 0; r < m.rows(); ++r) {
            norm += std::norm(data[r * cols + c]);
        }
        norm = std::sqrt(norm);
        if (norm > 1e-300) {
            for (std::size_t r = 0; r < m.rows(); ++r) {
                data[r * cols + c] /= norm;
            }
        }
    }
}

Real state_flux_z_unchecked(const Matrix& W, std::size_t c) {
    const std::size_t N = W.rows() / 4;
    const std::size_t cols = W.cols();
    const auto& data = W.data();
    Complex flux{};
    for (std::size_t i = 0; i < N; ++i) {
        const Complex Ex = data[i * cols + c];
        const Complex Ey = data[(N + i) * cols + c];
        const Complex Hx = data[(2 * N + i) * cols + c];
        const Complex Hy = data[(3 * N + i) * cols + c];
        flux += Ex * std::conj(Hy) - Ey * std::conj(Hx);
    }
    return std::real(flux);
}

void normalize_state_flux(Matrix& W) {
    auto& data = W.data();
    const std::size_t cols = W.cols();
    for (std::size_t c = 0; c < W.cols(); ++c) {
        const Real f = std::abs(state_flux_z_unchecked(W, c));
        if (f > 1e-300) {
            const Real s = std::sqrt(f);
            for (std::size_t r = 0; r < W.rows(); ++r) {
                data[r * cols + c] /= s;
            }
        }
    }
}

std::vector<std::size_t> flux_mode_order(const std::vector<Complex>& values,
                                         const Matrix& W,
                                         std::size_t half) {
    if (W.rows() % 4 != 0 || W.cols() < values.size()) {
        throw std::invalid_argument("mode partition expects a 4N state matrix with enough columns");
    }
    std::vector<std::size_t> idx(values.size());
    std::vector<Real> flux(values.size());
    for (std::size_t i = 0; i < idx.size(); ++i) {
        idx[i] = i;
        flux[i] = state_flux_z_unchecked(W, i);
    }
    std::stable_sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) {
        auto score = [&](std::size_t i) {
            const Real im = std::imag(values[i]);
            if (std::abs(im) > 1e-10) {
                return im;
            }
            return flux[i];
        };
        const Real sa = score(a);
        const Real sb = score(b);
        if (std::abs(sa - sb) > 1e-12) {
            return sa > sb;
        }
        return std::real(values[a]) > std::real(values[b]);
    });
    if (idx.size() != 2 * half) {
        throw std::runtime_error("mode partition expected exactly 2*half eigenvalues");
    }
    return idx;
}

Complex gamma_branch(Complex gamma_sq) {
    Complex g = std::sqrt(gamma_sq);
    if (std::imag(g) < -1e-14 ||
        (std::abs(std::imag(g)) <= 1e-14 && std::real(g) < 0.0)) {
        g = -g;
    }
    return g;
}

std::vector<Complex> make_propagation_phases(const std::vector<Complex>& gamma,
                                             std::size_t forward_count,
                                             Real thickness_um,
                                             Real wavelength_um) {
    if (forward_count > gamma.size()) {
        throw std::invalid_argument("propagation phase forward block exceeds gamma storage");
    }
    const Real k0d = two_pi * thickness_um / wavelength_um;
    std::vector<Complex> phase(gamma.size());
    for (std::size_t i = 0; i < gamma.size(); ++i) {
        const bool down = i < forward_count;
        phase[i] = bounded_exp(iu * (down ? gamma[i] : -gamma[i]) * k0d);
    }
    return phase;
}

bool matrices_close(const Matrix& a, const Matrix& b, Real tol = matrix_scalar_check_tol) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) {
        return false;
    }
    const Real scale = std::max({Real{1.0}, max_abs(a), max_abs(b)});
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::abs(a.data()[i] - b.data()[i]) > tol * scale) {
            return false;
        }
    }
    return true;
}

bool tensor_epsilon_blocks_are_scalar_material(const TensorFourierMatrices& tensors) {
    if (tensors.eps[0][0].empty()) {
        return false;
    }
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            if (r == c) {
                if (!matrices_close(tensors.eps[r][c], tensors.eps[0][0])) {
                    return false;
                }
            } else if (!matrix_is_zero(tensors.eps[r][c])) {
                return false;
            }
        }
    }
    return true;
}

bool tensor_mu_blocks_are_common_scalar_identity(const TensorFourierMatrices& tensors,
                                                Complex* common_mu = nullptr) {
    Complex mu_x{};
    Complex mu_y{};
    Complex mu_z{};
    if (!matrix_is_scalar_identity(tensors.mu[0][0], &mu_x) ||
        !matrix_is_scalar_identity(tensors.mu[1][1], &mu_y) ||
        !matrix_is_scalar_identity(tensors.mu[2][2], &mu_z)) {
        return false;
    }
    if (std::abs(mu_x - mu_y) > matrix_scalar_check_tol ||
        std::abs(mu_x - mu_z) > matrix_scalar_check_tol) {
        return false;
    }
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            if (r != c && !matrix_is_zero(tensors.mu[r][c])) {
                return false;
            }
        }
    }
    if (common_mu != nullptr) {
        *common_mu = mu_x;
    }
    return true;
}

bool matrix_has_shape(const Matrix& m, std::size_t N) {
    return m.rows() == N && m.cols() == N;
}

bool tensor_q_blocks_complete(const std::array<std::array<Matrix, 3>, 3>& blocks,
                              std::size_t N) {
    for (const auto& row : blocks) {
        for (const auto& block : row) {
            if (!matrix_has_shape(block, N)) {
                return false;
            }
        }
    }
    return true;
}

bool inverse_block_needs_completion(const Matrix& m, std::size_t N) {
    return !m.empty() && !matrix_has_shape(m, N);
}

std::optional<TensorFourierMatrices> completed_factorization_if_needed(
    const TensorFourierMatrices& tensors,
    std::size_t N) {
    const bool eps_q_complete = tensor_q_blocks_complete(tensors.li_eps_q, N);
    const bool mu_q_complete = tensor_q_blocks_complete(tensors.li_mu_q, N);
    const bool eps_inv_bad = inverse_block_needs_completion(tensors.li_eps_q_zz_inverse, N);
    const bool mu_inv_bad = inverse_block_needs_completion(tensors.li_mu_q_zz_inverse, N);
    if (eps_q_complete && mu_q_complete && !eps_inv_bad && !mu_inv_bad) {
        return std::nullopt;
    }

    TensorFourierMatrices out = tensors;
    if (!eps_q_complete) {
        out.li_eps_q = out.eps;
    }
    if (!mu_q_complete) {
        out.li_mu_q = out.mu;
    }
    if (out.li_eps_q_zz_inverse.empty() || eps_inv_bad) {
        out.li_eps_q_zz_inverse = inverse(out.li_eps_q[2][2]);
    }
    if (out.li_mu_q_zz_inverse.empty() || mu_inv_bad) {
        out.li_mu_q_zz_inverse = inverse(out.li_mu_q[2][2]);
    }
    return out;
}

void validate_tensor_block_size(const TensorFourierMatrices& tensors, std::size_t N) {
    const auto validate = [&](const Matrix& m, const char* name) {
        if (m.rows() != N || m.cols() != N) {
            throw std::invalid_argument(
                std::string(name) + " tensor Fourier block size must match harmonic count");
        }
    };
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            validate(tensors.eps[r][c], "epsilon");
            validate(tensors.mu[r][c], "mu");
            validate(tensors.li_eps_q[r][c], "Li epsilon");
            validate(tensors.li_mu_q[r][c], "Li mu");
        }
    }
}

bool diagonal_epsilon_blocks_support_reduced_modes(const TensorFourierMatrices& tensors) {
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            if (r != c && !matrix_is_zero(tensors.li_eps_q[r][c])) {
                return false;
            }
        }
    }
    return true;
}

bool in_plane_epsilon_blocks_support_reduced_modes(const TensorFourierMatrices& tensors) {
    return matrix_is_zero(tensors.li_eps_q[0][2]) &&
           matrix_is_zero(tensors.li_eps_q[1][2]) &&
           matrix_is_zero(tensors.li_eps_q[2][0]) &&
           matrix_is_zero(tensors.li_eps_q[2][1]);
}

bool tensor_metadata_valid_for(const TensorFourierMatrices& tensors, std::size_t N) {
    return tensors.metadata.valid && tensors.metadata.harmonic_count == N;
}

Complex periodic_scalar_mu_from_tensor_blocks(const TensorFourierMatrices& tensors,
                                              std::size_t harmonic_count) {
    if (tensor_metadata_valid_for(tensors, harmonic_count) &&
        tensors.metadata.factorization_complete &&
        tensors.metadata.common_scalar_mu_identity) {
        return tensors.metadata.common_scalar_mu;
    }
    return scalar_mu_from_tensor_blocks(
        tensors,
        "reduced periodic RCWA route requires scalar permeability",
        "reduced periodic RCWA route requires one scalar permeability value",
        "reduced periodic RCWA route requires diagonal scalar permeability");
}

LayerModes make_modes_from_reduced_eigensystem(Matrix electric_modes,
                                               Matrix magnetic_numerator,
                                               std::vector<Complex> gamma_sq,
                                               Real thickness_um,
                                               Real wavelength_um) {
    const std::size_t mode_count = electric_modes.rows();
    if (mode_count == 0 || mode_count % 2 != 0 ||
        electric_modes.cols() != mode_count ||
        magnetic_numerator.rows() != mode_count ||
        magnetic_numerator.cols() != mode_count ||
        gamma_sq.size() != mode_count) {
        throw std::invalid_argument("reduced periodic eigensystem has inconsistent dimensions");
    }
    const std::size_t N = mode_count / 2;
    Matrix W(4 * N, 4 * N);
    std::vector<Complex> gamma(4 * N);

    for (std::size_t mode = 0; mode < mode_count; ++mode) {
        const Complex g = gamma_branch(gamma_sq[mode]);
        if (std::abs(g) < Real{1e-12} ||
            !std::isfinite(std::real(g)) ||
            !std::isfinite(std::imag(g))) {
            throw std::runtime_error("reduced periodic mode solve encountered a singular mode");
        }
        const std::size_t up_col = mode_count + mode;
        gamma[mode] = g;
        gamma[up_col] = -g;

        for (std::size_t h = 0; h < N; ++h) {
            const Complex ex = electric_modes(h, mode);
            const Complex ey = electric_modes(N + h, mode);
            const Complex hx = magnetic_numerator(h, mode) / g;
            const Complex hy = magnetic_numerator(N + h, mode) / g;

            W(h, mode) = ex;
            W(N + h, mode) = ey;
            W(2 * N + h, mode) = hx;
            W(3 * N + h, mode) = hy;

            W(h, up_col) = ex;
            W(N + h, up_col) = ey;
            W(2 * N + h, up_col) = -hx;
            W(3 * N + h, up_col) = -hy;
        }
    }

    normalize_state_flux(W);

    std::vector<Complex> phase =
        make_propagation_phases(gamma, mode_count, thickness_um, wavelength_um);

    return {
        std::move(W),
        std::move(phase),
        std::move(gamma),
        LayerComputationKind::PatternedRcwa,
        false,
    };
}

std::optional<LayerModes> compute_periodic_modes_reduced(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Complex mu_r,
    Real thickness_um,
    Real wavelength_um) {
    if (!diagonal_epsilon_blocks_support_reduced_modes(tensors)) {
        return std::nullopt;
    }

    const Complex inv_mu = Complex{1.0, 0.0} / mu_r;
    const auto kx = diagonal_entries(Kx);
    const auto ky = diagonal_entries(Ky);

    const Matrix& E11 = tensors.li_eps_q[0][0];
    const Matrix& E22 = tensors.li_eps_q[1][1];
    const Matrix& E33 = tensors.li_eps_q[2][2];

    Matrix computed_invE33;
    const Matrix* invE33 = &tensors.li_eps_q_zz_inverse;
    if (invE33->empty()) {
        computed_invE33 = inverse(E33);
        invE33 = &computed_invE33;
    }
    const Matrix kxInvE33 = left_scale_rows(kx, *invE33);
    const Matrix kyInvE33 = left_scale_rows(ky, *invE33);

    const Matrix C00 = diagonal_product_matrix(kx, ky, -inv_mu);
    const Matrix C01 = diagonal_product_minus_matrix(kx, kx, E22, inv_mu);
    const Matrix C10 = matrix_minus_diagonal_product(E11, ky, ky, inv_mu);
    const Matrix C11 = diagonal_product_matrix(ky, kx, inv_mu);
    const Matrix C = block2(C00, C01, C10, C11);

    const Matrix kxE11 = left_scale_rows(kx, E11);
    const Matrix kyE22 = left_scale_rows(ky, E22);
    Matrix R00 = mu_r * E11 - kxInvE33 * kxE11;
    subtract_diagonal_product_in_place(R00, ky, ky);
    Matrix R01 = -(kxInvE33 * kyE22);
    add_diagonal_product_in_place(R01, kx, ky);
    Matrix R10 = -(kyInvE33 * kxE11);
    add_diagonal_product_in_place(R10, kx, ky);
    Matrix R11 = mu_r * E22 - kyInvE33 * kyE22;
    subtract_diagonal_product_in_place(R11, kx, kx);
    const Matrix reduced_operator = block2(R00, R01, R10, R11);

    Eigensystem er = eig(reduced_operator);
    normalize_columns(er.vectors);
    Matrix magnetic_numerator = C * er.vectors;
    return make_modes_from_reduced_eigensystem(
        std::move(er.vectors),
        std::move(magnetic_numerator),
        std::move(er.values),
        thickness_um,
        wavelength_um);
}

std::optional<LayerModes> compute_periodic_modes_in_plane_reduced(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Complex mu_r,
    Real thickness_um,
    Real wavelength_um) {
    if (!in_plane_epsilon_blocks_support_reduced_modes(tensors)) {
        return std::nullopt;
    }

    const std::size_t N = Kx.rows();
    const Complex inv_mu = Complex{1.0, 0.0} / mu_r;
    const auto kx = diagonal_entries(Kx);
    const auto ky = diagonal_entries(Ky);

    const Matrix& E11 = tensors.li_eps_q[0][0];
    const Matrix& E12 = tensors.li_eps_q[0][1];
    const Matrix& E21 = tensors.li_eps_q[1][0];
    const Matrix& E22 = tensors.li_eps_q[1][1];
    const Matrix& E33 = tensors.li_eps_q[2][2];

    Matrix computed_invE33;
    const Matrix* invE33 = &tensors.li_eps_q_zz_inverse;
    if (invE33->empty()) {
        computed_invE33 = inverse(E33);
        invE33 = &computed_invE33;
    }

    const Matrix kxInvE33 = left_scale_rows(kx, *invE33);
    const Matrix kyInvE33 = left_scale_rows(ky, *invE33);
    const Matrix mu_identity = mu_r * Matrix::identity(N);

    // In-plane tensor epsilon with scalar mu has the block form
    // gamma * E_t = Q * H_t, gamma * H_t = C * E_t.  Solving
    // (Q*C)E_t = gamma^2 E_t avoids the full 4N first-order eigenproblem.
    const Matrix Q = block2(
        right_scale_columns(kxInvE33, ky),
        mu_identity - right_scale_columns(kxInvE33, kx),
        right_scale_columns(kyInvE33, ky) - mu_identity,
        -right_scale_columns(kyInvE33, kx));
    const Matrix C = block2(
        diagonal_product_matrix(kx, ky, -inv_mu) - E21,
        diagonal_product_matrix(kx, kx, inv_mu) - E22,
        E11 - diagonal_product_matrix(ky, ky, inv_mu),
        diagonal_product_matrix(ky, kx, inv_mu) + E12);

    Eigensystem er = eig(Q * C);
    normalize_columns(er.vectors);
    Matrix magnetic_numerator = C * er.vectors;
    return make_modes_from_reduced_eigensystem(
        std::move(er.vectors),
        std::move(magnetic_numerator),
        std::move(er.values),
        thickness_um,
        wavelength_um);
}

LayerModes modes_from_state_matrix(const Matrix& A,
                                   Real thickness_um,
                                   Real wavelength_um) {
    const std::size_t total = A.rows();
    if (total % 4 != 0 || A.cols() != total) {
        throw std::invalid_argument("layer matrix must be 4N x 4N");
    }
    const std::size_t N = total / 4;
    const std::size_t mode_count = 2 * N;

    Eigensystem er = eig(A);
    normalize_columns(er.vectors);
    auto order = flux_mode_order(er.values, er.vectors, mode_count);
    Matrix W = select_columns(er.vectors, order);
    std::vector<Complex> gamma = select_values(er.values, order);
    normalize_state_flux(W);

    std::vector<Complex> phase =
        make_propagation_phases(gamma, mode_count, thickness_um, wavelength_um);

    return {
        std::move(W),
        std::move(phase),
        std::move(gamma),
        LayerComputationKind::PatternedRcwa,
        false,
    };
}

Matrix anisotropic_order_matrix(const Tensor3& eps,
                                const Tensor3& mu,
                                Complex kx,
                                Complex ky) {
    if (std::abs(eps(2, 2)) < 1e-30 || std::abs(mu(2, 2)) < 1e-30) {
        throw std::runtime_error(
            "uniform anisotropic layer has singular epsilon_zz or mu_zz");
    }
    const Complex invE33 = Complex{1.0, 0.0} / eps(2, 2);
    const Complex invM33 = Complex{1.0, 0.0} / mu(2, 2);

    Matrix A(4, 4);
    A(0, 0) = -kx * invE33 * eps(2, 0) - mu(1, 2) * invM33 * ky;
    A(0, 1) = -kx * invE33 * eps(2, 1) + mu(1, 2) * invM33 * kx;
    A(0, 2) = kx * invE33 * ky + mu(1, 0) - mu(1, 2) * invM33 * mu(2, 0);
    A(0, 3) = -kx * invE33 * kx + mu(1, 1) - mu(1, 2) * invM33 * mu(2, 1);

    A(1, 0) = -ky * invE33 * eps(2, 0) + mu(0, 2) * invM33 * ky;
    A(1, 1) = -ky * invE33 * eps(2, 1) - mu(0, 2) * invM33 * kx;
    A(1, 2) = ky * invE33 * ky - mu(0, 0) + mu(0, 2) * invM33 * mu(2, 0);
    A(1, 3) = -ky * invE33 * kx - mu(0, 1) + mu(0, 2) * invM33 * mu(2, 1);

    A(2, 0) = -kx * invM33 * ky - eps(1, 0) + eps(1, 2) * invE33 * eps(2, 0);
    A(2, 1) = kx * invM33 * kx - eps(1, 1) + eps(1, 2) * invE33 * eps(2, 1);
    A(2, 2) = -kx * invM33 * mu(2, 0) - eps(1, 2) * invE33 * ky;
    A(2, 3) = -kx * invM33 * mu(2, 1) + eps(1, 2) * invE33 * kx;

    A(3, 0) = -ky * invM33 * ky + eps(0, 0) - eps(0, 2) * invE33 * eps(2, 0);
    A(3, 1) = ky * invM33 * kx + eps(0, 1) - eps(0, 2) * invE33 * eps(2, 1);
    A(3, 2) = -ky * invM33 * mu(2, 0) + eps(0, 2) * invE33 * ky;
    A(3, 3) = -ky * invM33 * mu(2, 1) - eps(0, 2) * invE33 * kx;
    return A;
}

void set_order_mode(Matrix& W,
                    std::vector<Complex>& gamma,
                    std::size_t harmonic,
                    std::size_t harmonic_count,
                    std::size_t global_col,
                    const Matrix& local_vectors,
                    std::size_t local_col,
                    Complex local_gamma) {
    const Real f = std::abs(state_flux_z(local_vectors, local_col));
    const Real scale = f > 1e-300 ? std::sqrt(f) : 1.0;
    auto& dst = W.data();
    const auto& src = local_vectors.data();
    const std::size_t cols = W.cols();
    const std::size_t local_cols = local_vectors.cols();
    dst[harmonic * cols + global_col] = src[local_col] / scale;
    dst[(harmonic_count + harmonic) * cols + global_col] =
        src[local_cols + local_col] / scale;
    dst[(2 * harmonic_count + harmonic) * cols + global_col] =
        src[2 * local_cols + local_col] / scale;
    dst[(3 * harmonic_count + harmonic) * cols + global_col] =
        src[3 * local_cols + local_col] / scale;
    gamma[global_col] = local_gamma;
}

LayerModes anisotropic_uniform_modes(const Tensor3& eps,
                                     const Tensor3& mu,
                                     const Matrix& Kx,
                                     const Matrix& Ky,
                                     Real thickness_um,
                                     Real wavelength_um) {
    const std::size_t N = Kx.rows();
    const std::size_t mode_count = 2 * N;
    Matrix W(4 * N, 4 * N);
    std::vector<Complex> gamma(4 * N);
    const auto kx = diagonal_entries(Kx);
    const auto ky = diagonal_entries(Ky);

    for (std::size_t h = 0; h < N; ++h) {
        Eigensystem er = eig(anisotropic_order_matrix(eps, mu, kx[h], ky[h]));
        normalize_columns(er.vectors);
        const auto order = flux_mode_order(er.values, er.vectors, 2);
        set_order_mode(W, gamma, h, N, h, er.vectors, order[0], er.values[order[0]]);
        set_order_mode(W, gamma, h, N, N + h, er.vectors, order[1], er.values[order[1]]);
        set_order_mode(
            W, gamma, h, N, mode_count + h, er.vectors, order[2], er.values[order[2]]);
        set_order_mode(
            W, gamma, h, N, mode_count + N + h, er.vectors, order[3], er.values[order[3]]);
    }

    std::vector<Complex> phase =
        make_propagation_phases(gamma, mode_count, thickness_um, wavelength_um);
    return {
        std::move(W),
        std::move(phase),
        std::move(gamma),
        LayerComputationKind::UniformTransfer,
        false,
    };
}

LayerModes isotropic_uniform_modes(Complex eps_r,
                                   Complex mu_r,
                                   const Matrix& Kx,
                                   const Matrix& Ky,
                                   Real thickness_um,
                                   Real wavelength_um) {
    const std::size_t N = Kx.rows();
    Matrix W(4 * N, 4 * N);
    const auto kx = diagonal_entries(Kx);
    const auto ky = diagonal_entries(Ky);
    std::vector<Complex> gamma(4 * N);

    auto fill_state = [&](std::size_t col, std::size_t i, Complex gz, bool te) {
        const Complex ax = kx[i];
        const Complex ay = ky[i];
        const Real rho = std::sqrt(std::norm(ax) + std::norm(ay));
        Complex Ex{}, Ey{}, Hx{}, Hy{};
        if (te) {
            if (rho < 1e-14) {
                Ey = {1.0, 0.0};
            } else {
                Ex = -ay / rho;
                Ey = ax / rho;
            }
            const Complex Ez = std::abs(gz) < Real{1e-14}
                ? Complex{}
                : -(ax * Ex + ay * Ey) / gz;
            Hx = (ay * Ez - gz * Ey) / mu_r;
            Hy = (gz * Ex - ax * Ez) / mu_r;
        } else {
            if (rho < 1e-14) {
                Hy = {1.0, 0.0};
            } else {
                Hx = -ay / rho;
                Hy = ax / rho;
            }
            const Complex Hz = std::abs(gz) < Real{1e-14}
                ? Complex{}
                : -(ax * Hx + ay * Hy) / gz;
            Ex = (gz * Hy - ay * Hz) / eps_r;
            Ey = (ax * Hz - gz * Hx) / eps_r;
        }
        W(i, col) = Ex;
        W(N + i, col) = Ey;
        W(2 * N + i, col) = Hx;
        W(3 * N + i, col) = Hy;
        gamma[col] = gz;
    };

    for (std::size_t i = 0; i < N; ++i) {
        const Complex gamma2 = eps_r * mu_r - kx[i] * kx[i] - ky[i] * ky[i];
        const Complex gz = gamma_branch(gamma2);
        fill_state(i, i, gz, true);
        fill_state(N + i, i, gz, false);
        fill_state(2 * N + i, i, -gz, true);
        fill_state(3 * N + i, i, -gz, false);
    }

    normalize_state_flux(W);

    std::vector<Complex> phase =
        make_propagation_phases(gamma, 2 * N, thickness_um, wavelength_um);
    return {
        std::move(W),
        std::move(phase),
        std::move(gamma),
        LayerComputationKind::UniformTransfer,
        true,
    };
}

} // namespace

void annotate_tensor_fourier_metadata(TensorFourierMatrices& tensors,
                                      std::size_t harmonic_count) {
    tensors.metadata.valid = true;
    tensors.metadata.harmonic_count = harmonic_count;
    tensors.metadata.factorization_complete =
        tensor_q_blocks_complete(tensors.li_eps_q, harmonic_count) &&
        tensor_q_blocks_complete(tensors.li_mu_q, harmonic_count) &&
        !inverse_block_needs_completion(tensors.li_eps_q_zz_inverse, harmonic_count) &&
        !inverse_block_needs_completion(tensors.li_mu_q_zz_inverse, harmonic_count);
    tensors.metadata.scalar_epsilon_blocks =
        tensor_epsilon_blocks_are_scalar_material(tensors);
    Complex common_mu{};
    tensors.metadata.common_scalar_mu_identity =
        tensor_mu_blocks_are_common_scalar_identity(tensors, &common_mu);
    tensors.metadata.common_scalar_mu = common_mu;
    tensors.metadata.diagonal_epsilon_blocks =
        diagonal_epsilon_blocks_support_reduced_modes(tensors);
}

const std::vector<Complex>& propagation_phase(const LayerModes& modes) {
    if (!modes.phase.empty()) {
        return modes.phase;
    }
    throw std::invalid_argument("layer modes do not contain propagation phase storage");
}

Real state_flux_z(const Matrix& W, std::size_t c) {
    if (W.rows() % 4 != 0 || c >= W.cols()) {
        throw std::invalid_argument("flux calculation expects a 4N state matrix and valid column");
    }
    return state_flux_z_unchecked(W, c);
}

Real propagating_flux_weight(const LayerModes& modes, std::size_t column) {
    const Real flux = std::abs(state_flux_z(modes.W, column));
    return flux > Real{1e-10} ? flux : Real{0.0};
}

Matrix propagation_matrix_block(const LayerModes& modes, std::size_t offset, std::size_t count) {
    const auto& phase = propagation_phase(modes);
    if (offset + count > phase.size()) {
        throw std::invalid_argument("propagation phase block is outside layer mode storage");
    }
    Matrix out(count, count);
    auto& data = out.data();
    for (std::size_t i = 0; i < count; ++i) {
        data[i * count + i] = phase[offset + i];
    }
    return out;
}

LayerModes compute_uniform_modes(
    const Tensor3& eps,
    const Tensor3& mu,
    const Matrix& Kx,
    const Matrix& Ky,
    Real thickness_um,
    Real wavelength_um) {
    if (Kx.rows() != Kx.cols() || Ky.rows() != Ky.cols() || Kx.rows() != Ky.rows()) {
        throw std::invalid_argument("Kx and Ky must be square matrices with equal size");
    }

    Complex eps_scalar{};
    Complex mu_scalar{};
    if (tensor_is_scalar(eps, &eps_scalar) && tensor_is_scalar(mu, &mu_scalar)) {
        return isotropic_uniform_modes(
            eps_scalar, mu_scalar, Kx, Ky, thickness_um, wavelength_um);
    }

    return anisotropic_uniform_modes(eps, mu, Kx, Ky, thickness_um, wavelength_um);
}

static LayerModes compute_isotropic_periodic_modes_impl(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Real thickness_um,
    Real wavelength_um);

static LayerModes compute_anisotropic_tensor_periodic_modes_impl(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Real thickness_um,
    Real wavelength_um);

LayerModes compute_periodic_modes(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Real thickness_um,
    Real wavelength_um) {
    const std::size_t N = Kx.rows();
    std::optional<TensorFourierMatrices> completed;
    if (!tensor_metadata_valid_for(tensors, N) ||
        !tensors.metadata.factorization_complete) {
        completed = completed_factorization_if_needed(tensors, N);
    }
    const TensorFourierMatrices& effective = completed ? *completed : tensors;
    const bool use_metadata = !completed &&
        tensor_metadata_valid_for(effective, N) &&
        effective.metadata.factorization_complete;
    const bool scalar_epsilon = use_metadata
        ? effective.metadata.scalar_epsilon_blocks
        : tensor_epsilon_blocks_are_scalar_material(effective);
    const bool common_scalar_mu = use_metadata
        ? effective.metadata.common_scalar_mu_identity
        : tensor_mu_blocks_are_common_scalar_identity(effective);
    const bool diagonal_epsilon = use_metadata
        ? effective.metadata.diagonal_epsilon_blocks
        : diagonal_epsilon_blocks_support_reduced_modes(effective);
    if (scalar_epsilon && common_scalar_mu && diagonal_epsilon) {
        return compute_isotropic_periodic_modes_impl(
            effective, Kx, Ky, thickness_um, wavelength_um);
    }
    if (common_scalar_mu) {
        const Complex mu_r = periodic_scalar_mu_from_tensor_blocks(effective, N);
        if (auto reduced = compute_periodic_modes_in_plane_reduced(
                effective, Kx, Ky, mu_r, thickness_um, wavelength_um)) {
            return std::move(*reduced);
        }
    }
    return compute_anisotropic_tensor_periodic_modes_impl(
        effective, Kx, Ky, thickness_um, wavelength_um);
}

static LayerModes compute_isotropic_periodic_modes_impl(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Real thickness_um,
    Real wavelength_um) {
    const std::size_t N = Kx.rows();
    if (Kx.cols() != N || Ky.rows() != N || Ky.cols() != N) {
        throw std::invalid_argument("Kx and Ky must be square matrices with equal size");
    }
    validate_tensor_block_size(tensors, N);
    if (!tensor_metadata_valid_for(tensors, N) &&
        !tensor_epsilon_blocks_are_scalar_material(tensors)) {
        throw std::invalid_argument(
            "isotropic periodic RCWA route requires scalar epsilon tensor blocks");
    }
    const Complex mu_r = periodic_scalar_mu_from_tensor_blocks(tensors, N);
    if (auto reduced = compute_periodic_modes_reduced(
            tensors, Kx, Ky, mu_r, thickness_um, wavelength_um)) {
        return std::move(*reduced);
    }
    throw std::runtime_error("isotropic periodic RCWA route requires diagonal epsilon blocks");
}

static LayerModes compute_anisotropic_tensor_periodic_modes_impl(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Real thickness_um,
    Real wavelength_um) {
    const std::size_t N = Kx.rows();
    if (Kx.cols() != N || Ky.rows() != N || Ky.cols() != N) {
        throw std::invalid_argument("Kx and Ky must be square matrices with equal size");
    }
    validate_tensor_block_size(tensors, N);
    const auto kx = diagonal_entries(Kx);
    const auto ky = diagonal_entries(Ky);

    const Matrix& E11 = tensors.li_eps_q[0][0];
    const Matrix& E12 = tensors.li_eps_q[0][1];
    const Matrix& E13 = tensors.li_eps_q[0][2];
    const Matrix& E21 = tensors.li_eps_q[1][0];
    const Matrix& E22 = tensors.li_eps_q[1][1];
    const Matrix& E23 = tensors.li_eps_q[1][2];
    const Matrix& E31 = tensors.li_eps_q[2][0];
    const Matrix& E32 = tensors.li_eps_q[2][1];
    const Matrix& E33 = tensors.li_eps_q[2][2];
    const Matrix& M11 = tensors.li_mu_q[0][0];
    const Matrix& M12 = tensors.li_mu_q[0][1];
    const Matrix& M13 = tensors.li_mu_q[0][2];
    const Matrix& M21 = tensors.li_mu_q[1][0];
    const Matrix& M22 = tensors.li_mu_q[1][1];
    const Matrix& M23 = tensors.li_mu_q[1][2];
    const Matrix& M31 = tensors.li_mu_q[2][0];
    const Matrix& M32 = tensors.li_mu_q[2][1];
    const Matrix& M33 = tensors.li_mu_q[2][2];

    Matrix computed_invE33;
    const Matrix* invE33 = &tensors.li_eps_q_zz_inverse;
    if (invE33->empty()) {
        computed_invE33 = inverse(E33);
        invE33 = &computed_invE33;
    }
    Matrix computed_invM33;
    const Matrix* invM33 = &tensors.li_mu_q_zz_inverse;
    if (invM33->empty()) {
        computed_invM33 = inverse(M33);
        invM33 = &computed_invM33;
    }
    const Matrix kxInvE33 = left_scale_rows(kx, *invE33);
    const Matrix kyInvE33 = left_scale_rows(ky, *invE33);
    const Matrix kxInvM33 = left_scale_rows(kx, *invM33);
    const Matrix kyInvM33 = left_scale_rows(ky, *invM33);
    const Matrix E23InvE33 = E23 * *invE33;
    const Matrix E13InvE33 = E13 * *invE33;
    const Matrix M23InvM33 = M23 * *invM33;
    const Matrix M13InvM33 = M13 * *invM33;

    const Matrix A00 = -(kxInvE33 * E31) - right_scale_columns(M23InvM33, ky);
    const Matrix A01 = -(kxInvE33 * E32) + right_scale_columns(M23InvM33, kx);
    const Matrix A02 = right_scale_columns(kxInvE33, ky) + M21 - M23InvM33 * M31;
    const Matrix A03 = -right_scale_columns(kxInvE33, kx) + M22 - M23InvM33 * M32;

    const Matrix A10 = -(kyInvE33 * E31) + right_scale_columns(M13InvM33, ky);
    const Matrix A11 = -(kyInvE33 * E32) - right_scale_columns(M13InvM33, kx);
    const Matrix A12 = right_scale_columns(kyInvE33, ky) - M11 + M13InvM33 * M31;
    const Matrix A13 = -right_scale_columns(kyInvE33, kx) - M12 + M13InvM33 * M32;

    const Matrix A20 = -right_scale_columns(kxInvM33, ky) - E21 + E23InvE33 * E31;
    const Matrix A21 = right_scale_columns(kxInvM33, kx) - E22 + E23InvE33 * E32;
    const Matrix A22 = -(kxInvM33 * M31) - right_scale_columns(E23InvE33, ky);
    const Matrix A23 = -(kxInvM33 * M32) + right_scale_columns(E23InvE33, kx);

    const Matrix A30 = -right_scale_columns(kyInvM33, ky) + E11 - E13InvE33 * E31;
    const Matrix A31 = right_scale_columns(kyInvM33, kx) + E12 - E13InvE33 * E32;
    const Matrix A32 = -(kyInvM33 * M31) + right_scale_columns(E13InvE33, ky);
    const Matrix A33 = -(kyInvM33 * M32) - right_scale_columns(E13InvE33, kx);

    const Matrix A = block4(A00, A01, A02, A03,
                            A10, A11, A12, A13,
                            A20, A21, A22, A23,
                            A30, A31, A32, A33);
    return modes_from_state_matrix(A, thickness_um, wavelength_um);
}

} // namespace rcwa
