#include "rcwa/layer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "rcwa/solver_internal.hpp"

namespace rcwa {

namespace {

std::vector<Complex> diag_entries(const Matrix& a) {
    const std::size_t n = std::min(a.rows(), a.cols());
    std::vector<Complex> d(n);
    for (std::size_t i = 0; i < n; ++i) {
        d[i] = a(i, i);
    }
    return d;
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
    for (std::size_t r = 0; r < m.rows(); ++r) {
        const Complex scale = diag[r];
        for (std::size_t c = 0; c < m.cols(); ++c) {
            out(r, c) = scale * m(r, c);
        }
    }
    return out;
}

Matrix right_scale_columns(const Matrix& m, const std::vector<Complex>& diag) {
    if (diag.size() != m.cols()) {
        throw std::invalid_argument("right diagonal scale size must match matrix columns");
    }
    Matrix out(m.rows(), m.cols());
    for (std::size_t r = 0; r < m.rows(); ++r) {
        for (std::size_t c = 0; c < m.cols(); ++c) {
            out(r, c) = m(r, c) * diag[c];
        }
    }
    return out;
}

std::vector<Complex> diagonal_product(const std::vector<Complex>& a,
                                      const std::vector<Complex>& b,
                                      Complex scale = {1.0, 0.0}) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("diagonal product sizes must match");
    }
    std::vector<Complex> out(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        out[i] = scale * a[i] * b[i];
    }
    return out;
}

Matrix diagonal_matrix_from_product(const std::vector<Complex>& a,
                                    const std::vector<Complex>& b,
                                    Complex scale = {1.0, 0.0}) {
    return Matrix::diagonal(diagonal_product(a, b, scale));
}

Matrix select_columns(const Matrix& m, const std::vector<std::size_t>& cols) {
    Matrix out(m.rows(), cols.size());
    for (std::size_t c = 0; c < cols.size(); ++c) {
        for (std::size_t r = 0; r < m.rows(); ++r) {
            out(r, c) = m(r, cols[c]);
        }
    }
    return out;
}

std::vector<Complex> select_values(const std::vector<Complex>& values,
                                   const std::vector<std::size_t>& idx) {
    std::vector<Complex> out;
    out.reserve(idx.size());
    for (const auto i : idx) {
        out.push_back(values[i]);
    }
    return out;
}

void normalize_columns(Matrix& m) {
    for (std::size_t c = 0; c < m.cols(); ++c) {
        Real norm = 0.0;
        for (std::size_t r = 0; r < m.rows(); ++r) {
            norm += std::norm(m(r, c));
        }
        norm = std::sqrt(norm);
        if (norm > 1e-300) {
            for (std::size_t r = 0; r < m.rows(); ++r) {
                m(r, c) /= norm;
            }
        }
    }
}

Real state_flux_z(const Matrix& W, std::size_t c) {
    const std::size_t N = W.rows() / 4;
    Complex flux{};
    for (std::size_t i = 0; i < N; ++i) {
        const Complex Ex = W(i, c);
        const Complex Ey = W(N + i, c);
        const Complex Hx = W(2 * N + i, c);
        const Complex Hy = W(3 * N + i, c);
        flux += Ex * std::conj(Hy) - Ey * std::conj(Hx);
    }
    return std::real(flux);
}

void normalize_state_flux(Matrix& W) {
    for (std::size_t c = 0; c < W.cols(); ++c) {
        const Real f = std::abs(state_flux_z(W, c));
        if (f > 1e-300) {
            const Real s = std::sqrt(f);
            for (std::size_t r = 0; r < W.rows(); ++r) {
                W(r, c) /= s;
            }
        }
    }
}

std::vector<std::size_t> flux_mode_order(const std::vector<Complex>& values,
                                         const Matrix& W,
                                         std::size_t half) {
    std::vector<std::size_t> idx(values.size());
    for (std::size_t i = 0; i < idx.size(); ++i) {
        idx[i] = i;
    }
    std::stable_sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) {
        auto score = [&](std::size_t i) {
            const Real im = std::imag(values[i]);
            if (std::abs(im) > 1e-10) {
                return im;
            }
            return state_flux_z(W, i);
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

Complex bounded_phase_from_exponent(Complex exponent) {
    const Real real = std::real(exponent);
    const Real imag = std::imag(exponent);
    if (real > 0.0) {
        return {std::cos(imag), std::sin(imag)};
    }
    if (real < std::log(std::numeric_limits<Real>::min())) {
        return {};
    }
    return std::exp(exponent);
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

Complex periodic_scalar_mu_from_tensor_blocks(const TensorFourierMatrices& tensors) {
    return scalar_mu_from_tensor_blocks(
        tensors,
        "periodic tensor RCWA currently requires scalar permeability",
        "periodic tensor RCWA requires one scalar permeability value",
        "periodic tensor RCWA currently requires diagonal scalar permeability");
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

    const Real k0d = two_pi * thickness_um / wavelength_um;
    std::vector<Complex> phase(4 * N);
    for (std::size_t i = 0; i < 4 * N; ++i) {
        const bool down = i < mode_count;
        phase[i] = bounded_phase_from_exponent(iu * (down ? gamma[i] : -gamma[i]) * k0d);
    }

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

    const std::size_t N = Kx.rows();
    const Matrix I = Matrix::identity(N);
    const Matrix muI = mu_r * I;
    const Complex inv_mu = Complex{1.0, 0.0} / mu_r;
    const auto kx = diag_entries(Kx);
    const auto ky = diag_entries(Ky);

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

    const Matrix C00 = -diagonal_matrix_from_product(kx, ky, inv_mu);
    const Matrix C01 = diagonal_matrix_from_product(kx, kx, inv_mu) - E22;
    const Matrix C10 = E11 - diagonal_matrix_from_product(ky, ky, inv_mu);
    const Matrix C11 = diagonal_matrix_from_product(ky, kx, inv_mu);
    const Matrix C = block2(C00, C01, C10, C11);

    const Matrix kxE11 = left_scale_rows(kx, E11);
    const Matrix kyE22 = left_scale_rows(ky, E22);
    const Matrix reduced_operator = block2(
        mu_r * E11 - diagonal_matrix_from_product(ky, ky) - kxInvE33 * kxE11,
        diagonal_matrix_from_product(kx, ky) - kxInvE33 * kyE22,
        diagonal_matrix_from_product(kx, ky) - kyInvE33 * kxE11,
        mu_r * E22 - diagonal_matrix_from_product(kx, kx) - kyInvE33 * kyE22);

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

    const Real k0d = two_pi * thickness_um / wavelength_um;
    std::vector<Complex> phase(total);
    for (std::size_t i = 0; i < total; ++i) {
        const bool down = i < mode_count;
        phase[i] = bounded_phase_from_exponent(iu * (down ? gamma[i] : -gamma[i]) * k0d);
    }

    return {
        std::move(W),
        std::move(phase),
        std::move(gamma),
        LayerComputationKind::PatternedRcwa,
        false,
    };
}

Matrix anisotropic_order_matrix(const Tensor3& eps,
                                Complex mu_r,
                                Complex kx,
                                Complex ky) {
    if (std::abs(eps(2, 2)) < 1e-30 || std::abs(mu_r) < 1e-30) {
        throw std::runtime_error(
            "uniform anisotropic layer has singular epsilon_zz or permeability");
    }
    const Complex invE33 = Complex{1.0, 0.0} / eps(2, 2);
    const Complex inv_mu = Complex{1.0, 0.0} / mu_r;

    Matrix A(4, 4);
    A(0, 0) = -kx * invE33 * eps(2, 0);
    A(0, 1) = -kx * invE33 * eps(2, 1);
    A(0, 2) = kx * invE33 * ky;
    A(0, 3) = mu_r - kx * invE33 * kx;

    A(1, 0) = -ky * invE33 * eps(2, 0);
    A(1, 1) = -ky * invE33 * eps(2, 1);
    A(1, 2) = ky * invE33 * ky - mu_r;
    A(1, 3) = -ky * invE33 * kx;

    A(2, 0) = -kx * ky * inv_mu - eps(1, 0) + eps(1, 2) * invE33 * eps(2, 0);
    A(2, 1) = kx * kx * inv_mu - eps(1, 1) + eps(1, 2) * invE33 * eps(2, 1);
    A(2, 2) = -eps(1, 2) * invE33 * ky;
    A(2, 3) = eps(1, 2) * invE33 * kx;

    A(3, 0) = eps(0, 0) - eps(0, 2) * invE33 * eps(2, 0) - ky * ky * inv_mu;
    A(3, 1) = eps(0, 1) - eps(0, 2) * invE33 * eps(2, 1) + ky * kx * inv_mu;
    A(3, 2) = eps(0, 2) * invE33 * ky;
    A(3, 3) = -eps(0, 2) * invE33 * kx;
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
    W(harmonic, global_col) = local_vectors(0, local_col) / scale;
    W(harmonic_count + harmonic, global_col) = local_vectors(1, local_col) / scale;
    W(2 * harmonic_count + harmonic, global_col) = local_vectors(2, local_col) / scale;
    W(3 * harmonic_count + harmonic, global_col) = local_vectors(3, local_col) / scale;
    gamma[global_col] = local_gamma;
}

LayerModes anisotropic_uniform_modes(const Tensor3& eps,
                                     Complex mu_r,
                                     const Matrix& Kx,
                                     const Matrix& Ky,
                                     Real thickness_um,
                                     Real wavelength_um) {
    const std::size_t N = Kx.rows();
    const std::size_t mode_count = 2 * N;
    Matrix W(4 * N, 4 * N);
    std::vector<Complex> gamma(4 * N);
    const auto kx = diag_entries(Kx);
    const auto ky = diag_entries(Ky);

    for (std::size_t h = 0; h < N; ++h) {
        Eigensystem er = eig(anisotropic_order_matrix(eps, mu_r, kx[h], ky[h]));
        normalize_columns(er.vectors);
        const auto order = flux_mode_order(er.values, er.vectors, 2);
        set_order_mode(W, gamma, h, N, h, er.vectors, order[0], er.values[order[0]]);
        set_order_mode(W, gamma, h, N, N + h, er.vectors, order[1], er.values[order[1]]);
        set_order_mode(
            W, gamma, h, N, mode_count + h, er.vectors, order[2], er.values[order[2]]);
        set_order_mode(
            W, gamma, h, N, mode_count + N + h, er.vectors, order[3], er.values[order[3]]);
    }

    const Real k0d = two_pi * thickness_um / wavelength_um;
    std::vector<Complex> phase(4 * N);
    for (std::size_t i = 0; i < 4 * N; ++i) {
        const bool down = i < mode_count;
        phase[i] = bounded_phase_from_exponent(iu * (down ? gamma[i] : -gamma[i]) * k0d);
    }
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
    const auto kx = diag_entries(Kx);
    const auto ky = diag_entries(Ky);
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
            const Complex Ez = -(ax * Ex + ay * Ey) / gz;
            Hx = (ay * Ez - gz * Ey) / mu_r;
            Hy = (gz * Ex - ax * Ez) / mu_r;
        } else {
            if (rho < 1e-14) {
                Hy = {1.0, 0.0};
            } else {
                Hx = -ay / rho;
                Hy = ax / rho;
            }
            const Complex Hz = -(ax * Hx + ay * Hy) / gz;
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

    const Real k0d = two_pi * thickness_um / wavelength_um;
    std::vector<Complex> phase(4 * N);
    for (std::size_t i = 0; i < 4 * N; ++i) {
        const bool down = i < 2 * N;
        phase[i] = bounded_phase_from_exponent(iu * (down ? gamma[i] : -gamma[i]) * k0d);
    }
    return {
        std::move(W),
        std::move(phase),
        std::move(gamma),
        LayerComputationKind::UniformTransfer,
        true,
    };
}

} // namespace

const std::vector<Complex>& propagation_phase(const LayerModes& modes) {
    if (!modes.phase.empty()) {
        return modes.phase;
    }
    throw std::invalid_argument("layer modes do not contain propagation phase storage");
}

Matrix propagation_matrix_block(const LayerModes& modes, std::size_t offset, std::size_t count) {
    const auto& phase = propagation_phase(modes);
    if (offset + count > phase.size()) {
        throw std::invalid_argument("propagation phase block is outside layer mode storage");
    }
    std::vector<Complex> diagonal(count);
    for (std::size_t i = 0; i < count; ++i) {
        diagonal[i] = phase[offset + i];
    }
    return Matrix::diagonal(diagonal);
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

    if (!tensor_is_scalar(mu, &mu_scalar)) {
        throw std::runtime_error(
            "uniform anisotropic layers currently require scalar permeability");
    }
    return anisotropic_uniform_modes(eps, mu_scalar, Kx, Ky, thickness_um, wavelength_um);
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
    if (tensor_epsilon_blocks_are_scalar_material(tensors)) {
        return compute_isotropic_periodic_modes_impl(tensors, Kx, Ky, thickness_um, wavelength_um);
    }
    return compute_anisotropic_tensor_periodic_modes_impl(
        tensors, Kx, Ky, thickness_um, wavelength_um);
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
    if (!tensor_epsilon_blocks_are_scalar_material(tensors)) {
        throw std::invalid_argument(
            "isotropic periodic RCWA route requires scalar epsilon tensor blocks");
    }
    const Complex mu_r = periodic_scalar_mu_from_tensor_blocks(tensors);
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
    if (tensor_epsilon_blocks_are_scalar_material(tensors)) {
        throw std::invalid_argument(
            "anisotropic tensor periodic RCWA route requires non-scalar epsilon tensor blocks");
    }
    const Complex mu_r = periodic_scalar_mu_from_tensor_blocks(tensors);
    const Complex inv_mu = Complex{1.0, 0.0} / mu_r;
    const Matrix I = Matrix::identity(N);
    const Matrix muI = mu_r * I;
    const auto kx = diag_entries(Kx);
    const auto ky = diag_entries(Ky);

    const Matrix& E11 = tensors.li_eps_q[0][0];
    const Matrix& E12 = tensors.li_eps_q[0][1];
    const Matrix& E13 = tensors.li_eps_q[0][2];
    const Matrix& E21 = tensors.li_eps_q[1][0];
    const Matrix& E22 = tensors.li_eps_q[1][1];
    const Matrix& E23 = tensors.li_eps_q[1][2];
    const Matrix& E31 = tensors.li_eps_q[2][0];
    const Matrix& E32 = tensors.li_eps_q[2][1];
    const Matrix& E33 = tensors.li_eps_q[2][2];

    Matrix computed_invE33;
    const Matrix* invE33 = &tensors.li_eps_q_zz_inverse;
    if (invE33->empty()) {
        computed_invE33 = inverse(E33);
        invE33 = &computed_invE33;
    }
    const Matrix kxInvE33 = left_scale_rows(kx, *invE33);
    const Matrix kyInvE33 = left_scale_rows(ky, *invE33);
    const Matrix E23InvE33 = E23 * *invE33;
    const Matrix E13InvE33 = E13 * *invE33;

    const Matrix A00 = -(kxInvE33 * E31);
    const Matrix A01 = -(kxInvE33 * E32);
    const Matrix A02 = right_scale_columns(kxInvE33, ky);
    const Matrix A03 = muI - right_scale_columns(kxInvE33, kx);

    const Matrix A10 = -(kyInvE33 * E31);
    const Matrix A11 = -(kyInvE33 * E32);
    const Matrix A12 = right_scale_columns(kyInvE33, ky) - muI;
    const Matrix A13 = -right_scale_columns(kyInvE33, kx);

    const Matrix A20 = -diagonal_matrix_from_product(kx, ky, inv_mu) -
        E21 + E23InvE33 * E31;
    const Matrix A21 = diagonal_matrix_from_product(kx, kx, inv_mu) -
        E22 + E23InvE33 * E32;
    const Matrix A22 = -right_scale_columns(E23InvE33, ky);
    const Matrix A23 = right_scale_columns(E23InvE33, kx);

    const Matrix A30 = E11 - E13InvE33 * E31 -
        diagonal_matrix_from_product(ky, ky, inv_mu);
    const Matrix A31 = E12 - E13InvE33 * E32 +
        diagonal_matrix_from_product(ky, kx, inv_mu);
    const Matrix A32 = right_scale_columns(E13InvE33, ky);
    const Matrix A33 = -right_scale_columns(E13InvE33, kx);

    const Matrix A = block4(A00, A01, A02, A03,
                            A10, A11, A12, A13,
                            A20, A21, A22, A23,
                            A30, A31, A32, A33);
    return modes_from_state_matrix(A, thickness_um, wavelength_um);
}

} // namespace rcwa
