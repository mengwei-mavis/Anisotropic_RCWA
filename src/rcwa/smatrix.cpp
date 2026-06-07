#include "rcwa/smatrix.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace rcwa {

namespace {

Real tangential_flux_z(const Matrix& W, std::size_t c) {
    if (W.rows() % 4 != 0 || c >= W.cols()) {
        throw std::invalid_argument("flux calculation expects a 4N state matrix and valid column");
    }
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

Real propagating_flux_weight(const LayerModes& modes, std::size_t c) {
    const Real f = std::abs(tangential_flux_z(modes.W, c));
    return f > 1e-10 ? f : 0.0;
}

Matrix down_modes(const LayerModes& modes) {
    const std::size_t state_size = modes.W.rows();
    const std::size_t mode_count = state_size / 2;
    return modes.W.block(0, 0, state_size, mode_count);
}

void set_mode_block(Matrix& target,
                    std::size_t row,
                    std::size_t col,
                    const LayerModes& modes,
                    bool down,
                    Complex scale = {1.0, 0.0}) {
    const std::size_t state_size = modes.W.rows();
    const std::size_t mode_count = state_size / 2;
    const std::size_t source_offset = down ? 0 : mode_count;
    const std::size_t target_cols = target.cols();
    const std::size_t source_cols = modes.W.cols();
    const auto& source = modes.W.data();
    auto& dst = target.data();
    for (std::size_t r = 0; r < state_size; ++r) {
        const std::size_t target_base = (row + r) * target_cols + col;
        const std::size_t source_base = r * source_cols + source_offset;
        for (std::size_t c = 0; c < mode_count; ++c) {
            dst[target_base + c] = scale * source[source_base + c];
        }
    }
}

void add_mode_block(Matrix& target,
                    std::size_t row,
                    std::size_t col,
                    const LayerModes& modes,
                    bool down,
                    Complex scale = {1.0, 0.0}) {
    const std::size_t state_size = modes.W.rows();
    const std::size_t mode_count = state_size / 2;
    const std::size_t source_offset = down ? 0 : mode_count;
    const std::size_t target_cols = target.cols();
    const std::size_t source_cols = modes.W.cols();
    const auto& source = modes.W.data();
    auto& dst = target.data();
    for (std::size_t r = 0; r < state_size; ++r) {
        const std::size_t target_base = (row + r) * target_cols + col;
        const std::size_t source_base = r * source_cols + source_offset;
        for (std::size_t c = 0; c < mode_count; ++c) {
            dst[target_base + c] += scale * source[source_base + c];
        }
    }
}

void set_selected_mode_columns(Matrix& target,
                               std::size_t row,
                               std::size_t col,
                               const LayerModes& modes,
                               bool down,
                               const std::vector<std::size_t>& columns,
                               Complex scale = {1.0, 0.0}) {
    const std::size_t state_size = modes.W.rows();
    const std::size_t mode_count = state_size / 2;
    const std::size_t source_offset = down ? 0 : mode_count;
    const std::size_t target_cols = target.cols();
    const std::size_t source_cols = modes.W.cols();
    const auto& source_data = modes.W.data();
    auto& target_data = target.data();
    for (std::size_t c = 0; c < columns.size(); ++c) {
        const std::size_t source = columns[c];
        if (source >= mode_count) {
            throw std::invalid_argument("selected mode column is out of range");
        }
        for (std::size_t r = 0; r < state_size; ++r) {
            target_data[(row + r) * target_cols + col + c] =
                scale * source_data[r * source_cols + source_offset + source];
        }
    }
}

bool is_uniform_transfer(const LayerModes& modes) {
    return modes.kind == LayerComputationKind::UniformTransfer;
}

void require_phase_range(const LayerModes& layer, std::size_t offset, std::size_t count) {
    if (offset + count > propagation_phase(layer).size()) {
        throw std::invalid_argument("phase block is outside layer mode storage");
    }
}

Matrix left_scale_rows_by_phase(const LayerModes& layer,
                                std::size_t phase_offset,
                                const Matrix& m) {
    require_phase_range(layer, phase_offset, m.rows());
    const auto& phase = propagation_phase(layer);
    Matrix out(m.rows(), m.cols());
    const auto& src = m.data();
    auto& dst = out.data();
    const std::size_t cols = m.cols();
    for (std::size_t r = 0; r < m.rows(); ++r) {
        const Complex scale = phase[phase_offset + r];
        const std::size_t base = r * cols;
        for (std::size_t c = 0; c < cols; ++c) {
            dst[base + c] = scale * src[base + c];
        }
    }
    return out;
}

Matrix right_scale_columns_by_phase(const LayerModes& layer,
                                    std::size_t phase_offset,
                                    const Matrix& m) {
    require_phase_range(layer, phase_offset, m.cols());
    const auto& phase = propagation_phase(layer);
    Matrix out(m.rows(), m.cols());
    const auto& src = m.data();
    auto& dst = out.data();
    const std::size_t cols = m.cols();
    for (std::size_t r = 0; r < m.rows(); ++r) {
        const std::size_t base = r * cols;
        for (std::size_t c = 0; c < cols; ++c) {
            dst[base + c] = src[base + c] * phase[phase_offset + c];
        }
    }
    return out;
}

Matrix scale_rows_and_columns_by_phase(const LayerModes& layer,
                                       std::size_t row_phase_offset,
                                       std::size_t col_phase_offset,
                                       const Matrix& m) {
    require_phase_range(layer, row_phase_offset, m.rows());
    require_phase_range(layer, col_phase_offset, m.cols());
    const auto& phase = propagation_phase(layer);
    Matrix out(m.rows(), m.cols());
    const auto& src = m.data();
    auto& dst = out.data();
    const std::size_t cols = m.cols();
    for (std::size_t r = 0; r < m.rows(); ++r) {
        const Complex row_scale = phase[row_phase_offset + r];
        const std::size_t base = r * cols;
        for (std::size_t c = 0; c < cols; ++c) {
            dst[base + c] = row_scale * src[base + c] * phase[col_phase_offset + c];
        }
    }
    return out;
}

SMatrix identity_smatrix(std::size_t n) {
    SMatrix S;
    S.S11 = Matrix::zeros(n, n);
    S.S12 = Matrix::identity(n);
    S.S21 = Matrix::identity(n);
    S.S22 = Matrix::zeros(n, n);
    return S;
}

Matrix multiply_left_2x2(const Matrix& a, const Matrix& b) {
    if (a.rows() != 2 || a.cols() != 2 || b.rows() != 2) {
        throw std::invalid_argument("2x2 left multiply expects a 2x2 lhs and two rhs rows");
    }
    const std::size_t cols = b.cols();
    Matrix out(2, cols);
    const Complex a00 = a(0, 0);
    const Complex a01 = a(0, 1);
    const Complex a10 = a(1, 0);
    const Complex a11 = a(1, 1);
    const auto& src = b.data();
    auto& dst = out.data();
    for (std::size_t c = 0; c < cols; ++c) {
        const Complex b0 = src[c];
        const Complex b1 = src[cols + c];
        dst[c] = a00 * b0 + a01 * b1;
        dst[cols + c] = a10 * b0 + a11 * b1;
    }
    return out;
}

Matrix identity_minus_product(const Matrix& a, const Matrix& b) {
    Matrix out = a * b;
    const std::size_t n = out.rows();
    if (out.cols() != n) {
        throw std::invalid_argument("identity-minus product expects a square result");
    }
    auto& data = out.data();
    for (Complex& value : data) {
        value = -value;
    }
    for (std::size_t i = 0; i < n; ++i) {
        data[i * n + i] += Complex{1.0, 0.0};
    }
    return out;
}

Matrix identity_minus_multiply_left_2x2(const Matrix& a, const Matrix& b) {
    Matrix out = multiply_left_2x2(a, b);
    if (out.rows() != 2 || out.cols() != 2) {
        throw std::invalid_argument("2x2 identity-minus product expects a square result");
    }
    auto& data = out.data();
    for (Complex& value : data) {
        value = -value;
    }
    data[0] += Complex{1.0, 0.0};
    data[3] += Complex{1.0, 0.0};
    return out;
}

Matrix solve_2x2(const Matrix& A, const Matrix& B) {
    if (A.rows() != 2 || A.cols() != 2 || B.rows() != 2) {
        throw std::invalid_argument("2x2 solve expects a 2x2 lhs and two rhs rows");
    }
    const Complex a00 = A(0, 0);
    const Complex a01 = A(0, 1);
    const Complex a10 = A(1, 0);
    const Complex a11 = A(1, 1);
    const Complex det = a00 * a11 - a01 * a10;
    if (std::abs(det) < Real{1e-30}) {
        return solve_linear(A, B);
    }
    Matrix out(2, B.cols());
    for (std::size_t c = 0; c < B.cols(); ++c) {
        const Complex b0 = B(0, c);
        const Complex b1 = B(1, c);
        out(0, c) = (a11 * b0 - a01 * b1) / det;
        out(1, c) = (-a10 * b0 + a00 * b1) / det;
    }
    return out;
}

SMatrix full_star_product_2x2(const SMatrix& left, const SMatrix& right) {
    const Matrix A1 = identity_minus_multiply_left_2x2(right.S11, left.S22);

    Matrix rhs1(2, 4);
    rhs1.set_block(0, 0, multiply_left_2x2(right.S11, left.S21));
    rhs1.set_block(0, 2, right.S12);
    const Matrix D1 = solve_2x2(A1, rhs1);
    const Matrix D1_R11_L21 = D1.block(0, 0, 2, 2);
    const Matrix D1_R12 = D1.block(0, 2, 2, 2);

    const Matrix D2_L21 = left.S21 + multiply_left_2x2(left.S22, D1_R11_L21);
    const Matrix D2_L22_R12 = multiply_left_2x2(left.S22, D1_R12);

    SMatrix S;
    S.S11 = left.S11 + multiply_left_2x2(left.S12, D1_R11_L21);
    S.S12 = multiply_left_2x2(left.S12, D1_R12);
    S.S21 = multiply_left_2x2(right.S21, D2_L21);
    S.S22 = right.S22 + multiply_left_2x2(right.S21, D2_L22_R12);
    return S;
}

SMatrix full_star_product(const SMatrix& left, const SMatrix& right) {
    const std::size_t n = left.S11.rows();
    if (left.S11.cols() != n || left.S12.rows() != n || left.S12.cols() != n ||
        left.S21.rows() != n || left.S21.cols() != n ||
        left.S22.rows() != n || left.S22.cols() != n ||
        right.S11.rows() != n || right.S11.cols() != n ||
        right.S12.rows() != n || right.S12.cols() != n ||
        right.S21.rows() != n || right.S21.cols() != n ||
        right.S22.rows() != n || right.S22.cols() != n) {
        throw std::invalid_argument("full star_product expects matching square S-matrix blocks");
    }

    if (n == 2) {
        return full_star_product_2x2(left, right);
    }

    const Matrix A1 = identity_minus_product(right.S11, left.S22);

    Matrix rhs1(n, 2 * n);
    rhs1.set_block(0, 0, right.S11 * left.S21);
    rhs1.set_block(0, n, right.S12);
    const Matrix D1 = solve_linear(A1, rhs1);
    const Matrix D1_R11_L21 = D1.block(0, 0, n, n);
    const Matrix D1_R12 = D1.block(0, n, n, n);

    const Matrix D2_L21 = left.S21 + left.S22 * D1_R11_L21;
    const Matrix D2_L22_R12 = left.S22 * D1_R12;

    SMatrix S;
    S.S11 = left.S11 + left.S12 * D1_R11_L21;
    S.S12 = left.S12 * D1_R12;
    S.S21 = right.S21 * D2_L21;
    S.S22 = right.S22 + right.S21 * D2_L22_R12;
    return S;
}

std::array<std::size_t, 4> local_state_rows(std::size_t harmonic, std::size_t N) {
    return {harmonic, N + harmonic, 2 * N + harmonic, 3 * N + harmonic};
}

std::array<std::size_t, 2> local_down_cols(std::size_t harmonic, std::size_t N) {
    return {harmonic, N + harmonic};
}

std::array<std::size_t, 2> local_up_cols(std::size_t harmonic, std::size_t N) {
    return {2 * N + harmonic, 3 * N + harmonic};
}

std::array<std::size_t, 2> local_block_indices(std::size_t harmonic, std::size_t N) {
    return {harmonic, N + harmonic};
}

Matrix local_mode_block(const LayerModes& modes,
                        std::size_t harmonic,
                        bool down) {
    const std::size_t N = modes.W.rows() / 4;
    const auto rows = local_state_rows(harmonic, N);
    const auto cols = down ? local_down_cols(harmonic, N) : local_up_cols(harmonic, N);
    Matrix out(4, 2);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        for (std::size_t c = 0; c < cols.size(); ++c) {
            out(r, c) = modes.W(rows[r], cols[c]);
        }
    }
    return out;
}

SMatrix local_interface_smatrix(const LayerModes& left,
                                const LayerModes& right,
                                std::size_t harmonic) {
    if (left.is_isotropic_uniform && right.is_isotropic_uniform) {
        const std::size_t N = left.W.rows() / 4;
        const auto rows = local_state_rows(harmonic, N);
        SMatrix S;
        S.S11 = Matrix::zeros(2, 2);
        S.S12 = Matrix::zeros(2, 2);
        S.S21 = Matrix::zeros(2, 2);
        S.S22 = Matrix::zeros(2, 2);
        for (std::size_t pol = 0; pol < 2; ++pol) {
            const std::size_t left_down = pol == 0 ? harmonic : N + harmonic;
            const std::size_t right_down = pol == 0 ? harmonic : N + harmonic;
            const std::size_t left_up = 2 * N + left_down;
            const std::size_t right_up = 2 * N + right_down;

            std::size_t best_a = 0;
            std::size_t best_b = 1;
            Real best_det = -1.0;
            for (std::size_t a = 0; a < rows.size(); ++a) {
                for (std::size_t b = a + 1; b < rows.size(); ++b) {
                    const Complex det =
                        left.W(rows[a], left_up) * (-right.W(rows[b], right_down)) -
                        left.W(rows[b], left_up) * (-right.W(rows[a], right_down));
                    const Real magnitude = std::norm(det);
                    if (magnitude > best_det) {
                        best_det = magnitude;
                        best_a = a;
                        best_b = b;
                    }
                }
            }

            Matrix A(2, 2);
            A(0, 0) = left.W(rows[best_a], left_up);
            A(1, 0) = left.W(rows[best_b], left_up);
            A(0, 1) = -right.W(rows[best_a], right_down);
            A(1, 1) = -right.W(rows[best_b], right_down);

            Matrix B(2, 2);
            B(0, 0) = -left.W(rows[best_a], left_down);
            B(1, 0) = -left.W(rows[best_b], left_down);
            B(0, 1) = right.W(rows[best_a], right_up);
            B(1, 1) = right.W(rows[best_b], right_up);

            const Matrix X = solve_2x2(A, B);
            S.S11(pol, pol) = X(0, 0);
            S.S12(pol, pol) = X(0, 1);
            S.S21(pol, pol) = X(1, 0);
            S.S22(pol, pol) = X(1, 1);
        }
        return S;
    }

    const Matrix Ld = local_mode_block(left, harmonic, true);
    const Matrix Lu = local_mode_block(left, harmonic, false);
    const Matrix Rd = local_mode_block(right, harmonic, true);
    const Matrix Ru = local_mode_block(right, harmonic, false);

    Matrix A(4, 4);
    A.set_block(0, 0, Lu);
    A.set_block(0, 2, -Rd);

    Matrix B(4, 4);
    B.set_block(0, 0, -Ld);
    B.set_block(0, 2, Ru);

    const Matrix X = solve_linear(A, B);
    SMatrix S;
    S.S11 = X.block(0, 0, 2, 2);
    S.S12 = X.block(0, 2, 2, 2);
    S.S21 = X.block(2, 0, 2, 2);
    S.S22 = X.block(2, 2, 2, 2);
    return S;
}

SMatrix local_propagation_smatrix(const LayerModes& layer, std::size_t harmonic) {
    const std::size_t N = layer.W.rows() / 4;
    const auto& phase = propagation_phase(layer);
    if (phase.size() < 4 * N) {
        throw std::invalid_argument("uniform layer propagation phase storage is incomplete");
    }

    SMatrix S;
    S.S11 = Matrix::zeros(2, 2);
    S.S12 = Matrix::zeros(2, 2);
    S.S21 = Matrix::zeros(2, 2);
    S.S22 = Matrix::zeros(2, 2);
    S.S21(0, 0) = phase[harmonic];
    S.S21(1, 1) = phase[N + harmonic];
    S.S12(0, 0) = phase[2 * N + harmonic];
    S.S12(1, 1) = phase[3 * N + harmonic];
    return S;
}

void set_global_block(Matrix& target,
                      const Matrix& block,
                      std::size_t harmonic,
                      std::size_t N) {
    const auto idx = local_block_indices(harmonic, N);
    for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t c = 0; c < 2; ++c) {
            target(idx[r], idx[c]) = block(r, c);
        }
    }
}

SMatrix uniform_propagation_smatrix(const LayerModes& layer) {
    const std::size_t state_size = layer.W.rows();
    if (state_size % 4 != 0) {
        throw std::invalid_argument("uniform propagation state size must be divisible by four");
    }
    const std::size_t N = state_size / 4;
    SMatrix S;
    S.S11 = Matrix::zeros(2 * N, 2 * N);
    S.S12 = Matrix::zeros(2 * N, 2 * N);
    S.S21 = Matrix::zeros(2 * N, 2 * N);
    S.S22 = Matrix::zeros(2 * N, 2 * N);
    for (std::size_t h = 0; h < N; ++h) {
        const SMatrix local = local_propagation_smatrix(layer, h);
        set_global_block(S.S12, local.S12, h, N);
        set_global_block(S.S21, local.S21, h, N);
    }
    return S;
}

SMatrix propagation_smatrix(const LayerModes& layer) {
    if (is_uniform_transfer(layer)) {
        return uniform_propagation_smatrix(layer);
    }
    const std::size_t n = layer.W.rows() / 2;
    SMatrix S;
    S.S11 = Matrix::zeros(n, n);
    S.S12 = propagation_matrix_block(layer, n, n);
    S.S21 = propagation_matrix_block(layer, 0, n);
    S.S22 = Matrix::zeros(n, n);
    return S;
}

SMatrix uniform_interface_smatrix(const LayerModes& left, const LayerModes& right) {
    const std::size_t state_size = left.W.rows();
    if (right.W.rows() != state_size || left.W.cols() != state_size ||
        right.W.cols() != state_size || state_size % 4 != 0) {
        throw std::invalid_argument("uniform interface media must have matching modal dimensions");
    }
    const std::size_t N = state_size / 4;
    const std::size_t block = 2 * N;
    SMatrix S;
    S.S11 = Matrix::zeros(block, block);
    S.S12 = Matrix::zeros(block, block);
    S.S21 = Matrix::zeros(block, block);
    S.S22 = Matrix::zeros(block, block);
    for (std::size_t h = 0; h < N; ++h) {
        const SMatrix local = local_interface_smatrix(left, right, h);
        set_global_block(S.S11, local.S11, h, N);
        set_global_block(S.S12, local.S12, h, N);
        set_global_block(S.S21, local.S21, h, N);
        set_global_block(S.S22, local.S22, h, N);
    }
    return S;
}

SMatrix dense_interface_smatrix(const LayerModes& left, const LayerModes& right) {
    const std::size_t state_size = left.W.rows();
    if (right.W.rows() != state_size || left.W.cols() != state_size ||
        right.W.cols() != state_size) {
        throw std::invalid_argument("interface media must have matching modal dimensions");
    }
    const std::size_t mode_count = state_size / 2;

    Matrix A(state_size, state_size);
    set_mode_block(A, 0, 0, left, false);
    set_mode_block(A, 0, mode_count, right, true, {-1.0, 0.0});

    Matrix B(state_size, state_size);
    set_mode_block(B, 0, 0, left, true, {-1.0, 0.0});
    set_mode_block(B, 0, mode_count, right, false);

    const Matrix X = solve_linear(A, B);
    SMatrix S;
    S.S11 = X.block(0, 0, mode_count, mode_count);
    S.S12 = X.block(0, mode_count, mode_count, mode_count);
    S.S21 = X.block(mode_count, 0, mode_count, mode_count);
    S.S22 = X.block(mode_count, mode_count, mode_count, mode_count);
    return S;
}

SMatrix interface_smatrix(const LayerModes& left, const LayerModes& right) {
    if (is_uniform_transfer(left) && is_uniform_transfer(right)) {
        return uniform_interface_smatrix(left, right);
    }
    return dense_interface_smatrix(left, right);
}

SMatrix uniform_segment_smatrix(const std::vector<LayerModes>& media,
                                std::size_t start,
                                std::size_t end,
                                bool include_start_propagation) {
    if (start >= end || end >= media.size()) {
        throw std::invalid_argument("uniform segment requires start < end within media");
    }
    for (std::size_t i = start; i <= end; ++i) {
        if (!is_uniform_transfer(media[i])) {
            throw std::invalid_argument("uniform segment contains a patterned medium");
        }
    }

    const std::size_t state_size = media[start].W.rows();
    if (state_size % 4 != 0) {
        throw std::invalid_argument("uniform segment state size must be divisible by four");
    }
    const std::size_t N = state_size / 4;
    const std::size_t block = 2 * N;
    SMatrix out;
    out.S11 = Matrix::zeros(block, block);
    out.S12 = Matrix::zeros(block, block);
    out.S21 = Matrix::zeros(block, block);
    out.S22 = Matrix::zeros(block, block);

    for (std::size_t h = 0; h < N; ++h) {
        SMatrix local =
            include_start_propagation ? local_propagation_smatrix(media[start], h)
                                      : identity_smatrix(2);
        for (std::size_t i = start; i < end; ++i) {
            local = full_star_product(local, local_interface_smatrix(media[i], media[i + 1], h));
            if (i + 1 < end) {
                local = full_star_product(local, local_propagation_smatrix(media[i + 1], h));
            }
        }
        set_global_block(out.S11, local.S11, h, N);
        set_global_block(out.S12, local.S12, h, N);
        set_global_block(out.S21, local.S21, h, N);
        set_global_block(out.S22, local.S22, h, N);
    }
    return out;
}

struct PartialSMatrix {
    Matrix R;
    Matrix T;
    Matrix S12;
    Matrix S22;
};

struct LocalScatteringBlocks {
    std::size_t harmonic_count{};
    std::vector<std::array<Complex, 4>> S11;
    std::vector<std::array<Complex, 4>> S21;
};

std::array<Complex, 4> local_block_values(const Matrix& block) {
    if (block.rows() != 2 || block.cols() != 2) {
        throw std::invalid_argument("local scattering block must be 2x2");
    }
    return {block(0, 0), block(0, 1), block(1, 0), block(1, 1)};
}

LocalScatteringBlocks uniform_terminal_segment_blocks(const std::vector<LayerModes>& media,
                                                      std::size_t start,
                                                      std::size_t end,
                                                      bool include_start_propagation) {
    if (start >= end || end >= media.size()) {
        throw std::invalid_argument("uniform terminal segment requires start < end within media");
    }
    for (std::size_t i = start; i <= end; ++i) {
        if (!is_uniform_transfer(media[i])) {
            throw std::invalid_argument("uniform terminal segment contains a patterned medium");
        }
    }

    const std::size_t state_size = media[start].W.rows();
    if (state_size % 4 != 0) {
        throw std::invalid_argument("uniform terminal segment state size must be divisible by four");
    }
    const std::size_t N = state_size / 4;
    LocalScatteringBlocks out;
    out.harmonic_count = N;
    out.S11.resize(N);
    out.S21.resize(N);

    for (std::size_t h = 0; h < N; ++h) {
        SMatrix local =
            include_start_propagation ? local_propagation_smatrix(media[start], h)
                                      : identity_smatrix(2);
        for (std::size_t i = start; i < end; ++i) {
            local = full_star_product(local, local_interface_smatrix(media[i], media[i + 1], h));
            if (i + 1 < end) {
                local = full_star_product(local, local_propagation_smatrix(media[i + 1], h));
            }
        }
        out.S11[h] = local_block_values(local.S11);
        out.S21[h] = local_block_values(local.S21);
    }
    return out;
}

Matrix left_multiply_local_blocks(const std::vector<std::array<Complex, 4>>& blocks,
                                  const Matrix& m) {
    const std::size_t N = blocks.size();
    const std::size_t n = 2 * N;
    if (m.rows() != n) {
        throw std::invalid_argument("block-diagonal product row count must match segment size");
    }
    const std::size_t cols = m.cols();
    Matrix out(n, cols);
    const auto& src = m.data();
    auto& dst = out.data();
    for (std::size_t h = 0; h < N; ++h) {
        const auto& b = blocks[h];
        const std::size_t te = h;
        const std::size_t tm = N + h;
        const std::size_t te_base = te * cols;
        const std::size_t tm_base = tm * cols;
        for (std::size_t c = 0; c < cols; ++c) {
            const Complex x_te = src[te_base + c];
            const Complex x_tm = src[tm_base + c];
            dst[te_base + c] = b[0] * x_te + b[1] * x_tm;
            dst[tm_base + c] = b[2] * x_te + b[3] * x_tm;
        }
    }
    return out;
}

Matrix identity_minus_left_multiply_local_blocks(
    const std::vector<std::array<Complex, 4>>& blocks,
    const Matrix& m) {
    const std::size_t N = blocks.size();
    const std::size_t n = 2 * N;
    if (m.rows() != n || m.cols() != n) {
        throw std::invalid_argument("block-diagonal feedback product must be square");
    }
    Matrix out(n, n);
    const auto& src = m.data();
    auto& dst = out.data();
    for (std::size_t h = 0; h < N; ++h) {
        const auto& b = blocks[h];
        const std::size_t te = h;
        const std::size_t tm = N + h;
        const std::size_t te_base = te * n;
        const std::size_t tm_base = tm * n;
        for (std::size_t c = 0; c < n; ++c) {
            const Complex x_te = src[te_base + c];
            const Complex x_tm = src[tm_base + c];
            dst[te_base + c] = -(b[0] * x_te + b[1] * x_tm);
            dst[tm_base + c] = -(b[2] * x_te + b[3] * x_tm);
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        dst[i * n + i] += Complex{1.0, 0.0};
    }
    return out;
}

PartialSMatrix partial_from_terminal_blocks(const LocalScatteringBlocks& segment,
                                            const std::vector<std::size_t>& channels) {
    const std::size_t N = segment.harmonic_count;
    const std::size_t n = 2 * N;
    PartialSMatrix out;
    out.R = Matrix(n, channels.size());
    out.T = Matrix(n, channels.size());
    for (std::size_t c = 0; c < channels.size(); ++c) {
        const std::size_t source = channels[c];
        if (source >= n) {
            throw std::invalid_argument("selected incident channel is outside segment size");
        }
        const std::size_t h = source < N ? source : source - N;
        const std::size_t local_col = source < N ? 0 : 1;
        const std::size_t te = h;
        const std::size_t tm = N + h;
        out.R(te, c) = segment.S11[h][local_col];
        out.R(tm, c) = segment.S11[h][2 + local_col];
        out.T(te, c) = segment.S21[h][local_col];
        out.T(tm, c) = segment.S21[h][2 + local_col];
    }
    return out;
}

void cascade_terminal_uniform_segment(PartialSMatrix& partial,
                                      bool& initialized,
                                      const LocalScatteringBlocks& segment,
                                      const std::vector<std::size_t>& channels) {
    const std::size_t n = 2 * segment.harmonic_count;
    if (!initialized) {
        partial = partial_from_terminal_blocks(segment, channels);
        initialized = true;
        return;
    }
    if (partial.R.rows() != n || partial.T.rows() != n ||
        partial.S12.rows() != n || partial.S12.cols() != n ||
        partial.S22.rows() != n || partial.S22.cols() != n ||
        partial.R.cols() != partial.T.cols()) {
        throw std::invalid_argument(
            "terminal uniform segment cascade expects matching dimensions");
    }

    const Matrix A = identity_minus_left_multiply_local_blocks(segment.S11, partial.S22);
    const Matrix feedback = solve_linear(
        A,
        left_multiply_local_blocks(segment.S11, partial.T));

    PartialSMatrix out;
    out.R = partial.R + partial.S12 * feedback;
    out.T = left_multiply_local_blocks(
        segment.S21,
        partial.T + partial.S22 * feedback);
    partial = std::move(out);
}

std::size_t uniform_run_end(const std::vector<LayerModes>& media, std::size_t start) {
    std::size_t end = start;
    while (end + 1 < media.size() && is_uniform_transfer(media[end + 1])) {
        ++end;
    }
    return end;
}

PartialSMatrix star_product(const PartialSMatrix& left, const SMatrix& right);

PartialSMatrix partial_from_smatrix(const SMatrix& full, const std::vector<std::size_t>& channels) {
    const std::size_t n = full.S11.rows();
    if (full.S11.cols() != n || full.S21.rows() != n || full.S21.cols() != n) {
        throw std::invalid_argument("partial extraction expects square S11/S21 blocks");
    }
    PartialSMatrix out;
    out.R = Matrix(n, channels.size());
    out.T = Matrix(n, channels.size());
    const std::size_t channel_count = channels.size();
    const auto& s11 = full.S11.data();
    const auto& s21 = full.S21.data();
    auto& r_data = out.R.data();
    auto& t_data = out.T.data();
    for (std::size_t c = 0; c < channels.size(); ++c) {
        const std::size_t source = channels[c];
        if (source >= n) {
            throw std::invalid_argument("selected incident channel is outside S-matrix size");
        }
        for (std::size_t r = 0; r < n; ++r) {
            r_data[r * channel_count + c] = s11[r * n + source];
            t_data[r * channel_count + c] = s21[r * n + source];
        }
    }
    out.S12 = full.S12;
    out.S22 = full.S22;
    return out;
}

PartialSMatrix partial_from_dense_interface(const LayerModes& left,
                                            const LayerModes& right,
                                            const std::vector<std::size_t>& channels) {
    const std::size_t state_size = left.W.rows();
    if (right.W.rows() != state_size || left.W.cols() != state_size ||
        right.W.cols() != state_size) {
        throw std::invalid_argument("interface media must have matching modal dimensions");
    }
    const std::size_t mode_count = state_size / 2;

    Matrix A(state_size, state_size);
    set_mode_block(A, 0, 0, left, false);
    set_mode_block(A, 0, mode_count, right, true, {-1.0, 0.0});

    Matrix rhs(state_size, channels.size() + mode_count);
    set_selected_mode_columns(rhs, 0, 0, left, true, channels, {-1.0, 0.0});
    set_mode_block(rhs, 0, channels.size(), right, false);

    const Matrix X = solve_linear(A, rhs);
    PartialSMatrix out;
    out.R = X.block(0, 0, mode_count, channels.size());
    out.T = X.block(mode_count, 0, mode_count, channels.size());
    out.S12 = X.block(0, channels.size(), mode_count, mode_count);
    out.S22 = X.block(mode_count, channels.size(), mode_count, mode_count);
    return out;
}

void cascade_smatrix(PartialSMatrix& partial,
                     bool& initialized,
                     const SMatrix& full,
                     const std::vector<std::size_t>& channels) {
    if (initialized) {
        partial = star_product(partial, full);
    } else {
        partial = partial_from_smatrix(full, channels);
        initialized = true;
    }
}

void cascade_terminal_smatrix(PartialSMatrix& partial,
                              bool& initialized,
                              const SMatrix& full,
                              const std::vector<std::size_t>& channels) {
    if (!initialized) {
        partial = partial_from_smatrix(full, channels);
        partial.S12 = {};
        partial.S22 = {};
        initialized = true;
        return;
    }

    const std::size_t n = partial.R.rows();
    if (partial.T.rows() != n ||
        partial.S12.rows() != n || partial.S12.cols() != n ||
        partial.S22.rows() != n || partial.S22.cols() != n ||
        full.S11.rows() != n || full.S11.cols() != n ||
        full.S21.rows() != n || full.S21.cols() != n ||
        partial.R.cols() != partial.T.cols()) {
        throw std::invalid_argument("terminal star_product expects matching S-matrix blocks");
    }

    const Matrix A = identity_minus_product(full.S11, partial.S22);
    const Matrix feedback = solve_linear(A, full.S11 * partial.T);

    PartialSMatrix out;
    out.R = partial.R + partial.S12 * feedback;
    out.T = full.S21 * (partial.T + partial.S22 * feedback);
    partial = std::move(out);
}

PartialSMatrix cascade_propagation(const PartialSMatrix& left, const LayerModes& layer) {
    const std::size_t state_size = layer.W.rows();
    const std::size_t n = state_size / 2;

    PartialSMatrix out;
    out.R = left.R;
    out.T = left_scale_rows_by_phase(layer, 0, left.T);
    out.S12 = right_scale_columns_by_phase(layer, n, left.S12);
    out.S22 = scale_rows_and_columns_by_phase(layer, 0, n, left.S22);
    return out;
}

PartialSMatrix cascade_dense_interface(const PartialSMatrix& left,
                                       const LayerModes& interface_left,
                                       const LayerModes& interface_right) {
    const std::size_t state_size = interface_left.W.rows();
    if (interface_right.W.rows() != state_size || interface_left.W.cols() != state_size ||
        interface_right.W.cols() != state_size) {
        throw std::invalid_argument("interface media must have matching modal dimensions");
    }
    const std::size_t mode_count = state_size / 2;
    if (left.R.rows() != mode_count || left.T.rows() != mode_count ||
        left.S12.rows() != mode_count || left.S12.cols() != mode_count ||
        left.S22.rows() != mode_count || left.S22.cols() != mode_count ||
        left.R.cols() != left.T.cols()) {
        throw std::invalid_argument("partial interface cascade expects matching dimensions");
    }

    const Matrix Ld = down_modes(interface_left);
    Matrix left_feedback = Ld * left.S22;
    add_mode_block(left_feedback, 0, 0, interface_left, false);

    Matrix A(state_size, state_size);
    A.set_block(0, 0, left_feedback);
    set_mode_block(A, 0, mode_count, interface_right, true, {-1.0, 0.0});

    Matrix rhs(state_size, left.T.cols() + mode_count);
    rhs.set_block(0, 0, -(Ld * left.T));
    set_mode_block(rhs, 0, left.T.cols(), interface_right, false);

    const Matrix X = solve_linear(A, rhs);
    const Matrix reflected_feedback = X.block(0, 0, mode_count, left.T.cols());
    const Matrix right_feedback = X.block(0, left.T.cols(), mode_count, mode_count);

    PartialSMatrix out;
    out.R = left.R + left.S12 * reflected_feedback;
    out.T = X.block(mode_count, 0, mode_count, left.T.cols());
    out.S12 = left.S12 * right_feedback;
    out.S22 = X.block(mode_count, left.T.cols(), mode_count, mode_count);
    return out;
}

PartialSMatrix cascade_terminal_dense_interface(const PartialSMatrix& left,
                                                const LayerModes& interface_left,
                                                const LayerModes& interface_right) {
    const std::size_t state_size = interface_left.W.rows();
    if (interface_right.W.rows() != state_size || interface_left.W.cols() != state_size ||
        interface_right.W.cols() != state_size) {
        throw std::invalid_argument("interface media must have matching modal dimensions");
    }
    const std::size_t mode_count = state_size / 2;
    if (left.R.rows() != mode_count || left.T.rows() != mode_count ||
        left.S12.rows() != mode_count || left.S12.cols() != mode_count ||
        left.S22.rows() != mode_count || left.S22.cols() != mode_count ||
        left.R.cols() != left.T.cols()) {
        throw std::invalid_argument(
            "terminal partial interface cascade expects matching dimensions");
    }

    const Matrix Ld = down_modes(interface_left);
    Matrix left_feedback = Ld * left.S22;
    add_mode_block(left_feedback, 0, 0, interface_left, false);

    Matrix A(state_size, state_size);
    A.set_block(0, 0, left_feedback);
    set_mode_block(A, 0, mode_count, interface_right, true, {-1.0, 0.0});

    Matrix rhs(state_size, left.T.cols());
    rhs.set_block(0, 0, -(Ld * left.T));

    const Matrix X = solve_linear(A, rhs);
    const Matrix reflected_feedback = X.block(0, 0, mode_count, left.T.cols());

    PartialSMatrix out;
    out.R = left.R + left.S12 * reflected_feedback;
    out.T = X.block(mode_count, 0, mode_count, left.T.cols());
    return out;
}

PartialSMatrix star_product(const PartialSMatrix& left, const SMatrix& right) {
    const std::size_t n = left.R.rows();
    if (left.R.cols() != left.T.cols() ||
        left.T.rows() != n ||
        left.S12.rows() != n || left.S12.cols() != n ||
        left.S22.rows() != n || left.S22.cols() != n ||
        right.S11.rows() != n || right.S11.cols() != n ||
        right.S12.rows() != n || right.S12.cols() != n ||
        right.S21.rows() != n || right.S21.cols() != n ||
        right.S22.rows() != n || right.S22.cols() != n) {
        throw std::invalid_argument("partial star_product expects matching S-matrix blocks");
    }

    const Matrix A1 = identity_minus_product(right.S11, left.S22);
    Matrix rhs1(n, left.T.cols() + n);
    rhs1.set_block(0, 0, right.S11 * left.T);
    rhs1.set_block(0, left.T.cols(), right.S12);
    const Matrix D1 = solve_linear(A1, rhs1);
    const Matrix D1_R11_T = D1.block(0, 0, n, left.T.cols());
    const Matrix D1_R12 = D1.block(0, left.T.cols(), n, n);

    const Matrix D2_T = left.T + left.S22 * D1_R11_T;
    const Matrix D2_S22_R12 = left.S22 * D1_R12;

    PartialSMatrix out;
    out.R = left.R + left.S12 * D1_R11_T;
    out.T = right.S21 * D2_T;
    out.S12 = left.S12 * D1_R12;
    out.S22 = right.S22 + right.S21 * D2_S22_R12;
    return out;
}

PartialSMatrix stack_to_partial_smatrix(const std::vector<LayerModes>& media,
                                        const std::vector<std::size_t>& channels) {
    if (media.size() < 2) {
        throw std::invalid_argument("partial stack solve expects at least two media");
    }
    const std::size_t last = media.size() - 1;
    PartialSMatrix S;
    bool initialized = false;
    std::size_t pos = 0;
    while (pos < last) {
        if (is_uniform_transfer(media[pos])) {
            const std::size_t run_end = uniform_run_end(media, pos);
            if (run_end > pos) {
                const bool include_start_propagation = pos != 0;
                if (run_end == last) {
                    cascade_terminal_uniform_segment(
                        S,
                        initialized,
                        uniform_terminal_segment_blocks(
                            media,
                            pos,
                            run_end,
                            include_start_propagation),
                        channels);
                } else {
                    const SMatrix segment =
                        uniform_segment_smatrix(media, pos, run_end, include_start_propagation);
                    cascade_smatrix(S, initialized, segment, channels);
                }
                pos = run_end;
                continue;
            }
        }

        if (pos != 0) {
            if (!initialized) {
                throw std::logic_error("stack propagation encountered before first interface");
            }
            S = cascade_propagation(S, media[pos]);
        }
        const bool terminal = pos + 1 == last;
        if (is_uniform_transfer(media[pos]) && is_uniform_transfer(media[pos + 1])) {
            const SMatrix interface = uniform_interface_smatrix(media[pos], media[pos + 1]);
            if (terminal) {
                cascade_terminal_smatrix(S, initialized, interface, channels);
            } else {
                cascade_smatrix(S, initialized, interface, channels);
            }
        } else if (initialized) {
            S = terminal
                ? cascade_terminal_dense_interface(S, media[pos], media[pos + 1])
                : cascade_dense_interface(S, media[pos], media[pos + 1]);
        } else {
            S = partial_from_dense_interface(media[pos], media[pos + 1], channels);
            if (terminal) {
                S.S12 = {};
                S.S22 = {};
            }
            initialized = true;
        }
        ++pos;
    }
    if (!initialized) {
        throw std::logic_error("stack solve did not produce a scattering matrix");
    }
    return S;
}

SMatrix stack_to_full_smatrix(const std::vector<LayerModes>& media) {
    if (media.size() < 2) {
        throw std::invalid_argument("full stack S-parameter solve expects at least two media");
    }

    SMatrix S;
    bool initialized = false;
    const auto cascade = [&](const SMatrix& next) {
        if (initialized) {
            S = full_star_product(S, next);
        } else {
            S = next;
            initialized = true;
        }
    };

    const std::size_t last = media.size() - 1;
    for (std::size_t pos = 0; pos < last; ++pos) {
        if (pos != 0) {
            cascade(propagation_smatrix(media[pos]));
        }
        cascade(interface_smatrix(media[pos], media[pos + 1]));
    }
    if (!initialized) {
        throw std::logic_error("full stack solve did not produce a scattering matrix");
    }
    return S;
}

ZeroOrderAmplitudes stack_to_zero_order_amplitudes(const std::vector<LayerModes>& media,
                                                   int harmonic_count,
                                                   int center_idx) {
    if (media.size() < 2) {
        throw std::invalid_argument("zero-order amplitude solve expects at least two media");
    }
    if (harmonic_count <= 0 || center_idx < 0 || center_idx >= harmonic_count) {
        throw std::invalid_argument("zero-order amplitude solve received invalid harmonic indices");
    }

    const std::size_t N = static_cast<std::size_t>(harmonic_count);
    const std::size_t te0 = static_cast<std::size_t>(center_idx);
    const std::size_t tm0 = N + static_cast<std::size_t>(center_idx);
    const PartialSMatrix S = stack_to_partial_smatrix(media, {te0, tm0});

    ZeroOrderAmplitudes out;
    out.R = Matrix(2, 2);
    out.T = Matrix(2, 2);
    out.R(0, 0) = S.R(te0, 0);
    out.R(0, 1) = S.R(te0, 1);
    out.R(1, 0) = S.R(tm0, 0);
    out.R(1, 1) = S.R(tm0, 1);
    out.T(0, 0) = S.T(te0, 0);
    out.T(0, 1) = S.T(te0, 1);
    out.T(1, 0) = S.T(tm0, 0);
    out.T(1, 1) = S.T(tm0, 1);
    return out;
}

template <bool IncludeOrders>
using DiffractionOutput = std::conditional_t<IncludeOrders, DiffractionResult, DiffractionTotals>;

struct IncidentChannelPlan {
    std::array<std::size_t, 2> channels{};
    std::array<std::size_t, 2> columns{};
    std::array<Complex, 2> amplitudes{};
    std::size_t count{};
};

struct SpectrumSolvePlan {
    std::vector<std::size_t> channels;
    std::vector<IncidentChannelPlan> incidents;
};

SpectrumSolvePlan make_spectrum_solve_plan(const std::vector<Polarization>& polarizations,
                                           std::size_t te0,
                                           std::size_t tm0) {
    SpectrumSolvePlan plan;
    plan.channels.reserve(2);
    bool need_te = false;
    bool need_tm = false;
    for (Polarization pol : polarizations) {
        need_te = need_te || pol == Polarization::TE || pol == Polarization::Both ||
                  pol == Polarization::LCP || pol == Polarization::RCP;
        need_tm = need_tm || pol == Polarization::TM || pol == Polarization::Both ||
                  pol == Polarization::LCP || pol == Polarization::RCP;
    }
    if (need_te) {
        plan.channels.push_back(te0);
    }
    if (need_tm) {
        plan.channels.push_back(tm0);
    }
    if (plan.channels.empty()) {
        return plan;
    }

    const auto channel_column = [&](std::size_t channel) -> std::size_t {
        for (std::size_t i = 0; i < plan.channels.size(); ++i) {
            if (plan.channels[i] == channel) {
                return i;
            }
        }
        throw std::invalid_argument("requested incident channel was not solved");
    };

    plan.incidents.reserve(polarizations.size());
    for (Polarization pol : polarizations) {
        IncidentChannelPlan incident;
        if (pol == Polarization::TE) {
            incident.channels = {te0, 0};
            incident.columns = {channel_column(te0), 0};
            incident.amplitudes = {Complex{1.0, 0.0}, Complex{}};
            incident.count = 1;
        } else if (pol == Polarization::TM) {
            incident.channels = {tm0, 0};
            incident.columns = {channel_column(tm0), 0};
            incident.amplitudes = {Complex{1.0, 0.0}, Complex{}};
            incident.count = 1;
        } else if (pol == Polarization::Both) {
            const Complex amplitude{1.0 / std::sqrt(2.0), 0.0};
            incident.channels = {te0, tm0};
            incident.columns = {channel_column(te0), channel_column(tm0)};
            incident.amplitudes = {amplitude, amplitude};
            incident.count = 2;
        } else {
            const Complex amplitude{1.0 / std::sqrt(2.0), 0.0};
            const Complex handed_phase =
                pol == Polarization::LCP ? Complex{0.0, 1.0} : Complex{0.0, -1.0};
            incident.channels = {te0, tm0};
            incident.columns = {channel_column(te0), channel_column(tm0)};
            incident.amplitudes = {amplitude, handed_phase * amplitude};
            incident.count = 2;
        }
        plan.incidents.push_back(incident);
    }
    return plan;
}

struct FluxWeights {
    std::vector<Real> incident;
    std::vector<Real> reflected;
    std::vector<Real> transmitted;
};

FluxWeights make_flux_weights(const std::vector<LayerModes>& media, std::size_t block) {
    FluxWeights weights;
    weights.incident.resize(block);
    weights.reflected.resize(block);
    weights.transmitted.resize(block);
    for (std::size_t i = 0; i < block; ++i) {
        weights.incident[i] = propagating_flux_weight(media.front(), i);
        weights.reflected[i] = propagating_flux_weight(media.front(), block + i);
        weights.transmitted[i] = propagating_flux_weight(media.back(), i);
    }
    return weights;
}

template <bool IncludeOrders>
std::vector<DiffractionOutput<IncludeOrders>> compute_stack_efficiencies_impl(
    const std::vector<LayerModes>& media,
    int harmonic_count,
    int center_idx,
    const std::vector<Polarization>& polarizations) {
    if (media.size() < 2) {
        throw std::invalid_argument("efficiency stack solve expects at least two media");
    }
    const std::size_t N = static_cast<std::size_t>(harmonic_count);
    const std::size_t block = 2 * N;
    const std::size_t te0 = static_cast<std::size_t>(center_idx);
    const std::size_t tm0 = N + static_cast<std::size_t>(center_idx);

    const SpectrumSolvePlan plan = make_spectrum_solve_plan(polarizations, te0, tm0);
    if (plan.channels.empty()) {
        return {};
    }

    const PartialSMatrix S = stack_to_partial_smatrix(media, plan.channels);
    const FluxWeights weights = make_flux_weights(media, block);

    std::vector<DiffractionOutput<IncludeOrders>> out;
    out.reserve(polarizations.size());
    for (const IncidentChannelPlan& incident : plan.incidents) {
        Real incident_flux = 0.0;
        for (std::size_t i = 0; i < incident.count; ++i) {
            incident_flux += std::norm(incident.amplitudes[i]) *
                weights.incident[incident.channels[i]];
        }
        if (incident_flux < 1e-14) {
            incident_flux = 1.0;
        }

        DiffractionOutput<IncludeOrders> d;
        if constexpr (IncludeOrders) {
            d.R.resize(N);
            d.T.resize(N);
        }
        Real Rtot = 0.0;
        Real Ttot = 0.0;
        Real R0 = 0.0;
        Real T0 = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            const std::size_t te = i;
            const std::size_t tm = N + i;
            Complex refl_te{};
            Complex refl_tm{};
            Complex tran_te{};
            Complex tran_tm{};
            for (std::size_t channel = 0; channel < incident.count; ++channel) {
                const Complex amplitude = incident.amplitudes[channel];
                const std::size_t col = incident.columns[channel];
                refl_te += S.R(te, col) * amplitude;
                refl_tm += S.R(tm, col) * amplitude;
                tran_te += S.T(te, col) * amplitude;
                tran_tm += S.T(tm, col) * amplitude;
            }
            const Real R =
                (std::norm(refl_te) * weights.reflected[te] +
                 std::norm(refl_tm) * weights.reflected[tm]) /
                incident_flux;
            const Real T =
                (std::norm(tran_te) * weights.transmitted[te] +
                 std::norm(tran_tm) * weights.transmitted[tm]) /
                incident_flux;
            if constexpr (IncludeOrders) {
                d.R[i] = R;
                d.T[i] = T;
            }
            if (i == static_cast<std::size_t>(center_idx)) {
                R0 = R;
                T0 = T;
            }
            Rtot += R;
            Ttot += T;
        }

        d.R0 = R0;
        d.T0 = T0;
        d.R_total = Rtot;
        d.T_total = Ttot;
        d.conservation = Rtot + Ttot;
        out.push_back(std::move(d));
    }
    return out;
}

} // namespace

std::vector<DiffractionResult> compute_stack_efficiencies_for_polarizations(
    const std::vector<LayerModes>& media,
    int harmonic_count,
    int center_idx,
    const std::vector<Polarization>& polarizations) {
    return compute_stack_efficiencies_impl<true>(
        media,
        harmonic_count,
        center_idx,
        polarizations);
}

std::vector<DiffractionTotals> compute_stack_totals_for_polarizations(
    const std::vector<LayerModes>& media,
    int harmonic_count,
    int center_idx,
    const std::vector<Polarization>& polarizations) {
    return compute_stack_efficiencies_impl<false>(
        media,
        harmonic_count,
        center_idx,
        polarizations);
}

SMatrix compute_stack_smatrix(const std::vector<LayerModes>& media) {
    return stack_to_full_smatrix(media);
}

ZeroOrderAmplitudes compute_zero_order_amplitudes(const std::vector<LayerModes>& media,
                                                  int harmonic_count,
                                                  int center_idx) {
    return stack_to_zero_order_amplitudes(media, harmonic_count, center_idx);
}

} // namespace rcwa
