#include "rcwa/smatrix.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace rcwa {

namespace {

void set_matrix_columns(Matrix& target,
                        std::size_t target_col,
                        const Matrix& source,
                        std::size_t source_col,
                        std::size_t column_count,
                        Complex scale = {1.0, 0.0}) {
    if (target.rows() != source.rows() ||
        target_col > target.cols() || target.cols() - target_col < column_count ||
        source_col > source.cols() || source.cols() - source_col < column_count) {
        throw std::invalid_argument("matrix column copy is outside bounds");
    }
    const std::size_t target_cols = target.cols();
    const std::size_t source_cols = source.cols();
    const auto& src = source.data();
    auto& dst = target.data();
    for (std::size_t r = 0; r < source.rows(); ++r) {
        const std::size_t target_base = r * target_cols + target_col;
        const std::size_t source_base = r * source_cols + source_col;
        for (std::size_t c = 0; c < column_count; ++c) {
            dst[target_base + c] = scale * src[source_base + c];
        }
    }
}

Matrix down_modes_multiply_columns(const LayerModes& modes,
                                   const Matrix& first,
                                   const Matrix& second) {
    const std::size_t state_size = modes.W.rows();
    const std::size_t mode_count = state_size / 2;
    if (first.rows() != mode_count || second.rows() != mode_count) {
        throw std::invalid_argument("down-mode projection expects matching row counts");
    }

    Matrix rhs(mode_count, first.cols() + second.cols());
    rhs.set_block(0, 0, first);
    rhs.set_block(0, first.cols(), second);
    return multiply_column_block(modes.W, 0, mode_count, rhs);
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

using Block2 = std::array<Complex, 4>;

struct LocalSMatrix {
    Block2 S11{};
    Block2 S12{};
    Block2 S21{};
    Block2 S22{};
};

Block2 zero_block() {
    return {};
}

Block2 identity_block() {
    return {Complex{1.0, 0.0}, Complex{}, Complex{}, Complex{1.0, 0.0}};
}

Block2 diagonal_block(Complex a, Complex b) {
    return {a, Complex{}, Complex{}, b};
}

Block2 block_from_matrix(const Matrix& m) {
    if (m.rows() != 2 || m.cols() != 2) {
        throw std::invalid_argument("2x2 block extraction expects a 2x2 matrix");
    }
    return {m(0, 0), m(0, 1), m(1, 0), m(1, 1)};
}

Block2 block_from_matrix(const Matrix& m, std::size_t row, std::size_t col) {
    if (row + 2 > m.rows() || col + 2 > m.cols()) {
        throw std::invalid_argument("2x2 block extraction is outside matrix bounds");
    }
    return {m(row, col), m(row, col + 1), m(row + 1, col), m(row + 1, col + 1)};
}

Matrix matrix_from_block(const Block2& block) {
    Matrix out(2, 2);
    out(0, 0) = block[0];
    out(0, 1) = block[1];
    out(1, 0) = block[2];
    out(1, 1) = block[3];
    return out;
}

Block2 add_block(const Block2& a, const Block2& b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]};
}

Block2 multiply_block(const Block2& a, const Block2& b) {
    return {
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    };
}

Block2 identity_minus_product_block(const Block2& a, const Block2& b) {
    const Block2 p = multiply_block(a, b);
    return {
        Complex{1.0, 0.0} - p[0],
        -p[1],
        -p[2],
        Complex{1.0, 0.0} - p[3],
    };
}

Block2 solve_block(const Block2& A, const Block2& B) {
    const Complex det = A[0] * A[3] - A[1] * A[2];
    if (std::abs(det) < Real{1e-30}) {
        return block_from_matrix(solve_linear(matrix_from_block(A), matrix_from_block(B)));
    }
    return {
        (A[3] * B[0] - A[1] * B[2]) / det,
        (A[3] * B[1] - A[1] * B[3]) / det,
        (-A[2] * B[0] + A[0] * B[2]) / det,
        (-A[2] * B[1] + A[0] * B[3]) / det,
    };
}

LocalSMatrix identity_local_smatrix() {
    return {
        zero_block(),
        identity_block(),
        identity_block(),
        zero_block(),
    };
}

LocalSMatrix local_star_product(const LocalSMatrix& left, const LocalSMatrix& right) {
    const Block2 A1 = identity_minus_product_block(right.S11, left.S22);
    const Block2 D1_R11_L21 = solve_block(A1, multiply_block(right.S11, left.S21));
    const Block2 D1_R12 = solve_block(A1, right.S12);
    const Block2 D2_L21 = add_block(left.S21, multiply_block(left.S22, D1_R11_L21));
    const Block2 D2_L22_R12 = multiply_block(left.S22, D1_R12);

    return {
        add_block(left.S11, multiply_block(left.S12, D1_R11_L21)),
        multiply_block(left.S12, D1_R12),
        multiply_block(right.S21, D2_L21),
        add_block(right.S22, multiply_block(right.S21, D2_L22_R12)),
    };
}

LocalSMatrix local_from_smatrix(const SMatrix& S) {
    return {
        block_from_matrix(S.S11),
        block_from_matrix(S.S12),
        block_from_matrix(S.S21),
        block_from_matrix(S.S22),
    };
}

SMatrix smatrix_from_local(const LocalSMatrix& local) {
    return {
        matrix_from_block(local.S11),
        matrix_from_block(local.S12),
        matrix_from_block(local.S21),
        matrix_from_block(local.S22),
    };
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

SMatrix full_star_product_2x2(const SMatrix& left, const SMatrix& right) {
    return smatrix_from_local(
        local_star_product(local_from_smatrix(left), local_from_smatrix(right)));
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

LocalSMatrix local_interface_smatrix(const LayerModes& left,
                                     const LayerModes& right,
                                     std::size_t harmonic) {
    if (left.is_isotropic_uniform && right.is_isotropic_uniform) {
        const std::size_t N = left.W.rows() / 4;
        const auto rows = local_state_rows(harmonic, N);
        LocalSMatrix S;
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

            const Block2 A{
                left.W(rows[best_a], left_up),
                -right.W(rows[best_a], right_down),
                left.W(rows[best_b], left_up),
                -right.W(rows[best_b], right_down),
            };
            const Block2 B{
                -left.W(rows[best_a], left_down),
                right.W(rows[best_a], right_up),
                -left.W(rows[best_b], left_down),
                right.W(rows[best_b], right_up),
            };
            const Block2 X = solve_block(A, B);
            const std::size_t diag = pol == 0 ? 0 : 3;
            S.S11[diag] = X[0];
            S.S12[diag] = X[1];
            S.S21[diag] = X[2];
            S.S22[diag] = X[3];
        }
        return S;
    }

    const std::size_t N = left.W.rows() / 4;
    const auto rows = local_state_rows(harmonic, N);
    const auto down_cols = local_down_cols(harmonic, N);
    const auto up_cols = local_up_cols(harmonic, N);

    Matrix A(4, 4);
    Matrix B(4, 4);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        for (std::size_t c = 0; c < down_cols.size(); ++c) {
            A(r, c) = left.W(rows[r], up_cols[c]);
            A(r, 2 + c) = -right.W(rows[r], down_cols[c]);
            B(r, c) = -left.W(rows[r], down_cols[c]);
            B(r, 2 + c) = right.W(rows[r], up_cols[c]);
        }
    }

    const Matrix X = solve_linear(A, B);
    return {
        block_from_matrix(X, 0, 0),
        block_from_matrix(X, 0, 2),
        block_from_matrix(X, 2, 0),
        block_from_matrix(X, 2, 2),
    };
}

LocalSMatrix local_propagation_smatrix(const LayerModes& layer, std::size_t harmonic) {
    const std::size_t N = layer.W.rows() / 4;
    const auto& phase = propagation_phase(layer);
    if (phase.size() < 4 * N) {
        throw std::invalid_argument("uniform layer propagation phase storage is incomplete");
    }

    return {
        zero_block(),
        diagonal_block(phase[2 * N + harmonic], phase[3 * N + harmonic]),
        diagonal_block(phase[harmonic], phase[N + harmonic]),
        zero_block(),
    };
}

void set_global_block(Matrix& target,
                      const Block2& block,
                      std::size_t harmonic,
                      std::size_t N) {
    const auto idx = local_block_indices(harmonic, N);
    target(idx[0], idx[0]) = block[0];
    target(idx[0], idx[1]) = block[1];
    target(idx[1], idx[0]) = block[2];
    target(idx[1], idx[1]) = block[3];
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
        const LocalSMatrix local = local_propagation_smatrix(layer, h);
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
    return dense_interface_smatrix(left, right);
}

struct PartialSMatrix {
    Matrix R;
    Matrix T;
    Matrix S12;
    Matrix S22;
    std::vector<std::size_t> output_rows;
};

[[nodiscard]] bool uses_projected_outputs(const std::vector<std::size_t>& output_rows) {
    return !output_rows.empty();
}

[[nodiscard]] std::size_t partial_output_row_count(const PartialSMatrix& partial,
                                                   std::size_t full_rows) {
    return uses_projected_outputs(partial.output_rows) ? partial.output_rows.size() : full_rows;
}

[[nodiscard]] Matrix select_matrix_rows(const Matrix& source,
                                        const std::vector<std::size_t>& rows) {
    if (!uses_projected_outputs(rows)) {
        return source;
    }
    Matrix out(rows.size(), source.cols());
    const auto& src = source.data();
    auto& dst = out.data();
    const std::size_t source_cols = source.cols();
    const std::size_t out_cols = out.cols();
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const std::size_t source_row = rows[r];
        if (source_row >= source.rows()) {
            throw std::invalid_argument("selected output row is outside source matrix bounds");
        }
        for (std::size_t c = 0; c < source_cols; ++c) {
            dst[r * out_cols + c] = src[source_row * source_cols + c];
        }
    }
    return out;
}

[[nodiscard]] std::vector<std::size_t> make_row_lookup(
    std::size_t full_rows,
    const std::vector<std::size_t>& output_rows) {
    if (!uses_projected_outputs(output_rows)) {
        return {};
    }
    std::vector<std::size_t> lookup(full_rows, std::numeric_limits<std::size_t>::max());
    for (std::size_t r = 0; r < output_rows.size(); ++r) {
        const std::size_t source_row = output_rows[r];
        if (source_row >= full_rows) {
            throw std::invalid_argument("selected output row is outside the mode count");
        }
        lookup[source_row] = r;
    }
    return lookup;
}

void set_projected_entry(Matrix& target,
                         std::size_t full_row,
                         std::size_t col,
                         Complex value,
                         const std::vector<std::size_t>& lookup) {
    if (lookup.empty()) {
        target(full_row, col) = value;
        return;
    }
    const std::size_t row = lookup[full_row];
    if (row != std::numeric_limits<std::size_t>::max()) {
        target(row, col) = value;
    }
}

struct LocalScatteringBlocks {
    std::size_t harmonic_count{};
    std::vector<Block2> S11;
    std::vector<Block2> S12;
    std::vector<Block2> S21;
    std::vector<Block2> S22;
};

void require_local_segment_blocks(const LocalScatteringBlocks& segment) {
    const std::size_t N = segment.harmonic_count;
    if (segment.S11.size() != N || segment.S12.size() != N ||
        segment.S21.size() != N || segment.S22.size() != N) {
        throw std::invalid_argument("uniform segment block storage is incomplete");
    }
}

void set_local_block_diagonal(Matrix& target,
                              std::size_t col_offset,
                              const std::vector<Block2>& blocks) {
    const std::size_t N = blocks.size();
    const std::size_t n = 2 * N;
    if (target.rows() != n || col_offset > target.cols() || target.cols() - col_offset < n) {
        throw std::invalid_argument("local block diagonal write is outside matrix bounds");
    }
    for (std::size_t h = 0; h < N; ++h) {
        const Block2& b = blocks[h];
        const std::size_t te = h;
        const std::size_t tm = N + h;
        target(te, col_offset + te) = b[0];
        target(te, col_offset + tm) = b[1];
        target(tm, col_offset + te) = b[2];
        target(tm, col_offset + tm) = b[3];
    }
}

[[nodiscard]] Matrix local_response_columns(const std::vector<Block2>& blocks,
                                            const std::vector<std::size_t>& channels,
                                            const std::vector<std::size_t>& output_rows = {}) {
    const std::size_t N = blocks.size();
    const std::size_t n = 2 * N;
    const std::vector<std::size_t> lookup = make_row_lookup(n, output_rows);
    const std::size_t row_count = uses_projected_outputs(output_rows) ? output_rows.size() : n;
    Matrix out(row_count, channels.size());
    for (std::size_t c = 0; c < channels.size(); ++c) {
        const std::size_t source = channels[c];
        if (source >= n) {
            throw std::invalid_argument("selected incident channel is outside segment size");
        }
        const std::size_t h = source < N ? source : source - N;
        const std::size_t local_col = source < N ? 0 : 1;
        const std::size_t te = h;
        const std::size_t tm = N + h;
        set_projected_entry(out, te, c, blocks[h][local_col], lookup);
        set_projected_entry(out, tm, c, blocks[h][2 + local_col], lookup);
    }
    return out;
}

[[nodiscard]] Matrix local_square_rows(const std::vector<Block2>& blocks,
                                       const std::vector<std::size_t>& output_rows = {}) {
    const std::size_t n = 2 * blocks.size();
    Matrix full = Matrix::zeros(n, n);
    set_local_block_diagonal(full, 0, blocks);
    return select_matrix_rows(full, output_rows);
}

void add_local_block_diagonal(Matrix& target, const std::vector<Block2>& blocks) {
    const std::size_t N = blocks.size();
    const std::size_t n = 2 * N;
    if (target.rows() != n || target.cols() != n) {
        throw std::invalid_argument("local block diagonal add expects a matching square matrix");
    }
    for (std::size_t h = 0; h < N; ++h) {
        const Block2& b = blocks[h];
        const std::size_t te = h;
        const std::size_t tm = N + h;
        target(te, te) += b[0];
        target(te, tm) += b[1];
        target(tm, te) += b[2];
        target(tm, tm) += b[3];
    }
}

std::size_t validate_uniform_segment(const std::vector<LayerModes>& media,
                                     std::size_t start,
                                     std::size_t end) {
    if (start >= end || end >= media.size()) {
        throw std::invalid_argument("uniform segment requires start < end within media");
    }

    const std::size_t state_size = media[start].W.rows();
    if (state_size % 4 != 0 || media[start].W.cols() != state_size) {
        throw std::invalid_argument("uniform segment state matrix must be square 4N x 4N");
    }
    for (std::size_t i = start; i <= end; ++i) {
        if (!is_uniform_transfer(media[i])) {
            throw std::invalid_argument("uniform segment contains a patterned medium");
        }
        if (media[i].W.rows() != state_size || media[i].W.cols() != state_size) {
            throw std::invalid_argument("uniform segment media must have matching dimensions");
        }
    }
    return state_size / 4;
}

template <typename Fn>
std::size_t for_each_uniform_segment_local(const std::vector<LayerModes>& media,
                                           std::size_t start,
                                           std::size_t end,
                                           bool include_start_propagation,
                                           Fn&& fn) {
    const std::size_t N = validate_uniform_segment(media, start, end);
    for (std::size_t h = 0; h < N; ++h) {
        LocalSMatrix local =
            include_start_propagation ? local_propagation_smatrix(media[start], h)
                                      : identity_local_smatrix();
        for (std::size_t i = start; i < end; ++i) {
            local = local_star_product(local, local_interface_smatrix(media[i], media[i + 1], h));
            if (i + 1 < end) {
                local = local_star_product(local, local_propagation_smatrix(media[i + 1], h));
            }
        }
        fn(h, N, local);
    }
    return N;
}

LocalScatteringBlocks uniform_segment_blocks(const std::vector<LayerModes>& media,
                                             std::size_t start,
                                             std::size_t end,
                                             bool include_start_propagation) {
    LocalScatteringBlocks out;
    const std::size_t N = for_each_uniform_segment_local(
        media,
        start,
        end,
        include_start_propagation,
        [&](std::size_t h, std::size_t harmonic_count, const LocalSMatrix& local) {
            if (h == 0) {
                out.S11.resize(harmonic_count);
                out.S12.resize(harmonic_count);
                out.S21.resize(harmonic_count);
                out.S22.resize(harmonic_count);
            }
            out.S11[h] = local.S11;
            out.S12[h] = local.S12;
            out.S21[h] = local.S21;
            out.S22[h] = local.S22;
        });
    out.harmonic_count = N;
    return out;
}

SMatrix uniform_segment_smatrix(const std::vector<LayerModes>& media,
                                std::size_t start,
                                std::size_t end,
                                bool include_start_propagation) {
    const LocalScatteringBlocks segment =
        uniform_segment_blocks(media, start, end, include_start_propagation);
    require_local_segment_blocks(segment);
    const std::size_t N = segment.harmonic_count;
    const std::size_t block = 2 * N;
    SMatrix out;
    out.S11 = Matrix::zeros(block, block);
    out.S12 = Matrix::zeros(block, block);
    out.S21 = Matrix::zeros(block, block);
    out.S22 = Matrix::zeros(block, block);
    set_local_block_diagonal(out.S11, 0, segment.S11);
    set_local_block_diagonal(out.S12, 0, segment.S12);
    set_local_block_diagonal(out.S21, 0, segment.S21);
    set_local_block_diagonal(out.S22, 0, segment.S22);
    return out;
}

Matrix left_multiply_local_blocks(const std::vector<Block2>& blocks, const Matrix& m) {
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
    const std::vector<Block2>& blocks,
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

PartialSMatrix partial_from_terminal_blocks(
    const LocalScatteringBlocks& segment,
    const std::vector<std::size_t>& channels,
    const std::vector<std::size_t>& output_rows = {}) {
    require_local_segment_blocks(segment);
    PartialSMatrix out;
    out.R = local_response_columns(segment.S11, channels, output_rows);
    out.T = local_response_columns(segment.S21, channels, output_rows);
    out.output_rows = output_rows;
    return out;
}

PartialSMatrix partial_from_uniform_segment(
    const LocalScatteringBlocks& segment,
    const std::vector<std::size_t>& channels,
    const std::vector<std::size_t>& output_rows = {}) {
    const std::size_t n = 2 * segment.harmonic_count;
    PartialSMatrix out;
    out.R = local_response_columns(segment.S11, channels, output_rows);
    out.T = local_response_columns(segment.S21, channels);
    out.S12 = local_square_rows(segment.S12, output_rows);
    out.S22 = Matrix::zeros(n, n);
    set_local_block_diagonal(out.S22, 0, segment.S22);
    out.output_rows = output_rows;
    return out;
}

void require_partial_for_uniform_segment(const PartialSMatrix& partial,
                                         const LocalScatteringBlocks& segment,
                                         const char* op) {
    require_local_segment_blocks(segment);
    const std::size_t n = 2 * segment.harmonic_count;
    const std::size_t output_rows = partial_output_row_count(partial, n);
    if (partial.R.rows() != output_rows || partial.T.rows() != n ||
        partial.S12.rows() != output_rows || partial.S12.cols() != n ||
        partial.S22.rows() != n || partial.S22.cols() != n ||
        partial.R.cols() != partial.T.cols()) {
        throw std::invalid_argument(op);
    }
}

void cascade_uniform_segment(PartialSMatrix& partial,
                             bool& initialized,
                             const LocalScatteringBlocks& segment,
                             const std::vector<std::size_t>& channels,
                             const std::vector<std::size_t>& output_rows = {}) {
    if (!initialized) {
        partial = partial_from_uniform_segment(segment, channels, output_rows);
        initialized = true;
        return;
    }
    require_partial_for_uniform_segment(
        partial,
        segment,
        "uniform segment cascade expects matching dimensions");

    const std::size_t n = 2 * segment.harmonic_count;
    const std::size_t incident_count = partial.T.cols();
    const Matrix A = identity_minus_left_multiply_local_blocks(segment.S11, partial.S22);
    Matrix rhs(n, incident_count + n);
    rhs.set_block(0, 0, left_multiply_local_blocks(segment.S11, partial.T));
    set_local_block_diagonal(rhs, incident_count, segment.S12);

    const Matrix D1 = solve_linear(A, rhs);
    const Matrix D1_R11_T = D1.block(0, 0, n, incident_count);
    const Matrix D1_R12 = D1.block(0, incident_count, n, n);

    const Matrix D2_T = partial.T + partial.S22 * D1_R11_T;
    const Matrix D2_S22_R12 = partial.S22 * D1_R12;

    PartialSMatrix out;
    out.R = partial.R + partial.S12 * D1_R11_T;
    out.T = left_multiply_local_blocks(segment.S21, D2_T);
    out.S12 = partial.S12 * D1_R12;
    out.S22 = left_multiply_local_blocks(segment.S21, D2_S22_R12);
    add_local_block_diagonal(out.S22, segment.S22);
    out.output_rows = partial.output_rows;
    partial = std::move(out);
}

void cascade_terminal_uniform_segment(PartialSMatrix& partial,
                                      bool& initialized,
                                      const LocalScatteringBlocks& segment,
                                      const std::vector<std::size_t>& channels,
                                      const std::vector<std::size_t>& output_rows = {}) {
    if (!initialized) {
        partial = partial_from_terminal_blocks(segment, channels, output_rows);
        initialized = true;
        return;
    }
    require_partial_for_uniform_segment(
        partial,
        segment,
        "terminal uniform segment cascade expects matching dimensions");

    const Matrix A = identity_minus_left_multiply_local_blocks(segment.S11, partial.S22);
    const Matrix feedback = solve_linear(
        A,
        left_multiply_local_blocks(segment.S11, partial.T));

    PartialSMatrix out;
    const Matrix reflected = partial.R + partial.S12 * feedback;
    const Matrix full_T = left_multiply_local_blocks(
        segment.S21,
        partial.T + partial.S22 * feedback);
    out.R = partial.output_rows.empty() ? select_matrix_rows(reflected, output_rows) : reflected;
    out.T = select_matrix_rows(full_T, output_rows);
    out.output_rows = partial.output_rows.empty() ? output_rows : partial.output_rows;
    partial = std::move(out);
}

std::size_t uniform_run_end(const std::vector<LayerModes>& media, std::size_t start) {
    std::size_t end = start;
    while (end + 1 < media.size() && is_uniform_transfer(media[end + 1])) {
        ++end;
    }
    return end;
}

PartialSMatrix partial_from_dense_interface(
    const LayerModes& left,
    const LayerModes& right,
    const std::vector<std::size_t>& channels,
    const std::vector<std::size_t>& output_rows = {},
    bool terminal_output = false) {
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
    out.R = select_matrix_rows(
        X.block(0, 0, mode_count, channels.size()),
        output_rows);
    const Matrix transmitted = X.block(mode_count, 0, mode_count, channels.size());
    out.T = terminal_output ? select_matrix_rows(transmitted, output_rows) : transmitted;
    out.S12 = select_matrix_rows(
        X.block(0, channels.size(), mode_count, mode_count),
        output_rows);
    out.S22 = X.block(mode_count, channels.size(), mode_count, mode_count);
    out.output_rows = output_rows;
    return out;
}

void cascade_propagation(PartialSMatrix& partial, const LayerModes& layer) {
    const std::size_t state_size = layer.W.rows();
    const std::size_t n = state_size / 2;
    const std::size_t output_rows = partial_output_row_count(partial, n);
    if (partial.T.rows() != n ||
        partial.S12.rows() != output_rows || partial.S12.cols() != n ||
        partial.S22.rows() != n || partial.S22.cols() != n) {
        throw std::invalid_argument("partial propagation cascade expects matching dimensions");
    }

    partial.T = left_scale_rows_by_phase(layer, 0, partial.T);
    partial.S12 = right_scale_columns_by_phase(layer, n, partial.S12);
    partial.S22 = scale_rows_and_columns_by_phase(layer, 0, n, partial.S22);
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
    const std::size_t output_rows = partial_output_row_count(left, mode_count);
    if (left.R.rows() != output_rows || left.T.rows() != mode_count ||
        left.S12.rows() != output_rows || left.S12.cols() != mode_count ||
        left.S22.rows() != mode_count || left.S22.cols() != mode_count ||
        left.R.cols() != left.T.cols()) {
        throw std::invalid_argument("partial interface cascade expects matching dimensions");
    }

    const Matrix projected = down_modes_multiply_columns(interface_left, left.S22, left.T);

    Matrix A(state_size, state_size);
    set_matrix_columns(A, 0, projected, 0, mode_count);
    add_mode_block(A, 0, 0, interface_left, false);
    set_mode_block(A, 0, mode_count, interface_right, true, {-1.0, 0.0});

    Matrix rhs(state_size, left.T.cols() + mode_count);
    set_matrix_columns(rhs, 0, projected, mode_count, left.T.cols(), {-1.0, 0.0});
    set_mode_block(rhs, 0, left.T.cols(), interface_right, false);

    const Matrix X = solve_linear(A, rhs);
    const Matrix reflected_feedback = X.block(0, 0, mode_count, left.T.cols());
    const Matrix right_feedback = X.block(0, left.T.cols(), mode_count, mode_count);

    PartialSMatrix out;
    out.R = left.R + left.S12 * reflected_feedback;
    out.T = X.block(mode_count, 0, mode_count, left.T.cols());
    out.S12 = left.S12 * right_feedback;
    out.S22 = X.block(mode_count, left.T.cols(), mode_count, mode_count);
    out.output_rows = left.output_rows;
    return out;
}

PartialSMatrix cascade_terminal_dense_interface(const PartialSMatrix& left,
                                                const LayerModes& interface_left,
                                                const LayerModes& interface_right,
                                                const std::vector<std::size_t>& output_rows = {}) {
    const std::size_t state_size = interface_left.W.rows();
    if (interface_right.W.rows() != state_size || interface_left.W.cols() != state_size ||
        interface_right.W.cols() != state_size) {
        throw std::invalid_argument("interface media must have matching modal dimensions");
    }
    const std::size_t mode_count = state_size / 2;
    const std::size_t output_row_count = partial_output_row_count(left, mode_count);
    if (left.R.rows() != output_row_count || left.T.rows() != mode_count ||
        left.S12.rows() != output_row_count || left.S12.cols() != mode_count ||
        left.S22.rows() != mode_count || left.S22.cols() != mode_count ||
        left.R.cols() != left.T.cols()) {
        throw std::invalid_argument(
            "terminal partial interface cascade expects matching dimensions");
    }

    const Matrix projected = down_modes_multiply_columns(interface_left, left.S22, left.T);

    Matrix A(state_size, state_size);
    set_matrix_columns(A, 0, projected, 0, mode_count);
    add_mode_block(A, 0, 0, interface_left, false);
    set_mode_block(A, 0, mode_count, interface_right, true, {-1.0, 0.0});

    Matrix rhs(state_size, left.T.cols());
    set_matrix_columns(rhs, 0, projected, mode_count, left.T.cols(), {-1.0, 0.0});

    const Matrix X = solve_linear(A, rhs);
    const Matrix reflected_feedback = X.block(0, 0, mode_count, left.T.cols());

    PartialSMatrix out;
    const Matrix reflected = left.R + left.S12 * reflected_feedback;
    const Matrix full_T = X.block(mode_count, 0, mode_count, left.T.cols());
    out.R = left.output_rows.empty() ? select_matrix_rows(reflected, output_rows) : reflected;
    out.T = select_matrix_rows(full_T, output_rows);
    out.output_rows = left.output_rows.empty() ? output_rows : left.output_rows;
    return out;
}

PartialSMatrix stack_to_partial_smatrix(const std::vector<LayerModes>& media,
                                        const std::vector<std::size_t>& channels,
                                        const std::vector<std::size_t>& output_rows = {}) {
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
                const LocalScatteringBlocks segment =
                    uniform_segment_blocks(media, pos, run_end, include_start_propagation);
                if (run_end == last) {
                    cascade_terminal_uniform_segment(
                        S,
                        initialized,
                        segment,
                        channels,
                        output_rows);
                } else {
                    cascade_uniform_segment(S, initialized, segment, channels, output_rows);
                }
                pos = run_end;
                continue;
            }
        }

        if (pos != 0) {
            if (!initialized) {
                throw std::logic_error("stack propagation encountered before first interface");
            }
            cascade_propagation(S, media[pos]);
        }
        const bool terminal = pos + 1 == last;
        if (initialized) {
            S = terminal
                ? cascade_terminal_dense_interface(S, media[pos], media[pos + 1], output_rows)
                : cascade_dense_interface(S, media[pos], media[pos + 1]);
        } else {
            S = partial_from_dense_interface(
                media[pos],
                media[pos + 1],
                channels,
                output_rows,
                terminal);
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
    std::size_t pos = 0;
    while (pos < last) {
        if (is_uniform_transfer(media[pos])) {
            const std::size_t run_end = uniform_run_end(media, pos);
            if (run_end > pos) {
                cascade(uniform_segment_smatrix(media, pos, run_end, pos != 0));
                pos = run_end;
                continue;
            }
        }
        if (pos != 0) {
            cascade(propagation_smatrix(media[pos]));
        }
        cascade(interface_smatrix(media[pos], media[pos + 1]));
        ++pos;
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
    std::size_t te_column = 0;
    std::size_t tm_column = 0;
    if (need_te) {
        te_column = plan.channels.size();
        plan.channels.push_back(te0);
    }
    if (need_tm) {
        tm_column = plan.channels.size();
        plan.channels.push_back(tm0);
    }
    if (plan.channels.empty()) {
        return plan;
    }

    plan.incidents.reserve(polarizations.size());
    for (Polarization pol : polarizations) {
        IncidentChannelPlan incident;
        if (pol == Polarization::TE) {
            incident.channels = {te0, 0};
            incident.columns = {te_column, 0};
            incident.amplitudes = {Complex{1.0, 0.0}, Complex{}};
            incident.count = 1;
        } else if (pol == Polarization::TM) {
            incident.channels = {tm0, 0};
            incident.columns = {tm_column, 0};
            incident.amplitudes = {Complex{1.0, 0.0}, Complex{}};
            incident.count = 1;
        } else if (pol == Polarization::Both) {
            const Complex amplitude{1.0 / std::sqrt(2.0), 0.0};
            incident.channels = {te0, tm0};
            incident.columns = {te_column, tm_column};
            incident.amplitudes = {amplitude, amplitude};
            incident.count = 2;
        } else {
            const Complex amplitude{1.0 / std::sqrt(2.0), 0.0};
            const Complex handed_phase =
                pol == Polarization::LCP ? Complex{0.0, 1.0} : Complex{0.0, -1.0};
            incident.channels = {te0, tm0};
            incident.columns = {te_column, tm_column};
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

std::vector<std::size_t> make_observed_output_rows(const FluxWeights& weights,
                                                   std::size_t block) {
    std::vector<std::size_t> rows;
    rows.reserve(block);
    for (std::size_t row = 0; row < block; ++row) {
        if (weights.reflected[row] > Real{0.0} ||
            weights.transmitted[row] > Real{0.0}) {
            rows.push_back(row);
        }
    }
    return rows.size() == block ? std::vector<std::size_t>{} : rows;
}

std::size_t checked_harmonic_count(int harmonic_count, int center_idx, const char* op) {
    if (harmonic_count <= 0 || center_idx < 0 || center_idx >= harmonic_count) {
        throw std::invalid_argument(op);
    }
    return static_cast<std::size_t>(harmonic_count);
}

Real incident_flux_for(const IncidentChannelPlan& incident, const FluxWeights& weights) {
    Real flux = 0.0;
    for (std::size_t i = 0; i < incident.count; ++i) {
        flux += std::norm(incident.amplitudes[i]) * weights.incident[incident.channels[i]];
    }
    return flux < 1e-14 ? Real{1.0} : flux;
}

struct DiffractionOrderPower {
    Real R{};
    Real T{};
};

struct ScatteringMatrixView {
    const std::vector<Complex>& R;
    const std::vector<Complex>& T;
    const std::vector<std::size_t>& row_lookup;
    std::size_t cols{};

    [[nodiscard]] Complex value_at(const std::vector<Complex>& values,
                                   std::size_t row,
                                   std::size_t col) const {
        if (row_lookup.empty()) {
            return values[row * cols + col];
        }
        const std::size_t projected = row_lookup[row];
        return projected == std::numeric_limits<std::size_t>::max()
            ? Complex{}
            : values[projected * cols + col];
    }

    DiffractionOrderPower order_power(const IncidentChannelPlan& incident,
                                      const FluxWeights& weights,
                                      std::size_t te,
                                      std::size_t tm,
                                      Real incident_flux) const {
        Complex refl_te{};
        Complex refl_tm{};
        Complex tran_te{};
        Complex tran_tm{};
        if (incident.count == 1) {
            const std::size_t col = incident.columns[0];
            const Complex amplitude = incident.amplitudes[0];
            refl_te = value_at(R, te, col) * amplitude;
            refl_tm = value_at(R, tm, col) * amplitude;
            tran_te = value_at(T, te, col) * amplitude;
            tran_tm = value_at(T, tm, col) * amplitude;
        } else {
            const std::size_t col0 = incident.columns[0];
            const std::size_t col1 = incident.columns[1];
            const Complex amplitude0 = incident.amplitudes[0];
            const Complex amplitude1 = incident.amplitudes[1];
            refl_te = value_at(R, te, col0) * amplitude0 +
                value_at(R, te, col1) * amplitude1;
            refl_tm = value_at(R, tm, col0) * amplitude0 +
                value_at(R, tm, col1) * amplitude1;
            tran_te = value_at(T, te, col0) * amplitude0 +
                value_at(T, te, col1) * amplitude1;
            tran_tm = value_at(T, tm, col0) * amplitude0 +
                value_at(T, tm, col1) * amplitude1;
        }
        return {
            (std::norm(refl_te) * weights.reflected[te] +
             std::norm(refl_tm) * weights.reflected[tm]) /
                incident_flux,
            (std::norm(tran_te) * weights.transmitted[te] +
             std::norm(tran_tm) * weights.transmitted[tm]) /
                incident_flux,
        };
    }
};

template <bool IncludeOrders>
std::vector<DiffractionOutput<IncludeOrders>> compute_stack_efficiencies_impl(
    const std::vector<LayerModes>& media,
    int harmonic_count,
    int center_idx,
    const std::vector<Polarization>& polarizations) {
    if (media.size() < 2) {
        throw std::invalid_argument("efficiency stack solve expects at least two media");
    }
    const std::size_t N = checked_harmonic_count(
        harmonic_count,
        center_idx,
        "efficiency stack solve received invalid harmonic indices");
    const std::size_t block = 2 * N;
    const std::size_t te0 = static_cast<std::size_t>(center_idx);
    const std::size_t tm0 = N + static_cast<std::size_t>(center_idx);

    const SpectrumSolvePlan plan = make_spectrum_solve_plan(polarizations, te0, tm0);
    if (plan.channels.empty()) {
        return {};
    }

    const FluxWeights weights = make_flux_weights(media, block);
    const std::vector<std::size_t> output_rows = make_observed_output_rows(weights, block);
    const PartialSMatrix S = stack_to_partial_smatrix(media, plan.channels, output_rows);
    const std::vector<std::size_t> row_lookup = make_row_lookup(block, S.output_rows);
    const ScatteringMatrixView scattering{S.R.data(), S.T.data(), row_lookup, S.R.cols()};
    const std::size_t center = static_cast<std::size_t>(center_idx);

    std::vector<DiffractionOutput<IncludeOrders>> out;
    out.reserve(polarizations.size());
    for (const IncidentChannelPlan& incident : plan.incidents) {
        const Real incident_flux = incident_flux_for(incident, weights);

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
            const DiffractionOrderPower power =
                scattering.order_power(incident, weights, te, tm, incident_flux);
            if constexpr (IncludeOrders) {
                d.R[i] = power.R;
                d.T[i] = power.T;
            }
            if (i == center) {
                R0 = power.R;
                T0 = power.T;
            }
            Rtot += power.R;
            Ttot += power.T;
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
