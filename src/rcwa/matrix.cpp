#include "rcwa/matrix.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

#ifdef RCWA_HAS_LAPACKE
#ifdef RCWA_HAS_MKL
#define lapack_complex_float std::complex<float>
#define lapack_complex_double std::complex<double>
#include <mkl_lapacke.h>
#else
#include <lapacke.h>
#endif
#endif

#ifdef RCWA_HAS_CBLAS
#ifdef RCWA_HAS_MKL
#include <mkl_cblas.h>
#else
#include <cblas.h>
#endif
#endif

#ifndef RCWA_HAS_LAPACKE
#error "RCWA requires LAPACKE for solve_linear() and eig()."
#endif

#ifndef RCWA_HAS_CBLAS
#error "RCWA requires CBLAS for dense matrix multiplication."
#endif

namespace rcwa {

namespace {

std::size_t checked_matrix_size(std::size_t rows, std::size_t cols) {
    if (cols != 0 && rows > std::numeric_limits<std::size_t>::max() / cols) {
        throw std::invalid_argument("matrix dimensions are too large");
    }
    return rows * cols;
}

void require_same_shape(const Matrix& a, const Matrix& b, const char* op) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) {
        std::ostringstream message;
        message << op << " expects matching matrix shapes, got "
                << a.rows() << "x" << a.cols() << " and "
                << b.rows() << "x" << b.cols();
        throw std::invalid_argument(message.str());
    }
}

void require_block_in_bounds(const Matrix& m,
                             std::size_t r,
                             std::size_t c,
                             std::size_t nr,
                             std::size_t nc,
                             const char* op) {
    if (r > m.rows() || c > m.cols() || nr > m.rows() - r || nc > m.cols() - c) {
        std::ostringstream message;
        message << op << " range is outside matrix bounds: matrix="
                << m.rows() << "x" << m.cols()
                << ", row=" << r << ", col=" << c
                << ", rows=" << nr << ", cols=" << nc;
        throw std::out_of_range(message.str());
    }
}

void require_row_in_bounds(const Matrix& m, std::size_t r) {
    if (r >= m.rows()) {
        std::ostringstream message;
        message << "matrix row index " << r
                << " is outside row count " << m.rows();
        throw std::out_of_range(message.str());
    }
}

void require_col_in_bounds(const Matrix& m, std::size_t c) {
    if (c >= m.cols()) {
        std::ostringstream message;
        message << "matrix column index " << c
                << " is outside column count " << m.cols();
        throw std::out_of_range(message.str());
    }
}

} // namespace

const char* linear_algebra_backend_detail() {
#ifdef RCWA_HAS_MKL
    return "Intel oneAPI MKL LAPACKE";
#else
    return "LAPACKE";
#endif
}

const char* matrix_multiply_backend_detail() {
#ifdef RCWA_HAS_MKL
    return "Intel oneAPI MKL CBLAS";
#else
    return "CBLAS";
#endif
}

Matrix::Matrix(std::size_t rows, std::size_t cols)
    : rows_(rows), cols_(cols), data_(checked_matrix_size(rows, cols), Complex{}) {}

Matrix::Matrix(std::size_t rows, std::size_t cols, Complex fill)
    : rows_(rows), cols_(cols), data_(checked_matrix_size(rows, cols), fill) {}

Matrix::Matrix(std::size_t rows, std::size_t cols, std::vector<Complex> data)
    : rows_(rows), cols_(cols), data_(std::move(data)) {
    const std::size_t expected = checked_matrix_size(rows, cols);
    if (data_.size() != expected) {
        std::ostringstream message;
        message << "matrix data size must equal rows * cols, got "
                << data_.size() << " values for "
                << rows << "x" << cols;
        throw std::invalid_argument(message.str());
    }
}

Matrix Matrix::zeros(std::size_t rows, std::size_t cols) {
    return {rows, cols};
}

Matrix Matrix::identity(std::size_t n) {
    Matrix out(n, n);
    auto& data = out.data_;
    for (std::size_t i = 0; i < n; ++i) {
        data[i * n + i] = {1.0, 0.0};
    }
    return out;
}

Matrix Matrix::diagonal(const std::vector<Complex>& d) {
    Matrix out(d.size(), d.size());
    auto& data = out.data_;
    const std::size_t n = d.size();
    for (std::size_t i = 0; i < d.size(); ++i) {
        data[i * n + i] = d[i];
    }
    return out;
}

Complex& Matrix::operator()(std::size_t r, std::size_t c) {
    return data_[r * cols_ + c];
}

const Complex& Matrix::operator()(std::size_t r, std::size_t c) const {
    return data_[r * cols_ + c];
}

Matrix Matrix::block(std::size_t r, std::size_t c, std::size_t nr, std::size_t nc) const {
    require_block_in_bounds(*this, r, c, nr, nc, "matrix block");
    Matrix out(nr, nc);
    for (std::size_t i = 0; i < nr; ++i) {
        const auto* src = data_.data() + (r + i) * cols_ + c;
        auto* dst = out.data_.data() + i * nc;
        std::copy_n(src, nc, dst);
    }
    return out;
}

void Matrix::set_block(std::size_t r, std::size_t c, const Matrix& src) {
    require_block_in_bounds(*this, r, c, src.rows(), src.cols(), "matrix set_block");
    for (std::size_t i = 0; i < src.rows(); ++i) {
        const auto* src_row = src.data_.data() + i * src.cols_;
        auto* dst_row = data_.data() + (r + i) * cols_ + c;
        std::copy_n(src_row, src.cols_, dst_row);
    }
}

std::vector<Complex> Matrix::row(std::size_t r) const {
    require_row_in_bounds(*this, r);
    std::vector<Complex> out(cols_);
    std::copy_n(data_.data() + r * cols_, cols_, out.data());
    return out;
}

std::vector<Complex> Matrix::col(std::size_t c) const {
    require_col_in_bounds(*this, c);
    std::vector<Complex> out(rows_);
    for (std::size_t i = 0; i < rows_; ++i) {
        out[i] = data_[i * cols_ + c];
    }
    return out;
}

Matrix add(const Matrix& a, const Matrix& b) {
    require_same_shape(a, b, "matrix addition");
    Matrix out(a.rows(), a.cols());
    const auto& a_data = a.data();
    const auto& b_data = b.data();
    auto& out_data = out.data();
    for (std::size_t i = 0; i < a.size(); ++i) {
        out_data[i] = a_data[i] + b_data[i];
    }
    return out;
}

Matrix subtract(const Matrix& a, const Matrix& b) {
    require_same_shape(a, b, "matrix subtraction");
    Matrix out(a.rows(), a.cols());
    const auto& a_data = a.data();
    const auto& b_data = b.data();
    auto& out_data = out.data();
    for (std::size_t i = 0; i < a.size(); ++i) {
        out_data[i] = a_data[i] - b_data[i];
    }
    return out;
}

Matrix negate(const Matrix& a) {
    Matrix out(a.rows(), a.cols());
    const auto& a_data = a.data();
    auto& out_data = out.data();
    for (std::size_t i = 0; i < a.size(); ++i) {
        out_data[i] = -a_data[i];
    }
    return out;
}

Matrix scale(Complex s, const Matrix& a) {
    Matrix out(a.rows(), a.cols());
    const auto& a_data = a.data();
    auto& out_data = out.data();
    for (std::size_t i = 0; i < a.size(); ++i) {
        out_data[i] = s * a_data[i];
    }
    return out;
}

Matrix multiply(const Matrix& a, const Matrix& b) {
    const std::size_t a_rows = a.rows();
    const std::size_t a_cols = a.cols();
    const std::size_t b_cols = b.cols();
    if (a_cols != b.rows()) {
        std::ostringstream message;
        message << "matrix multiplication expects lhs columns to match rhs rows, got "
                << a_rows << "x" << a_cols << " and "
                << b.rows() << "x" << b.cols();
        throw std::invalid_argument(message.str());
    }
    Matrix out(a_rows, b_cols);
    if (a_rows == 0 || a_cols == 0 || b_cols == 0) {
        return out;
    }
    if (a_rows > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        a_cols > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        b_cols > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("matrix dimensions exceed CBLAS integer range");
    }
    const Complex alpha{1.0, 0.0};
    const Complex beta{0.0, 0.0};
    const Complex* a_ptr = a.data().data();
    const Complex* b_ptr = b.data().data();
    Complex* out_ptr = out.data().data();
    if (b_cols == 1) {
#ifdef RCWA_SINGLE_PRECISION
        cblas_cgemv(
            CblasRowMajor,
            CblasNoTrans,
            static_cast<int>(a_rows),
            static_cast<int>(a_cols),
            &alpha,
            a_ptr,
            static_cast<int>(a_cols),
            b_ptr,
            1,
            &beta,
            out_ptr,
            1);
#else
        cblas_zgemv(
            CblasRowMajor,
            CblasNoTrans,
            static_cast<int>(a_rows),
            static_cast<int>(a_cols),
            &alpha,
            a_ptr,
            static_cast<int>(a_cols),
            b_ptr,
            1,
            &beta,
            out_ptr,
            1);
#endif
        return out;
    }
#ifdef RCWA_SINGLE_PRECISION
    cblas_cgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        static_cast<int>(a_rows),
        static_cast<int>(b_cols),
        static_cast<int>(a_cols),
        &alpha,
        a_ptr,
        static_cast<int>(a_cols),
        b_ptr,
        static_cast<int>(b_cols),
        &beta,
        out_ptr,
        static_cast<int>(b_cols));
#else
    cblas_zgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        static_cast<int>(a_rows),
        static_cast<int>(b_cols),
        static_cast<int>(a_cols),
        &alpha,
        a_ptr,
        static_cast<int>(a_cols),
        b_ptr,
        static_cast<int>(b_cols),
        &beta,
        out_ptr,
        static_cast<int>(b_cols));
#endif
    return out;
}

Matrix multiply_column_block(const Matrix& a,
                             std::size_t column_offset,
                             std::size_t column_count,
                             const Matrix& b) {
    const std::size_t a_rows = a.rows();
    const std::size_t a_cols = a.cols();
    const std::size_t b_cols = b.cols();
    if (column_offset > a_cols || column_count > a_cols - column_offset) {
        throw std::invalid_argument("matrix column block lies outside lhs bounds");
    }
    if (column_count != b.rows()) {
        throw std::invalid_argument(
            "matrix column block multiplication expects rhs rows to match block width");
    }
    Matrix out(a_rows, b_cols);
    if (a_rows == 0 || column_count == 0 || b_cols == 0) {
        return out;
    }
    if (a_rows > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        a_cols > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        column_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        b_cols > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("matrix dimensions exceed CBLAS integer range");
    }
    const Complex alpha{1.0, 0.0};
    const Complex beta{0.0, 0.0};
    const Complex* a_ptr = a.data().data() + column_offset;
    const Complex* b_ptr = b.data().data();
    Complex* out_ptr = out.data().data();
    if (b_cols == 1) {
#ifdef RCWA_SINGLE_PRECISION
        cblas_cgemv(
            CblasRowMajor,
            CblasNoTrans,
            static_cast<int>(a_rows),
            static_cast<int>(column_count),
            &alpha,
            a_ptr,
            static_cast<int>(a_cols),
            b_ptr,
            1,
            &beta,
            out_ptr,
            1);
#else
        cblas_zgemv(
            CblasRowMajor,
            CblasNoTrans,
            static_cast<int>(a_rows),
            static_cast<int>(column_count),
            &alpha,
            a_ptr,
            static_cast<int>(a_cols),
            b_ptr,
            1,
            &beta,
            out_ptr,
            1);
#endif
        return out;
    }
#ifdef RCWA_SINGLE_PRECISION
    cblas_cgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        static_cast<int>(a_rows),
        static_cast<int>(b_cols),
        static_cast<int>(column_count),
        &alpha,
        a_ptr,
        static_cast<int>(a_cols),
        b_ptr,
        static_cast<int>(b_cols),
        &beta,
        out_ptr,
        static_cast<int>(b_cols));
#else
    cblas_zgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        static_cast<int>(a_rows),
        static_cast<int>(b_cols),
        static_cast<int>(column_count),
        &alpha,
        a_ptr,
        static_cast<int>(a_cols),
        b_ptr,
        static_cast<int>(b_cols),
        &beta,
        out_ptr,
        static_cast<int>(b_cols));
#endif
    return out;
}

Matrix transpose(const Matrix& a) {
    const std::size_t rows = a.rows();
    const std::size_t cols = a.cols();
    Matrix out(cols, rows);
    const auto& src = a.data();
    auto& dst = out.data();
    for (std::size_t i = 0; i < rows; ++i) {
        const std::size_t src_base = i * cols;
        for (std::size_t j = 0; j < cols; ++j) {
            dst[j * rows + i] = src[src_base + j];
        }
    }
    return out;
}

Matrix conjugate_transpose(const Matrix& a) {
    const std::size_t rows = a.rows();
    const std::size_t cols = a.cols();
    Matrix out(cols, rows);
    const auto& src = a.data();
    auto& dst = out.data();
    for (std::size_t i = 0; i < rows; ++i) {
        const std::size_t src_base = i * cols;
        for (std::size_t j = 0; j < cols; ++j) {
            dst[j * rows + i] = std::conj(src[src_base + j]);
        }
    }
    return out;
}

Real max_abs(const Matrix& a) {
    Real m = 0.0;
    for (const auto& v : a.data()) {
        m = std::max(m, std::abs(v));
    }
    return m;
}

Real frobenius_norm(const Matrix& a) {
    Real s = 0.0;
    for (const auto& v : a.data()) {
        s += std::norm(v);
    }
    return std::sqrt(s);
}

namespace {

typedef
#ifdef RCWA_SINGLE_PRECISION
    lapack_complex_float
#else
    lapack_complex_double
#endif
        LapackComplex;

LapackComplex make_lapack_complex(Real re, Real im) {
#ifdef RCWA_HAS_MKL
    return LapackComplex{re, im};
#else
#ifdef RCWA_SINGLE_PRECISION
    return lapack_make_complex_float(re, im);
#else
    return lapack_make_complex_double(re, im);
#endif
#endif
}

Real lapack_real(LapackComplex z) {
#ifdef RCWA_HAS_MKL
    return static_cast<Real>(z.real());
#else
#ifdef RCWA_SINGLE_PRECISION
    return lapack_complex_float_real(z);
#else
    return lapack_complex_double_real(z);
#endif
#endif
}

Real lapack_imag(LapackComplex z) {
#ifdef RCWA_HAS_MKL
    return static_cast<Real>(z.imag());
#else
#ifdef RCWA_SINGLE_PRECISION
    return lapack_complex_float_imag(z);
#else
    return lapack_complex_double_imag(z);
#endif
#endif
}

lapack_int lapack_gesv(int matrix_layout,
                       lapack_int n,
                       lapack_int nrhs,
                       LapackComplex* a,
                       lapack_int lda,
                       lapack_int* ipiv,
                       LapackComplex* b,
                       lapack_int ldb) {
#ifdef RCWA_SINGLE_PRECISION
    return LAPACKE_cgesv(matrix_layout, n, nrhs, a, lda, ipiv, b, ldb);
#else
    return LAPACKE_zgesv(matrix_layout, n, nrhs, a, lda, ipiv, b, ldb);
#endif
}

lapack_int lapack_geev(lapack_int n,
                       LapackComplex* a,
                       lapack_int lda,
                       LapackComplex* w,
                       LapackComplex* vr,
                       lapack_int ldvr) {
#ifdef RCWA_SINGLE_PRECISION
    return LAPACKE_cgeev(LAPACK_COL_MAJOR, 'N', 'V', n, a, lda, w, nullptr, n, vr, ldvr);
#else
    return LAPACKE_zgeev(LAPACK_COL_MAJOR, 'N', 'V', n, a, lda, w, nullptr, n, vr, ldvr);
#endif
}

Matrix from_col_major_lapack(const std::vector<LapackComplex>& data,
                             std::size_t rows,
                             std::size_t cols) {
    Matrix out(rows, cols);
    auto& dst = out.data();
    for (std::size_t c = 0; c < cols; ++c) {
        for (std::size_t r = 0; r < rows; ++r) {
            const auto z = data[c * rows + r];
            dst[r * cols + c] = Complex{lapack_real(z), lapack_imag(z)};
        }
    }
    return out;
}

std::vector<LapackComplex> to_col_major_lapack(const Matrix& a) {
    const std::size_t rows = a.rows();
    const std::size_t cols = a.cols();
    std::vector<LapackComplex> out(rows * cols);
    const auto& src = a.data();
    for (std::size_t c = 0; c < cols; ++c) {
        const std::size_t dst_base = c * rows;
        for (std::size_t r = 0; r < rows; ++r) {
            const Complex z = src[r * cols + c];
            out[dst_base + r] = make_lapack_complex(std::real(z), std::imag(z));
        }
    }
    return out;
}

Matrix from_row_major_lapack(std::vector<LapackComplex>&& data,
                             std::size_t rows,
                             std::size_t cols) {
    if constexpr (std::is_same_v<LapackComplex, Complex>) {
        return Matrix(rows, cols, std::move(data));
    }
    Matrix out(rows, cols);
    auto& dst = out.data();
    for (std::size_t i = 0; i < dst.size(); ++i) {
        const auto z = data[i];
        dst[i] = Complex{lapack_real(z), lapack_imag(z)};
    }
    return out;
}

std::vector<LapackComplex> to_row_major_lapack(const Matrix& a) {
    const auto& src = a.data();
    if constexpr (std::is_same_v<LapackComplex, Complex>) {
        return std::vector<LapackComplex>(src.begin(), src.end());
    }
    std::vector<LapackComplex> out(a.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        out[i] = make_lapack_complex(std::real(src[i]), std::imag(src[i]));
    }
    return out;
}

bool all_finite(const Matrix& m) {
    for (const auto& z : m.data()) {
        if (!std::isfinite(std::real(z)) || !std::isfinite(std::imag(z))) {
            return false;
        }
    }
    return true;
}

} // namespace

Matrix solve_linear(const Matrix& A, const Matrix& B) {
    if (A.rows() != A.cols() || A.rows() != B.rows()) {
        throw std::invalid_argument("solve_linear expects A square and compatible with B");
    }
    if (A.rows() > static_cast<std::size_t>(std::numeric_limits<lapack_int>::max()) ||
        B.cols() > static_cast<std::size_t>(std::numeric_limits<lapack_int>::max())) {
        throw std::invalid_argument("matrix dimensions exceed LAPACK integer range");
    }
    if (B.cols() == 0) {
        return Matrix(A.rows(), 0);
    }
    if (!all_finite(A) || !all_finite(B)) {
        throw std::runtime_error("linear solve failed: input matrix contains non-finite values");
    }

    const auto n = static_cast<lapack_int>(A.rows());
    const auto nrhs = static_cast<lapack_int>(B.cols());
    auto a = to_row_major_lapack(A);
    auto b = to_row_major_lapack(B);
    std::vector<lapack_int> ipiv(static_cast<std::size_t>(n));
    const lapack_int info = lapack_gesv(
        LAPACK_ROW_MAJOR,
        n,
        nrhs,
        a.data(),
        n,
        ipiv.data(),
        b.data(),
        nrhs);
    if (info < 0) {
        std::ostringstream message;
        message << "LAPACKE gesv received an invalid argument " << -info
                << " for A=" << A.rows() << "x" << A.cols()
                << ", B=" << B.rows() << "x" << B.cols();
        throw std::runtime_error(message.str());
    }
    if (info > 0) {
        throw std::runtime_error("linear solve failed: matrix is singular");
    }
    Matrix x = from_row_major_lapack(std::move(b), A.rows(), B.cols());
    if (!all_finite(x)) {
        throw std::runtime_error("linear solve failed: non-finite result");
    }
    return x;
}

Eigensystem eig(const Matrix& A) {
    if (A.rows() != A.cols()) {
        throw std::invalid_argument("eig expects a square matrix");
    }
    if (A.rows() > static_cast<std::size_t>(std::numeric_limits<lapack_int>::max())) {
        throw std::invalid_argument("matrix dimensions exceed LAPACK integer range");
    }

    const auto n = static_cast<lapack_int>(A.rows());
    auto a = to_col_major_lapack(A);
    std::vector<LapackComplex> w(static_cast<std::size_t>(n));
    std::vector<LapackComplex> vr(static_cast<std::size_t>(n) * static_cast<std::size_t>(n));
    const lapack_int info = lapack_geev(n, a.data(), n, w.data(), vr.data(), n);
    if (info < 0) {
        throw std::runtime_error("LAPACKE geev received an invalid argument");
    }
    if (info > 0) {
        throw std::runtime_error("complex eigenvalue decomposition failed to converge");
    }

    Eigensystem out;
    out.values.resize(static_cast<std::size_t>(n));
    for (lapack_int i = 0; i < n; ++i) {
        const auto z = w[static_cast<std::size_t>(i)];
        out.values[static_cast<std::size_t>(i)] =
            Complex{lapack_real(z), lapack_imag(z)};
    }
    out.vectors = from_col_major_lapack(vr, A.rows(), A.rows());
    if (!all_finite(out.vectors)) {
        throw std::runtime_error("complex eigenvalue decomposition produced non-finite vectors");
    }
    return out;
}

Matrix inverse(const Matrix& A) {
    return solve_linear(A, Matrix::identity(A.rows()));
}

std::ostream& operator<<(std::ostream& os, const Matrix& m) {
    os << std::fixed << std::setprecision(6);
    for (std::size_t i = 0; i < m.rows(); ++i) {
        os << "[ ";
        for (std::size_t j = 0; j < m.cols(); ++j) {
            const auto& v = m(i, j);
            os << "(" << std::real(v);
            if (std::imag(v) >= 0.0) {
                os << "+";
            }
            os << std::imag(v) << "j)";
            if (j + 1 < m.cols()) {
                os << "  ";
            }
        }
        os << " ]\n";
    }
    return os;
}

} // namespace rcwa
