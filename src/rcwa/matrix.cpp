#include "rcwa/computation.hpp"
#include "rcwa/sparse.hpp"
#include "rcwa/matrix.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <optional>
#include <ostream>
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

void requireSameShape(const Matrix& a, const Matrix& b, const char* op) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) {
        std::ostringstream message;
        message << op << " expects matching matrix shapes, got "
                << a.rows() << "x" << a.cols() << " and "
                << b.rows() << "x" << b.cols();
        throw std::invalid_argument(message.str());
    }
}

void requireBlockInBounds(const Matrix& m,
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

}

const char* linearAlgebraBackendDetail() {
#ifdef RCWA_HAS_MKL
    return "Intel oneAPI MKL LAPACKE";
#else
    return "LAPACKE";
#endif
}

const char* matrixMultiplyBackendDetail() {
#ifdef RCWA_HAS_MKL
    return "Intel oneAPI MKL CBLAS";
#else
    return "CBLAS";
#endif
}

Matrix::Matrix(std::size_t rows, std::size_t cols)
    : mRows(rows), mCols(cols), mAllocation(checkedProduct(rows, cols, "matrix")),
      mData(checkedProduct(rows, cols, "matrix"), Complex{}) {}

Matrix::Matrix(std::size_t rows, std::size_t cols, Complex fill)
    : mRows(rows), mCols(cols), mAllocation(checkedProduct(rows, cols, "matrix")),
      mData(checkedProduct(rows, cols, "matrix"), fill) {}

Matrix::Matrix(std::size_t rows, std::size_t cols, std::vector<Complex> data)
    : mRows(rows), mCols(cols), mAllocation(data.capacity()), mData(std::move(data)) {
    const std::size_t expected = checkedProduct(rows, cols, "matrix");
    if (mData.size() != expected) {
        std::ostringstream message;
        message << "matrix data size must equal rows * cols, got "
                << mData.size() << " values for "
                << rows << "x" << cols;
        throw std::invalid_argument(message.str());
    }
}

void MatrixMemoryAccount::acquire(std::size_t bytes) {
    auto value = live.load(std::memory_order_relaxed);
    for (;;) {
        const auto budget = limit.load(std::memory_order_relaxed);
        if (bytes > std::numeric_limits<std::size_t>::max()-value ||
            (budget && (value > budget || bytes > budget-value))) {
            ++rejected;
            throw std::runtime_error("RCWA shared Matrix memory budget exceeded");
        }
        if (live.compare_exchange_weak(value, value+bytes, std::memory_order_relaxed)) break;
    }
    value += bytes;
    auto high = peak.load(std::memory_order_relaxed);
    while (high < value && !peak.compare_exchange_weak(high, value, std::memory_order_relaxed)) {}
}

MatrixAllocation::MatrixAllocation(std::size_t elements)
    : mAccount(currentMatrixMemoryAccount()),
      mBytes(checkedProduct(elements, sizeof(Complex), "matrix bytes")) {
    if (mAccount) mAccount->acquire(mBytes);
}
MatrixAllocation::MatrixAllocation(const MatrixAllocation& other)
    : mAccount(currentMatrixMemoryAccount()), mBytes(other.mBytes) {
    if (!mAccount) mAccount = other.mAccount;
    if (mAccount) mAccount->acquire(mBytes);
}
MatrixAllocation::MatrixAllocation(MatrixAllocation&& other) noexcept
    : mAccount(std::move(other.mAccount)), mBytes(std::exchange(other.mBytes, 0)) {}
MatrixAllocation& MatrixAllocation::operator=(MatrixAllocation other) noexcept {
    mAccount.swap(other.mAccount);
    std::swap(mBytes, other.mBytes);
    return *this;
}
MatrixAllocation::~MatrixAllocation() {
    if (mAccount) mAccount->live.fetch_sub(mBytes, std::memory_order_relaxed);
}

Matrix& Matrix::operator=(Matrix other) noexcept {
    std::swap(mRows, other.mRows);
    std::swap(mCols, other.mCols);
    std::swap(mAllocation, other.mAllocation);
    mData.swap(other.mData);
    return *this;
}

Matrix Matrix::zeros(std::size_t rows, std::size_t cols) {
    return {rows, cols};
}

BandMatrix::BandMatrix(std::size_t order, std::size_t lower, std::size_t upper)
    : mLower(lower), mUpper(upper) {
    const auto limit=static_cast<std::size_t>(std::numeric_limits<lapack_int>::max());
    if (order>limit || (order==0 ? lower!=0 || upper!=0 : lower>=order || upper>=order) ||
        lower>(limit-upper-1)/2)
        throw std::invalid_argument("invalid band matrix dimensions or LAPACK storage size");
    mStorage=Matrix(2*lower+upper+1,order);
}

Complex& BandMatrix::operator()(std::size_t row,std::size_t column) {
    if (row>=rows() || column>=cols() ||
        (row>=column ? row-column>mLower : column-row>mUpper))
        throw std::out_of_range("entry lies outside the matrix band");
    return mStorage(mLower+mUpper+row-column,column);
}

void BandMatrix::setBlock(std::size_t row,std::size_t column,const Matrix& block) {
    if (row>rows() || column>cols() || block.rows()>rows()-row || block.cols()>cols()-column)
        throw std::out_of_range("band matrix block lies outside matrix bounds");
    for (std::size_t r=0;r<block.rows();++r)
        for (std::size_t c=0;c<block.cols();++c) (*this)(row+r,column+c)=block(r,c);
}

Matrix Matrix::identity(std::size_t n) {
    return scaledIdentity(n, {1.0, 0.0});
}

Matrix Matrix::scaledIdentity(std::size_t n, Complex value) {
    Matrix out(n, n);
    auto& data = out.mData;
    for (std::size_t i = 0; i < n; ++i) {
        data[i * n + i] = value;
    }
    return out;
}

Matrix Matrix::diagonal(const std::vector<Complex>& d) {
    Matrix out(d.size(), d.size());
    auto& data = out.mData;
    const std::size_t n = d.size();
    for (std::size_t i = 0; i < d.size(); ++i) {
        data[i * n + i] = d[i];
    }
    return out;
}

Complex& Matrix::operator()(std::size_t r, std::size_t c) {
    return mData[r * mCols + c];
}

const Complex& Matrix::operator()(std::size_t r, std::size_t c) const {
    return mData[r * mCols + c];
}

Matrix Matrix::block(std::size_t r, std::size_t c, std::size_t nr, std::size_t nc) const {
    requireBlockInBounds(*this, r, c, nr, nc, "matrix block");
    Matrix out(nr, nc);
    for (std::size_t i = 0; i < nr; ++i) {
        const auto* src = mData.data() + (r + i) * mCols + c;
        auto* dst = out.mData.data() + i * nc;
        std::copy_n(src, nc, dst);
    }
    return out;
}

void Matrix::setBlock(std::size_t r, std::size_t c, const Matrix& src) {
    requireBlockInBounds(*this, r, c, src.rows(), src.cols(), "matrix set_block");
    for (std::size_t i = 0; i < src.rows(); ++i) {
        const auto* srcRow = src.mData.data() + i * src.mCols;
        auto* dstRow = mData.data() + (r + i) * mCols + c;
        std::copy_n(srcRow, src.mCols, dstRow);
    }
}

void Matrix::reset(std::size_t rows, std::size_t cols, Complex fill) {
    const std::size_t count = checkedProduct(rows, cols, "matrix workspace");
    if (count > mData.capacity()) {
        *this = Matrix(rows, cols, fill);
        return;
    }
    mRows = rows;
    mCols = cols;
    mData.assign(count, fill);
}

void Matrix::resizeForOverwrite(std::size_t rows, std::size_t cols) {
    const std::size_t count = checkedProduct(rows, cols, "matrix workspace");
    if (count > mData.capacity()) {
        *this = Matrix(rows, cols);
        return;
    }
    mRows = rows;
    mCols = cols;
    mData.resize(count);
}

DiagonalOperator::DiagonalOperator(std::vector<Complex> values)
    : mValues(std::move(values)) {}

Matrix DiagonalOperator::toDense() const {
    return Matrix::diagonal(mValues);
}

Matrix adjoint(const Matrix& matrix) {
    Matrix result(matrix.cols(), matrix.rows());
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        for (std::size_t column = 0; column < matrix.cols(); ++column) {
            result(column, row) = std::conj(matrix(row, column));
        }
    }
    return result;
}

Matrix add(const Matrix& a, const Matrix& b) {
    requireSameShape(a, b, "matrix addition");
    Matrix out(a.rows(), a.cols());
    const auto& aData = a.data();
    const auto& bData = b.data();
    auto& outData = out.data();
    for (std::size_t i = 0; i < a.size(); ++i) {
        outData[i] = aData[i] + bData[i];
    }
    return out;
}

Matrix subtract(const Matrix& a, const Matrix& b) {
    requireSameShape(a, b, "matrix subtraction");
    Matrix out(a.rows(), a.cols());
    const auto& aData = a.data();
    const auto& bData = b.data();
    auto& outData = out.data();
    for (std::size_t i = 0; i < a.size(); ++i) {
        outData[i] = aData[i] - bData[i];
    }
    return out;
}

Matrix negate(const Matrix& a) {
    Matrix out(a.rows(), a.cols());
    const auto& aData = a.data();
    auto& outData = out.data();
    for (std::size_t i = 0; i < a.size(); ++i) {
        outData[i] = -aData[i];
    }
    return out;
}

Matrix scale(Complex s, const Matrix& a) {
    Matrix out(a.rows(), a.cols());
    const auto& aData = a.data();
    auto& outData = out.data();
    for (std::size_t i = 0; i < a.size(); ++i) {
        outData[i] = s * aData[i];
    }
    return out;
}

bool detail::isZeroMatrix(const Matrix& matrix) noexcept {
    return std::all_of(matrix.data().begin(), matrix.data().end(),
        [](Complex value) { return value == Complex{}; });
}

Matrix multiply(const Matrix& a, const Matrix& b) {
    const std::size_t aRows = a.rows();
    const std::size_t aCols = a.cols();
    const std::size_t bCols = b.cols();
    if (aCols != b.rows()) {
        std::ostringstream message;
        message << "matrix multiplication expects lhs columns to match rhs rows, got "
                << aRows << "x" << aCols << " and "
                << b.rows() << "x" << b.cols();
        throw std::invalid_argument(message.str());
    }
    if (computationOptions().sparseProducts) {
        if (auto sparse = trySparseMultiply(a, b)) return std::move(*sparse);
    }
    Matrix out(aRows, bCols);
    if (aRows == 0 || aCols == 0 || bCols == 0) {
        return out;
    }
    if (aRows > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        aCols > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        bCols > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("matrix dimensions exceed CBLAS integer range");
    }
    const Complex alpha{1.0, 0.0};
    const Complex beta{0.0, 0.0};
    const Complex* aPtr = a.data().data();
    const Complex* bPtr = b.data().data();
    Complex* outPtr = out.data().data();
    if (bCols == 1) {
#ifdef RCWA_SINGLE_PRECISION
        cblas_cgemv(
            CblasRowMajor,
            CblasNoTrans,
            static_cast<int>(aRows),
            static_cast<int>(aCols),
            &alpha,
            aPtr,
            static_cast<int>(aCols),
            bPtr,
            1,
            &beta,
            outPtr,
            1);
#else
        cblas_zgemv(
            CblasRowMajor,
            CblasNoTrans,
            static_cast<int>(aRows),
            static_cast<int>(aCols),
            &alpha,
            aPtr,
            static_cast<int>(aCols),
            bPtr,
            1,
            &beta,
            outPtr,
            1);
#endif
        return out;
    }
#ifdef RCWA_SINGLE_PRECISION
    cblas_cgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        static_cast<int>(aRows),
        static_cast<int>(bCols),
        static_cast<int>(aCols),
        &alpha,
        aPtr,
        static_cast<int>(aCols),
        bPtr,
        static_cast<int>(bCols),
        &beta,
        outPtr,
        static_cast<int>(bCols));
#else
    cblas_zgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        static_cast<int>(aRows),
        static_cast<int>(bCols),
        static_cast<int>(aCols),
        &alpha,
        aPtr,
        static_cast<int>(aCols),
        bPtr,
        static_cast<int>(bCols),
        &beta,
        outPtr,
        static_cast<int>(bCols));
#endif
    return out;
}

Matrix multiply(const DiagonalOperator& a, const Matrix& b) {
    return leftScaleRows(a.values(), b);
}

Matrix leftScaleRows(
    const std::vector<Complex>& diagonal,
    const Matrix& matrix) {
    if (diagonal.size() != matrix.rows()) {
        std::ostringstream message;
        message << "left diagonal multiplication expects operator size to match "
                << "matrix rows, got " << diagonal.size() << " and "
                << matrix.rows() << "x" << matrix.cols();
        throw std::invalid_argument(message.str());
    }
    Matrix out(matrix.rows(), matrix.cols());
    const auto& source = matrix.data();
    auto& target = out.data();
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        const Complex factor = diagonal[row];
        const std::size_t offset = row * matrix.cols();
        for (std::size_t column = 0; column < matrix.cols(); ++column) {
            target[offset + column] = factor * source[offset + column];
        }
    }
    return out;
}

Matrix multiply(const Matrix& a, const DiagonalOperator& b) {
    return rightScaleColumns(a, b.values());
}

Matrix rightScaleColumns(
    const Matrix& matrix,
    const std::vector<Complex>& diagonal) {
    if (matrix.cols() != diagonal.size()) {
        std::ostringstream message;
        message << "right diagonal multiplication expects operator size to match "
                << "matrix columns, got " << matrix.rows() << "x" << matrix.cols()
                << " and " << diagonal.size();
        throw std::invalid_argument(message.str());
    }
    Matrix out(matrix.rows(), matrix.cols());
    const auto& source = matrix.data();
    auto& target = out.data();
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        const std::size_t offset = row * matrix.cols();
        for (std::size_t column = 0; column < matrix.cols(); ++column) {
            target[offset + column] = source[offset + column] * diagonal[column];
        }
    }
    return out;
}

void multiplyAccumulate(Matrix& target,
                        const Matrix& a,
                        const Matrix& b,
                        Complex alpha) {
    const std::size_t aRows = a.rows();
    const std::size_t aCols = a.cols();
    const std::size_t bCols = b.cols();
    if (aCols != b.rows() || target.rows() != aRows || target.cols() != bCols) {
        std::ostringstream message;
        message << "matrix multiply-accumulate expects target="
                << aRows << "x" << bCols << ", lhs="
                << aRows << "x" << aCols << ", rhs="
                << b.rows() << "x" << bCols << ", got target="
                << target.rows() << "x" << target.cols();
        throw std::invalid_argument(message.str());
    }
    if (aRows == 0 || aCols == 0 || bCols == 0 || alpha == Complex{}) {
        return;
    }
    if (computationOptions().sparseProducts) {
        if (auto sparse = trySparseMultiply(a, b)) {
            for (std::size_t i = 0; i < target.size(); ++i)
                target.data()[i] += alpha * sparse->data()[i];
            return;
        }
    }
    if (aRows > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        aCols > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        bCols > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("matrix dimensions exceed CBLAS integer range");
    }
    const Complex beta{1.0, 0.0};
    const Complex* aPtr = a.data().data();
    const Complex* bPtr = b.data().data();
    Complex* targetPtr = target.data().data();
    if (bCols == 1) {
#ifdef RCWA_SINGLE_PRECISION
        cblas_cgemv(
            CblasRowMajor,
            CblasNoTrans,
            static_cast<int>(aRows),
            static_cast<int>(aCols),
            &alpha,
            aPtr,
            static_cast<int>(aCols),
            bPtr,
            1,
            &beta,
            targetPtr,
            1);
#else
        cblas_zgemv(
            CblasRowMajor,
            CblasNoTrans,
            static_cast<int>(aRows),
            static_cast<int>(aCols),
            &alpha,
            aPtr,
            static_cast<int>(aCols),
            bPtr,
            1,
            &beta,
            targetPtr,
            1);
#endif
        return;
    }
#ifdef RCWA_SINGLE_PRECISION
    cblas_cgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        static_cast<int>(aRows),
        static_cast<int>(bCols),
        static_cast<int>(aCols),
        &alpha,
        aPtr,
        static_cast<int>(aCols),
        bPtr,
        static_cast<int>(bCols),
        &beta,
        targetPtr,
        static_cast<int>(bCols));
#else
    cblas_zgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        static_cast<int>(aRows),
        static_cast<int>(bCols),
        static_cast<int>(aCols),
        &alpha,
        aPtr,
        static_cast<int>(aCols),
        bPtr,
        static_cast<int>(bCols),
        &beta,
        targetPtr,
        static_cast<int>(bCols));
#endif
}

Matrix multiplyColumnBlock(const Matrix& a,
                             std::size_t columnOffset,
                             std::size_t columnCount,
                             const Matrix& b) {
    const std::size_t aRows = a.rows();
    const std::size_t aCols = a.cols();
    const std::size_t bCols = b.cols();
    if (columnOffset > aCols || columnCount > aCols - columnOffset) {
        throw std::invalid_argument("matrix column block lies outside lhs bounds");
    }
    if (columnCount != b.rows()) {
        throw std::invalid_argument(
            "matrix column block multiplication expects rhs rows to match block width");
    }
    Matrix out(aRows, bCols);
    if (aRows == 0 || columnCount == 0 || bCols == 0) {
        return out;
    }
    if (aRows > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        aCols > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        columnCount > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        bCols > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("matrix dimensions exceed CBLAS integer range");
    }
    const Complex alpha{1.0, 0.0};
    const Complex beta{0.0, 0.0};
    const Complex* aPtr = a.data().data() + columnOffset;
    const Complex* bPtr = b.data().data();
    Complex* outPtr = out.data().data();
    if (bCols == 1) {
#ifdef RCWA_SINGLE_PRECISION
        cblas_cgemv(
            CblasRowMajor,
            CblasNoTrans,
            static_cast<int>(aRows),
            static_cast<int>(columnCount),
            &alpha,
            aPtr,
            static_cast<int>(aCols),
            bPtr,
            1,
            &beta,
            outPtr,
            1);
#else
        cblas_zgemv(
            CblasRowMajor,
            CblasNoTrans,
            static_cast<int>(aRows),
            static_cast<int>(columnCount),
            &alpha,
            aPtr,
            static_cast<int>(aCols),
            bPtr,
            1,
            &beta,
            outPtr,
            1);
#endif
        return out;
    }
#ifdef RCWA_SINGLE_PRECISION
    cblas_cgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        static_cast<int>(aRows),
        static_cast<int>(bCols),
        static_cast<int>(columnCount),
        &alpha,
        aPtr,
        static_cast<int>(aCols),
        bPtr,
        static_cast<int>(bCols),
        &beta,
        outPtr,
        static_cast<int>(bCols));
#else
    cblas_zgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        static_cast<int>(aRows),
        static_cast<int>(bCols),
        static_cast<int>(columnCount),
        &alpha,
        aPtr,
        static_cast<int>(aCols),
        bPtr,
        static_cast<int>(bCols),
        &beta,
        outPtr,
        static_cast<int>(bCols));
#endif
    return out;
}

Real maxAbs(const Matrix& a) {
    Real m = 0.0;
    for (const auto& v : a.data()) {
        m = std::max(m, std::abs(v));
    }
    return m;
}

Real maxAbs(const DiagonalOperator& a) {
    Real maximum = 0.0;
    for (const Complex value : a.values()) {
        maximum = std::max(maximum, std::abs(value));
    }
    return maximum;
}

namespace {

typedef
#ifdef RCWA_SINGLE_PRECISION
    lapack_complex_float
#else
    lapack_complex_double
#endif
        LapackComplex;

Real lapackReal(LapackComplex z) {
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

Real lapackImag(LapackComplex z) {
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

lapack_int lapackGetrf(int matrixLayout,
                        lapack_int m,
                        lapack_int n,
                        LapackComplex* a,
                        lapack_int lda,
                        lapack_int* ipiv) {
#ifdef RCWA_SINGLE_PRECISION
    return LAPACKE_cgetrf(matrixLayout, m, n, a, lda, ipiv);
#else
    return LAPACKE_zgetrf(matrixLayout, m, n, a, lda, ipiv);
#endif
}

lapack_int lapackGetrs(int matrixLayout,
                        lapack_int n,
                        lapack_int nrhs,
                        const LapackComplex* a,
                        lapack_int lda,
                        const lapack_int* ipiv,
                        LapackComplex* b,
                        lapack_int ldb,
                        char transpose = 'N') {
#ifdef RCWA_SINGLE_PRECISION
    return LAPACKE_cgetrs(
        matrixLayout, transpose, n, nrhs, a, lda, ipiv, b, ldb);
#else
    return LAPACKE_zgetrs(
        matrixLayout, transpose, n, nrhs, a, lda, ipiv, b, ldb);
#endif
}

lapack_int lapackGecon(int matrixLayout,
                        lapack_int n,
                        const LapackComplex* a,
                        lapack_int lda,
                        Real anorm,
                        Real* reciprocalCondition) {
#ifdef RCWA_SINGLE_PRECISION
    return LAPACKE_cgecon(
        matrixLayout, '1', n, a, lda, anorm, reciprocalCondition);
#else
    return LAPACKE_zgecon(
        matrixLayout, '1', n, a, lda, anorm, reciprocalCondition);
#endif
}

lapack_int lapackGeevWork(lapack_int n,
                           LapackComplex* a,
                           lapack_int lda,
                           LapackComplex* w,
                           LapackComplex* vr,
                           lapack_int ldvr,
                           LapackComplex* work,
                           lapack_int lwork,
                           Real* rwork) {
#ifdef RCWA_SINGLE_PRECISION
    return LAPACKE_cgeev_work(
        LAPACK_COL_MAJOR,
        'N',
        'V',
        n,
        a,
        lda,
        w,
        nullptr,
        n,
        vr,
        ldvr,
        work,
        lwork,
        rwork);
#else
    return LAPACKE_zgeev_work(
        LAPACK_COL_MAJOR,
        'N',
        'V',
        n,
        a,
        lda,
        w,
        nullptr,
        n,
        vr,
        ldvr,
        work,
        lwork,
        rwork);
#endif
}

lapack_int lapackRealGeevWork(lapack_int n,
                              Real* a,
                              Real* realValues,
                              Real* imagValues,
                              Real* vectors,
                              Real* work,
                              lapack_int lwork) {
#ifdef RCWA_SINGLE_PRECISION
    return LAPACKE_sgeev_work(
        LAPACK_COL_MAJOR,
        'N',
        'V',
        n,
        a,
        n,
        realValues,
        imagValues,
        nullptr,
        n,
        vectors,
        n,
        work,
        lwork);
#else
    return LAPACKE_dgeev_work(
        LAPACK_COL_MAJOR,
        'N',
        'V',
        n,
        a,
        n,
        realValues,
        imagValues,
        nullptr,
        n,
        vectors,
        n,
        work,
        lwork);
#endif
}

void copyToColMajorLapack(const Matrix& source,
                           std::vector<LapackComplex>& destination) {
    const std::size_t rows = source.rows();
    const std::size_t cols = source.cols();
    destination.resize(rows * cols);
    const auto& src = source.data();
    // Use column-major LAPACK with a tiled transpose to avoid LAPACKE row-major copies.
    constexpr std::size_t tileSize = 32;
    for (std::size_t r0 = 0; r0 < rows; r0 += tileSize) {
        const std::size_t rEnd = std::min(rows, r0 + tileSize);
        for (std::size_t c0 = 0; c0 < cols; c0 += tileSize) {
            const std::size_t cEnd = std::min(cols, c0 + tileSize);
            for (std::size_t r = r0; r < rEnd; ++r) {
                const std::size_t srcBase = r * cols;
                for (std::size_t c = c0; c < cEnd; ++c) {
                    const Complex z = src[srcBase + c];
#ifdef RCWA_HAS_MKL
                    destination[c * rows + r] = z;
#else
#ifdef RCWA_SINGLE_PRECISION
                    destination[c * rows + r] =
                        lapack_make_complex_float(std::real(z), std::imag(z));
#else
                    destination[c * rows + r] =
                        lapack_make_complex_double(std::real(z), std::imag(z));
#endif
#endif
                }
            }
        }
    }
}

Matrix fromColMajorLapack(const std::vector<LapackComplex>& data,
                           std::size_t rows,
                           std::size_t cols) {
    Matrix out(rows, cols);
    auto& dst = out.data();
    constexpr std::size_t tileSize = 32;
    for (std::size_t r0 = 0; r0 < rows; r0 += tileSize) {
        const std::size_t rEnd = std::min(rows, r0 + tileSize);
        for (std::size_t c0 = 0; c0 < cols; c0 += tileSize) {
            const std::size_t cEnd = std::min(cols, c0 + tileSize);
            for (std::size_t r = r0; r < rEnd; ++r) {
                const std::size_t dstBase = r * cols;
                for (std::size_t c = c0; c < cEnd; ++c) {
                    const auto z = data[c * rows + r];
#ifdef RCWA_HAS_MKL
                    dst[dstBase + c] = z;
#else
                    dst[dstBase + c] =
                        Complex{lapackReal(z), lapackImag(z)};
#endif
                }
            }
        }
    }
    return out;
}

bool allFinite(const Matrix& m) {
    for (const auto& z : m.data()) {
        if (!std::isfinite(std::real(z)) || !std::isfinite(std::imag(z))) {
            return false;
        }
    }
    return true;
}

Real lapackComplexOneAbs(Complex value) noexcept {
    return std::abs(std::real(value)) + std::abs(std::imag(value));
}

Real matrixOneNorm(const Matrix& matrix) {
    Real norm = 0.0;
    for (std::size_t col = 0; col < matrix.cols(); ++col) {
        Real sum = 0.0;
        for (std::size_t row = 0; row < matrix.rows(); ++row) {
            sum += lapackComplexOneAbs(matrix(row, col));
        }
        norm = std::max(norm, sum);
    }
    return norm;
}

struct LinearSolveWorkspace {
    std::vector<LapackComplex> a;
    std::vector<LapackComplex> b;
    std::vector<lapack_int> pivots;
};

struct EigenWorkspace {
    std::vector<LapackComplex> a;
    std::vector<LapackComplex> values;
    std::vector<LapackComplex> vectors;
    std::vector<LapackComplex> work;
    std::vector<Real> realWork;
    std::vector<std::pair<lapack_int, lapack_int>> optimalWorkSizes;
};

struct RealEigenWorkspace {
    std::vector<Real> a;
    std::vector<Real> realValues;
    std::vector<Real> imagValues;
    std::vector<Real> vectors;
    std::vector<Real> work;
    std::vector<std::pair<lapack_int, lapack_int>> optimalWorkSizes;
};

thread_local LinearSolveWorkspace linearSolveWorkspace;
thread_local EigenWorkspace eigenWorkspace;
thread_local RealEigenWorkspace realEigenWorkspace;

lapack_int optimalGeevWorkSize(EigenWorkspace& workspace,
                                lapack_int n,
                                LapackComplex* a,
                                LapackComplex* values,
                                LapackComplex* vectors) {
    for (const auto& [cachedN, cachedSize] : workspace.optimalWorkSizes) {
        if (cachedN == n) {
            return cachedSize;
        }
    }

    LapackComplex query{};
    workspace.realWork.resize(std::max<std::size_t>(1, 2 * static_cast<std::size_t>(n)));
    const lapack_int info = lapackGeevWork(
        n,
        a,
        n,
        values,
        vectors,
        n,
        &query,
        -1,
        workspace.realWork.data());
    if (info != 0) {
        throw std::runtime_error("LAPACKE geev workspace query failed");
    }
    const auto requested = static_cast<lapack_int>(std::max<Real>(
        Real{2} * static_cast<Real>(n),
        lapackReal(query)));
    workspace.optimalWorkSizes.emplace_back(n, requested);
    return requested;
}

lapack_int optimalRealGeevWorkSize(RealEigenWorkspace& workspace,
                                   lapack_int n,
                                   Real* a,
                                   Real* realValues,
                                   Real* imagValues,
                                   Real* vectors) {
    for (const auto& [cachedN, cachedSize] : workspace.optimalWorkSizes) {
        if (cachedN == n) {
            return cachedSize;
        }
    }

    Real query{};
    const lapack_int info = lapackRealGeevWork(
        n,
        a,
        realValues,
        imagValues,
        vectors,
        &query,
        -1);
    if (info != 0) {
        throw std::runtime_error("LAPACKE real geev workspace query failed");
    }
    const auto requested = static_cast<lapack_int>(std::max<Real>(
        Real{4} * static_cast<Real>(n),
        query));
    workspace.optimalWorkSizes.emplace_back(n, requested);
    return requested;
}

bool matrixIsExactlyReal(const Matrix& matrix) {
    return std::all_of(
        matrix.data().begin(),
        matrix.data().end(),
        [](Complex value) { return std::imag(value) == Real{0}; });
}

Eigensystem realEig(const Matrix& A) {
    const std::size_t size = A.rows();
    const auto n = static_cast<lapack_int>(size);
    auto& workspace = realEigenWorkspace;
    workspace.a.resize(size * size);
    const auto& source = A.data();
    constexpr std::size_t tileSize = 32;
    for (std::size_t r0 = 0; r0 < size; r0 += tileSize) {
        const std::size_t rEnd = std::min(size, r0 + tileSize);
        for (std::size_t c0 = 0; c0 < size; c0 += tileSize) {
            const std::size_t cEnd = std::min(size, c0 + tileSize);
            for (std::size_t r = r0; r < rEnd; ++r) {
                const std::size_t sourceBase = r * size;
                for (std::size_t c = c0; c < cEnd; ++c) {
                    workspace.a[c * size + r] = std::real(source[sourceBase + c]);
                }
            }
        }
    }
    workspace.realValues.resize(size);
    workspace.imagValues.resize(size);
    workspace.vectors.resize(size * size);
    const lapack_int lwork = optimalRealGeevWorkSize(
        workspace,
        n,
        workspace.a.data(),
        workspace.realValues.data(),
        workspace.imagValues.data(),
        workspace.vectors.data());
    workspace.work.resize(static_cast<std::size_t>(lwork));
    const lapack_int info = lapackRealGeevWork(
        n,
        workspace.a.data(),
        workspace.realValues.data(),
        workspace.imagValues.data(),
        workspace.vectors.data(),
        workspace.work.data(),
        lwork);
    if (info < 0) {
        throw std::runtime_error("LAPACKE real geev received an invalid argument");
    }
    if (info > 0) {
        throw std::runtime_error("real eigenvalue decomposition failed to converge");
    }

    Eigensystem out;
    out.values.resize(size);
    out.vectors = Matrix(size, size);
    auto& vectors = out.vectors.data();
    std::size_t column = 0;
    while (column < size) {
        const Real imag = workspace.imagValues[column];
        out.values[column] = {workspace.realValues[column], imag};
        if (imag == Real{0}) {
            for (std::size_t row = 0; row < size; ++row) {
                vectors[row * size + column] = {
                    workspace.vectors[column * size + row],
                    Real{0}};
            }
            ++column;
            continue;
        }
        if (!(imag > Real{0}) || column + 1 >= size ||
            workspace.imagValues[column + 1] != -imag) {
            throw std::runtime_error(
                "real eigenvalue decomposition returned a malformed conjugate pair");
        }
        out.values[column + 1] = {
            workspace.realValues[column + 1],
            workspace.imagValues[column + 1]};
        for (std::size_t row = 0; row < size; ++row) {
            const Real realPart = workspace.vectors[column * size + row];
            const Real imagPart = workspace.vectors[(column + 1) * size + row];
            vectors[row * size + column] = {realPart, imagPart};
            vectors[row * size + column + 1] = {realPart, -imagPart};
        }
        column += 2;
    }
    if (!allFinite(out.vectors)) {
        throw std::runtime_error(
            "real eigenvalue decomposition produced non-finite vectors");
    }
    return out;
}

std::optional<Matrix> solveLinearImpl(const Matrix& A,
                                       const Matrix& B,
                                       std::optional<Real> minimumReciprocalCondition) {
    const auto n = static_cast<lapack_int>(A.rows());
    const auto nrhs = static_cast<lapack_int>(B.cols());
    auto& workspace = linearSolveWorkspace;
    copyToColMajorLapack(A, workspace.a);
    copyToColMajorLapack(B, workspace.b);
    workspace.pivots.resize(static_cast<std::size_t>(n));

    const lapack_int factorInfo = lapackGetrf(
        LAPACK_COL_MAJOR,
        n,
        n,
        workspace.a.data(),
        n,
        workspace.pivots.data());
    if (factorInfo < 0) {
        throw std::runtime_error("LAPACKE getrf received an invalid argument");
    }
    if (factorInfo > 0) {
        if (minimumReciprocalCondition) {
            return std::nullopt;
        }
        throw std::runtime_error("linear solve failed: matrix is singular");
    }

    if (minimumReciprocalCondition) {
        Real reciprocalCondition{};
        const lapack_int conditionInfo = lapackGecon(
            LAPACK_COL_MAJOR,
            n,
            workspace.a.data(),
            n,
            matrixOneNorm(A),
            &reciprocalCondition);
        if (conditionInfo != 0 || !std::isfinite(reciprocalCondition) ||
            reciprocalCondition < *minimumReciprocalCondition) {
            return std::nullopt;
        }
    }

    const lapack_int solveInfo = lapackGetrs(
        LAPACK_COL_MAJOR,
        n,
        nrhs,
        workspace.a.data(),
        n,
        workspace.pivots.data(),
        workspace.b.data(),
        n);
    if (solveInfo != 0) {
        throw std::runtime_error("LAPACKE getrs failed to solve the factored system");
    }
    Matrix solution = fromColMajorLapack(workspace.b, A.rows(), B.cols());
    if (!allFinite(solution)) {
        throw std::runtime_error("linear solve failed: non-finite result");
    }
    return solution;
}

bool isDiagonalMatrix(const Matrix& matrix) {
    const auto size = matrix.rows();
    const auto& entries = matrix.data();
    for (std::size_t row = 0; row < size; ++row) {
        for (std::size_t column = 0; column < size; ++column) {
            if (row != column && entries[row * size + column] != Complex{}) {
                return false;
            }
        }
    }
    return true;
}

// Immutable column-major factors owned by an autodiff solve node. The forward
// solve and every reverse solve share LU, but use separate RHS workspaces.
class AdjointLu {
public:
    explicit AdjointLu(const Matrix& matrix)
        : mAllocation(matrix.size()) {
        if(matrix.empty() || matrix.rows()!=matrix.cols() ||
            matrix.rows()>static_cast<std::size_t>(std::numeric_limits<lapack_int>::max()))
            throw std::invalid_argument("autodiff LU requires a supported nonempty square matrix");
        mSize=static_cast<lapack_int>(matrix.rows());
        copyToColMajorLapack(matrix,mFactors);
        mPivots.resize(matrix.rows());
        const auto info=lapackGetrf(LAPACK_COL_MAJOR,mSize,mSize,mFactors.data(),mSize,mPivots.data());
        if(info<0) throw std::runtime_error("autodiff getrf received an invalid argument");
        if(info>0) throw std::runtime_error("linear solve failed: matrix is singular");
    }

    Matrix solve(const Matrix& rhs,bool conjugateTranspose=false) const {
        if(rhs.rows()!=static_cast<std::size_t>(mSize) ||
            rhs.cols()>static_cast<std::size_t>(std::numeric_limits<lapack_int>::max()))
            throw std::invalid_argument("autodiff solve has incompatible right-hand side");
        if(rhs.cols()==0) return Matrix(rhs.rows(),0);
        if(!allFinite(rhs)) throw std::runtime_error("autodiff solve has non-finite right-hand side");
        auto& scratch=linearSolveWorkspace.b;
        copyToColMajorLapack(rhs,scratch);
        const auto info=lapackGetrs(LAPACK_COL_MAJOR,mSize,static_cast<lapack_int>(rhs.cols()),
            mFactors.data(),mSize,mPivots.data(),scratch.data(),mSize,conjugateTranspose?'C':'N');
        if(info!=0) throw std::runtime_error("autodiff getrs failed");
        auto result=fromColMajorLapack(scratch,rhs.rows(),rhs.cols());
        if(!allFinite(result)) throw std::runtime_error("linear solve failed: non-finite result");
        return result;
    }
private:
    MatrixAllocation mAllocation;
    lapack_int mSize{};
    std::vector<LapackComplex> mFactors;
    std::vector<lapack_int> mPivots;
};

Matrix solveDiagonal(const Matrix& matrix, const Matrix& rhs) {
    Matrix solution = rhs;
    auto& entries = solution.data();
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        const Complex pivot = matrix(row, row);
        if (pivot == Complex{}) {
            throw std::runtime_error("linear solve failed: matrix is singular");
        }
        for (std::size_t column = 0; column < rhs.cols(); ++column) {
            // Divide directly: forming 1/pivot can overflow even when the
            // solution is representable (small pivot and small RHS).
            entries[row * rhs.cols() + column] /= pivot;
        }
    }
    if (!allFinite(solution)) {
        throw std::runtime_error("linear solve failed: non-finite result");
    }
    return solution;
}

}

Matrix solveLinear(const Matrix& A, const Matrix& B) {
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
    if (!allFinite(A) || !allFinite(B)) {
        throw std::runtime_error("linear solve failed: input matrix contains non-finite values");
    }

    if (isDiagonalMatrix(A)) {
        return solveDiagonal(A, B);
    }
    return std::move(*solveLinearImpl(A, B, std::nullopt));
}

Matrix solveLinear(const BandMatrix& A,const Matrix& B) {
    if (A.rows()!=B.rows() || B.cols()>static_cast<std::size_t>(std::numeric_limits<lapack_int>::max()))
        throw std::invalid_argument("band solve expects compatible RHS dimensions within LAPACK range");
    if (!allFinite(A.storage()) || !allFinite(B))
        throw std::runtime_error("band solve failed: input contains non-finite values");
    if (A.rows()==0 || B.cols()==0) return Matrix(A.rows(),B.cols());
    auto& workspace=linearSolveWorkspace;
    copyToColMajorLapack(A.storage(),workspace.a);
    copyToColMajorLapack(B,workspace.b);
    const auto n=static_cast<lapack_int>(A.rows());
    workspace.pivots.resize(A.rows());
#ifdef RCWA_SINGLE_PRECISION
    const auto info=LAPACKE_cgbsv(
#else
    const auto info=LAPACKE_zgbsv(
#endif
        LAPACK_COL_MAJOR,n,static_cast<lapack_int>(A.lowerBandwidth()),
        static_cast<lapack_int>(A.upperBandwidth()),static_cast<lapack_int>(B.cols()),
        workspace.a.data(),static_cast<lapack_int>(A.storage().rows()),
        workspace.pivots.data(),workspace.b.data(),n);
    if (info<0) throw std::runtime_error("LAPACKE gbsv received an invalid argument");
    if (info>0) throw std::runtime_error("band solve failed: matrix is singular");
    Matrix result=fromColMajorLapack(workspace.b,B.rows(),B.cols());
    if (!allFinite(result)) throw std::runtime_error("band solve failed: non-finite result");
    return result;
}

std::optional<Matrix> trySolveLinearWellConditioned(
    const Matrix& A,
    const Matrix& B,
    Real minimumReciprocalCondition) {
    if (A.rows() != A.cols() || A.rows() != B.rows()) {
        throw std::invalid_argument(
            "conditioned linear solve expects A square and compatible with B");
    }
    if (!(minimumReciprocalCondition >= Real{0}) ||
        !std::isfinite(minimumReciprocalCondition)) {
        throw std::invalid_argument(
            "minimum reciprocal condition must be finite and non-negative");
    }
    if (A.rows() > static_cast<std::size_t>(std::numeric_limits<lapack_int>::max()) ||
        B.cols() > static_cast<std::size_t>(std::numeric_limits<lapack_int>::max())) {
        throw std::invalid_argument("matrix dimensions exceed LAPACK integer range");
    }
    if (B.cols() == 0) {
        return Matrix(A.rows(), 0);
    }
    if (!allFinite(A) || !allFinite(B)) {
        return std::nullopt;
    }
    return solveLinearImpl(A, B, minimumReciprocalCondition);
}

Matrix solveConsistentLinear(const Matrix& A, const Matrix& B) {
    const Real tolerance = Real{64} * std::numeric_limits<Real>::epsilon();
    if (auto regular = trySolveLinearWellConditioned(A, B, tolerance)) {
        return std::move(*regular);
    }
    if (!allFinite(A) || !allFinite(B)) {
        throw std::invalid_argument("consistent linear solve requires finite matrices");
    }
    // Modal normalizations can span many orders of magnitude. Equilibrate
    // before distinguishing a redundant equation from a small physical mode.
    Matrix balanced = A, rhsBalanced = B;
    for (std::size_t row = 0; row < A.rows(); ++row) {
        Real norm{};
        for (std::size_t col = 0; col < A.cols(); ++col) { norm = std::max(norm, std::abs(A(row, col))); }
        if (norm == 0) { continue; }
        for (std::size_t col = 0; col < A.cols(); ++col) { balanced(row, col) /= norm; }
        for (std::size_t col = 0; col < B.cols(); ++col) { rhsBalanced(row, col) /= norm; }
    }
    std::vector<Complex> columnScale(A.cols(), Complex{1});
    for (std::size_t col = 0; col < A.cols(); ++col) {
        Real norm{};
        for (std::size_t row = 0; row < A.rows(); ++row) { norm = std::max(norm, std::abs(balanced(row, col))); }
        if (norm == 0) { continue; }
        columnScale[col] = Real{1} / norm;
        for (std::size_t row = 0; row < A.rows(); ++row) { balanced(row, col) /= norm; }
    }
    if (auto regular = trySolveLinearWellConditioned(balanced, rhsBalanced, tolerance)) {
        return leftScaleRows(columnScale, *regular);
    }
    std::vector<LapackComplex> a, b;
    copyToColMajorLapack(balanced, a);
    copyToColMajorLapack(rhsBalanced, b);
    const auto n = static_cast<lapack_int>(A.rows());
    const auto rhs = static_cast<lapack_int>(B.cols());
    std::vector<Real> singular(A.rows());
    lapack_int rank{};
#ifdef RCWA_SINGLE_PRECISION
    const auto info = LAPACKE_cgelsd(LAPACK_COL_MAJOR, n, n, rhs, a.data(), n,
        b.data(), n, singular.data(), tolerance, &rank);
#else
    const auto info = LAPACKE_zgelsd(LAPACK_COL_MAJOR, n, n, rhs, a.data(), n,
        b.data(), n, singular.data(), tolerance, &rank);
#endif
    if (info != 0) { throw std::runtime_error("minimum-norm modal constraint solve failed"); }
    Matrix result = fromColMajorLapack(b, A.rows(), B.cols());
    const Real residual = maxAbs(balanced * result - rhsBalanced);
    if (!allFinite(result) || residual > Real{1024} * tolerance * std::max(maxAbs(rhsBalanced), std::numeric_limits<Real>::min())) {
        std::ostringstream message;
        message << "singular modal constraints are inconsistent (rank " << rank << '/' << n
                << ", residual " << residual << ", rhs " << maxAbs(B) << ", matrix " << maxAbs(A)
                << "); increase the Fourier or aperture mode resolution";
        throw std::runtime_error(message.str());
    }
    return leftScaleRows(columnScale, result);
}

LuPanel factorLuPanel(const Matrix &panel) {
    if (panel.rows() < panel.cols() || panel.empty() || !allFinite(panel))
        throw std::invalid_argument("LU panel must be finite, tall and nonempty");
    if (panel.rows() > static_cast<std::size_t>(std::numeric_limits<lapack_int>::max()))
        throw std::invalid_argument("LU panel too large");
    std::vector<LapackComplex> a;
    copyToColMajorLapack(panel, a);
    std::vector<lapack_int> piv(panel.cols());
    const auto m = static_cast<lapack_int>(panel.rows()), n = static_cast<lapack_int>(panel.cols());
#ifdef RCWA_SINGLE_PRECISION
    auto info = LAPACKE_cgetrf(LAPACK_COL_MAJOR, m, n, a.data(), m, piv.data());
#else
    auto info = LAPACKE_zgetrf(LAPACK_COL_MAJOR, m, n, a.data(), m, piv.data());
#endif
    if (info > 0)
        throw std::runtime_error("singular disk LU panel");
    if (info < 0)
        throw std::runtime_error("invalid disk LU panel argument");
    LuPanel result;
    result.factors = fromColMajorLapack(a, panel.rows(), panel.cols());
    for (auto p : piv)
        result.pivots.push_back(static_cast<std::size_t>(p - 1));
    return result;
}
Matrix solveTriangular(const Matrix &a, const Matrix &rhs, bool lower, bool unitDiagonal) {
    if (a.rows() != a.cols() || a.rows() != rhs.rows() || !allFinite(a) || !allFinite(rhs))
        throw std::invalid_argument("invalid triangular solve");
    if (a.empty() || rhs.empty())
        return rhs;
    if (std::max(a.rows(), rhs.cols()) >
        static_cast<std::size_t>(std::numeric_limits<lapack_int>::max()))
        throw std::invalid_argument("triangular solve exceeds LAPACK integer range");
    std::vector<LapackComplex> aa, bb;
    copyToColMajorLapack(a, aa);
    copyToColMajorLapack(rhs, bb);
    const auto n = static_cast<lapack_int>(a.rows()), nrhs = static_cast<lapack_int>(rhs.cols());
#ifdef RCWA_SINGLE_PRECISION
    const auto info = LAPACKE_ctrtrs(LAPACK_COL_MAJOR, lower ? 'L' : 'U', 'N', unitDiagonal ? 'U' : 'N',
                                     n, nrhs, aa.data(), n, bb.data(), n);
#else
    const auto info = LAPACKE_ztrtrs(LAPACK_COL_MAJOR, lower ? 'L' : 'U', 'N', unitDiagonal ? 'U' : 'N',
                                     n, nrhs, aa.data(), n, bb.data(), n);
#endif
    if (info != 0)
        throw std::runtime_error("triangular solve failed or is singular");
    return fromColMajorLapack(bb, a.rows(), rhs.cols());
}
SingularSystem singularSystem(const Matrix& a) {
    if (a.empty() || !allFinite(a) ||
        std::max(a.rows(),a.cols())>static_cast<std::size_t>(std::numeric_limits<lapack_int>::max()))
        throw std::invalid_argument("SVD requires a finite nonempty matrix within LAPACK dimensions");
    Matrix input=a;
    const auto m=static_cast<lapack_int>(a.rows()),n=static_cast<lapack_int>(a.cols());
    SingularSystem result{Matrix(a.rows(),a.rows()),Matrix(a.cols(),a.cols()),
        std::vector<Real>(std::min(m,n))};
    std::vector<Real> superb(std::max(1,std::min(m,n)-1));
#ifdef RCWA_SINGLE_PRECISION
    const auto info=LAPACKE_cgesvd(LAPACK_ROW_MAJOR,'A','A',m,n,input.data().data(),n,
        result.values.data(),result.left.data().data(),m,result.rightAdjoint.data().data(),n,superb.data());
#else
    const auto info=LAPACKE_zgesvd(LAPACK_ROW_MAJOR,'A','A',m,n,input.data().data(),n,
        result.values.data(),result.left.data().data(),m,result.rightAdjoint.data().data(),n,superb.data());
#endif
    if (info!=0) throw std::runtime_error("singular vector decomposition failed");
    return result;
}

Matrix leftNullspace(const Matrix& a, Real rcond) {
    if (!allFinite(a) || !std::isfinite(rcond) || rcond < -1 || rcond > 1 ||
        std::max(a.rows(), a.cols()) > static_cast<std::size_t>(std::numeric_limits<lapack_int>::max())) {
        throw std::invalid_argument("invalid left nullspace input");
    }
    if (a.empty()) return Matrix::identity(a.rows());
    const auto m = static_cast<lapack_int>(a.rows()), n = static_cast<lapack_int>(a.cols());
    std::vector<LapackComplex> values, u(checkedProduct(a.rows(), a.rows(), "left nullspace")), unused(1);
    copyToColMajorLapack(a, values);
    std::vector<Real> singular(std::min(m, n)), superb(std::max(1, std::min(m, n)-1));
#ifdef RCWA_SINGLE_PRECISION
    const auto info = LAPACKE_cgesvd(LAPACK_COL_MAJOR, 'A', 'N', m, n, values.data(), m,
        singular.data(), u.data(), m, unused.data(), 1, superb.data());
#else
    const auto info = LAPACKE_zgesvd(LAPACK_COL_MAJOR, 'A', 'N', m, n, values.data(), m,
        singular.data(), u.data(), m, unused.data(), 1, superb.data());
#endif
    if (info != 0) throw std::runtime_error("left nullspace SVD failed");
    if (rcond < 0) rcond = std::numeric_limits<Real>::epsilon() * std::max(m, n);
    const auto rank = static_cast<std::size_t>(std::count_if(singular.begin(), singular.end(),
        [&](Real value) { return value > rcond * singular.front(); }));
    Matrix result(a.rows()-rank, a.rows());
    for (std::size_t r=rank; r<a.rows(); ++r) {
        for (std::size_t c=0; c<a.rows(); ++c) {
            const auto value=u[c+r*a.rows()];
            result(r-rank,c)={lapackReal(value),-lapackImag(value)};
        }
    }
    return result;
}

Matrix matrixExponential(const Matrix& input) {
    if (input.rows()!=input.cols())
        throw std::invalid_argument("matrix exponential requires a square matrix");
    if (input.empty()) return input;
    Real norm{};
    for (std::size_t c=0;c<input.cols();++c) {
        Real column{};
        for (std::size_t r=0;r<input.rows();++r) {
            const Complex value=input(r,c);
            requireFinite(value,"matrix exponential input");
            column+=std::abs(value);
        }
        norm=std::max(norm,column);
    }
    if (!std::isfinite(norm)) throw std::overflow_error("matrix exponential norm overflow");
    constexpr Real theta=Real{5.371920351148152};
    const int squares=norm>theta ? std::max(0,static_cast<int>(std::ceil(std::log2(norm/theta)))) : 0;
    if (squares>1023) throw std::overflow_error("matrix exponential scaling overflow");
    const Matrix a=scale(std::ldexp(Real{1},-squares),input);
    const Matrix a2=a*a, a4=a2*a2, a6=a4*a2;
    const Matrix identity=Matrix::identity(a.rows());
    constexpr std::array<Real,14> b{
        Real{64764752532480000.},Real{32382376266240000.},Real{7771770303897600.},
        Real{1187353796428800.},Real{129060195264000.},Real{10559470521600.},
        Real{670442572800.},Real{33522128640.},Real{1323241920.},
        Real{40840800.},Real{960960.},Real{16380.},Real{182.},Real{1.}};
    const Matrix u=a*(a6*(b[13]*a6+b[11]*a4+b[9]*a2)+
                      b[7]*a6+b[5]*a4+b[3]*a2+b[1]*identity);
    const Matrix v=a6*(b[12]*a6+b[10]*a4+b[8]*a2)+
                   b[6]*a6+b[4]*a4+b[2]*a2+b[0]*identity;
    Matrix result=solveLinear(v-u,v+u);
    for (int i=0;i<squares;++i) result=result*result;
    for (Complex value:result.data()) requireFinite(value,"matrix exponential result");
    return result;
}

LeastSquaresResult leastSquares(const Matrix &a, const Matrix &b, Real rcond) {
    if (!a.rows() || !a.cols() || b.rows() != a.rows() || !b.cols() || !allFinite(a) || !allFinite(b) ||
        !std::isfinite(rcond) || rcond > 1 || rcond < -1)
        throw std::invalid_argument(
            "least squares requires finite compatible nonempty matrices and -1 <= rcond <= 1");
    if (std::max({a.rows(), a.cols(), b.cols()}) >
        static_cast<std::size_t>(std::numeric_limits<lapack_int>::max()))
        throw std::invalid_argument("least squares dimensions exceed LAPACK integer range");
    const auto m = static_cast<lapack_int>(a.rows()), n = static_cast<lapack_int>(a.cols());
    const auto nrhs = static_cast<lapack_int>(b.cols()), ldb = std::max(m, n);
    Matrix padded(static_cast<std::size_t>(ldb), b.cols());
    padded.setBlock(0, 0, b);
    std::vector<LapackComplex> aa, bb;
    copyToColMajorLapack(a, aa);
    copyToColMajorLapack(padded, bb);
    LeastSquaresResult out;
    out.singularValues.resize(std::min(m, n));
    lapack_int rank = 0;
    if (rcond < 0)
        rcond = std::numeric_limits<Real>::epsilon() * std::max(m, n);
#ifdef RCWA_SINGLE_PRECISION
    const auto info = LAPACKE_cgelsd(LAPACK_COL_MAJOR, m, n, nrhs, aa.data(), m, bb.data(), ldb,
                                     out.singularValues.data(), rcond, &rank);
#else
    const auto info = LAPACKE_zgelsd(LAPACK_COL_MAJOR, m, n, nrhs, aa.data(), m, bb.data(), ldb,
                                     out.singularValues.data(), rcond, &rank);
#endif
    if (info != 0)
        throw std::runtime_error("least squares SVD failed");
    out.coefficients = fromColMajorLapack(bb, ldb, nrhs).block(0, 0, n, nrhs);
    out.rank = static_cast<std::size_t>(rank);
    out.condition = out.rank < a.cols() ? std::numeric_limits<Real>::infinity()
                                        : out.singularValues.front() / out.singularValues.back();
    const auto residual = a * out.coefficients - b;
    Real nr = 0, nb = 0;
    for (auto v : residual.data())
        nr = std::hypot(nr, std::abs(v));
    for (auto v : b.data())
        nb = std::hypot(nb, std::abs(v));
    out.relativeResidual = nr / std::max(nb, std::numeric_limits<Real>::min());
    return out;
}

Real conditionNumber(const Matrix &a) {

    const auto result = leastSquares(a, Matrix(a.rows(), 1), 0);
    return result.singularValues.back() == 0
               ? std::numeric_limits<Real>::infinity()
               : result.singularValues.front() / result.singularValues.back();
}

Eigensystem eig(const Matrix& A) {
    if (A.rows() != A.cols()) {
        throw std::invalid_argument("eig expects a square matrix");
    }
    if (A.rows() == 0) {
        return {};
    }
    if (A.rows() > static_cast<std::size_t>(std::numeric_limits<lapack_int>::max())) {
        throw std::invalid_argument("matrix dimensions exceed LAPACK integer range");
    }
    if (matrixIsExactlyReal(A)) {
        return realEig(A);
    }

    const auto n = static_cast<lapack_int>(A.rows());
    auto& workspace = eigenWorkspace;
    copyToColMajorLapack(A, workspace.a);
    workspace.values.resize(static_cast<std::size_t>(n));
    workspace.vectors.resize(
        static_cast<std::size_t>(n) * static_cast<std::size_t>(n));
    const lapack_int lwork = optimalGeevWorkSize(
        workspace,
        n,
        workspace.a.data(),
        workspace.values.data(),
        workspace.vectors.data());
    workspace.work.resize(static_cast<std::size_t>(lwork));
    workspace.realWork.resize(std::max<std::size_t>(
        1,
        2 * static_cast<std::size_t>(n)));
    const lapack_int info = lapackGeevWork(
        n,
        workspace.a.data(),
        n,
        workspace.values.data(),
        workspace.vectors.data(),
        n,
        workspace.work.data(),
        lwork,
        workspace.realWork.data());
    if (info < 0) {
        throw std::runtime_error("LAPACKE geev received an invalid argument");
    }
    if (info > 0) {
        throw std::runtime_error("complex eigenvalue decomposition failed to converge");
    }

    Eigensystem out;
    out.values.resize(static_cast<std::size_t>(n));
    for (lapack_int i = 0; i < n; ++i) {
        const auto z = workspace.values[static_cast<std::size_t>(i)];
        out.values[static_cast<std::size_t>(i)] =
            Complex{lapackReal(z), lapackImag(z)};
    }
    out.vectors = fromColMajorLapack(workspace.vectors, A.rows(), A.rows());
    if (!allFinite(out.vectors)) {
        throw std::runtime_error("complex eigenvalue decomposition produced non-finite vectors");
    }
    return out;
}

std::vector<Real> hermitianEigenvalues(const Matrix& a, const Matrix* b, Matrix* vectors) {
    if (a.empty() || a.rows() != a.cols() || !allFinite(a) ||
        a.rows() > std::size_t(std::numeric_limits<lapack_int>::max()) ||
        (b && (b->rows() != a.rows() || b->cols() != a.cols() || !allFinite(*b))))
        throw std::invalid_argument("Hermitian eigenproblem requires finite matching square matrices");
    const Real tolerance = Real{128} * std::numeric_limits<Real>::epsilon();
    for (const Matrix* matrix : {&a, b}) {
        if (!matrix) continue;
        const Real scale = std::max(Real{1}, maxAbs(*matrix));
        for (std::size_t r = 0; r < matrix->rows(); ++r)
            for (std::size_t c = r; c < matrix->cols(); ++c)
                if (std::abs((*matrix)(r, c) - std::conj((*matrix)(c, r))) > tolerance * scale)
                    throw std::invalid_argument("Hermitian eigenproblem received a non-Hermitian matrix");
    }
    const auto n = static_cast<lapack_int>(a.rows());
    std::vector<LapackComplex> ac, bc;
    copyToColMajorLapack(a, ac);
    std::vector<Real> values(a.rows());
    const char job = vectors ? 'V' : 'N';
    lapack_int info{};
    if (b) {
        copyToColMajorLapack(*b, bc);
#ifdef RCWA_SINGLE_PRECISION
        info = LAPACKE_chegvd(LAPACK_COL_MAJOR, 1, job, 'U', n, ac.data(), n,
                             bc.data(), n, values.data());
#else
        info = LAPACKE_zhegvd(LAPACK_COL_MAJOR, 1, job, 'U', n, ac.data(), n,
                             bc.data(), n, values.data());
#endif
    } else {
#ifdef RCWA_SINGLE_PRECISION
        info = LAPACKE_cheevd(LAPACK_COL_MAJOR, job, 'U', n, ac.data(), n, values.data());
#else
        info = LAPACKE_zheevd(LAPACK_COL_MAJOR, job, 'U', n, ac.data(), n, values.data());
#endif
    }
    if (info > n && b)
        throw std::invalid_argument("Hermitian eigenproblem metric is not positive definite");
    if (info != 0)
        throw std::runtime_error("Hermitian LAPACK eigensolver failed: " + std::to_string(info));
    for (Real value : values) requireFinite(value, "Hermitian eigenvalue");
    if (vectors) *vectors = fromColMajorLapack(ac, a.rows(), a.rows());
    return values;
}

Matrix inverse(const Matrix& A) {
    return solveLinear(A, Matrix::identity(A.rows()));
}

GeneralizedEigensystem generalizedEig(const Matrix& a,const Matrix& b,bool leftVectors) {
    if(a.empty()||a.rows()!=a.cols()||b.rows()!=a.rows()||b.cols()!=a.cols()||
       a.rows()>std::size_t(std::numeric_limits<lapack_int>::max())||!allFinite(a)||!allFinite(b))
        throw std::invalid_argument("generalized eig requires finite equally sized square matrices");
    const auto n=static_cast<lapack_int>(a.rows());
    std::vector<LapackComplex> ac,bc,alpha(n),beta(n),vectors(a.size()),left(leftVectors?a.size():1);
    copyToColMajorLapack(a,ac);copyToColMajorLapack(b,bc);
#ifdef RCWA_SINGLE_PRECISION
    const auto info=LAPACKE_cggev(LAPACK_COL_MAJOR,leftVectors?'V':'N','V',n,ac.data(),n,bc.data(),n,
        alpha.data(),beta.data(),left.data(),leftVectors?n:1,vectors.data(),n);
#else
    const auto info=LAPACKE_zggev(LAPACK_COL_MAJOR,leftVectors?'V':'N','V',n,ac.data(),n,bc.data(),n,
        alpha.data(),beta.data(),left.data(),leftVectors?n:1,vectors.data(),n);
#endif
    if(info) throw std::runtime_error("generalized QZ eigensolver failed: "+std::to_string(info));
    GeneralizedEigensystem out;out.vectors=fromColMajorLapack(vectors,a.rows(),a.rows());
    if(leftVectors) out.leftVectors=fromColMajorLapack(left,a.rows(),a.rows());
    if(!allFinite(out.vectors)||(leftVectors&&!allFinite(out.leftVectors)))
        throw std::runtime_error("nonfinite generalized eigenvectors");
    for(int i=0;i<n;++i) {
        out.alpha.emplace_back(lapackReal(alpha[i]),lapackImag(alpha[i]));
        out.beta.emplace_back(lapackReal(beta[i]),lapackImag(beta[i]));
    }
    return out;
}

namespace detail {

namespace {

// Accumulate op(A) op(B) without materializing conjugate transposes or a
// temporary product. The destination must not alias either operand.
void accumulateProduct(Matrix& target,const Matrix& a,const Matrix& b,
    bool adjointA,bool adjointB,Complex alpha=1) {
    const auto rows=adjointA?a.cols():a.rows(),inner=adjointA?a.rows():a.cols();
    const auto columns=adjointB?b.rows():b.cols(),rhsRows=adjointB?b.cols():b.rows();
    if(inner!=rhsRows) throw std::invalid_argument("adjoint product shape mismatch");
    const bool empty=target.empty();
    if(empty) target.reset(rows,columns);
    else if(target.rows()!=rows || target.cols()!=columns)
        throw std::logic_error("autodiff adjoint shape mismatch");
    if(!rows || !columns || !inner || alpha==Complex{}) return;
    for(auto size:{rows,columns,inner,a.cols(),b.cols()})
        if(size>static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("matrix dimensions exceed CBLAS integer range");
    const Complex beta=empty?Complex{}:Complex{1};
    const auto left=adjointA?CblasConjTrans:CblasNoTrans;
    const auto right=adjointB?CblasConjTrans:CblasNoTrans;
#ifdef RCWA_SINGLE_PRECISION
    cblas_cgemm(
#else
    cblas_zgemm(
#endif
        CblasRowMajor,left,right,static_cast<int>(rows),static_cast<int>(columns),
        static_cast<int>(inner),&alpha,a.data().data(),static_cast<int>(a.cols()),
        b.data().data(),static_cast<int>(b.cols()),&beta,target.data().data(),static_cast<int>(columns));
}

Matrix indexedBlock(const Matrix& source,const std::vector<std::size_t>& rows,
    const std::vector<std::size_t>& columns) {
    Matrix result(rows.size(),columns.size());
    for(std::size_t i=0;i<rows.size();++i) for(std::size_t j=0;j<columns.size();++j)
        result(i,j)=source(rows[i],columns[j]);
    return result;
}

Matrix indexedAssembly(const std::array<const Matrix*,4>& blocks,
    const std::vector<std::size_t>& first,const std::vector<std::size_t>& second) {
    const auto size=first.size()+second.size();Matrix result(size,size);
    for(std::size_t i=0;i<2;++i) for(std::size_t j=0;j<2;++j) {
        const auto& rows=i?second:first;const auto& columns=j?second:first;
        for(std::size_t r=0;r<rows.size();++r) for(std::size_t c=0;c<columns.size();++c)
            result(rows[r],columns[c])=(*blocks[2*i+j])(r,c);
    }
    return result;
}

}

MatrixTape::Id MatrixTape::input(Matrix value, bool differentiable) {
    for (auto v : value.data()) requireFinite(v, "autodiff input");
    if (value.empty()) throw std::invalid_argument("autodiff input must be nonempty");
    return record(std::move(value), differentiable, {});
}

MatrixTape::Id MatrixTape::record(Matrix value, bool differentiable, Pullback pullback) {
    for (auto v : value.data()) requireFinite(v, "autodiff operation");
    mNodes.push_back({std::move(value), differentiable, differentiable ? std::move(pullback) : Pullback{}});
    return mNodes.size() - 1;
}

void MatrixTape::accumulate(std::vector<Matrix>& gradients, Id id, Matrix contribution) const {
    if (!tracked(id)) return;
    auto& target = gradients.at(id);
    if (target.empty()) target = std::move(contribution);
    else {
        if (target.rows()!=contribution.rows() || target.cols()!=contribution.cols())
            throw std::logic_error("autodiff adjoint shape mismatch");
        for (std::size_t i=0;i<target.size();++i) target.data()[i]+=contribution.data()[i];
    }
}

MatrixTape::Id MatrixTape::add(Id a, Id b, Complex bScale) {
    return record(value(a)+bScale*value(b), tracked(a)||tracked(b),
        [=](const Matrix& g,const MatrixTape& t,std::vector<Matrix>& out) {
            t.accumulate(out,a,g); t.accumulate(out,b,std::conj(bScale)*g);
        });
}

MatrixTape::Id MatrixTape::scale(Id a, Complex factor) {
    return record(factor*value(a),tracked(a),
        [=](const Matrix& g,const MatrixTape& t,std::vector<Matrix>& out) {
            t.accumulate(out,a,std::conj(factor)*g);
        });
}

MatrixTape::Id MatrixTape::product(Id a, Id b) {
    if(value(a).cols()!=value(b).rows()) throw std::invalid_argument("autodiff product shape mismatch");
    // Curl permutations, wavevector diagonals and exterior-port bases have a
    // fixed number of exact nonzeros per harmonic. Their adjoints remain sparse.
    // Only constants qualify: zeros of a design variable must retain derivatives.
    if(!tracked(a) || !tracked(b)) {
        const bool onLeft=!tracked(a);const Id constant=onLeft?a:b,variable=onLeft?b:a;
        const auto& c=value(constant);
        struct Entry {std::size_t row,column;Complex value;};
        std::vector<Entry> entries;
        const auto limit=4*std::max(c.rows(),c.cols());
        for(std::size_t r=0;r<c.rows() && entries.size()<=limit;++r)
            for(std::size_t j=0;j<c.cols();++j) if(c(r,j)!=Complex{}) {
                entries.push_back({r,j,c(r,j)});if(entries.size()>limit) break;
            }
        if(entries.size()<=limit && c.size()>4*entries.size()) {
            const auto& x=value(variable);Matrix output(value(a).rows(),value(b).cols());
            for(const auto& e:entries) {
                if(onLeft) {
                    auto* target=output.data().data()+e.row*output.cols();
                    const auto* source=x.data().data()+e.column*x.cols();
                    for(std::size_t j=0;j<x.cols();++j) target[j]+=e.value*source[j];
                } else {
                    for(std::size_t i=0;i<x.rows();++i) output(i,e.column)+=x(i,e.row)*e.value;
                }
            }
            return record(std::move(output),tracked(variable),
                [variable,onLeft,entries=std::move(entries)](const Matrix& g,const MatrixTape& t,std::vector<Matrix>& out) {
                    Matrix gradient(t.value(variable).rows(),t.value(variable).cols());
                    for(const auto& e:entries) {
                        if(onLeft) {
                            auto* target=gradient.data().data()+e.column*gradient.cols();
                            const auto* source=g.data().data()+e.row*g.cols();
                            for(std::size_t j=0;j<g.cols();++j) target[j]+=std::conj(e.value)*source[j];
                        } else {
                            for(std::size_t i=0;i<g.rows();++i) gradient(i,e.row)+=g(i,e.column)*std::conj(e.value);
                        }
                    }
                    t.accumulate(out,variable,std::move(gradient));
                });
        }
    }
    return record(value(a)*value(b),tracked(a)||tracked(b),
        [=](const Matrix& g,const MatrixTape& t,std::vector<Matrix>& out) {
            if(t.tracked(a)) accumulateProduct(out[a],g,t.value(b),false,true);
            if(t.tracked(b)) accumulateProduct(out[b],t.value(a),g,true,false);
        });
}

MatrixTape::Id MatrixTape::scalarProduct(Id a, Id scalar) {
    if(value(scalar).rows()!=1 || value(scalar).cols()!=1)
        throw std::invalid_argument("autodiff scalar must be 1x1");
    return record(value(scalar)(0,0)*value(a),tracked(a)||tracked(scalar),
        [=](const Matrix& g,const MatrixTape& t,std::vector<Matrix>& out) {
            t.accumulate(out,a,std::conj(t.value(scalar)(0,0))*g);
            if(t.tracked(scalar)) {
                Complex v{};
                for(std::size_t i=0;i<g.size();++i) v+=std::conj(t.value(a).data()[i])*g.data()[i];
                t.accumulate(out,scalar,Matrix(1,1,v));
            }
        });
}

MatrixTape::Id MatrixTape::solve(Id a, Id b) {
    if(value(a).rows()!=value(a).cols() || value(a).rows()!=value(b).rows())
        throw std::invalid_argument("autodiff solve expects a square matrix and compatible right-hand side");
    const auto result=mNodes.size();
    const bool active=tracked(a)||tracked(b);
    // Retain the inexpensive diagonal path; a dense factor would waste memory.
    std::shared_ptr<const AdjointLu> factors;
    if(active && !isDiagonalMatrix(value(a))) factors=std::make_shared<AdjointLu>(value(a));
    auto solution=factors?factors->solve(value(b)):solveLinear(value(a),value(b));
    return record(std::move(solution),active,
        [a,b,result,factors=std::move(factors)](const Matrix& g,const MatrixTape& t,std::vector<Matrix>& out) {
            auto rhs=factors?factors->solve(g,true):solveLinear(adjoint(t.value(a)),g);
            if(t.tracked(a)) accumulateProduct(out[a],rhs,t.value(result),false,true,-1);
            t.accumulate(out,b,std::move(rhs));
        });
}

MatrixTape::Id MatrixTape::select(Id a,std::vector<std::size_t> rows,std::vector<std::size_t> columns) {
    Matrix selected(rows.size(),columns.size());
    for(std::size_t i=0;i<rows.size();++i) for(std::size_t j=0;j<columns.size();++j)
        selected(i,j)=value(a)(rows[i],columns[j]);
    return record(std::move(selected),tracked(a),
        [a,rows=std::move(rows),columns=std::move(columns)](const Matrix& g,const MatrixTape& t,std::vector<Matrix>& out) {
            Matrix full(t.value(a).rows(),t.value(a).cols());
            for(std::size_t i=0;i<rows.size();++i) for(std::size_t j=0;j<columns.size();++j)
                full(rows[i],columns[j])+=g(i,j);
            t.accumulate(out,a,std::move(full));
        });
}

MatrixTape::Id MatrixTape::principalPivot(Id a,std::vector<std::size_t> indices) {
    const auto& source=value(a);const auto n=source.rows();
    if(!n || source.cols()!=n) throw std::invalid_argument("principal pivot requires a nonempty square matrix");
    std::vector<bool> selected(n);
    for(auto i:indices) {
        if(i>=n || selected[i]) throw std::invalid_argument("principal pivot indices must be distinct and in range");
        selected[i]=true;
    }
    if(indices.empty()) return a;
    std::vector<std::size_t> rest;
    for(std::size_t i=0;i<n;++i) if(!selected[i]) rest.push_back(i);
    const auto p=inverse(indexedBlock(source,indices,indices));
    const auto left=indexedBlock(source,rest,indices);
    const auto q=-(p*indexedBlock(source,indices,rest)),r=left*p;
    const auto s=indexedBlock(source,rest,rest)+left*q;
    const auto result=mNodes.size();
    auto transformed=indexedAssembly({&p,&q,&r,&s},indices,rest);
    return record(std::move(transformed),tracked(a),
        [a,result,indices=std::move(indices),rest=std::move(rest)]
        (const Matrix& g,const MatrixTape& tape,std::vector<Matrix>& out) {
            const auto& transformed=tape.value(result);
            const auto p=indexedBlock(transformed,indices,indices),q=indexedBlock(transformed,indices,rest);
            const auto r=indexedBlock(transformed,rest,indices);
            const auto gp=indexedBlock(g,indices,indices),gq=indexedBlock(g,indices,rest);
            const auto gr=indexedBlock(g,rest,indices),gs=indexedBlock(g,rest,rest);
            // dF = [-P,0;-R,I] dA [P,Q;0,I]. Contract the two factors
            // in blocks, avoiding a graph of copied selections and assemblies.
            Matrix upper,lower,nn,nt;
            accumulateProduct(upper,gp,p,false,true);
            accumulateProduct(upper,gq,q,false,true);
            accumulateProduct(lower,gr,p,false,true);
            accumulateProduct(lower,gs,q,false,true);
            accumulateProduct(nn,p,upper,true,false,-1);
            accumulateProduct(nn,r,lower,true,false,-1);
            accumulateProduct(nt,p,gq,true,false,-1);
            accumulateProduct(nt,r,gs,true,false,-1);
            tape.accumulate(out,a,indexedAssembly({&nn,&nt,&lower,&gs},indices,rest));
        });
}

MatrixTape::Id MatrixTape::assemble(const std::vector<Id>& blocks,std::size_t nr,std::size_t nc) {
    if(!nr || !nc || blocks.size()!=checkedProduct(nr,nc,"autodiff blocks"))
        throw std::invalid_argument("invalid autodiff block assembly");
    std::vector<std::size_t> rows(nr+1),cols(nc+1);
    for(std::size_t i=0;i<nr;++i) rows[i+1]=rows[i]+value(blocks[i*nc]).rows();
    for(std::size_t j=0;j<nc;++j) cols[j+1]=cols[j]+value(blocks[j]).cols();
    Matrix assembled(rows.back(),cols.back()); bool active=false;
    for(std::size_t i=0;i<nr;++i) for(std::size_t j=0;j<nc;++j) {
        const auto id=blocks[i*nc+j]; const auto& block=value(id);
        if(block.rows()!=rows[i+1]-rows[i] || block.cols()!=cols[j+1]-cols[j])
            throw std::invalid_argument("inconsistent autodiff block sizes");
        assembled.setBlock(rows[i],cols[j],block); active=active||tracked(id);
    }
    return record(std::move(assembled),active,[blocks,rows,cols,nr,nc](const Matrix& g,const MatrixTape& t,std::vector<Matrix>& out) {
        for(std::size_t i=0;i<nr;++i) for(std::size_t j=0;j<nc;++j) if(t.tracked(blocks[i*nc+j]))
            t.accumulate(out,blocks[i*nc+j],g.block(rows[i],cols[j],rows[i+1]-rows[i],cols[j+1]-cols[j]));
    });
}

MatrixTape::Id MatrixTape::linearCombination(const std::vector<Id>& inputs,
    const std::vector<Complex>& coefficients) {
    if(inputs.empty() || inputs.size()!=coefficients.size())
        throw std::invalid_argument("invalid autodiff linear combination");
    Matrix result(value(inputs[0]).rows(),value(inputs[0]).cols());
    bool active=false;
    for(std::size_t k=0;k<inputs.size();++k) {
        const auto& v=value(inputs[k]);
        if(v.rows()!=result.rows() || v.cols()!=result.cols())
            throw std::invalid_argument("autodiff linear combination shape mismatch");
        requireFinite(coefficients[k],"autodiff coefficient");
        active=active||tracked(inputs[k]);
        for(std::size_t i=0;i<result.size();++i) result.data()[i]+=coefficients[k]*v.data()[i];
    }
    return record(std::move(result),active,
        [inputs,coefficients](const Matrix& g,const MatrixTape& t,std::vector<Matrix>& out) {
            for(std::size_t k=0;k<inputs.size();++k) if(t.tracked(inputs[k]))
                t.accumulate(out,inputs[k],std::conj(coefficients[k])*g);
        });
}

MatrixTape::Id MatrixTape::kronecker(Id a,Id b) {
    return kroneckerSum({a},{b});
}

MatrixTape::Id MatrixTape::kroneckerSum(const std::vector<Id>& left,const std::vector<Id>& right) {
    if(left.empty() || left.size()!=right.size())
        throw std::invalid_argument("invalid autodiff Kronecker sum");
    const auto xr=value(left[0]).rows(),xc=value(left[0]).cols();
    const auto yr=value(right[0]).rows(),yc=value(right[0]).cols();
    const auto xs=checkedProduct(xr,xc,"Kronecker left size"),ys=checkedProduct(yr,yc,"Kronecker right size");
    const auto count=left.size();
    // sum_k X_k (x) Y_k is a rank-count product after a fixed index shuffle.
    // Pack partitions as the contraction dimension, so both forward and reverse
    // use BLAS rather than count passes through the large output matrix.
    Matrix x(xs,count),y(count,ys);bool active=false,trackLeft=false,trackRight=false;
    for(std::size_t k=0;k<count;++k) {
        const auto& a=value(left[k]);const auto& b=value(right[k]);
        if(a.rows()!=xr || a.cols()!=xc || b.rows()!=yr || b.cols()!=yc)
            throw std::invalid_argument("autodiff Kronecker sum shape mismatch");
        trackLeft=trackLeft||tracked(left[k]);trackRight=trackRight||tracked(right[k]);
        for(std::size_t i=0;i<xs;++i) x.data()[i*count+k]=a.data()[i];
        std::copy(b.data().begin(),b.data().end(),y.data().begin()+k*ys);
    }
    active=trackLeft||trackRight;
    const auto packed=x*y;
    Matrix result(checkedProduct(xr,yr,"Kronecker rows"),checkedProduct(xc,yc,"Kronecker columns"));
    for(std::size_t i=0;i<xr;++i) for(std::size_t j=0;j<xc;++j) for(std::size_t r=0;r<yr;++r)
        std::copy_n(packed.data().data()+(i*xc+j)*ys+r*yc,yc,
            result.data().data()+(i*yr+r)*result.cols()+j*yc);
    return record(std::move(result),active,
        [left,right,x=std::move(x),y=std::move(y),xr,xc,yr,yc,trackLeft,trackRight]
        (const Matrix& g,const MatrixTape& t,std::vector<Matrix>& out) {
            Matrix packedGradient(x.rows(),y.cols());
            for(std::size_t i=0;i<xr;++i) for(std::size_t j=0;j<xc;++j) for(std::size_t r=0;r<yr;++r)
                std::copy_n(g.data().data()+(i*yr+r)*g.cols()+j*yc,yc,
                    packedGradient.data().data()+(i*xc+j)*y.cols()+r*yc);
            if(trackLeft) {
                Matrix gx;accumulateProduct(gx,packedGradient,y,false,true);
                for(std::size_t k=0;k<left.size();++k) if(t.tracked(left[k])) {
                    Matrix contribution(xr,xc);
                    for(std::size_t i=0;i<contribution.size();++i) contribution.data()[i]=gx.data()[i*left.size()+k];
                    t.accumulate(out,left[k],std::move(contribution));
                }
            }
            if(trackRight) {
                Matrix gy;accumulateProduct(gy,x,packedGradient,true,false);
                for(std::size_t k=0;k<right.size();++k) if(t.tracked(right[k])) {
                    Matrix contribution(yr,yc);
                    std::copy_n(gy.data().data()+k*contribution.size(),contribution.size(),contribution.data().data());
                    t.accumulate(out,right[k],std::move(contribution));
                }
            }
        });
}

std::vector<Matrix> MatrixTape::backward(const std::vector<std::pair<Id,Matrix>>& seeds) const {
    std::vector<Matrix> gradients(mNodes.size());
    for(const auto& [id,seed]:seeds) {
        if(seed.rows()!=value(id).rows() || seed.cols()!=value(id).cols())
            throw std::invalid_argument("autodiff seed has incorrect shape");
        for(auto v:seed.data()) requireFinite(v,"autodiff seed");
        if(!isZeroMatrix(seed)) accumulate(gradients,id,seed);
    }
    for(std::size_t i=mNodes.size();i-->0;) if(!gradients[i].empty() && mNodes[i].pullback) {
        // Structural zeros arise when selecting blocks or requesting only R/T.
        // Do not differentiate a zero cotangent through expensive dense kernels.
        if(!isZeroMatrix(gradients[i])) mNodes[i].pullback(gradients[i],*this,gradients);
        gradients[i]=Matrix{};
    }
    return gradients;
}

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

}
