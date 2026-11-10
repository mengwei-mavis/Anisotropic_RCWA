#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iosfwd>
#include <optional>
#include <vector>
#include <atomic>
#include <memory>
#include <functional>

#include "rcwa/types.hpp"

namespace rcwa {

[[nodiscard]] const char* linearAlgebraBackendDetail();
[[nodiscard]] const char* matrixMultiplyBackendDetail();

// Shared by workers and retained by matrices that outlive their solve.
// External BLAS workspaces and Python arrays are outside this account.
struct MatrixMemoryAccount {
    std::atomic<std::size_t> limit{}, live{}, peak{}, rejected{};
    void acquire(std::size_t bytes);
};
[[nodiscard]] std::shared_ptr<MatrixMemoryAccount> currentMatrixMemoryAccount();

class MatrixAllocation {
public:
    MatrixAllocation() = default;
    explicit MatrixAllocation(std::size_t elements);
    MatrixAllocation(const MatrixAllocation&);
    MatrixAllocation(MatrixAllocation&&) noexcept;
    MatrixAllocation& operator=(MatrixAllocation other) noexcept;
    ~MatrixAllocation();
private:
    std::shared_ptr<MatrixMemoryAccount> mAccount;
    std::size_t mBytes{};
};

class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t cols);
    Matrix(std::size_t rows, std::size_t cols, Complex fill);
    Matrix(std::size_t rows, std::size_t cols, std::vector<Complex> data);
    Matrix(const Matrix&) = default;
    Matrix(Matrix&&) noexcept = default;
    Matrix& operator=(Matrix other) noexcept;

    static Matrix zeros(std::size_t rows, std::size_t cols);
    static Matrix identity(std::size_t n);
    static Matrix scaledIdentity(std::size_t n, Complex value);
    static Matrix diagonal(const std::vector<Complex>& d);

    [[nodiscard]] std::size_t rows() const noexcept { return mRows; }
    [[nodiscard]] std::size_t cols() const noexcept { return mCols; }
    [[nodiscard]] bool empty() const noexcept { return mRows == 0 || mCols == 0; }
    [[nodiscard]] std::size_t size() const noexcept { return mData.size(); }

    Complex& operator()(std::size_t r, std::size_t c);
    const Complex& operator()(std::size_t r, std::size_t c) const;

    // Mutate elements only; change storage through reset/resizeForOverwrite.
    [[nodiscard]] std::vector<Complex>& data() noexcept { return mData; }
    [[nodiscard]] const std::vector<Complex>& data() const noexcept { return mData; }

    [[nodiscard]] Matrix block(std::size_t r,
                               std::size_t c,
                               std::size_t nr,
                               std::size_t nc) const;
    void setBlock(std::size_t r, std::size_t c, const Matrix& src);

    // Internal workspace helpers. resizeForOverwrite retains allocation and
    // deliberately preserves existing entries when the element count is
    // unchanged; callers must overwrite the complete logical matrix.
    void reset(std::size_t rows, std::size_t cols, Complex fill = {});
    void resizeForOverwrite(std::size_t rows, std::size_t cols);

private:
    std::size_t mRows{};
    std::size_t mCols{};
    MatrixAllocation mAllocation;
    std::vector<Complex> mData{};
};

// General band storage, including the extra lower-band rows needed by pivoted
// LAPACK LU. Assembly and factorization use O(n*(lower+upper)) memory.
class BandMatrix {
public:
    BandMatrix(std::size_t order, std::size_t lower, std::size_t upper);
    [[nodiscard]] std::size_t rows() const noexcept { return mStorage.cols(); }
    [[nodiscard]] std::size_t cols() const noexcept { return rows(); }
    [[nodiscard]] std::size_t lowerBandwidth() const noexcept { return mLower; }
    [[nodiscard]] std::size_t upperBandwidth() const noexcept { return mUpper; }
    [[nodiscard]] const Matrix& storage() const noexcept { return mStorage; }
    Complex& operator()(std::size_t row, std::size_t column);
    void setBlock(std::size_t row, std::size_t column, const Matrix& block);
private:
    std::size_t mLower{}, mUpper{};
    Matrix mStorage;
};

namespace detail {

// Structural zero only: never discard small but nonzero tensor couplings.
[[nodiscard]] bool isZeroMatrix(const Matrix& matrix) noexcept;

class Fingerprint64 {
public:
    explicit Fingerprint64(std::uint64_t seed) noexcept : mState(seed) {}

    void append(std::uint64_t value) noexcept {
        mState ^= value + UINT64_C(0x9e3779b97f4a7c15) +
            (mState << 6) + (mState >> 2);
    }

    void append(Real value) noexcept {
        std::uint64_t bits{};
        std::memcpy(&bits, &value, sizeof(value));
        append(bits);
    }

    void append(Complex value) noexcept {
        append(std::real(value));
        append(std::imag(value));
    }

    void append(const Matrix& matrix) noexcept {
        append(static_cast<std::uint64_t>(matrix.rows()));
        append(static_cast<std::uint64_t>(matrix.cols()));
        for (const Complex value : matrix.data()) {
            append(value);
        }
    }

    [[nodiscard]] std::uint64_t value() const noexcept { return mState; }
    [[nodiscard]] std::uint64_t nonzeroValue() const noexcept {
        return mState == 0 ? UINT64_C(1) : mState;
    }

private:
    std::uint64_t mState{};
};

}

// Exact O(N) storage for diagonal Fourier-space operators such as Kx, Ky,
// and modal propagation factors.  RCWA convolution, modal, and scattering
// matrices remain dense; materializing this operator is therefore explicit.
class DiagonalOperator {
public:
    DiagonalOperator() = default;
    explicit DiagonalOperator(std::vector<Complex> values);

    [[nodiscard]] std::size_t size() const noexcept { return mValues.size(); }
    [[nodiscard]] std::size_t rows() const noexcept { return size(); }
    [[nodiscard]] std::size_t cols() const noexcept { return size(); }
    [[nodiscard]] bool empty() const noexcept { return mValues.empty(); }
    [[nodiscard]] const std::vector<Complex>& values() const noexcept {
        return mValues;
    }
    [[nodiscard]] const Complex& operator[](std::size_t index) const {
        return mValues[index];
    }
    [[nodiscard]] Complex operator()(std::size_t row, std::size_t column) const {
        return row == column ? mValues[row] : Complex{};
    }
    [[nodiscard]] Matrix toDense() const;

private:
    std::vector<Complex> mValues{};
};

[[nodiscard]] Matrix adjoint(const Matrix& matrix);
[[nodiscard]] Matrix add(const Matrix& a, const Matrix& b);
[[nodiscard]] Matrix subtract(const Matrix& a, const Matrix& b);
[[nodiscard]] Matrix negate(const Matrix& a);
[[nodiscard]] Matrix scale(Complex s, const Matrix& a);
[[nodiscard]] Matrix multiply(const Matrix& a, const Matrix& b);
[[nodiscard]] Matrix multiply(const DiagonalOperator& a, const Matrix& b);
[[nodiscard]] Matrix multiply(const Matrix& a, const DiagonalOperator& b);
[[nodiscard]] Matrix leftScaleRows(
    const std::vector<Complex>& diagonal,
    const Matrix& matrix);
[[nodiscard]] Matrix rightScaleColumns(
    const Matrix& matrix,
    const std::vector<Complex>& diagonal);
void multiplyAccumulate(Matrix& target,
                        const Matrix& a,
                        const Matrix& b,
                        Complex alpha = {1.0, 0.0});
[[nodiscard]] Matrix multiplyColumnBlock(const Matrix& a,
                                           std::size_t columnOffset,
                                           std::size_t columnCount,
                                           const Matrix& b);

[[nodiscard]] Matrix solveLinear(const Matrix& A, const Matrix& B);
[[nodiscard]] Matrix solveLinear(const BandMatrix& A, const Matrix& B);
// For redundant modal constraints (e.g. two touching opaque surfaces): use
// an equilibrated minimum-norm solution only when the singular system is consistent.
[[nodiscard]] Matrix solveConsistentLinear(const Matrix& A, const Matrix& B);
[[nodiscard]] std::optional<Matrix> trySolveLinearWellConditioned(
    const Matrix& A,
    const Matrix& B,
    Real minimumReciprocalCondition);
[[nodiscard]] Matrix inverse(const Matrix& A);
// Scaling/squaring with the order-13 Pade approximant; no modal inverse.
[[nodiscard]] Matrix matrixExponential(const Matrix& A);

namespace detail {

// Complex reverse mode: df = Re tr(gradient^H dvalue), for real objectives.
// Internal graph nodes are immutable; each backward call owns its adjoints.
class MatrixTape {
public:
    using Id = std::size_t;
    using Pullback = std::function<void(const Matrix&, const MatrixTape&, std::vector<Matrix>&)>;
    Id input(Matrix value, bool differentiable = true);
    Id record(Matrix value, bool differentiable, Pullback pullback);
    const Matrix& value(Id id) const { return mNodes.at(id).value; }
    bool tracked(Id id) const { return mNodes.at(id).tracked; }
    Id add(Id a, Id b, Complex bScale = 1);
    Id scale(Id a, Complex factor);
    Id product(Id a, Id b);
    Id scalarProduct(Id a, Id scalar);
    Id solve(Id a, Id b);
    // Signed principal pivot transform on a square matrix; selected variables
    // exchange roles with their responses. No symmetry or Hermiticity assumed.
    Id principalPivot(Id a, std::vector<std::size_t> indices);
    Id select(Id a, std::vector<std::size_t> rows, std::vector<std::size_t> columns);
    Id assemble(const std::vector<Id>& blocks, std::size_t blockRows, std::size_t blockColumns);
    Id kronecker(Id a, Id b);
    Id kroneckerSum(const std::vector<Id>& left, const std::vector<Id>& right);
    Id linearCombination(const std::vector<Id>& inputs, const std::vector<Complex>& coefficients);
    std::vector<Matrix> backward(const std::vector<std::pair<Id, Matrix>>& seeds) const;
    void accumulate(std::vector<Matrix>& gradients, Id id, Matrix contribution) const;
private:
    struct Node { Matrix value; bool tracked{}; Pullback pullback; };
    std::vector<Node> mNodes;
};

}

struct LuPanel {
    Matrix factors;
    std::vector<std::size_t> pivots;
};
[[nodiscard]] LuPanel factorLuPanel(const Matrix &panel);
[[nodiscard]] Matrix solveTriangular(const Matrix &triangular, const Matrix &rhs, bool lower = false,
                                     bool unitDiagonal = false);

struct LeastSquaresResult {
    Matrix coefficients;
    std::vector<Real> singularValues;
    std::size_t rank{};
    Real relativeResidual{}, condition{};
};
[[nodiscard]] LeastSquaresResult leastSquares(const Matrix &a, const Matrix &b, Real rcond = -1);
[[nodiscard]] Real conditionNumber(const Matrix &a);
// Orthonormal rows spanning {v^H : v^H A=0}; SVD, without forming A*A^H.
[[nodiscard]] Matrix leftNullspace(const Matrix& a, Real rcond = -1);
struct SingularSystem {
    Matrix left, rightAdjoint;
    std::vector<Real> values;
};
[[nodiscard]] SingularSystem singularSystem(const Matrix& a);

struct Eigensystem {
    std::vector<Complex> values;
    Matrix vectors;
};

[[nodiscard]] Eigensystem eig(const Matrix &A);
// Ascending real eigenvalues of A x=lambda B x. A is Hermitian; optional
// B is Hermitian positive definite. Uses the corresponding LAPACK driver.
// Optional eigenvectors are columns, normalized with B (identity if omitted).
[[nodiscard]] std::vector<Real> hermitianEigenvalues(
    const Matrix& a, const Matrix* b = nullptr, Matrix* vectors = nullptr);
struct GeneralizedEigensystem {
    std::vector<Complex> alpha, beta;
    Matrix vectors, leftVectors;
};
// Homogeneous eigenvalues: beta*A*v = alpha*B*v, including infinite roots.
[[nodiscard]] GeneralizedEigensystem generalizedEig(const Matrix &a, const Matrix &b,
                                                    bool leftVectors = false);

[[nodiscard]] Real maxAbs(const Matrix &a);
[[nodiscard]] Real maxAbs(const DiagonalOperator &a);

[[nodiscard]] inline Matrix operator+(const Matrix &a, const Matrix &b) {
    return add(a, b);
}

[[nodiscard]] inline Matrix operator-(const Matrix &a, const Matrix &b) {
    return subtract(a, b);
}

[[nodiscard]] inline Matrix operator-(const Matrix &a) {
    return negate(a);
}

[[nodiscard]] inline Matrix operator*(const Matrix &a, const Matrix &b) {
    return multiply(a, b);
}

[[nodiscard]] inline Matrix operator*(Complex s, const Matrix &a) {
    return scale(s, a);
}

[[nodiscard]] inline Matrix operator*(const Matrix &a, Complex s) {
    return scale(s, a);
}

std::ostream &operator<<(std::ostream &os, const Matrix &m);

}
