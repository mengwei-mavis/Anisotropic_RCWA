#pragma once

#include <cstddef>
#include <iosfwd>
#include <optional>
#include <vector>

#include "rcwa/types.hpp"

namespace rcwa {

[[nodiscard]] const char* linearAlgebraBackendDetail();
[[nodiscard]] const char* matrixMultiplyBackendDetail();

class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t cols);
    Matrix(std::size_t rows, std::size_t cols, Complex fill);
    Matrix(std::size_t rows, std::size_t cols, std::vector<Complex> data);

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

    [[nodiscard]] std::vector<Complex>& data() noexcept { return mData; }
    [[nodiscard]] const std::vector<Complex>& data() const noexcept { return mData; }

    [[nodiscard]] Matrix block(std::size_t r,
                               std::size_t c,
                               std::size_t nr,
                               std::size_t nc) const;
    void setBlock(std::size_t r, std::size_t c, const Matrix& src);

private:
    std::size_t mRows{};
    std::size_t mCols{};
    std::vector<Complex> mData{};
};

[[nodiscard]] Matrix add(const Matrix& a, const Matrix& b);
[[nodiscard]] Matrix subtract(const Matrix& a, const Matrix& b);
[[nodiscard]] Matrix negate(const Matrix& a);
[[nodiscard]] Matrix scale(Complex s, const Matrix& a);
[[nodiscard]] Matrix multiply(const Matrix& a, const Matrix& b);
[[nodiscard]] Matrix multiplyColumnBlock(const Matrix& a,
                                           std::size_t columnOffset,
                                           std::size_t columnCount,
                                           const Matrix& b);

[[nodiscard]] Matrix solveLinear(const Matrix& A, const Matrix& B);
[[nodiscard]] std::optional<Matrix> trySolveLinearWellConditioned(
    const Matrix& A,
    const Matrix& B,
    Real minimumReciprocalCondition);
[[nodiscard]] Matrix inverse(const Matrix& A);

struct Eigensystem {
    std::vector<Complex> values;
    Matrix vectors;
};

[[nodiscard]] Eigensystem eig(const Matrix& A);

[[nodiscard]] Real maxAbs(const Matrix& a);

[[nodiscard]] inline Matrix operator+(const Matrix& a, const Matrix& b) {
    return add(a, b);
}

[[nodiscard]] inline Matrix operator-(const Matrix& a, const Matrix& b) {
    return subtract(a, b);
}

[[nodiscard]] inline Matrix operator-(const Matrix& a) {
    return negate(a);
}

[[nodiscard]] inline Matrix operator*(const Matrix& a, const Matrix& b) {
    return multiply(a, b);
}

[[nodiscard]] inline Matrix operator*(Complex s, const Matrix& a) {
    return scale(s, a);
}

[[nodiscard]] inline Matrix operator*(const Matrix& a, Complex s) {
    return scale(s, a);
}

std::ostream& operator<<(std::ostream& os, const Matrix& m);

} // namespace rcwa
