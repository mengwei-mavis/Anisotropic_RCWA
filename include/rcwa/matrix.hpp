#pragma once

#include <cstddef>
#include <iosfwd>
#include <string>
#include <vector>

#include "rcwa/types.hpp"

namespace rcwa {

[[nodiscard]] const char* linear_algebra_backend_detail();
[[nodiscard]] const char* matrix_multiply_backend_detail();

enum class LinearAlgebraBackend {
    Cpu,
    Cuda,
    Auto,
};

void set_linear_algebra_backend(LinearAlgebraBackend backend);
void set_linear_algebra_backend_from_string(const std::string& backend);
[[nodiscard]] LinearAlgebraBackend linear_algebra_backend();
[[nodiscard]] const char* linear_algebra_backend_name();
[[nodiscard]] bool cuda_backend_available();
[[nodiscard]] const char* cuda_backend_detail();

class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t cols);
    Matrix(std::size_t rows, std::size_t cols, Complex fill);
    Matrix(std::size_t rows, std::size_t cols, std::vector<Complex> data);

    static Matrix zeros(std::size_t rows, std::size_t cols);
    static Matrix identity(std::size_t n);
    static Matrix diagonal(const std::vector<Complex>& d);

    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] bool empty() const noexcept { return rows_ == 0 || cols_ == 0; }
    [[nodiscard]] std::size_t size() const noexcept { return data_.size(); }

    Complex& operator()(std::size_t r, std::size_t c);
    const Complex& operator()(std::size_t r, std::size_t c) const;

    [[nodiscard]] std::vector<Complex>& data() noexcept { return data_; }
    [[nodiscard]] const std::vector<Complex>& data() const noexcept { return data_; }

    [[nodiscard]] Matrix block(std::size_t r,
                               std::size_t c,
                               std::size_t nr,
                               std::size_t nc) const;
    void set_block(std::size_t r, std::size_t c, const Matrix& src);

    [[nodiscard]] std::vector<Complex> row(std::size_t r) const;
    [[nodiscard]] std::vector<Complex> col(std::size_t c) const;

private:
    std::size_t rows_{};
    std::size_t cols_{};
    std::vector<Complex> data_{};
};

[[nodiscard]] Matrix add(const Matrix& a, const Matrix& b);
[[nodiscard]] Matrix subtract(const Matrix& a, const Matrix& b);
[[nodiscard]] Matrix negate(const Matrix& a);
[[nodiscard]] Matrix scale(Complex s, const Matrix& a);
[[nodiscard]] Matrix multiply(const Matrix& a, const Matrix& b);

[[nodiscard]] Matrix transpose(const Matrix& a);
[[nodiscard]] Matrix conjugate_transpose(const Matrix& a);

[[nodiscard]] Matrix solve_linear(const Matrix& A, const Matrix& B);
[[nodiscard]] Matrix inverse(const Matrix& A);

struct Eigensystem {
    std::vector<Complex> values;
    Matrix vectors;
};

[[nodiscard]] Eigensystem eig(const Matrix& A);

[[nodiscard]] Real max_abs(const Matrix& a);
[[nodiscard]] Real frobenius_norm(const Matrix& a);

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
