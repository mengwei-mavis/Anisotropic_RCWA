#pragma once
#include "rcwa/matrix.hpp"

namespace rcwa {
// Canonical zero-based CSR. Column indices are strictly increasing per row.
// Structural zeros alone are dropped; no numerical threshold is used.
class SparseMatrix {
public:
    SparseMatrix(std::size_t rows,std::size_t columns,std::vector<int> pointers,
        std::vector<int> indices,std::vector<Complex> values);
    [[nodiscard]] static SparseMatrix fromDense(const Matrix& matrix);
    [[nodiscard]] Matrix dense() const;
    [[nodiscard]] Matrix multiply(const Matrix& rhs) const;
    // lhs * this; uses a transposed sparse operation without transposing lhs.
    [[nodiscard]] Matrix leftMultiply(const Matrix& lhs) const;
    [[nodiscard]] Matrix solve(const Matrix& rhs) const;
    [[nodiscard]] Eigensystem eigenpairs(Complex shift,int count,int subspace=0,
        Real tolerance=1e-10,int maxIterations=100) const;
    const std::size_t rows{},columns{};
    const std::vector<int> pointers,indices;
    const std::vector<Complex> values;
};
// Exact sparse dispatch for structurally sparse left operands; dense fallback
// is signaled by nullopt. Never zeroes small nonzero coefficients.
[[nodiscard]] std::optional<Matrix> trySparseMultiply(const Matrix& a,const Matrix& b);
} // namespace rcwa
