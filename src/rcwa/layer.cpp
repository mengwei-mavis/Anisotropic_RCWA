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

inline constexpr Real matrixScalarCheckTol =
#ifdef RCWA_SINGLE_PRECISION
    Real{1e-5f};
#else
    Real{1e-12};
#endif

inline constexpr Real mirrorSymmetryCheckTol =
#ifdef RCWA_SINGLE_PRECISION
    Real{3e-4f};
#else
    Real{3e-11};
#endif

inline constexpr Real mirrorEigenResidualTol =
#ifdef RCWA_SINGLE_PRECISION
    Real{5e-3f};
#else
    Real{1e-8};
#endif

bool matrixIsZero(const Matrix& m, Real tol = matrixScalarCheckTol) {
    for (const auto& v : m.data()) {
        if (std::abs(v) > tol) {
            return false;
        }
    }
    return true;
}

bool matrixIsScalarIdentity(const Matrix& m,
                               Complex* value,
                               Real tol = matrixScalarCheckTol) {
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

Complex scalarMuFromTensorBlocks(const TensorFourierMatrices& tensors,
                                     const char* scalarError,
                                     const char* commonError,
                                     const char* diagonalError) {
    Complex muX{};
    Complex muY{};
    Complex muZ{};
    if (!matrixIsScalarIdentity(tensors.mu[0][0], &muX) ||
        !matrixIsScalarIdentity(tensors.mu[1][1], &muY) ||
        !matrixIsScalarIdentity(tensors.mu[2][2], &muZ)) {
        throw std::runtime_error(scalarError);
    }
    if (std::abs(muX - muY) > matrixScalarCheckTol ||
        std::abs(muX - muZ) > matrixScalarCheckTol) {
        throw std::runtime_error(commonError);
    }
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            if (r != c && !matrixIsZero(tensors.mu[r][c])) {
                throw std::runtime_error(diagonalError);
            }
        }
    }
    return muX;
}

Matrix block4(const Matrix& a00, const Matrix& a01, const Matrix& a02, const Matrix& a03,
              const Matrix& a10, const Matrix& a11, const Matrix& a12, const Matrix& a13,
              const Matrix& a20, const Matrix& a21, const Matrix& a22, const Matrix& a23,
              const Matrix& a30, const Matrix& a31, const Matrix& a32, const Matrix& a33) {
    const std::size_t n = a00.rows();
    Matrix out(4 * n, 4 * n);
    out.setBlock(0, 0, a00);         out.setBlock(0, n, a01);
    out.setBlock(0, 2 * n, a02);     out.setBlock(0, 3 * n, a03);
    out.setBlock(n, 0, a10);         out.setBlock(n, n, a11);
    out.setBlock(n, 2 * n, a12);     out.setBlock(n, 3 * n, a13);
    out.setBlock(2 * n, 0, a20);     out.setBlock(2 * n, n, a21);
    out.setBlock(2 * n, 2 * n, a22); out.setBlock(2 * n, 3 * n, a23);
    out.setBlock(3 * n, 0, a30);     out.setBlock(3 * n, n, a31);
    out.setBlock(3 * n, 2 * n, a32); out.setBlock(3 * n, 3 * n, a33);
    return out;
}

Matrix block2(const Matrix& a00, const Matrix& a01, const Matrix& a10, const Matrix& a11) {
    const std::size_t n = a00.rows();
    Matrix out(2 * n, 2 * n);
    out.setBlock(0, 0, a00);
    out.setBlock(0, n, a01);
    out.setBlock(n, 0, a10);
    out.setBlock(n, n, a11);
    return out;
}

Matrix leftScaleRows(const std::vector<Complex>& diag, const Matrix& m) {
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

Matrix rightScaleColumns(const Matrix& m, const std::vector<Complex>& diag) {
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

void requireDiagonalProductSize(const std::vector<Complex>& a,
                                   const std::vector<Complex>& b,
                                   const char* op) {
    if (a.size() != b.size()) {
        throw std::invalid_argument(std::string(op) + " diagonal product sizes must match");
    }
}

void requireSquareSize(const Matrix& m, std::size_t n, const char* op) {
    if (m.rows() != n || m.cols() != n) {
        throw std::invalid_argument(std::string(op) + " matrix size must match diagonal size");
    }
}

void addDiagonalProductInPlace(Matrix& m,
                                   const std::vector<Complex>& a,
                                   const std::vector<Complex>& b,
                                   Complex scale = {1.0, 0.0}) {
    requireDiagonalProductSize(a, b, "matrix diagonal update");
    requireSquareSize(m, a.size(), "matrix diagonal update");
    const std::size_t n = a.size();
    for (std::size_t i = 0; i < a.size(); ++i) {
        m.data()[i * n + i] += scale * a[i] * b[i];
    }
}

void subtractDiagonalProductInPlace(Matrix& m,
                                        const std::vector<Complex>& a,
                                        const std::vector<Complex>& b,
                                        Complex scale = {1.0, 0.0}) {
    addDiagonalProductInPlace(m, a, b, -scale);
}

Matrix diagonalProductMatrix(const std::vector<Complex>& a,
                               const std::vector<Complex>& b,
                               Complex scale = {1.0, 0.0}) {
    requireDiagonalProductSize(a, b, "diagonal matrix");
    const std::size_t n = a.size();
    Matrix out(n, n);
    for (std::size_t i = 0; i < n; ++i) {
        out.data()[i * n + i] = scale * a[i] * b[i];
    }
    return out;
}

Matrix diagonalProductMinusMatrix(const std::vector<Complex>& a,
                                     const std::vector<Complex>& b,
                                     const Matrix& m,
                                     Complex scale = {1.0, 0.0}) {
    requireDiagonalProductSize(a, b, "diagonal-minus-matrix");
    requireSquareSize(m, a.size(), "diagonal-minus-matrix");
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

Matrix matrixMinusDiagonalProduct(const Matrix& m,
                                     const std::vector<Complex>& a,
                                     const std::vector<Complex>& b,
                                     Complex scale = {1.0, 0.0}) {
    Matrix out = m;
    subtractDiagonalProductInPlace(out, a, b, scale);
    return out;
}

Matrix selectColumns(const Matrix& m, const std::vector<std::size_t>& cols) {
    Matrix out(m.rows(), cols.size());
    const auto& src = m.data();
    auto& dst = out.data();
    const std::size_t srcCols = m.cols();
    const std::size_t dstCols = out.cols();
    for (std::size_t c = 0; c < cols.size(); ++c) {
        const std::size_t sourceCol = cols[c];
        if (sourceCol >= srcCols) {
            throw std::invalid_argument("selected matrix column is outside source bounds");
        }
        for (std::size_t r = 0; r < m.rows(); ++r) {
            dst[r * dstCols + c] = src[r * srcCols + sourceCol];
        }
    }
    return out;
}

std::vector<Complex> selectValues(const std::vector<Complex>& values,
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

void normalizeColumns(Matrix& m) {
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

Real stateFluxZUnchecked(const Matrix& W, std::size_t c) {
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

void normalizeStateFlux(Matrix& W) {
    auto& data = W.data();
    const std::size_t cols = W.cols();
    for (std::size_t c = 0; c < W.cols(); ++c) {
        const Real f = std::abs(stateFluxZUnchecked(W, c));
        if (f > 1e-300) {
            const Real s = std::sqrt(f);
            for (std::size_t r = 0; r < W.rows(); ++r) {
                data[r * cols + c] /= s;
            }
        }
    }
}

std::vector<std::size_t> fluxModeOrder(const std::vector<Complex>& values,
                                         const Matrix& W,
                                         std::size_t half) {
    if (W.rows() % 4 != 0 || W.cols() < values.size()) {
        throw std::invalid_argument("mode partition expects a 4N state matrix with enough columns");
    }
    std::vector<std::size_t> idx(values.size());
    std::vector<Real> flux(values.size());
    for (std::size_t i = 0; i < idx.size(); ++i) {
        idx[i] = i;
        flux[i] = stateFluxZUnchecked(W, i);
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

Complex gammaBranch(Complex gammaSq) {
    Complex g = std::sqrt(gammaSq);
    if (std::imag(g) < -1e-14 ||
        (std::abs(std::imag(g)) <= 1e-14 && std::real(g) < 0.0)) {
        g = -g;
    }
    return g;
}

std::vector<Complex> makePropagationPhases(const std::vector<Complex>& gamma,
                                             std::size_t forwardCount,
                                             Real thicknessUm,
                                             Real wavelengthUm) {
    if (forwardCount > gamma.size()) {
        throw std::invalid_argument("propagation phase forward block exceeds gamma storage");
    }
    const Real k0d = twoPi * thicknessUm / wavelengthUm;
    std::vector<Complex> phase(gamma.size());
    for (std::size_t i = 0; i < gamma.size(); ++i) {
        const bool down = i < forwardCount;
        phase[i] = boundedExp(iu * (down ? gamma[i] : -gamma[i]) * k0d);
    }
    return phase;
}

bool matricesClose(const Matrix& a, const Matrix& b, Real tol = matrixScalarCheckTol) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) {
        return false;
    }
    const Real scale = std::max({Real{1.0}, maxAbs(a), maxAbs(b)});
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::abs(a.data()[i] - b.data()[i]) > tol * scale) {
            return false;
        }
    }
    return true;
}

bool tensorEpsilonBlocksAreScalarMaterial(const TensorFourierMatrices& tensors) {
    if (tensors.eps[0][0].empty()) {
        return false;
    }
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            if (r == c) {
                if (!matricesClose(tensors.eps[r][c], tensors.eps[0][0])) {
                    return false;
                }
            } else if (!matrixIsZero(tensors.eps[r][c])) {
                return false;
            }
        }
    }
    return true;
}

bool tensorMuBlocksAreCommonScalarIdentity(const TensorFourierMatrices& tensors,
                                                Complex* commonMu = nullptr) {
    Complex muX{};
    Complex muY{};
    Complex muZ{};
    if (!matrixIsScalarIdentity(tensors.mu[0][0], &muX) ||
        !matrixIsScalarIdentity(tensors.mu[1][1], &muY) ||
        !matrixIsScalarIdentity(tensors.mu[2][2], &muZ)) {
        return false;
    }
    if (std::abs(muX - muY) > matrixScalarCheckTol ||
        std::abs(muX - muZ) > matrixScalarCheckTol) {
        return false;
    }
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            if (r != c && !matrixIsZero(tensors.mu[r][c])) {
                return false;
            }
        }
    }
    if (commonMu != nullptr) {
        *commonMu = muX;
    }
    return true;
}

bool matrixHasShape(const Matrix& m, std::size_t N) {
    return m.rows() == N && m.cols() == N;
}

bool tensorQBlocksComplete(const std::array<std::array<Matrix, 3>, 3>& blocks,
                              std::size_t N) {
    for (const auto& row : blocks) {
        for (const auto& block : row) {
            if (!matrixHasShape(block, N)) {
                return false;
            }
        }
    }
    return true;
}

bool inverseBlockNeedsCompletion(const Matrix& m, std::size_t N) {
    return !m.empty() && !matrixHasShape(m, N);
}

std::optional<TensorFourierMatrices> completedFactorizationIfNeeded(
    const TensorFourierMatrices& tensors,
    std::size_t N) {
    const bool epsQComplete = tensorQBlocksComplete(tensors.liEpsQ, N);
    const bool muQComplete = tensorQBlocksComplete(tensors.liMuQ, N);
    const bool epsInvBad = inverseBlockNeedsCompletion(tensors.liEpsQZzInverse, N);
    const bool muInvBad = inverseBlockNeedsCompletion(tensors.liMuQZzInverse, N);
    if (epsQComplete && muQComplete && !epsInvBad && !muInvBad) {
        return std::nullopt;
    }

    TensorFourierMatrices out = tensors;
    if (!epsQComplete) {
        out.liEpsQ = out.eps;
    }
    if (!muQComplete) {
        out.liMuQ = out.mu;
    }
    if (out.liEpsQZzInverse.empty() || epsInvBad) {
        out.liEpsQZzInverse = inverse(out.liEpsQ[2][2]);
    }
    if (out.liMuQZzInverse.empty() || muInvBad) {
        out.liMuQZzInverse = inverse(out.liMuQ[2][2]);
    }
    return out;
}

void validateTensorBlockSize(const TensorFourierMatrices& tensors, std::size_t N) {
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
            validate(tensors.liEpsQ[r][c], "Li epsilon");
            validate(tensors.liMuQ[r][c], "Li mu");
        }
    }
}

bool diagonalEpsilonBlocksSupportReducedModes(const TensorFourierMatrices& tensors) {
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            if (r != c && !matrixIsZero(tensors.liEpsQ[r][c])) {
                return false;
            }
        }
    }
    return true;
}

bool inPlaneEpsilonBlocksSupportReducedModes(const TensorFourierMatrices& tensors) {
    return matrixIsZero(tensors.liEpsQ[0][2]) &&
           matrixIsZero(tensors.liEpsQ[1][2]) &&
           matrixIsZero(tensors.liEpsQ[2][0]) &&
           matrixIsZero(tensors.liEpsQ[2][1]);
}

bool tensorMetadataValidFor(const TensorFourierMatrices& tensors, std::size_t N) {
    return tensors.metadata.valid && tensors.metadata.harmonicCount == N;
}

struct SparseSymmetryColumn {
    std::array<std::size_t, 2> rows{};
    std::array<Real, 2> coefficients{};
    std::size_t count{};
};

struct YMirrorSplitBasis {
    std::vector<std::size_t> mirror;
    std::vector<SparseSymmetryColumn> evenSector;
    std::vector<SparseSymmetryColumn> oddSector;
};

bool finiteComplex(Complex value) {
    return std::isfinite(std::real(value)) && std::isfinite(std::imag(value));
}

std::optional<std::vector<std::size_t>> yMirrorHarmonicMap(
    const Matrix& Kx,
    const Matrix& Ky) {
    if (Kx.rows() == 0 || Kx.rows() != Kx.cols() ||
        Ky.rows() != Kx.rows() || Ky.cols() != Kx.cols()) {
        return std::nullopt;
    }

    const std::size_t N = Kx.rows();
    const Real scale = std::max({Real{1}, maxAbs(Kx), maxAbs(Ky)});
    const Real tolerance = mirrorSymmetryCheckTol * scale;
    for (std::size_t row = 0; row < N; ++row) {
        for (std::size_t column = 0; column < N; ++column) {
            if (row != column &&
                (std::abs(Kx(row, column)) > tolerance ||
                 std::abs(Ky(row, column)) > tolerance)) {
                return std::nullopt;
            }
        }
        if (!finiteComplex(Kx(row, row)) || !finiteComplex(Ky(row, row))) {
            return std::nullopt;
        }
    }

    std::vector<std::size_t> mirror(N, N);
    for (std::size_t harmonic = 0; harmonic < N; ++harmonic) {
        std::size_t candidate = N;
        for (std::size_t other = 0; other < N; ++other) {
            if (std::abs(Kx(other, other) - Kx(harmonic, harmonic)) <= tolerance &&
                std::abs(Ky(other, other) + Ky(harmonic, harmonic)) <= tolerance) {
                if (candidate != N) {
                    // A valid Fourier basis has one unique (kx,-ky) partner.
                    return std::nullopt;
                }
                candidate = other;
            }
        }
        if (candidate == N) {
            return std::nullopt;
        }
        mirror[harmonic] = candidate;
    }
    for (std::size_t harmonic = 0; harmonic < N; ++harmonic) {
        if (mirror[mirror[harmonic]] != harmonic) {
            return std::nullopt;
        }
    }
    return mirror;
}

bool matrixHasYMirrorParity(const Matrix& matrix,
                            const std::vector<std::size_t>& mirror,
                            Real parity) {
    const std::size_t N = mirror.size();
    if (matrix.rows() != N || matrix.cols() != N) {
        return false;
    }
    const Real tolerance = mirrorSymmetryCheckTol *
        std::max(Real{1}, maxAbs(matrix));
    for (std::size_t row = 0; row < N; ++row) {
        for (std::size_t column = 0; column < N; ++column) {
            const Complex mirrored =
                matrix(mirror[row], mirror[column]);
            if (std::abs(matrix(row, column) - parity * mirrored) > tolerance) {
                return false;
            }
        }
    }
    return true;
}

bool tensorFourierMatricesHaveYMirrorSymmetry(
    const TensorFourierMatrices& tensors,
    const std::vector<std::size_t>& mirror) {
    // Polar-vector component signs under (x,y,z) -> (x,-y,z).
    constexpr std::array<Real, 3> componentParity{Real{1}, Real{-1}, Real{1}};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            const Real parity = componentParity[row] * componentParity[column];
            if (!matrixHasYMirrorParity(tensors.eps[row][column], mirror, parity) ||
                !matrixHasYMirrorParity(tensors.mu[row][column], mirror, parity) ||
                !matrixHasYMirrorParity(tensors.liEpsQ[row][column], mirror, parity) ||
                !matrixHasYMirrorParity(tensors.liMuQ[row][column], mirror, parity)) {
                return false;
            }
        }
    }
    return (tensors.liEpsQZzInverse.empty() ||
            matrixHasYMirrorParity(tensors.liEpsQZzInverse, mirror, Real{1})) &&
           (tensors.liMuQZzInverse.empty() ||
            matrixHasYMirrorParity(tensors.liMuQZzInverse, mirror, Real{1}));
}

SparseSymmetryColumn singleSymmetryColumn(std::size_t row) {
    SparseSymmetryColumn column;
    column.rows[0] = row;
    column.coefficients[0] = Real{1};
    column.count = 1;
    return column;
}

SparseSymmetryColumn pairedSymmetryColumn(std::size_t first,
                                          std::size_t second,
                                          Real secondSign) {
    constexpr Real inverseSqrtTwo = Real{0.707106781186547524400844362104849039};
    SparseSymmetryColumn column;
    column.rows = {first, second};
    column.coefficients = {inverseSqrtTwo, secondSign * inverseSqrtTwo};
    column.count = 2;
    return column;
}

std::optional<YMirrorSplitBasis> makeYMirrorSplitBasis(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky) {
    auto mirror = yMirrorHarmonicMap(Kx, Ky);
    if (!mirror || !tensorFourierMatricesHaveYMirrorSymmetry(tensors, *mirror)) {
        return std::nullopt;
    }

    const std::size_t N = mirror->size();
    YMirrorSplitBasis basis;
    basis.mirror = std::move(*mirror);
    basis.evenSector.reserve(N);
    basis.oddSector.reserve(N);
    for (std::size_t harmonic = 0; harmonic < N; ++harmonic) {
        const std::size_t partner = basis.mirror[harmonic];
        if (partner == harmonic) {
            // S = diag(P_y,-P_y): Ex is even and Ey is odd on ky=0.
            basis.evenSector.push_back(singleSymmetryColumn(harmonic));
            basis.oddSector.push_back(singleSymmetryColumn(N + harmonic));
            continue;
        }
        if (partner < harmonic) {
            continue;
        }

        // For each nonzero +/-ky pair the even sector contains Ex-even and
        // Ey-odd combinations; the odd sector contains Ex-odd and Ey-even.
        basis.evenSector.push_back(
            pairedSymmetryColumn(harmonic, partner, Real{1}));
        basis.evenSector.push_back(
            pairedSymmetryColumn(N + harmonic, N + partner, Real{-1}));
        basis.oddSector.push_back(
            pairedSymmetryColumn(harmonic, partner, Real{-1}));
        basis.oddSector.push_back(
            pairedSymmetryColumn(N + harmonic, N + partner, Real{1}));
    }
    if (basis.evenSector.size() != N || basis.oddSector.size() != N) {
        return std::nullopt;
    }
    return basis;
}

Complex projectedOperatorEntry(const Matrix& full,
                               const SparseSymmetryColumn& left,
                               const SparseSymmetryColumn& right) {
    Complex value{};
    for (std::size_t i = 0; i < left.count; ++i) {
        for (std::size_t j = 0; j < right.count; ++j) {
            value += left.coefficients[i] * full(left.rows[i], right.rows[j]) *
                right.coefficients[j];
        }
    }
    return value;
}

Matrix projectSymmetrySector(
    const Matrix& full,
    const std::vector<SparseSymmetryColumn>& sector) {
    Matrix projected(sector.size(), sector.size());
    for (std::size_t row = 0; row < sector.size(); ++row) {
        for (std::size_t column = 0; column < sector.size(); ++column) {
            projected(row, column) =
                projectedOperatorEntry(full, sector[row], sector[column]);
        }
    }
    return projected;
}

Matrix projectSymmetryBlock(
    const Matrix& full,
    const std::vector<SparseSymmetryColumn>& left,
    const std::vector<SparseSymmetryColumn>& right) {
    Matrix projected(left.size(), right.size());
    for (std::size_t row = 0; row < left.size(); ++row) {
        for (std::size_t column = 0; column < right.size(); ++column) {
            projected(row, column) =
                projectedOperatorEntry(full, left[row], right[column]);
        }
    }
    return projected;
}

Real crossSectorResidual(
    const Matrix& full,
    const std::vector<SparseSymmetryColumn>& left,
    const std::vector<SparseSymmetryColumn>& right) {
    Real residual{};
    for (const auto& leftColumn : left) {
        for (const auto& rightColumn : right) {
            residual = std::max(
                residual,
                std::abs(projectedOperatorEntry(full, leftColumn, rightColumn)));
        }
    }
    return residual;
}

bool eigensystemResidualReliable(const Matrix& matrix,
                                 const Eigensystem& eigensystem) {
    const std::size_t N = matrix.rows();
    if (matrix.cols() != N || eigensystem.values.size() != N ||
        eigensystem.vectors.rows() != N || eigensystem.vectors.cols() != N) {
        return false;
    }
    const Real matrixScale = std::max(Real{1}, maxAbs(matrix));
    // Use the optimized BLAS path for all residuals at once. A scalar
    // eigenpair-by-eigenpair check would add another unoptimized O(N^3) loop
    // and erase much of the symmetry split's benefit.
    const Matrix applied = matrix * eigensystem.vectors;
    for (std::size_t mode = 0; mode < N; ++mode) {
        const Complex eigenvalue = eigensystem.values[mode];
        if (!finiteComplex(eigenvalue)) {
            return false;
        }
        Real vectorScale{};
        Real residual{};
        for (std::size_t row = 0; row < N; ++row) {
            const Complex vectorValue = eigensystem.vectors(row, mode);
            if (!finiteComplex(vectorValue)) {
                return false;
            }
            vectorScale = std::max(vectorScale, std::abs(vectorValue));
            const Complex value =
                applied(row, mode) - eigenvalue * vectorValue;
            residual = std::max(residual, std::abs(value));
        }
        const Real denominator = std::max(
            Real{1},
            (static_cast<Real>(N) * matrixScale + std::abs(eigenvalue)) *
                vectorScale);
        if (!(vectorScale > Real{1e-30}) ||
            residual > mirrorEigenResidualTol * denominator) {
            return false;
        }
    }
    return true;
}

void expandSymmetryEigenvectors(
    Matrix& target,
    std::size_t targetColumn,
    const std::vector<SparseSymmetryColumn>& sector,
    const Matrix& sectorVectors) {
    for (std::size_t mode = 0; mode < sectorVectors.cols(); ++mode) {
        for (std::size_t basisColumn = 0; basisColumn < sector.size(); ++basisColumn) {
            const Complex amplitude = sectorVectors(basisColumn, mode);
            const auto& sparse = sector[basisColumn];
            for (std::size_t entry = 0; entry < sparse.count; ++entry) {
                target(sparse.rows[entry], targetColumn + mode) +=
                    sparse.coefficients[entry] * amplitude;
            }
        }
    }
}

struct MirrorSplitReducedModes {
    Eigensystem electric;
    Matrix magneticNumerator;
};

std::optional<MirrorSplitReducedModes> solveYMirrorSectors(
    Matrix evenOperator,
    Matrix oddOperator,
    const Matrix& magneticOperator,
    const YMirrorSplitBasis& basis) {
    const Real magneticScale = std::max(Real{1}, maxAbs(magneticOperator));
    const Real forbiddenMagneticResidual = std::max(
        crossSectorResidual(
            magneticOperator, basis.evenSector, basis.evenSector),
        crossSectorResidual(
            magneticOperator, basis.oddSector, basis.oddSector));
    if (forbiddenMagneticResidual >
        mirrorSymmetryCheckTol * magneticScale) {
        return std::nullopt;
    }

    // H is an axial vector. For a physical even mode its [Hx,Hy] coefficient
    // pattern is the numerical odd-sector basis, and conversely for an odd
    // mode. C therefore maps E-even -> H-even(odd basis) and
    // E-odd -> H-odd(even basis).
    const Matrix evenMagneticOperator = projectSymmetryBlock(
        magneticOperator,
        basis.oddSector,
        basis.evenSector);
    const Matrix oddMagneticOperator = projectSymmetryBlock(
        magneticOperator,
        basis.evenSector,
        basis.oddSector);

    Eigensystem even;
    Eigensystem odd;
    try {
        even = eig(evenOperator);
        odd = eig(oddOperator);
    } catch (const std::runtime_error&) {
        return std::nullopt;
    }
    if (!eigensystemResidualReliable(evenOperator, even) ||
        !eigensystemResidualReliable(oddOperator, odd)) {
        return std::nullopt;
    }
    normalizeColumns(even.vectors);
    normalizeColumns(odd.vectors);

    const std::size_t N = basis.evenSector.size();
    MirrorSplitReducedModes combined;
    combined.electric.values.reserve(2 * N);
    combined.electric.values.insert(
        combined.electric.values.end(), even.values.begin(), even.values.end());
    combined.electric.values.insert(
        combined.electric.values.end(), odd.values.begin(), odd.values.end());
    combined.electric.vectors = Matrix(2 * N, 2 * N);
    expandSymmetryEigenvectors(
        combined.electric.vectors, 0, basis.evenSector, even.vectors);
    expandSymmetryEigenvectors(
        combined.electric.vectors, N, basis.oddSector, odd.vectors);

    const Matrix evenMagnetic = evenMagneticOperator * even.vectors;
    const Matrix oddMagnetic = oddMagneticOperator * odd.vectors;
    combined.magneticNumerator = Matrix(2 * N, 2 * N);
    expandSymmetryEigenvectors(
        combined.magneticNumerator, 0, basis.oddSector, evenMagnetic);
    expandSymmetryEigenvectors(
        combined.magneticNumerator, N, basis.evenSector, oddMagnetic);
    return combined;
}

std::optional<MirrorSplitReducedModes> tryYMirrorSplitEigensystem(
    const Matrix& reducedOperator,
    const Matrix& magneticOperator,
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky) {
    const std::size_t N = Kx.rows();
    if (reducedOperator.rows() != 2 * N || reducedOperator.cols() != 2 * N) {
        return std::nullopt;
    }
    const auto basis = makeYMirrorSplitBasis(tensors, Kx, Ky);
    if (!basis) {
        return std::nullopt;
    }

    const Real operatorScale = std::max(Real{1}, maxAbs(reducedOperator));
    const Real crossResidual = std::max(
        crossSectorResidual(
            reducedOperator, basis->evenSector, basis->oddSector),
        crossSectorResidual(
            reducedOperator, basis->oddSector, basis->evenSector));
    if (crossResidual > mirrorSymmetryCheckTol * operatorScale) {
        return std::nullopt;
    }

    Matrix evenOperator =
        projectSymmetrySector(reducedOperator, basis->evenSector);
    Matrix oddOperator =
        projectSymmetrySector(reducedOperator, basis->oddSector);
    return solveYMirrorSectors(
        std::move(evenOperator),
        std::move(oddOperator),
        magneticOperator,
        *basis);
}

std::optional<MirrorSplitReducedModes> tryYMirrorSplitProductEigensystem(
    const Matrix& electricFromMagnetic,
    const Matrix& magneticFromElectric,
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky) {
    const std::size_t N = Kx.rows();
    if (electricFromMagnetic.rows() != 2 * N ||
        electricFromMagnetic.cols() != 2 * N ||
        magneticFromElectric.rows() != 2 * N ||
        magneticFromElectric.cols() != 2 * N) {
        return std::nullopt;
    }
    const auto basis = makeYMirrorSplitBasis(tensors, Kx, Ky);
    if (!basis) {
        return std::nullopt;
    }

    // Q maps axial H coefficients to polar E coefficients. Same physical
    // parity therefore appears in opposite numerical sector bases.
    const Real electricScale =
        std::max(Real{1}, maxAbs(electricFromMagnetic));
    const Real forbiddenElectricResidual = std::max(
        crossSectorResidual(
            electricFromMagnetic, basis->evenSector, basis->evenSector),
        crossSectorResidual(
            electricFromMagnetic, basis->oddSector, basis->oddSector));
    if (forbiddenElectricResidual >
        mirrorSymmetryCheckTol * electricScale) {
        return std::nullopt;
    }

    const Matrix evenElectricOperator = projectSymmetryBlock(
        electricFromMagnetic,
        basis->evenSector,
        basis->oddSector);
    const Matrix oddElectricOperator = projectSymmetryBlock(
        electricFromMagnetic,
        basis->oddSector,
        basis->evenSector);
    const Matrix evenMagneticOperator = projectSymmetryBlock(
        magneticFromElectric,
        basis->oddSector,
        basis->evenSector);
    const Matrix oddMagneticOperator = projectSymmetryBlock(
        magneticFromElectric,
        basis->evenSector,
        basis->oddSector);
    Matrix evenOperator = evenElectricOperator * evenMagneticOperator;
    Matrix oddOperator = oddElectricOperator * oddMagneticOperator;
    return solveYMirrorSectors(
        std::move(evenOperator),
        std::move(oddOperator),
        magneticFromElectric,
        *basis);
}

Complex periodicScalarMuFromTensorBlocks(const TensorFourierMatrices& tensors,
                                              std::size_t harmonicCount) {
    if (tensorMetadataValidFor(tensors, harmonicCount) &&
        tensors.metadata.factorizationComplete &&
        tensors.metadata.commonScalarMuIdentity) {
        return tensors.metadata.commonScalarMu;
    }
    return scalarMuFromTensorBlocks(
        tensors,
        "reduced periodic RCWA route requires scalar permeability",
        "reduced periodic RCWA route requires one scalar permeability value",
        "reduced periodic RCWA route requires diagonal scalar permeability");
}

LayerModes makeModesFromReducedEigensystem(Matrix electricModes,
                                               Matrix magneticNumerator,
                                               std::vector<Complex> gammaSq,
                                               Real thicknessUm,
                                               Real wavelengthUm,
                                               bool usedYMirrorSymmetrySplit) {
    const std::size_t modeCount = electricModes.rows();
    if (modeCount == 0 || modeCount % 2 != 0 ||
        electricModes.cols() != modeCount ||
        magneticNumerator.rows() != modeCount ||
        magneticNumerator.cols() != modeCount ||
        gammaSq.size() != modeCount) {
        throw std::invalid_argument("reduced periodic eigensystem has inconsistent dimensions");
    }
    const std::size_t N = modeCount / 2;
    Matrix W(4 * N, 4 * N);
    std::vector<Complex> gamma(4 * N);

    for (std::size_t mode = 0; mode < modeCount; ++mode) {
        const Complex g = gammaBranch(gammaSq[mode]);
        if (std::abs(g) < Real{1e-12} ||
            !std::isfinite(std::real(g)) ||
            !std::isfinite(std::imag(g))) {
            throw std::runtime_error("reduced periodic mode solve encountered a singular mode");
        }
        const std::size_t upCol = modeCount + mode;
        gamma[mode] = g;
        gamma[upCol] = -g;

        for (std::size_t h = 0; h < N; ++h) {
            const Complex ex = electricModes(h, mode);
            const Complex ey = electricModes(N + h, mode);
            const Complex hx = magneticNumerator(h, mode) / g;
            const Complex hy = magneticNumerator(N + h, mode) / g;

            W(h, mode) = ex;
            W(N + h, mode) = ey;
            W(2 * N + h, mode) = hx;
            W(3 * N + h, mode) = hy;

            W(h, upCol) = ex;
            W(N + h, upCol) = ey;
            W(2 * N + h, upCol) = -hx;
            W(3 * N + h, upCol) = -hy;
        }
    }

    normalizeStateFlux(W);

    std::vector<Complex> phase =
        makePropagationPhases(gamma, modeCount, thicknessUm, wavelengthUm);

    return {
        std::move(W),
        std::move(phase),
        std::move(gamma),
        LayerComputationKind::PatternedRcwa,
        false,
        usedYMirrorSymmetrySplit,
        {},
    };
}

std::optional<LayerModes> computePeriodicModesReduced(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Complex muR,
    Real thicknessUm,
    Real wavelengthUm,
    bool allowYMirrorSymmetrySplit) {
    if (!diagonalEpsilonBlocksSupportReducedModes(tensors)) {
        return std::nullopt;
    }

    const Complex invMu = Complex{1.0, 0.0} / muR;
    const auto kx = diagonalEntries(Kx);
    const auto ky = diagonalEntries(Ky);

    const Matrix& E11 = tensors.liEpsQ[0][0];
    const Matrix& E22 = tensors.liEpsQ[1][1];
    const Matrix& E33 = tensors.liEpsQ[2][2];

    Matrix computedInvE33;
    const Matrix* invE33 = &tensors.liEpsQZzInverse;
    if (invE33->empty()) {
        computedInvE33 = inverse(E33);
        invE33 = &computedInvE33;
    }
    const Matrix kxInvE33 = leftScaleRows(kx, *invE33);
    const Matrix kyInvE33 = leftScaleRows(ky, *invE33);

    const Matrix C00 = diagonalProductMatrix(kx, ky, -invMu);
    const Matrix C01 = diagonalProductMinusMatrix(kx, kx, E22, invMu);
    const Matrix C10 = matrixMinusDiagonalProduct(E11, ky, ky, invMu);
    const Matrix C11 = diagonalProductMatrix(ky, kx, invMu);
    const Matrix C = block2(C00, C01, C10, C11);

    const Matrix kxE11 = leftScaleRows(kx, E11);
    const Matrix kyE22 = leftScaleRows(ky, E22);
    Matrix R00 = muR * E11 - kxInvE33 * kxE11;
    subtractDiagonalProductInPlace(R00, ky, ky);
    Matrix R01 = -(kxInvE33 * kyE22);
    addDiagonalProductInPlace(R01, kx, ky);
    Matrix R10 = -(kyInvE33 * kxE11);
    addDiagonalProductInPlace(R10, kx, ky);
    Matrix R11 = muR * E22 - kyInvE33 * kyE22;
    subtractDiagonalProductInPlace(R11, kx, kx);
    const Matrix reducedOperator = block2(R00, R01, R10, R11);

    std::optional<MirrorSplitReducedModes> split;
    if (allowYMirrorSymmetrySplit) {
        split = tryYMirrorSplitEigensystem(
            reducedOperator,
            C,
            tensors,
            Kx,
            Ky);
    }
    const bool usedYMirrorSymmetrySplit = split.has_value();
    Eigensystem er;
    Matrix magneticNumerator;
    if (split) {
        er = std::move(split->electric);
        magneticNumerator = std::move(split->magneticNumerator);
    } else {
        er = eig(reducedOperator);
        normalizeColumns(er.vectors);
        magneticNumerator = C * er.vectors;
    }
    return makeModesFromReducedEigensystem(
        std::move(er.vectors),
        std::move(magneticNumerator),
        std::move(er.values),
        thicknessUm,
        wavelengthUm,
        usedYMirrorSymmetrySplit);
}

std::optional<LayerModes> computePeriodicModesInPlaneReduced(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Complex muR,
    Real thicknessUm,
    Real wavelengthUm,
    bool allowYMirrorSymmetrySplit) {
    if (!inPlaneEpsilonBlocksSupportReducedModes(tensors)) {
        return std::nullopt;
    }

    const std::size_t N = Kx.rows();
    const Complex invMu = Complex{1.0, 0.0} / muR;
    const auto kx = diagonalEntries(Kx);
    const auto ky = diagonalEntries(Ky);

    const Matrix& E11 = tensors.liEpsQ[0][0];
    const Matrix& E12 = tensors.liEpsQ[0][1];
    const Matrix& E21 = tensors.liEpsQ[1][0];
    const Matrix& E22 = tensors.liEpsQ[1][1];
    const Matrix& E33 = tensors.liEpsQ[2][2];

    Matrix computedInvE33;
    const Matrix* invE33 = &tensors.liEpsQZzInverse;
    if (invE33->empty()) {
        computedInvE33 = inverse(E33);
        invE33 = &computedInvE33;
    }

    const Matrix kxInvE33 = leftScaleRows(kx, *invE33);
    const Matrix kyInvE33 = leftScaleRows(ky, *invE33);
    const Matrix muIdentity = muR * Matrix::identity(N);

    // In-plane tensor epsilon with scalar mu has the block form
    // gamma * E_t = Q * H_t, gamma * H_t = C * E_t.  Solving
    // (Q*C)E_t = gamma^2 E_t avoids the full 4N first-order eigenproblem.
    const Matrix Q = block2(
        rightScaleColumns(kxInvE33, ky),
        muIdentity - rightScaleColumns(kxInvE33, kx),
        rightScaleColumns(kyInvE33, ky) - muIdentity,
        -rightScaleColumns(kyInvE33, kx));
    const Matrix C = block2(
        diagonalProductMatrix(kx, ky, -invMu) - E21,
        diagonalProductMatrix(kx, kx, invMu) - E22,
        E11 - diagonalProductMatrix(ky, ky, invMu),
        diagonalProductMatrix(ky, kx, invMu) + E12);

    std::optional<MirrorSplitReducedModes> split;
    if (allowYMirrorSymmetrySplit) {
        split = tryYMirrorSplitProductEigensystem(Q, C, tensors, Kx, Ky);
    }
    const bool usedYMirrorSymmetrySplit = split.has_value();
    Eigensystem er;
    Matrix magneticNumerator;
    if (split) {
        er = std::move(split->electric);
        magneticNumerator = std::move(split->magneticNumerator);
    } else {
        const Matrix reducedOperator = Q * C;
        er = eig(reducedOperator);
        normalizeColumns(er.vectors);
        magneticNumerator = C * er.vectors;
    }
    return makeModesFromReducedEigensystem(
        std::move(er.vectors),
        std::move(magneticNumerator),
        std::move(er.values),
        thicknessUm,
        wavelengthUm,
        usedYMirrorSymmetrySplit);
}

LayerModes modesFromStateMatrix(const Matrix& A,
                                   Real thicknessUm,
                                   Real wavelengthUm) {
    const std::size_t total = A.rows();
    if (total % 4 != 0 || A.cols() != total) {
        throw std::invalid_argument("layer matrix must be 4N x 4N");
    }
    const std::size_t N = total / 4;
    const std::size_t modeCount = 2 * N;

    Eigensystem er = eig(A);
    normalizeColumns(er.vectors);
    auto order = fluxModeOrder(er.values, er.vectors, modeCount);
    Matrix W = selectColumns(er.vectors, order);
    std::vector<Complex> gamma = selectValues(er.values, order);
    normalizeStateFlux(W);

    std::vector<Complex> phase =
        makePropagationPhases(gamma, modeCount, thicknessUm, wavelengthUm);

    return {
        std::move(W),
        std::move(phase),
        std::move(gamma),
        LayerComputationKind::PatternedRcwa,
        false,
        false,
        {},
    };
}

Matrix anisotropicOrderMatrix(const Tensor3& eps,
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

Real uniformBlockFlux(const UniformModeBlock& block, std::size_t column) {
    const Complex Ex = block.values[column];
    const Complex Ey = block.values[4 + column];
    const Complex Hx = block.values[8 + column];
    const Complex Hy = block.values[12 + column];
    return std::real(Ex * std::conj(Hy) - Ey * std::conj(Hx));
}

void normalizeUniformBlockFlux(UniformModeBlock& block) {
    for (std::size_t column = 0; column < 4; ++column) {
        const Real flux = std::abs(uniformBlockFlux(block, column));
        if (flux <= Real{1e-300}) {
            continue;
        }
        const Real scale = std::sqrt(flux);
        for (std::size_t row = 0; row < 4; ++row) {
            block.values[row * 4 + column] /= scale;
        }
    }
}

void prepareUniformBlockInverse(UniformModeBlock& block) {
    std::array<Complex, 32> augmented{};
    Real matrixNorm = 0.0;
    for (std::size_t row = 0; row < 4; ++row) {
        Real rowNorm = 0.0;
        for (std::size_t column = 0; column < 4; ++column) {
            const Complex value = block.values[row * 4 + column];
            augmented[row * 8 + column] = value;
            rowNorm += std::abs(value);
        }
        augmented[row * 8 + 4 + row] = Complex{1.0, 0.0};
        matrixNorm = std::max(matrixNorm, rowNorm);
    }

    const Real pivotFloor = std::numeric_limits<Real>::epsilon() *
        std::max(matrixNorm, Real{1}) * Real{64};
    for (std::size_t column = 0; column < 4; ++column) {
        std::size_t pivot = column;
        Real pivotMagnitude = std::abs(augmented[column * 8 + column]);
        for (std::size_t row = column + 1; row < 4; ++row) {
            const Real candidate = std::abs(augmented[row * 8 + column]);
            if (candidate > pivotMagnitude) {
                pivot = row;
                pivotMagnitude = candidate;
            }
        }
        if (!(pivotMagnitude > pivotFloor) || !std::isfinite(pivotMagnitude)) {
            block.inverseReliable = false;
            return;
        }
        if (pivot != column) {
            for (std::size_t entry = 0; entry < 8; ++entry) {
                std::swap(
                    augmented[column * 8 + entry],
                    augmented[pivot * 8 + entry]);
            }
        }

        const Complex diagonal = augmented[column * 8 + column];
        for (std::size_t entry = 0; entry < 8; ++entry) {
            augmented[column * 8 + entry] /= diagonal;
        }
        for (std::size_t row = 0; row < 4; ++row) {
            if (row == column) {
                continue;
            }
            const Complex factor = augmented[row * 8 + column];
            for (std::size_t entry = 0; entry < 8; ++entry) {
                augmented[row * 8 + entry] -=
                    factor * augmented[column * 8 + entry];
            }
        }
    }

    Real inverseNorm = 0.0;
    for (std::size_t row = 0; row < 4; ++row) {
        Real rowNorm = 0.0;
        for (std::size_t column = 0; column < 4; ++column) {
            const Complex value = augmented[row * 8 + 4 + column];
            block.inverse[row * 4 + column] = value;
            rowNorm += std::abs(value);
        }
        inverseNorm = std::max(inverseNorm, rowNorm);
    }

    Real residualNorm = 0.0;
    for (std::size_t row = 0; row < 4; ++row) {
        Real rowResidual = 0.0;
        for (std::size_t column = 0; column < 4; ++column) {
            Complex value{};
            for (std::size_t inner = 0; inner < 4; ++inner) {
                value += block.values[row * 4 + inner] *
                    block.inverse[inner * 4 + column];
            }
            if (row == column) {
                value -= Complex{1.0, 0.0};
            }
            rowResidual += std::abs(value);
        }
        residualNorm = std::max(residualNorm, rowResidual);
    }

    const Real conditionEstimate = matrixNorm * inverseNorm;
    const Real epsilon = std::numeric_limits<Real>::epsilon();
    const Real maximumCondition = Real{1} / std::sqrt(epsilon);
    const Real residualLimit = Real{512} * epsilon *
        std::max(conditionEstimate, Real{1});
    block.inverseReliable = std::isfinite(conditionEstimate) &&
        conditionEstimate <= maximumCondition &&
        std::isfinite(residualNorm) && residualNorm <= residualLimit;
}

void prepareUniformBlockInverses(std::vector<UniformModeBlock>& blocks) {
    for (auto& block : blocks) {
        prepareUniformBlockInverse(block);
    }
}

void setOrderMode(std::vector<UniformModeBlock>& blocks,
                    std::vector<Complex>& gamma,
                    std::size_t harmonic,
                    std::size_t harmonicCount,
                    std::size_t localSlot,
                    const Matrix& localVectors,
                    std::size_t localCol,
                    Complex localGamma) {
    const Real f = std::abs(stateFluxZ(localVectors, localCol));
    const Real scale = f > 1e-300 ? std::sqrt(f) : 1.0;
    const auto& src = localVectors.data();
    const std::size_t localCols = localVectors.cols();
    UniformModeBlock& block = blocks[harmonic];
    for (std::size_t component = 0; component < 4; ++component) {
        block.values[component * 4 + localSlot] =
            src[component * localCols + localCol] / scale;
    }
    const std::size_t globalCol =
        localSlot * harmonicCount + harmonic;
    gamma[globalCol] = localGamma;
}

LayerModes anisotropicUniformModes(const Tensor3& eps,
                                     const Tensor3& mu,
                                     const Matrix& Kx,
                                     const Matrix& Ky,
                                     Real thicknessUm,
                                     Real wavelengthUm) {
    const std::size_t N = Kx.rows();
    const std::size_t modeCount = 2 * N;
    std::vector<UniformModeBlock> blocks(N);
    std::vector<Complex> gamma(4 * N);
    const auto kx = diagonalEntries(Kx);
    const auto ky = diagonalEntries(Ky);

    for (std::size_t h = 0; h < N; ++h) {
        Eigensystem er = eig(anisotropicOrderMatrix(eps, mu, kx[h], ky[h]));
        normalizeColumns(er.vectors);
        const auto order = fluxModeOrder(er.values, er.vectors, 2);
        setOrderMode(blocks, gamma, h, N, 0, er.vectors, order[0], er.values[order[0]]);
        setOrderMode(blocks, gamma, h, N, 1, er.vectors, order[1], er.values[order[1]]);
        setOrderMode(blocks, gamma, h, N, 2, er.vectors, order[2], er.values[order[2]]);
        setOrderMode(blocks, gamma, h, N, 3, er.vectors, order[3], er.values[order[3]]);
    }
    prepareUniformBlockInverses(blocks);

    std::vector<Complex> phase =
        makePropagationPhases(gamma, modeCount, thicknessUm, wavelengthUm);
    return {
        Matrix{},
        std::move(phase),
        std::move(gamma),
        LayerComputationKind::UniformTransfer,
        false,
        false,
        std::move(blocks),
    };
}

LayerModes isotropicUniformModes(Complex epsR,
                                   Complex muR,
                                   const Matrix& Kx,
                                   const Matrix& Ky,
    Real thicknessUm,
    Real wavelengthUm) {
    const std::size_t N = Kx.rows();
    std::vector<UniformModeBlock> blocks(N);
    const auto kx = diagonalEntries(Kx);
    const auto ky = diagonalEntries(Ky);
    std::vector<Complex> gamma(4 * N);

    auto fillState = [&](std::size_t localSlot, std::size_t i, Complex gz, bool te) {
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
            Hx = (ay * Ez - gz * Ey) / muR;
            Hy = (gz * Ex - ax * Ez) / muR;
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
            Ex = (gz * Hy - ay * Hz) / epsR;
            Ey = (ax * Hz - gz * Hx) / epsR;
        }
        UniformModeBlock& block = blocks[i];
        block.values[localSlot] = Ex;
        block.values[4 + localSlot] = Ey;
        block.values[8 + localSlot] = Hx;
        block.values[12 + localSlot] = Hy;
        gamma[localSlot * N + i] = gz;
    };

    for (std::size_t i = 0; i < N; ++i) {
        const Complex gamma2 = epsR * muR - kx[i] * kx[i] - ky[i] * ky[i];
        const Complex gz = gammaBranch(gamma2);
        fillState(0, i, gz, true);
        fillState(1, i, gz, false);
        fillState(2, i, -gz, true);
        fillState(3, i, -gz, false);
    }

    for (auto& block : blocks) {
        normalizeUniformBlockFlux(block);
    }
    prepareUniformBlockInverses(blocks);

    std::vector<Complex> phase =
        makePropagationPhases(gamma, 2 * N, thicknessUm, wavelengthUm);
    return {
        Matrix{},
        std::move(phase),
        std::move(gamma),
        LayerComputationKind::UniformTransfer,
        true,
        false,
        std::move(blocks),
    };
}

} // namespace

void annotateTensorFourierMetadata(TensorFourierMatrices& tensors,
                                      std::size_t harmonicCount) {
    tensors.metadata.valid = true;
    tensors.metadata.harmonicCount = harmonicCount;
    tensors.metadata.factorizationComplete =
        tensorQBlocksComplete(tensors.liEpsQ, harmonicCount) &&
        tensorQBlocksComplete(tensors.liMuQ, harmonicCount) &&
        !inverseBlockNeedsCompletion(tensors.liEpsQZzInverse, harmonicCount) &&
        !inverseBlockNeedsCompletion(tensors.liMuQZzInverse, harmonicCount);
    tensors.metadata.scalarEpsilonBlocks =
        tensorEpsilonBlocksAreScalarMaterial(tensors);
    Complex commonMu{};
    tensors.metadata.commonScalarMuIdentity =
        tensorMuBlocksAreCommonScalarIdentity(tensors, &commonMu);
    tensors.metadata.commonScalarMu = commonMu;
    tensors.metadata.diagonalEpsilonBlocks =
        diagonalEpsilonBlocksSupportReducedModes(tensors);
}

const std::vector<Complex>& propagationPhase(const LayerModes& modes) {
    if (!modes.phase.empty()) {
        return modes.phase;
    }
    throw std::invalid_argument("layer modes do not contain propagation phase storage");
}

bool hasCompactUniformModes(const LayerModes& modes) noexcept {
    return !modes.uniformBlocks.empty();
}

std::size_t layerHarmonicCount(const LayerModes& modes) {
    if (hasCompactUniformModes(modes)) {
        return modes.uniformBlocks.size();
    }
    if (modes.W.rows() == 0 || modes.W.rows() % 4 != 0 ||
        modes.W.cols() != modes.W.rows()) {
        throw std::invalid_argument(
            "layer modes must contain compact uniform blocks or a square 4N mode matrix");
    }
    return modes.W.rows() / 4;
}

std::size_t layerStateSize(const LayerModes& modes) {
    return 4 * layerHarmonicCount(modes);
}

Complex modeStateValue(const LayerModes& modes,
                       std::size_t row,
                       std::size_t column) {
    const std::size_t N = layerHarmonicCount(modes);
    const std::size_t stateSize = 4 * N;
    if (row >= stateSize || column >= stateSize) {
        throw std::out_of_range("mode matrix entry is outside layer mode storage");
    }
    if (!hasCompactUniformModes(modes)) {
        return modes.W(row, column);
    }

    const std::size_t rowHarmonic = row % N;
    const std::size_t columnHarmonic = column % N;
    if (rowHarmonic != columnHarmonic) {
        return {};
    }
    const std::size_t component = row / N;
    const std::size_t localColumn = column / N;
    return modes.uniformBlocks[rowHarmonic].values[component * 4 + localColumn];
}

Matrix materializeModeMatrix(const LayerModes& modes) {
    if (!hasCompactUniformModes(modes)) {
        return modes.W;
    }
    const std::size_t N = layerHarmonicCount(modes);
    Matrix dense(4 * N, 4 * N);
    for (std::size_t harmonic = 0; harmonic < N; ++harmonic) {
        const auto& block = modes.uniformBlocks[harmonic].values;
        for (std::size_t component = 0; component < 4; ++component) {
            const std::size_t row = component * N + harmonic;
            for (std::size_t localColumn = 0; localColumn < 4; ++localColumn) {
                const std::size_t column = localColumn * N + harmonic;
                dense(row, column) = block[component * 4 + localColumn];
            }
        }
    }
    return dense;
}

Real stateFluxZ(const Matrix& W, std::size_t c) {
    if (W.rows() % 4 != 0 || c >= W.cols()) {
        throw std::invalid_argument("flux calculation expects a 4N state matrix and valid column");
    }
    return stateFluxZUnchecked(W, c);
}

Real propagatingFluxWeight(const LayerModes& modes, std::size_t column) {
    const std::size_t N = layerHarmonicCount(modes);
    if (column >= 4 * N) {
        throw std::invalid_argument("flux calculation column is outside layer mode storage");
    }
    Real rawFlux{};
    if (hasCompactUniformModes(modes)) {
        rawFlux = uniformBlockFlux(
            modes.uniformBlocks[column % N],
            column / N);
    } else {
        rawFlux = stateFluxZ(modes.W, column);
    }
    const Real flux = std::abs(rawFlux);
    return flux > Real{1e-10} ? flux : Real{0.0};
}

Matrix propagationMatrixBlock(const LayerModes& modes, std::size_t offset, std::size_t count) {
    const auto& phase = propagationPhase(modes);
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

LayerModes computeUniformModes(
    const Tensor3& eps,
    const Tensor3& mu,
    const Matrix& Kx,
    const Matrix& Ky,
    Real thicknessUm,
    Real wavelengthUm) {
    if (Kx.rows() != Kx.cols() || Ky.rows() != Ky.cols() || Kx.rows() != Ky.rows()) {
        throw std::invalid_argument("Kx and Ky must be square matrices with equal size");
    }

    Complex epsScalar{};
    Complex muScalar{};
    if (tensorIsScalar(eps, &epsScalar) && tensorIsScalar(mu, &muScalar)) {
        return isotropicUniformModes(
            epsScalar, muScalar, Kx, Ky, thicknessUm, wavelengthUm);
    }

    return anisotropicUniformModes(eps, mu, Kx, Ky, thicknessUm, wavelengthUm);
}

static LayerModes computeIsotropicPeriodicModesImpl(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Real thicknessUm,
    Real wavelengthUm,
    bool allowYMirrorSymmetrySplit);

static LayerModes computeAnisotropicTensorPeriodicModesImpl(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Real thicknessUm,
    Real wavelengthUm);

LayerModes computePeriodicModes(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Real thicknessUm,
    Real wavelengthUm,
    bool allowYMirrorSymmetrySplit) {
    const std::size_t N = Kx.rows();
    std::optional<TensorFourierMatrices> completed;
    if (!tensorMetadataValidFor(tensors, N) ||
        !tensors.metadata.factorizationComplete) {
        completed = completedFactorizationIfNeeded(tensors, N);
    }
    const TensorFourierMatrices& effective = completed ? *completed : tensors;
    const bool useMetadata = !completed &&
        tensorMetadataValidFor(effective, N) &&
        effective.metadata.factorizationComplete;
    const bool scalarEpsilon = useMetadata
        ? effective.metadata.scalarEpsilonBlocks
        : tensorEpsilonBlocksAreScalarMaterial(effective);
    const bool commonScalarMu = useMetadata
        ? effective.metadata.commonScalarMuIdentity
        : tensorMuBlocksAreCommonScalarIdentity(effective);
    const bool diagonalEpsilon = useMetadata
        ? effective.metadata.diagonalEpsilonBlocks
        : diagonalEpsilonBlocksSupportReducedModes(effective);
    if (scalarEpsilon && commonScalarMu && diagonalEpsilon) {
        return computeIsotropicPeriodicModesImpl(
            effective,
            Kx,
            Ky,
            thicknessUm,
            wavelengthUm,
            allowYMirrorSymmetrySplit);
    }
    if (commonScalarMu) {
        const Complex muR = periodicScalarMuFromTensorBlocks(effective, N);
        if (auto reduced = computePeriodicModesInPlaneReduced(
                effective,
                Kx,
                Ky,
                muR,
                thicknessUm,
                wavelengthUm,
                allowYMirrorSymmetrySplit)) {
            return std::move(*reduced);
        }
    }
    return computeAnisotropicTensorPeriodicModesImpl(
        effective, Kx, Ky, thicknessUm, wavelengthUm);
}

static LayerModes computeIsotropicPeriodicModesImpl(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Real thicknessUm,
    Real wavelengthUm,
    bool allowYMirrorSymmetrySplit) {
    const std::size_t N = Kx.rows();
    if (Kx.cols() != N || Ky.rows() != N || Ky.cols() != N) {
        throw std::invalid_argument("Kx and Ky must be square matrices with equal size");
    }
    validateTensorBlockSize(tensors, N);
    if (!tensorMetadataValidFor(tensors, N) &&
        !tensorEpsilonBlocksAreScalarMaterial(tensors)) {
        throw std::invalid_argument(
            "isotropic periodic RCWA route requires scalar epsilon tensor blocks");
    }
    const Complex muR = periodicScalarMuFromTensorBlocks(tensors, N);
    if (auto reduced = computePeriodicModesReduced(
            tensors,
            Kx,
            Ky,
            muR,
            thicknessUm,
            wavelengthUm,
            allowYMirrorSymmetrySplit)) {
        return std::move(*reduced);
    }
    throw std::runtime_error("isotropic periodic RCWA route requires diagonal epsilon blocks");
}

static LayerModes computeAnisotropicTensorPeriodicModesImpl(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Real thicknessUm,
    Real wavelengthUm) {
    const std::size_t N = Kx.rows();
    if (Kx.cols() != N || Ky.rows() != N || Ky.cols() != N) {
        throw std::invalid_argument("Kx and Ky must be square matrices with equal size");
    }
    validateTensorBlockSize(tensors, N);
    const auto kx = diagonalEntries(Kx);
    const auto ky = diagonalEntries(Ky);

    const Matrix& E11 = tensors.liEpsQ[0][0];
    const Matrix& E12 = tensors.liEpsQ[0][1];
    const Matrix& E13 = tensors.liEpsQ[0][2];
    const Matrix& E21 = tensors.liEpsQ[1][0];
    const Matrix& E22 = tensors.liEpsQ[1][1];
    const Matrix& E23 = tensors.liEpsQ[1][2];
    const Matrix& E31 = tensors.liEpsQ[2][0];
    const Matrix& E32 = tensors.liEpsQ[2][1];
    const Matrix& E33 = tensors.liEpsQ[2][2];
    const Matrix& M11 = tensors.liMuQ[0][0];
    const Matrix& M12 = tensors.liMuQ[0][1];
    const Matrix& M13 = tensors.liMuQ[0][2];
    const Matrix& M21 = tensors.liMuQ[1][0];
    const Matrix& M22 = tensors.liMuQ[1][1];
    const Matrix& M23 = tensors.liMuQ[1][2];
    const Matrix& M31 = tensors.liMuQ[2][0];
    const Matrix& M32 = tensors.liMuQ[2][1];
    const Matrix& M33 = tensors.liMuQ[2][2];

    Matrix computedInvE33;
    const Matrix* invE33 = &tensors.liEpsQZzInverse;
    if (invE33->empty()) {
        computedInvE33 = inverse(E33);
        invE33 = &computedInvE33;
    }
    Matrix computedInvM33;
    const Matrix* invM33 = &tensors.liMuQZzInverse;
    if (invM33->empty()) {
        computedInvM33 = inverse(M33);
        invM33 = &computedInvM33;
    }
    const Matrix kxInvE33 = leftScaleRows(kx, *invE33);
    const Matrix kyInvE33 = leftScaleRows(ky, *invE33);
    const Matrix kxInvM33 = leftScaleRows(kx, *invM33);
    const Matrix kyInvM33 = leftScaleRows(ky, *invM33);
    const Matrix E23InvE33 = E23 * *invE33;
    const Matrix E13InvE33 = E13 * *invE33;
    const Matrix M23InvM33 = M23 * *invM33;
    const Matrix M13InvM33 = M13 * *invM33;

    const Matrix A00 = -(kxInvE33 * E31) - rightScaleColumns(M23InvM33, ky);
    const Matrix A01 = -(kxInvE33 * E32) + rightScaleColumns(M23InvM33, kx);
    const Matrix A02 = rightScaleColumns(kxInvE33, ky) + M21 - M23InvM33 * M31;
    const Matrix A03 = -rightScaleColumns(kxInvE33, kx) + M22 - M23InvM33 * M32;

    const Matrix A10 = -(kyInvE33 * E31) + rightScaleColumns(M13InvM33, ky);
    const Matrix A11 = -(kyInvE33 * E32) - rightScaleColumns(M13InvM33, kx);
    const Matrix A12 = rightScaleColumns(kyInvE33, ky) - M11 + M13InvM33 * M31;
    const Matrix A13 = -rightScaleColumns(kyInvE33, kx) - M12 + M13InvM33 * M32;

    const Matrix A20 = -rightScaleColumns(kxInvM33, ky) - E21 + E23InvE33 * E31;
    const Matrix A21 = rightScaleColumns(kxInvM33, kx) - E22 + E23InvE33 * E32;
    const Matrix A22 = -(kxInvM33 * M31) - rightScaleColumns(E23InvE33, ky);
    const Matrix A23 = -(kxInvM33 * M32) + rightScaleColumns(E23InvE33, kx);

    const Matrix A30 = -rightScaleColumns(kyInvM33, ky) + E11 - E13InvE33 * E31;
    const Matrix A31 = rightScaleColumns(kyInvM33, kx) + E12 - E13InvE33 * E32;
    const Matrix A32 = -(kyInvM33 * M31) + rightScaleColumns(E13InvE33, ky);
    const Matrix A33 = -(kyInvM33 * M32) - rightScaleColumns(E13InvE33, kx);

    const Matrix A = block4(A00, A01, A02, A03,
                            A10, A11, A12, A13,
                            A20, A21, A22, A23,
                            A30, A31, A32, A33);
    return modesFromStateMatrix(A, thicknessUm, wavelengthUm);
}

} // namespace rcwa
