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
                                               Real wavelengthUm) {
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
    };
}

std::optional<LayerModes> computePeriodicModesReduced(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Complex muR,
    Real thicknessUm,
    Real wavelengthUm) {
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

    Eigensystem er = eig(reducedOperator);
    normalizeColumns(er.vectors);
    Matrix magneticNumerator = C * er.vectors;
    return makeModesFromReducedEigensystem(
        std::move(er.vectors),
        std::move(magneticNumerator),
        std::move(er.values),
        thicknessUm,
        wavelengthUm);
}

std::optional<LayerModes> computePeriodicModesInPlaneReduced(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Complex muR,
    Real thicknessUm,
    Real wavelengthUm) {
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

    Eigensystem er = eig(Q * C);
    normalizeColumns(er.vectors);
    Matrix magneticNumerator = C * er.vectors;
    return makeModesFromReducedEigensystem(
        std::move(er.vectors),
        std::move(magneticNumerator),
        std::move(er.values),
        thicknessUm,
        wavelengthUm);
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

void setOrderMode(Matrix& W,
                    std::vector<Complex>& gamma,
                    std::size_t harmonic,
                    std::size_t harmonicCount,
                    std::size_t globalCol,
                    const Matrix& localVectors,
                    std::size_t localCol,
                    Complex localGamma) {
    const Real f = std::abs(stateFluxZ(localVectors, localCol));
    const Real scale = f > 1e-300 ? std::sqrt(f) : 1.0;
    auto& dst = W.data();
    const auto& src = localVectors.data();
    const std::size_t cols = W.cols();
    const std::size_t localCols = localVectors.cols();
    dst[harmonic * cols + globalCol] = src[localCol] / scale;
    dst[(harmonicCount + harmonic) * cols + globalCol] =
        src[localCols + localCol] / scale;
    dst[(2 * harmonicCount + harmonic) * cols + globalCol] =
        src[2 * localCols + localCol] / scale;
    dst[(3 * harmonicCount + harmonic) * cols + globalCol] =
        src[3 * localCols + localCol] / scale;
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
    Matrix W(4 * N, 4 * N);
    std::vector<Complex> gamma(4 * N);
    const auto kx = diagonalEntries(Kx);
    const auto ky = diagonalEntries(Ky);

    for (std::size_t h = 0; h < N; ++h) {
        Eigensystem er = eig(anisotropicOrderMatrix(eps, mu, kx[h], ky[h]));
        normalizeColumns(er.vectors);
        const auto order = fluxModeOrder(er.values, er.vectors, 2);
        setOrderMode(W, gamma, h, N, h, er.vectors, order[0], er.values[order[0]]);
        setOrderMode(W, gamma, h, N, N + h, er.vectors, order[1], er.values[order[1]]);
        setOrderMode(
            W, gamma, h, N, modeCount + h, er.vectors, order[2], er.values[order[2]]);
        setOrderMode(
            W, gamma, h, N, modeCount + N + h, er.vectors, order[3], er.values[order[3]]);
    }

    std::vector<Complex> phase =
        makePropagationPhases(gamma, modeCount, thicknessUm, wavelengthUm);
    return {
        std::move(W),
        std::move(phase),
        std::move(gamma),
        LayerComputationKind::UniformTransfer,
        false,
    };
}

LayerModes isotropicUniformModes(Complex epsR,
                                   Complex muR,
                                   const Matrix& Kx,
                                   const Matrix& Ky,
                                   Real thicknessUm,
                                   Real wavelengthUm) {
    const std::size_t N = Kx.rows();
    Matrix W(4 * N, 4 * N);
    const auto kx = diagonalEntries(Kx);
    const auto ky = diagonalEntries(Ky);
    std::vector<Complex> gamma(4 * N);

    auto fillState = [&](std::size_t col, std::size_t i, Complex gz, bool te) {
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
        W(i, col) = Ex;
        W(N + i, col) = Ey;
        W(2 * N + i, col) = Hx;
        W(3 * N + i, col) = Hy;
        gamma[col] = gz;
    };

    for (std::size_t i = 0; i < N; ++i) {
        const Complex gamma2 = epsR * muR - kx[i] * kx[i] - ky[i] * ky[i];
        const Complex gz = gammaBranch(gamma2);
        fillState(i, i, gz, true);
        fillState(N + i, i, gz, false);
        fillState(2 * N + i, i, -gz, true);
        fillState(3 * N + i, i, -gz, false);
    }

    normalizeStateFlux(W);

    std::vector<Complex> phase =
        makePropagationPhases(gamma, 2 * N, thicknessUm, wavelengthUm);
    return {
        std::move(W),
        std::move(phase),
        std::move(gamma),
        LayerComputationKind::UniformTransfer,
        true,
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

Real stateFluxZ(const Matrix& W, std::size_t c) {
    if (W.rows() % 4 != 0 || c >= W.cols()) {
        throw std::invalid_argument("flux calculation expects a 4N state matrix and valid column");
    }
    return stateFluxZUnchecked(W, c);
}

Real propagatingFluxWeight(const LayerModes& modes, std::size_t column) {
    const Real flux = std::abs(stateFluxZ(modes.W, column));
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
    Real wavelengthUm);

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
    Real wavelengthUm) {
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
            effective, Kx, Ky, thicknessUm, wavelengthUm);
    }
    if (commonScalarMu) {
        const Complex muR = periodicScalarMuFromTensorBlocks(effective, N);
        if (auto reduced = computePeriodicModesInPlaneReduced(
                effective, Kx, Ky, muR, thicknessUm, wavelengthUm)) {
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
    Real wavelengthUm) {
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
            tensors, Kx, Ky, muR, thicknessUm, wavelengthUm)) {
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
