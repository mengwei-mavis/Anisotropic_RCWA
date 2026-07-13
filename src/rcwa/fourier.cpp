#include "rcwa/fourier.hpp"

#include <cassert>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#ifdef RCWA_HAS_FFTW
#include <fftw3.h>
#endif

#ifdef RCWA_HAS_FFTW
#ifdef RCWA_SINGLE_PRECISION
#define RCWA_FFTW_COMPLEX fftwf_complex
#define RCWA_FFTW_MALLOC fftwf_malloc
#define RCWA_FFTW_FREE fftwf_free
#define RCWA_FFTW_PLAN fftwf_plan
#define RCWA_FFTW_PLAN_DFT_1D fftwf_plan_dft_1d
#define RCWA_FFTW_PLAN_DFT_2D fftwf_plan_dft_2d
#define RCWA_FFTW_EXECUTE fftwf_execute
#define RCWA_FFTW_EXECUTE_DFT fftwf_execute_dft
#define RCWA_FFTW_DESTROY_PLAN fftwf_destroy_plan
#else
#define RCWA_FFTW_COMPLEX fftw_complex
#define RCWA_FFTW_MALLOC fftw_malloc
#define RCWA_FFTW_FREE fftw_free
#define RCWA_FFTW_PLAN fftw_plan
#define RCWA_FFTW_PLAN_DFT_1D fftw_plan_dft_1d
#define RCWA_FFTW_PLAN_DFT_2D fftw_plan_dft_2d
#define RCWA_FFTW_EXECUTE fftw_execute
#define RCWA_FFTW_EXECUTE_DFT fftw_execute_dft
#define RCWA_FFTW_DESTROY_PLAN fftw_destroy_plan
#endif
#endif

namespace rcwa {

namespace {

bool complexIsFinite(Complex value) {
    return std::isfinite(std::real(value)) && std::isfinite(std::imag(value));
}

void requireFiniteComplex(Complex value, const char* context) {
    if (!complexIsFinite(value)) {
        throw std::invalid_argument(std::string(context) + " must be finite");
    }
}

void requireFiniteSamples(const std::vector<Complex>& samples, const char* context) {
    for (const Complex value : samples) {
        if (!complexIsFinite(value)) {
            throw std::invalid_argument(
                std::string(context) + " must contain only finite values");
        }
    }
}

int halfOrder(int N) {
    if (N <= 0 || N % 2 == 0) {
        throw std::invalid_argument("RCWA harmonic count N must be a positive odd integer");
    }
    return N / 2;
}

std::size_t coeffIndex2d(int p, int q, int Nx, int Ny) {
    const int Mx = halfOrder(Nx);
    const int My = halfOrder(Ny);
    return static_cast<std::size_t>(q + My) * static_cast<std::size_t>(Nx) +
        static_cast<std::size_t>(p + Mx);
}

std::size_t harmonicIndex2d(int ix, int iy, int Nx) {
    return static_cast<std::size_t>(iy) * static_cast<std::size_t>(Nx) +
        static_cast<std::size_t>(ix);
}

std::size_t checkedGridSize(int sampleCountX,
                              int sampleCountY,
                              const char* context) {
    if (sampleCountX <= 0 || sampleCountY <= 0) {
        throw std::invalid_argument(std::string(context) + " sample counts must be positive");
    }
    const auto sx = static_cast<std::size_t>(sampleCountX);
    const auto sy = static_cast<std::size_t>(sampleCountY);
    if (sx > std::numeric_limits<std::size_t>::max() / sy) {
        throw std::invalid_argument(std::string(context) + " sample grid is too large");
    }
    return sx * sy;
}

std::size_t checkedSquareSize(std::size_t n, const char* context) {
    if (n != 0 && n > std::numeric_limits<std::size_t>::max() / n) {
        throw std::invalid_argument(std::string(context) + " matrix is too large");
    }
    return n * n;
}

Matrix scalarIdentityMatrix(Complex value, std::size_t n) {
    Matrix out(n, n);
    for (std::size_t i = 0; i < n; ++i) {
        out.data()[i * n + i] = value;
    }
    return out;
}

Matrix reciprocalScalarIdentityMatrix(Complex value,
                                         std::size_t n,
                                         const char* context) {
    if (std::abs(value) == Real{0.0}) {
        throw std::runtime_error(std::string(context) + " is singular");
    }
    return scalarIdentityMatrix(Complex{1.0, 0.0} / value, n);
}

void fillUniformTensorBlocks(std::array<std::array<Matrix, 3>, 3>& blocks,
                                const Tensor3& tensor,
                                std::size_t n) {
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            blocks[r][c] = scalarIdentityMatrix(tensor(r, c), n);
        }
    }
}

std::vector<Complex> coeffsForBinary(Real fillFactor,
                                       Complex ridge,
                                       Complex groove,
                                       int N,
                                       Real centerOffsetFraction) {
    if (!std::isfinite(fillFactor) || fillFactor < 0.0 || fillFactor > 1.0) {
        throw std::invalid_argument("fill_factor must be finite and in [0, 1]");
    }
    requireFiniteComplex(ridge, "binary grating ridge value");
    requireFiniteComplex(groove, "binary grating groove value");
    if (!std::isfinite(centerOffsetFraction)) {
        throw std::invalid_argument("binary grating center offset must be finite");
    }
    const int M = halfOrder(N);
    std::vector<Complex> coeffs(static_cast<std::size_t>(N));
    for (int p = -M; p <= M; ++p) {
        Complex value{};
        if (p == 0) {
            value = groove + (ridge - groove) * fillFactor;
        } else {
            const Real x = pi * static_cast<Real>(p) * fillFactor;
            const Real sinc = std::sin(x) / (pi * static_cast<Real>(p));
            value = (ridge - groove) * sinc;
            const Real phase = -twoPi * static_cast<Real>(p) * centerOffsetFraction;
            value *= std::exp(Complex{0.0, phase});
        }
        coeffs[static_cast<std::size_t>(p + M)] = value;
    }
    return coeffs;
}

void fillLiQUniform(std::array<std::array<Matrix, 3>, 3>& q,
                       Matrix& zzInverse,
                       const Tensor3& tensor,
                       std::size_t n,
                       const char* zzName) {
    fillUniformTensorBlocks(q, tensor, n);
    zzInverse = reciprocalScalarIdentityMatrix(tensor(2, 2), n, zzName);
}

void fillLiEpsQUniform(TensorFourierMatrices& out, const Tensor3& eps, int N) {
    fillLiQUniform(
        out.liEpsQ,
        out.liEpsQZzInverse,
        eps,
        static_cast<std::size_t>(N),
        "epsilon_zz");
}

void fillLiEpsQUniform(TensorFourierMatrices& out,
                           const Tensor3& eps,
                           const HarmonicBasis& basis) {
    fillLiQUniform(out.liEpsQ, out.liEpsQZzInverse, eps, basis.size(), "epsilon_zz");
}

void fillLiMuQUniform(TensorFourierMatrices& out, const Tensor3& mu, int N) {
    fillLiQUniform(
        out.liMuQ,
        out.liMuQZzInverse,
        mu,
        static_cast<std::size_t>(N),
        "mu_zz");
}

void fillLiMuQUniform(TensorFourierMatrices& out,
                          const Tensor3& mu,
                          const HarmonicBasis& basis) {
    fillLiQUniform(out.liMuQ, out.liMuQZzInverse, mu, basis.size(), "mu_zz");
}

int convolutionCoeffCount(int retainedCount) {
    halfOrder(retainedCount);
    if (retainedCount > (std::numeric_limits<int>::max() + std::int64_t{1}) / 2) {
        throw std::invalid_argument("convolution coefficient count exceeds integer range");
    }
    return 2 * retainedCount - 1;
}

int coeffCountForSpan(int span) {
    if (span < 0) {
        throw std::invalid_argument("harmonic basis span must be non-negative");
    }
    if (span > (std::numeric_limits<int>::max() - 1) / 2) {
        throw std::invalid_argument("harmonic basis span exceeds integer range");
    }
    return 2 * span + 1;
}

void updateBasisOrders(HarmonicBasis& basis) {
    basis.orderX = 0;
    basis.orderY = 0;
    for (const auto& order : basis.orders) {
        basis.orderX = std::max(basis.orderX, std::abs(order.m));
        basis.orderY = std::max(basis.orderY, std::abs(order.n));
    }
}

std::vector<Complex> binaryComposite(Real fillFactor,
                                      const Tensor3& a,
                                      const Tensor3& b,
                                      Complex (*fn)(const Tensor3&),
                                      int N,
                                      Real centerOffsetFraction) {
    return fourierCoeffsBinaryGrating(
        fillFactor, fn(a), fn(b), N, centerOffsetFraction);
}

std::vector<Complex> lift1dCoeffsTo2d(const std::vector<Complex>& coeffs1d,
                                          int coeffCountX,
                                          int coeffCountY) {
    const int Mx = coeffCountX / 2;
    const int My = coeffCountY / 2;
    if (coeffs1d.size() != static_cast<std::size_t>(coeffCountX)) {
        throw std::invalid_argument("1D coefficient count must match x coefficient grid");
    }
    std::vector<Complex> out(checkedGridSize(
        coeffCountX,
        coeffCountY,
        "2D Fourier coefficient"));
    for (int p = -Mx; p <= Mx; ++p) {
        out[static_cast<std::size_t>(My * coeffCountX + (p + Mx))] =
            coeffs1d[static_cast<std::size_t>(p + Mx)];
    }
    return out;
}

Matrix liftedBinaryConvMatrix(Real fillFactor,
                                 const Tensor3& ridge,
                                 const Tensor3& groove,
                                 Complex (*component)(const Tensor3&),
                                 int coeffCountX,
                                 int coeffCountY,
                                 int retainedCountX,
                                 int retainedCountY,
                                 Real centerOffsetFraction) {
    const auto coeffs = lift1dCoeffsTo2d(
        fourierCoeffsBinaryGrating(
            fillFactor,
            component(ridge),
            component(groove),
            coeffCountX,
            centerOffsetFraction),
        coeffCountX,
        coeffCountY);
    return convMatrix2d(
        coeffs, coeffCountX, coeffCountY, retainedCountX, retainedCountY);
}

template <typename Conv>
void fillLiQFromConvolution(std::array<std::array<Matrix, 3>, 3>& q,
                                Matrix& zzInverse,
                                Conv&& conv) {
    q[0][0] = inverse(conv([](const Tensor3& e) {
        return Complex{1.0, 0.0} / e(0, 0);
    }));
    const Matrix c12 = conv([](const Tensor3& e) { return e(0, 1) / e(0, 0); });
    const Matrix c13 = conv([](const Tensor3& e) { return e(0, 2) / e(0, 0); });
    const Matrix c21 = conv([](const Tensor3& e) { return e(1, 0) / e(0, 0); });
    const Matrix c31 = conv([](const Tensor3& e) { return e(2, 0) / e(0, 0); });

    q[0][1] = q[0][0] * c12;
    q[0][2] = q[0][0] * c13;
    q[1][0] = c21 * q[0][0];
    q[2][0] = c31 * q[0][0];

    q[1][1] = c21 * q[0][0] * c12 + conv([](const Tensor3& e) {
        return e(1, 1) - e(1, 0) * e(0, 1) / e(0, 0);
    });
    q[1][2] = c21 * q[0][0] * c13 + conv([](const Tensor3& e) {
        return e(1, 2) - e(1, 0) * e(0, 2) / e(0, 0);
    });
    q[2][1] = c31 * q[0][0] * c12 + conv([](const Tensor3& e) {
        return e(2, 1) - e(2, 0) * e(0, 1) / e(0, 0);
    });
    q[2][2] = c31 * q[0][0] * c13 + conv([](const Tensor3& e) {
        return e(2, 2) - e(2, 0) * e(0, 2) / e(0, 0);
    });
    zzInverse = inverse(q[2][2]);
}

template <typename Conv>
void fillYNormalLiQFromConvolution(std::array<std::array<Matrix, 3>, 3>& q,
                                         Matrix& zzInverse,
                                         Conv&& conv) {
    q[1][1] = inverse(conv([](const Tensor3& e) {
        return Complex{1.0, 0.0} / e(1, 1);
    }));
    const Matrix c10 = conv([](const Tensor3& e) { return e(1, 0) / e(1, 1); });
    const Matrix c12 = conv([](const Tensor3& e) { return e(1, 2) / e(1, 1); });
    const Matrix c01 = conv([](const Tensor3& e) { return e(0, 1) / e(1, 1); });
    const Matrix c21 = conv([](const Tensor3& e) { return e(2, 1) / e(1, 1); });

    q[1][0] = q[1][1] * c10;
    q[1][2] = q[1][1] * c12;
    q[0][1] = c01 * q[1][1];
    q[2][1] = c21 * q[1][1];

    q[0][0] = c01 * q[1][1] * c10 + conv([](const Tensor3& e) {
        return e(0, 0) - e(0, 1) * e(1, 0) / e(1, 1);
    });
    q[0][2] = c01 * q[1][1] * c12 + conv([](const Tensor3& e) {
        return e(0, 2) - e(0, 1) * e(1, 2) / e(1, 1);
    });
    q[2][0] = c21 * q[1][1] * c10 + conv([](const Tensor3& e) {
        return e(2, 0) - e(2, 1) * e(1, 0) / e(1, 1);
    });
    q[2][2] = c21 * q[1][1] * c12 + conv([](const Tensor3& e) {
        return e(2, 2) - e(2, 1) * e(1, 2) / e(1, 1);
    });
    zzInverse = inverse(q[2][2]);
}

template <typename Conv>
void fillLiEpsQFromConvolution(TensorFourierMatrices& out, Conv&& conv) {
    fillLiQFromConvolution(out.liEpsQ, out.liEpsQZzInverse, std::forward<Conv>(conv));
}

template <typename Conv>
void fillYNormalLiEpsQFromConvolution(TensorFourierMatrices& out, Conv&& conv) {
    fillYNormalLiQFromConvolution(
        out.liEpsQ, out.liEpsQZzInverse, std::forward<Conv>(conv));
}

template <typename Conv>
void fillLiMuQFromConvolution(TensorFourierMatrices& out, Conv&& conv) {
    fillLiQFromConvolution(out.liMuQ, out.liMuQZzInverse, std::forward<Conv>(conv));
}

template <typename Conv>
void fillYNormalLiMuQFromConvolution(TensorFourierMatrices& out, Conv&& conv) {
    fillYNormalLiQFromConvolution(
        out.liMuQ, out.liMuQZzInverse, std::forward<Conv>(conv));
}

void fillLiEpsQBinary(TensorFourierMatrices& out,
                          Real fillFactor,
                          const Tensor3& ridge,
                          const Tensor3& groove,
                          int N,
                          Real centerOffsetFraction) {
    const int Nc = convolutionCoeffCount(N);
    auto conv = [&](Complex (*fn)(const Tensor3&)) {
        return toeplitzConvMatrix(
            binaryComposite(fillFactor, ridge, groove, fn, Nc, centerOffsetFraction), N);
    };
    fillLiEpsQFromConvolution(out, conv);
}

void fillLiMuQBinary(TensorFourierMatrices& out,
                         Real fillFactor,
                         const Tensor3& ridge,
                         const Tensor3& groove,
                         int N,
                         Real centerOffsetFraction) {
    const int Nc = convolutionCoeffCount(N);
    auto conv = [&](Complex (*fn)(const Tensor3&)) {
        return toeplitzConvMatrix(
            binaryComposite(fillFactor, ridge, groove, fn, Nc, centerOffsetFraction), N);
    };
    fillLiMuQFromConvolution(out, conv);
}

void fillLiEpsQBinary2d(TensorFourierMatrices& out,
                             Real fillFactor,
                             const Tensor3& ridge,
                             const Tensor3& groove,
                             int retainedCountX,
                             int retainedCountY,
                             Real centerOffsetFraction) {
    const int coeffCountX = convolutionCoeffCount(retainedCountX);
    const int coeffCountY = convolutionCoeffCount(retainedCountY);
    auto conv = [&](Complex (*component)(const Tensor3&)) {
        return liftedBinaryConvMatrix(
            fillFactor,
            ridge,
            groove,
            component,
            coeffCountX,
            coeffCountY,
            retainedCountX,
            retainedCountY,
            centerOffsetFraction);
    };
    fillLiEpsQFromConvolution(out, conv);
}

void fillLiMuQBinary2d(TensorFourierMatrices& out,
                            Real fillFactor,
                            const Tensor3& ridge,
                            const Tensor3& groove,
                            int retainedCountX,
                            int retainedCountY,
                            Real centerOffsetFraction) {
    const int coeffCountX = convolutionCoeffCount(retainedCountX);
    const int coeffCountY = convolutionCoeffCount(retainedCountY);
    auto conv = [&](Complex (*component)(const Tensor3&)) {
        return liftedBinaryConvMatrix(
            fillFactor,
            ridge,
            groove,
            component,
            coeffCountX,
            coeffCountY,
            retainedCountX,
            retainedCountY,
            centerOffsetFraction);
    };
    fillLiMuQFromConvolution(out, conv);
}

std::vector<Complex> tensorComponentSamples(const std::vector<Tensor3>& samples,
                                              std::size_t r,
                                              std::size_t c) {
    std::vector<Complex> out(samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i) out[i] = samples[i](r, c);
    return out;
}

std::vector<Complex> tensorFunctionSamples(const std::vector<Tensor3>& samples,
                                             Complex (*fn)(const Tensor3&)) {
    std::vector<Complex> out(samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i) {
        out[i] = fn(samples[i]);
    }
    return out;
}

bool allScalarTensors(const std::vector<Tensor3>& samples,
                        std::vector<Complex>* values = nullptr) {
    if (values != nullptr) {
        values->clear();
        values->reserve(samples.size());
    }
    for (const auto& t : samples) {
        Complex value{};
        if (!tensorIsScalar(t, &value)) {
            if (values != nullptr) {
                values->clear();
            }
            return false;
        }
        if (values != nullptr) {
            values->push_back(value);
        }
    }
    return true;
}

bool tensorSamplesAreConstant(const std::vector<Tensor3>& samples, Tensor3* value) {
    if (samples.empty()) {
        return false;
    }
    const Tensor3 first = samples.front();
    for (const auto& sample : samples) {
        if (sample.v != first.v) {
            return false;
        }
    }
    if (value != nullptr) {
        *value = first;
    }
    return true;
}

bool scalarSamplesAreConstant(const std::vector<Complex>& samples, Complex* value) {
    if (samples.empty()) {
        return false;
    }
    const Complex first = samples.front();
    for (const auto& sample : samples) {
        if (sample != first) {
            return false;
        }
    }
    if (value != nullptr) {
        *value = first;
    }
    return true;
}

bool complexDependencyClose(Complex a, Complex b) {
    const Real scale = std::max({Real{1.0}, std::abs(a), std::abs(b)});
    return std::abs(a - b) <= Real{1e-12} * scale;
}

bool scalarSamplesDependOnlyOnX(const std::vector<Complex>& samples,
                                     int sampleCountX,
                                     int sampleCountY) {
    for (int y = 1; y < sampleCountY; ++y) {
        for (int x = 0; x < sampleCountX; ++x) {
            const auto idx = static_cast<std::size_t>(y) *
                static_cast<std::size_t>(sampleCountX) +
                static_cast<std::size_t>(x);
            if (!complexDependencyClose(samples[idx], samples[static_cast<std::size_t>(x)])) {
                return false;
            }
        }
    }
    return true;
}

bool scalarSamplesDependOnlyOnY(const std::vector<Complex>& samples,
                                     int sampleCountX,
                                     int sampleCountY) {
    for (int y = 0; y < sampleCountY; ++y) {
        const auto row0 = static_cast<std::size_t>(y) *
            static_cast<std::size_t>(sampleCountX);
        for (int x = 1; x < sampleCountX; ++x) {
            if (!complexDependencyClose(samples[row0 + static_cast<std::size_t>(x)],
                                          samples[row0])) {
                return false;
            }
        }
    }
    return true;
}

bool tensorSamplesDependOnlyOnX(const std::vector<Tensor3>& samples,
                                     int sampleCountX,
                                     int sampleCountY) {
    for (int y = 1; y < sampleCountY; ++y) {
        for (int x = 0; x < sampleCountX; ++x) {
            const auto idx = static_cast<std::size_t>(y) *
                static_cast<std::size_t>(sampleCountX) +
                static_cast<std::size_t>(x);
            if (samples[idx].v != samples[static_cast<std::size_t>(x)].v) {
                return false;
            }
        }
    }
    return true;
}

bool tensorSamplesDependOnlyOnY(const std::vector<Tensor3>& samples,
                                     int sampleCountX,
                                     int sampleCountY) {
    for (int y = 0; y < sampleCountY; ++y) {
        const auto row0 = static_cast<std::size_t>(y) *
            static_cast<std::size_t>(sampleCountX);
        for (int x = 1; x < sampleCountX; ++x) {
            if (samples[row0 + static_cast<std::size_t>(x)].v != samples[row0].v) {
                return false;
            }
        }
    }
    return true;
}

void fillDirectLiQFromTensorBlocks(std::array<std::array<Matrix, 3>, 3>& q,
                                         Matrix& zzInverse,
                                         const std::array<std::array<Matrix, 3>, 3>& direct) {
    q = direct;
    zzInverse = inverse(q[2][2]);
}

void fillIsotropicTensorBlocks(std::array<std::array<Matrix, 3>, 3>& blocks,
                                  const Matrix& scalar,
                                  std::size_t n) {
    const Matrix zero(n, n);
    blocks[0][0] = scalar;
    blocks[0][1] = zero;
    blocks[0][2] = zero;
    blocks[1][0] = zero;
    blocks[1][1] = scalar;
    blocks[1][2] = zero;
    blocks[2][0] = zero;
    blocks[2][1] = zero;
    blocks[2][2] = scalar;
}

void fillScalarLi2dBlocks(std::array<std::array<Matrix, 3>, 3>& q,
                              Matrix& zzInverse,
                              const Matrix& directConv,
                              const Matrix& inverseConv,
                              bool factorizeX,
                              bool factorizeY,
                              std::size_t n) {
    const Matrix inverseRule = (factorizeX || factorizeY)
        ? inverse(inverseConv)
        : directConv;
    const Matrix zero(n, n);
    q[0][0] = factorizeX ? inverseRule : directConv;
    q[0][1] = zero;
    q[0][2] = zero;
    q[1][0] = zero;
    q[1][1] = factorizeY ? inverseRule : directConv;
    q[1][2] = zero;
    q[2][0] = zero;
    q[2][1] = zero;
    q[2][2] = directConv;
    zzInverse = inverse(directConv);
}

struct TangentProjectionSamples {
    std::vector<Complex> xx;
    std::vector<Complex> xy;
    std::vector<Complex> yx;
    std::vector<Complex> yy;
    bool hasInterface{};
};

struct TangentVectorSamples {
    std::vector<Real> tx;
    std::vector<Real> ty;
    bool hasInterface{};
};

std::size_t sampleIndex2d(int x, int y, int sampleCountX) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(sampleCountX) +
        static_cast<std::size_t>(x);
}

int wrapSampleIndex(int value, int count) {
    const int wrapped = value % count;
    return wrapped < 0 ? wrapped + count : wrapped;
}

int polTangentSmoothingIterations(int sampleCountX, int sampleCountY) {
    return std::max(20, std::min(128, (sampleCountX + sampleCountY) / 2));
}

Real blurredSampleComponent(const std::vector<Real>& values,
                              int x,
                              int y,
                              int sampleCountX,
                              int sampleCountY) {
    Real sum{};
    for (int dy = -1; dy <= 1; ++dy) {
        const int yy = wrapSampleIndex(y + dy, sampleCountY);
        const Real wy = dy == 0 ? Real{2.0} : Real{1.0};
        for (int dx = -1; dx <= 1; ++dx) {
            const int xx = wrapSampleIndex(x + dx, sampleCountX);
            const Real wx = dx == 0 ? Real{2.0} : Real{1.0};
            sum += wx * wy * values[sampleIndex2d(xx, yy, sampleCountX)];
        }
    }
    return sum / Real{16.0};
}

TangentVectorSamples tangentVectorFromMetricSamples(const std::vector<Real>& metricA,
                                                        const std::vector<Real>& metricB,
                                                        const std::vector<Real>& metricC,
                                                        Real metricScale,
                                                        int sampleCountX,
                                                        int sampleCountY) {
    const auto expected = checkedGridSize(sampleCountX, sampleCountY, "tangent-vector");
    if (metricA.size() != expected || metricB.size() != expected ||
        metricC.size() != expected) {
        throw std::invalid_argument("tangent-vector metric samples must match sample grid");
    }

    const Real interfaceTol = Real{1e-24} * std::max(Real{1.0}, metricScale);
    std::vector<Real> rawTx(expected, Real{0.0});
    std::vector<Real> rawTy(expected, Real{0.0});
    std::vector<unsigned char> interfaceMask(expected, 0);
    bool hasInterface = false;

    for (std::size_t idx = 0; idx < expected; ++idx) {
        const Real a = metricA[idx];
        const Real b = metricB[idx];
        const Real c = metricC[idx];
        const Real trace = a + c;
        if (trace <= interfaceTol) {
            continue;
        }

        const Real disc = std::sqrt(std::max(
            Real{0.0},
            (a - c) * (a - c) + Real{4.0} * b * b));
        const Real lambda = Real{0.5} * (trace + disc);
        Real nx = b;
        Real ny = lambda - a;
        Real normalNorm = std::hypot(nx, ny);
        if (normalNorm <= Real{1e-30}) {
            nx = lambda - c;
            ny = b;
            normalNorm = std::hypot(nx, ny);
        }
        if (normalNorm <= Real{1e-30}) {
            nx = a >= c ? Real{1.0} : Real{0.0};
            ny = a >= c ? Real{0.0} : Real{1.0};
            normalNorm = Real{1.0};
        }
        nx /= normalNorm;
        ny /= normalNorm;
        rawTx[idx] = -ny;
        rawTy[idx] = nx;
        interfaceMask[idx] = 1;
        hasInterface = true;
    }

    TangentVectorSamples out;
    out.tx.assign(expected, Real{0.0});
    out.ty.assign(expected, Real{0.0});
    out.hasInterface = hasInterface;
    if (!hasInterface) {
        return out;
    }

    std::vector<Real> tx = rawTx;
    std::vector<Real> ty = rawTy;
    std::vector<Real> nextTx(expected);
    std::vector<Real> nextTy(expected);
    const int iterations = polTangentSmoothingIterations(sampleCountX, sampleCountY);
    for (int iter = 0; iter < iterations; ++iter) {
        for (int y = 0; y < sampleCountY; ++y) {
            for (int x = 0; x < sampleCountX; ++x) {
                const std::size_t idx = sampleIndex2d(x, y, sampleCountX);
                if (interfaceMask[idx] != 0) {
                    nextTx[idx] = rawTx[idx];
                    nextTy[idx] = rawTy[idx];
                } else {
                    nextTx[idx] =
                        blurredSampleComponent(tx, x, y, sampleCountX, sampleCountY);
                    nextTy[idx] =
                        blurredSampleComponent(ty, x, y, sampleCountX, sampleCountY);
                }
            }
        }
        tx.swap(nextTx);
        ty.swap(nextTy);
    }

    Real maxTangentSq{};
    for (std::size_t i = 0; i < expected; ++i) {
        maxTangentSq = std::max(maxTangentSq, tx[i] * tx[i] + ty[i] * ty[i]);
    }
    if (maxTangentSq <= interfaceTol) {
        return out;
    }
    const Real scale = Real{1.0} / std::sqrt(maxTangentSq);
    for (std::size_t i = 0; i < expected; ++i) {
        out.tx[i] = tx[i] * scale;
        out.ty[i] = ty[i] * scale;
    }
    return out;
}

TangentProjectionSamples polTangentProjectionSamples(
    const std::vector<Complex>& samples,
    int sampleCountX,
    int sampleCountY) {
    const auto expected = checkedGridSize(sampleCountX, sampleCountY, "Pol/NVF");
    if (samples.size() != expected) {
        throw std::invalid_argument("Pol/NVF samples must match sample_count_x * sample_count_y");
    }

    Real sampleScale = Real{1.0};
    for (const Complex value : samples) {
        sampleScale = std::max(sampleScale, std::abs(value));
    }
    const Real interfaceTolSq = Real{1e-24} * sampleScale * sampleScale;

    std::vector<Real> metricA(expected, Real{0.0});
    std::vector<Real> metricB(expected, Real{0.0});
    std::vector<Real> metricC(expected, Real{0.0});

    for (int y = 0; y < sampleCountY; ++y) {
        const int yp = wrapSampleIndex(y + 1, sampleCountY);
        for (int x = 0; x < sampleCountX; ++x) {
            const int xp = wrapSampleIndex(x + 1, sampleCountX);
            const std::size_t idx = sampleIndex2d(x, y, sampleCountX);
            const Complex gx = samples[sampleIndex2d(xp, y, sampleCountX)] - samples[idx];
            const Complex gy = samples[sampleIndex2d(x, yp, sampleCountX)] - samples[idx];
            const Real a = std::norm(gx);
            const Real c = std::norm(gy);
            const Real b = std::real(gx * std::conj(gy));
            metricA[idx] = a;
            metricB[idx] = b;
            metricC[idx] = c;
        }
    }

    const TangentVectorSamples tangent = tangentVectorFromMetricSamples(
        metricA,
        metricB,
        metricC,
        interfaceTolSq / Real{1e-24},
        sampleCountX,
        sampleCountY);

    TangentProjectionSamples out;
    out.xx.assign(expected, Complex{});
    out.xy.assign(expected, Complex{});
    out.yx.assign(expected, Complex{});
    out.yy.assign(expected, Complex{});
    out.hasInterface = tangent.hasInterface;
    if (!tangent.hasInterface) {
        return out;
    }

    for (std::size_t i = 0; i < expected; ++i) {
        const Real txI = tangent.tx[i];
        const Real tyI = tangent.ty[i];
        out.xx[i] = Complex{txI * txI, 0.0};
        out.xy[i] = Complex{txI * tyI, 0.0};
        out.yx[i] = out.xy[i];
        out.yy[i] = Complex{tyI * tyI, 0.0};
    }

    const auto hasSampleMirror = [&](bool mirrorX) {
        for (int y = 0; y < sampleCountY; ++y) {
            for (int x = 0; x < sampleCountX; ++x) {
                const int mirroredX = mirrorX ? sampleCountX - 1 - x : x;
                const int mirroredY = mirrorX ? y : sampleCountY - 1 - y;
                if (!complexDependencyClose(
                        samples[sampleIndex2d(x, y, sampleCountX)],
                        samples[sampleIndex2d(
                            mirroredX,
                            mirroredY,
                            sampleCountX)])) {
                    return false;
                }
            }
        }
        return true;
    };
    const auto enforceProjectionMirror = [&](bool mirrorX) {
        for (int y = 0; y < sampleCountY; ++y) {
            for (int x = 0; x < sampleCountX; ++x) {
                const int mirroredX = mirrorX ? sampleCountX - 1 - x : x;
                const int mirroredY = mirrorX ? y : sampleCountY - 1 - y;
                const std::size_t index = sampleIndex2d(x, y, sampleCountX);
                const std::size_t mirroredIndex = sampleIndex2d(
                    mirroredX,
                    mirroredY,
                    sampleCountX);
                if (index > mirroredIndex) {
                    continue;
                }
                const Complex xx = Real{0.5} *
                    (out.xx[index] + out.xx[mirroredIndex]);
                const Complex yy = Real{0.5} *
                    (out.yy[index] + out.yy[mirroredIndex]);
                const Complex xy = Real{0.5} *
                    (out.xy[index] - out.xy[mirroredIndex]);
                out.xx[index] = xx;
                out.xx[mirroredIndex] = xx;
                out.yy[index] = yy;
                out.yy[mirroredIndex] = yy;
                out.xy[index] = xy;
                out.xy[mirroredIndex] = -xy;
                out.yx[index] = xy;
                out.yx[mirroredIndex] = -xy;
            }
        }
    };
    if (hasSampleMirror(true)) {
        enforceProjectionMirror(true);
    }
    if (hasSampleMirror(false)) {
        enforceProjectionMirror(false);
    }
    return out;
}

TangentProjectionSamples tangentProjectionFromVectorSamples(
    const std::vector<Real>& tangentX,
    const std::vector<Real>& tangentY,
    int sampleCountX,
    int sampleCountY) {
    const auto expected = checkedGridSize(
        sampleCountX,
        sampleCountY,
        "tangent projection");
    if (tangentX.size() != expected || tangentY.size() != expected) {
        throw std::invalid_argument(
            "tangent-vector samples must match sample_count_x * sample_count_y");
    }
    TangentProjectionSamples projection;
    projection.xx.resize(expected);
    projection.xy.resize(expected);
    projection.yx.resize(expected);
    projection.yy.resize(expected);
    for (std::size_t i = 0; i < expected; ++i) {
        const Real normSquared =
            tangentX[i] * tangentX[i] + tangentY[i] * tangentY[i];
        if (normSquared > Real{1e-28}) {
            projection.xx[i] = Complex{
                tangentX[i] * tangentX[i] / normSquared,
                0.0};
            projection.xy[i] = Complex{
                tangentX[i] * tangentY[i] / normSquared,
                0.0};
            projection.yy[i] = Complex{
                tangentY[i] * tangentY[i] / normSquared,
                0.0};
        } else {
            projection.xx[i] = Complex{1.0, 0.0};
        }
        projection.yx[i] = projection.xy[i];
    }
    projection.hasInterface = true;
    return projection;
}

template <typename ConvMatrix>
void fillScalarPol2dBlocksFromProjection(
    std::array<std::array<Matrix, 3>, 3>& q,
    Matrix& zzInverse,
    const Matrix& directConv,
    const Matrix& reciprocalConv,
    const TangentProjectionSamples& projection,
    int sampleCountX,
    int sampleCountY,
    int coeffCountX,
    int coeffCountY,
    std::size_t n,
    ConvMatrix&& convMatrix) {
    if (!projection.hasInterface) {
        fillScalarLi2dBlocks(q, zzInverse, directConv, directConv, false, false, n);
        return;
    }

    auto projectionConv = [&](const std::vector<Complex>& projectionSamples) {
        const auto coeffs = fourierCoeffsFromSamples2d(
            projectionSamples,
            sampleCountX,
            sampleCountY,
            coeffCountX,
            coeffCountY);
        return convMatrix(coeffs);
    };

    const Matrix Pxx = projectionConv(projection.xx);
    const Matrix Pxy = projectionConv(projection.xy);
    const Matrix Pyx = projectionConv(projection.yx);
    const Matrix Pyy = projectionConv(projection.yy);
    const Matrix inverseRule = inverse(reciprocalConv);
    const Matrix delta = inverseRule - directConv;

    const Matrix e2Xx = directConv + delta * Pxx;
    const Matrix e2Xy = delta * Pxy;
    const Matrix e2Yx = delta * Pyx;
    const Matrix e2Yy = directConv + delta * Pyy;
    const Matrix zero(n, n);

    q[0][0] = e2Yy;
    q[0][1] = -e2Yx;
    q[0][2] = zero;
    q[1][0] = -e2Xy;
    q[1][1] = e2Xx;
    q[1][2] = zero;
    q[2][0] = zero;
    q[2][1] = zero;
    q[2][2] = directConv;
    // D_z is eliminated through E_z = epsilon^{-1} D_z.  The corresponding
    // Li product is the convolution matrix [1/epsilon].
    zzInverse = reciprocalConv;
}

template <typename ConvMatrix>
void fillScalarPol2dBlocks(std::array<std::array<Matrix, 3>, 3>& q,
                           Matrix& zzInverse,
                           const Matrix& directConv,
                           const Matrix& reciprocalConv,
                           const std::vector<Complex>& samples,
                           int sampleCountX,
                           int sampleCountY,
                           int coeffCountX,
                           int coeffCountY,
                           std::size_t n,
                           ConvMatrix&& convMatrix) {
    const TangentProjectionSamples projection =
        polTangentProjectionSamples(samples, sampleCountX, sampleCountY);
    fillScalarPol2dBlocksFromProjection(
        q,
        zzInverse,
        directConv,
        reciprocalConv,
        projection,
        sampleCountX,
        sampleCountY,
        coeffCountX,
        coeffCountY,
        n,
        std::forward<ConvMatrix>(convMatrix));
}

std::vector<Complex> reciprocalSamples(const std::vector<Complex>& samples,
                                        const char* context) {
    std::vector<Complex> out;
    out.reserve(samples.size());
    for (const Complex value : samples) {
        if (std::abs(value) == Real{0.0}) {
            throw std::runtime_error(std::string(context) + " contains a singular scalar value");
        }
        out.push_back(Complex{1.0, 0.0} / value);
    }
    return out;
}

class IndexedSampleCoeffBuilder {
public:
    IndexedSampleCoeffBuilder(const std::vector<std::size_t>& sampleMaterialIndices,
                              const std::vector<std::vector<Complex>>& materialIndicatorCoeffs)
        : mSampleMaterialIndices(sampleMaterialIndices),
          mMaterialIndicatorCoeffs(materialIndicatorCoeffs) {
        if (mMaterialIndicatorCoeffs.empty()) {
            throw std::invalid_argument("indexed 2D samples require material indicator coefficients");
        }
        mCoeffCount = mMaterialIndicatorCoeffs.front().size();
        for (const auto& coeffs : mMaterialIndicatorCoeffs) {
            if (coeffs.size() != mCoeffCount) {
                throw std::invalid_argument(
                    "indexed 2D material indicators must share one coefficient grid");
            }
        }
        for (const std::size_t slot : mSampleMaterialIndices) {
            if (slot >= mMaterialIndicatorCoeffs.size()) {
                throw std::invalid_argument("indexed 2D sample material index is out of range");
            }
        }
    }

    [[nodiscard]] std::vector<Complex> operator()(const std::vector<Complex>& samples) const {
        const auto values = slotValues(samples);
        std::vector<Complex> coeffs(mCoeffCount);
        for (std::size_t slot = 0; slot < mMaterialIndicatorCoeffs.size(); ++slot) {
            if (values.seen[slot] == 0 || values.values[slot] == Complex{}) {
                continue;
            }
            const auto& indicator = mMaterialIndicatorCoeffs[slot];
            const Complex value = values.values[slot];
            for (std::size_t i = 0; i < mCoeffCount; ++i) {
                coeffs[i] += value * indicator[i];
            }
        }
        return coeffs;
    }

private:
    struct SlotValues {
        std::vector<Complex> values;
        std::vector<unsigned char> seen;
    };

    [[nodiscard]] SlotValues slotValues(const std::vector<Complex>& samples) const {
        if (samples.size() != mSampleMaterialIndices.size()) {
            throw std::invalid_argument("indexed 2D coefficient samples have wrong size");
        }
        SlotValues out{
            std::vector<Complex>(mMaterialIndicatorCoeffs.size()),
            std::vector<unsigned char>(mMaterialIndicatorCoeffs.size(), 0)};
        for (std::size_t i = 0; i < samples.size(); ++i) {
            const std::size_t slot = mSampleMaterialIndices[i];
            if (out.seen[slot] == 0) {
                out.values[slot] = samples[i];
                out.seen[slot] = 1;
            } else if (!complexDependencyClose(out.values[slot], samples[i])) {
                throw std::invalid_argument(
                    "indexed 2D sample values must be constant inside each material slot");
            }
        }
        return out;
    }

    const std::vector<std::size_t>& mSampleMaterialIndices;
    const std::vector<std::vector<Complex>>& mMaterialIndicatorCoeffs;
    std::size_t mCoeffCount{};
};

std::vector<Tensor3> expandIndexedTensors(const std::vector<Tensor3>& tensorsByMaterial,
                                            const std::vector<std::size_t>& indices) {
    if (tensorsByMaterial.empty()) {
        throw std::invalid_argument("indexed 2D tensor material table must not be empty");
    }
    std::vector<Tensor3> out;
    out.reserve(indices.size());
    for (const std::size_t slot : indices) {
        if (slot >= tensorsByMaterial.size()) {
            throw std::invalid_argument("indexed 2D tensor sample index is out of range");
        }
        out.push_back(tensorsByMaterial[slot]);
    }
    return out;
}

template <typename ConvMatrix, typename ConvFromSamples>
TensorFourierMatrices tensorFourierMatricesFromSamples2dImpl(
    const std::vector<Tensor3>& epsSamples,
    const std::vector<Tensor3>& muSamples,
    int sampleCountX,
    int sampleCountY,
    int coeffCountX,
    int coeffCountY,
    std::size_t retainedSize,
    bool factorizeX,
    bool factorizeY,
    ConvMatrix&& convMatrix,
    ConvFromSamples&& convFromSamples) {
    if (epsSamples.empty() || muSamples.empty()) {
        throw std::invalid_argument("2D tensor samples must not be empty");
    }
    const auto expected = checkedGridSize(sampleCountX, sampleCountY, "2D tensor");
    if (epsSamples.size() != expected || muSamples.size() != expected) {
        throw std::invalid_argument(
            "2D tensor sample sizes must equal sample_count_x * sample_count_y");
    }

    Tensor3 epsUniform;
    Tensor3 muUniformTensor;
    if (tensorSamplesAreConstant(epsSamples, &epsUniform) &&
        tensorSamplesAreConstant(muSamples, &muUniformTensor)) {
        TensorFourierMatrices out;
        fillUniformTensorBlocks(out.eps, epsUniform, retainedSize);
        fillUniformTensorBlocks(out.mu, muUniformTensor, retainedSize);
        fillLiQUniform(
            out.liEpsQ, out.liEpsQZzInverse, epsUniform, retainedSize, "epsilon_zz");
        fillLiQUniform(
            out.liMuQ, out.liMuQZzInverse, muUniformTensor, retainedSize, "mu_zz");
        return out;
    }

    std::vector<Complex> epsScalarSamples;
    std::vector<Complex> muScalarSamples;
    if (allScalarTensors(epsSamples, &epsScalarSamples) &&
        allScalarTensors(muSamples, &muScalarSamples)) {
        Complex muUniform{};
        const bool hasUniformMu = scalarSamplesAreConstant(muScalarSamples, &muUniform);
        const Matrix epsConv = convFromSamples(epsScalarSamples);
        const bool epsDependsOnlyOnX =
            scalarSamplesDependOnlyOnX(epsScalarSamples, sampleCountX, sampleCountY);
        const bool epsDependsOnlyOnY =
            scalarSamplesDependOnlyOnY(epsScalarSamples, sampleCountX, sampleCountY);
        const bool epsXOnly =
            factorizeX && epsDependsOnlyOnX && !epsDependsOnlyOnY;
        const bool epsYOnly =
            factorizeY && epsDependsOnlyOnY && !epsDependsOnlyOnX;
        const bool epsPol2d =
            factorizeX && factorizeY && !epsDependsOnlyOnX && !epsDependsOnlyOnY;
        Matrix invEpsConv = epsConv;
        if (epsXOnly || epsYOnly || epsPol2d) {
            invEpsConv = convFromSamples(reciprocalSamples(epsScalarSamples, "epsilon"));
        }
        TensorFourierMatrices out;
        fillIsotropicTensorBlocks(out.eps, epsConv, retainedSize);
        if (epsPol2d) {
            fillScalarPol2dBlocks(
                out.liEpsQ,
                out.liEpsQZzInverse,
                epsConv,
                invEpsConv,
                epsScalarSamples,
                sampleCountX,
                sampleCountY,
                coeffCountX,
                coeffCountY,
                retainedSize,
                convMatrix);
        } else {
            fillScalarLi2dBlocks(
                out.liEpsQ,
                out.liEpsQZzInverse,
                epsConv,
                invEpsConv,
                epsXOnly,
                epsYOnly,
                retainedSize);
        }
        if (hasUniformMu) {
            const Matrix muIdentity = scalarIdentityMatrix(muUniform, retainedSize);
            fillIsotropicTensorBlocks(out.mu, muIdentity, retainedSize);
            fillIsotropicTensorBlocks(out.liMuQ, muIdentity, retainedSize);
            out.liMuQZzInverse =
                reciprocalScalarIdentityMatrix(muUniform, retainedSize, "mu_zz");
        } else {
            const Matrix muConv = convFromSamples(muScalarSamples);
            fillIsotropicTensorBlocks(out.mu, muConv, retainedSize);
            const bool muDependsOnlyOnX =
                scalarSamplesDependOnlyOnX(muScalarSamples, sampleCountX, sampleCountY);
            const bool muDependsOnlyOnY =
                scalarSamplesDependOnlyOnY(muScalarSamples, sampleCountX, sampleCountY);
            const bool muXOnly =
                factorizeX && muDependsOnlyOnX && !muDependsOnlyOnY;
            const bool muYOnly =
                factorizeY && muDependsOnlyOnY && !muDependsOnlyOnX;
            const bool muPol2d =
                factorizeX && factorizeY && !muDependsOnlyOnX && !muDependsOnlyOnY;
            Matrix invMuConv = muConv;
            if (muXOnly || muYOnly || muPol2d) {
                invMuConv = convFromSamples(reciprocalSamples(muScalarSamples, "mu"));
            }
            if (muPol2d) {
                fillScalarPol2dBlocks(
                    out.liMuQ,
                    out.liMuQZzInverse,
                    muConv,
                    invMuConv,
                    muScalarSamples,
                    sampleCountX,
                    sampleCountY,
                    coeffCountX,
                    coeffCountY,
                    retainedSize,
                    convMatrix);
            } else {
                fillScalarLi2dBlocks(
                    out.liMuQ,
                    out.liMuQZzInverse,
                    muConv,
                    invMuConv,
                    muXOnly,
                    muYOnly,
                    retainedSize);
            }
        }
        return out;
    }

    TensorFourierMatrices out;
    Tensor3 sampledMuUniform;
    const bool hasUniformMu = tensorSamplesAreConstant(muSamples, &sampledMuUniform);
    if (hasUniformMu) {
        fillUniformTensorBlocks(out.mu, sampledMuUniform, retainedSize);
        fillLiQUniform(
            out.liMuQ, out.liMuQZzInverse, sampledMuUniform, retainedSize, "mu_zz");
    }
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            out.eps[r][c] = convFromSamples(tensorComponentSamples(epsSamples, r, c));
            if (!hasUniformMu) {
                out.mu[r][c] = convFromSamples(tensorComponentSamples(muSamples, r, c));
            }
        }
    }

    auto epsConv = [&](Complex (*fn)(const Tensor3&)) {
        return convFromSamples(tensorFunctionSamples(epsSamples, fn));
    };
    const bool epsXOnly =
        factorizeX &&
        tensorSamplesDependOnlyOnX(epsSamples, sampleCountX, sampleCountY) &&
        !tensorSamplesDependOnlyOnY(epsSamples, sampleCountX, sampleCountY);
    const bool epsYOnly =
        factorizeY &&
        tensorSamplesDependOnlyOnY(epsSamples, sampleCountX, sampleCountY) &&
        !tensorSamplesDependOnlyOnX(epsSamples, sampleCountX, sampleCountY);
    if (epsXOnly) {
        fillLiEpsQFromConvolution(out, epsConv);
    } else if (epsYOnly) {
        fillYNormalLiEpsQFromConvolution(out, epsConv);
    } else {
        fillDirectLiQFromTensorBlocks(out.liEpsQ, out.liEpsQZzInverse, out.eps);
    }
    if (!hasUniformMu) {
        auto muConv = [&](Complex (*fn)(const Tensor3&)) {
            return convFromSamples(tensorFunctionSamples(muSamples, fn));
        };
        const bool muXOnly =
            factorizeX &&
            tensorSamplesDependOnlyOnX(muSamples, sampleCountX, sampleCountY) &&
            !tensorSamplesDependOnlyOnY(muSamples, sampleCountX, sampleCountY);
        const bool muYOnly =
            factorizeY &&
            tensorSamplesDependOnlyOnY(muSamples, sampleCountX, sampleCountY) &&
            !tensorSamplesDependOnlyOnX(muSamples, sampleCountX, sampleCountY);
        if (muXOnly) {
            fillLiMuQFromConvolution(out, muConv);
        } else if (muYOnly) {
            fillYNormalLiMuQFromConvolution(out, muConv);
        } else {
            fillDirectLiQFromTensorBlocks(out.liMuQ, out.liMuQZzInverse, out.mu);
        }
    }
    return out;
}

std::size_t periodicIndex(int k, int size) {
    const int wrapped = ((k % size) + size) % size;
    return static_cast<std::size_t>(wrapped);
}

#ifdef RCWA_HAS_FFTW

struct FftwComplexDeleter {
    void operator()(RCWA_FFTW_COMPLEX* ptr) const {
        RCWA_FFTW_FREE(ptr);
    }
};

using FftwBuffer = std::unique_ptr<RCWA_FFTW_COMPLEX, FftwComplexDeleter>;

FftwBuffer makeFftwBuffer(std::size_t size) {
    const std::size_t bytes = checkedProduct(
        size,
        sizeof(RCWA_FFTW_COMPLEX),
        "FFTW buffer byte");
    FftwBuffer buffer(reinterpret_cast<RCWA_FFTW_COMPLEX*>(
        RCWA_FFTW_MALLOC(bytes)));
    if (!buffer) {
        throw std::runtime_error("FFTW allocation failed");
    }
    return buffer;
}

struct FftwPlanKey {
    bool twoDimensional{};
    int x{};
    int y{};

    bool operator<(const FftwPlanKey& other) const {
        return std::tie(twoDimensional, x, y) <
            std::tie(other.twoDimensional, other.x, other.y);
    }
};

class CachedFftwPlan {
public:
    CachedFftwPlan(bool twoDimensional, int x, int y)
        : mScratchIn(makeFftwBuffer(checkedProduct(
              static_cast<std::size_t>(x),
              static_cast<std::size_t>(y),
              "FFTW plan scratch"))),
          mScratchOut(makeFftwBuffer(checkedProduct(
              static_cast<std::size_t>(x),
              static_cast<std::size_t>(y),
              "FFTW plan scratch"))) {
        if (twoDimensional) {
            mPlan = RCWA_FFTW_PLAN_DFT_2D(
                y, x, mScratchIn.get(), mScratchOut.get(), FFTW_FORWARD, FFTW_ESTIMATE);
        } else {
            mPlan = RCWA_FFTW_PLAN_DFT_1D(
                x, mScratchIn.get(), mScratchOut.get(), FFTW_FORWARD, FFTW_ESTIMATE);
        }
        if (mPlan == nullptr) {
            throw std::runtime_error(twoDimensional
                ? "FFTW 2D plan creation failed"
                : "FFTW 1D plan creation failed");
        }
    }

    ~CachedFftwPlan() {
        if (mPlan != nullptr) {
            RCWA_FFTW_DESTROY_PLAN(mPlan);
        }
    }

    CachedFftwPlan(const CachedFftwPlan&) = delete;
    CachedFftwPlan& operator=(const CachedFftwPlan&) = delete;

    void execute(RCWA_FFTW_COMPLEX* in, RCWA_FFTW_COMPLEX* out) const {
        RCWA_FFTW_EXECUTE_DFT(mPlan, in, out);
    }

private:
    FftwBuffer mScratchIn;
    FftwBuffer mScratchOut;
    RCWA_FFTW_PLAN mPlan{};
};

struct FftwCoeffMap1D {
    std::vector<std::size_t> fftIndices;
};

struct FftwCoeffMap2D {
    std::vector<std::size_t> fftIndices;
    std::vector<Complex> shifts;
};

struct FftwCoeffMap1DKey {
    int sampleCount{};
    int harmonicCount{};

    bool operator<(const FftwCoeffMap1DKey& other) const {
        return std::tie(sampleCount, harmonicCount) <
            std::tie(other.sampleCount, other.harmonicCount);
    }
};

struct FftwCoeffMap2DKey {
    int sampleCountX{};
    int sampleCountY{};
    int harmonicCountX{};
    int harmonicCountY{};

    bool operator<(const FftwCoeffMap2DKey& other) const {
        return std::tie(sampleCountX, sampleCountY, harmonicCountX, harmonicCountY) <
            std::tie(
                other.sampleCountX,
                other.sampleCountY,
                other.harmonicCountX,
                other.harmonicCountY);
    }
};

std::mutex& fftwPlanCacheMutex() {
    static std::mutex mutex;
    return mutex;
}

std::mutex& fftwCoeffMapCacheMutex() {
    static std::mutex mutex;
    return mutex;
}

std::map<FftwPlanKey, std::unique_ptr<CachedFftwPlan>>& fftwPlanCache() {
    // Keep FFTW plans alive until process teardown.  When rcwa is loaded as a
    // Python extension on Windows, DLL unload order can otherwise destroy FFTW
    // before this static cache runs its destructors.
    static auto* cache = new std::map<FftwPlanKey, std::unique_ptr<CachedFftwPlan>>();
    return *cache;
}

std::map<FftwCoeffMap1DKey, std::shared_ptr<const FftwCoeffMap1D>>&
fftwCoeffMap1dCache() {
    static auto* cache =
        new std::map<FftwCoeffMap1DKey, std::shared_ptr<const FftwCoeffMap1D>>();
    return *cache;
}

std::map<FftwCoeffMap2DKey, std::shared_ptr<const FftwCoeffMap2D>>&
fftwCoeffMap2dCache() {
    static auto* cache =
        new std::map<FftwCoeffMap2DKey, std::shared_ptr<const FftwCoeffMap2D>>();
    return *cache;
}

const CachedFftwPlan& cachedFftwPlan(bool twoDimensional, int x, int y = 1) {
    const FftwPlanKey key{twoDimensional, x, y};
    std::lock_guard<std::mutex> lock(fftwPlanCacheMutex());
    auto& cache = fftwPlanCache();
    const auto found = cache.find(key);
    if (found != cache.end()) {
        return *found->second;
    }
    auto inserted = cache.emplace(key, std::make_unique<CachedFftwPlan>(twoDimensional, x, y));
    return *inserted.first->second;
}

std::shared_ptr<const FftwCoeffMap1D> makeFftwCoeffMap1d(int sampleCount,
                                                             int harmonicCount) {
    const int M = halfOrder(harmonicCount);
    auto map = std::make_shared<FftwCoeffMap1D>();
    map->fftIndices.reserve(static_cast<std::size_t>(harmonicCount));
    for (int p = -M; p <= M; ++p) {
        map->fftIndices.push_back(periodicIndex(p, sampleCount));
    }
    return map;
}

std::shared_ptr<const FftwCoeffMap2D> makeFftwCoeffMap2d(int sampleCountX,
                                                             int sampleCountY,
                                                             int harmonicCountX,
                                                             int harmonicCountY) {
    const int Mx = halfOrder(harmonicCountX);
    const int My = halfOrder(harmonicCountY);
    const auto total = checkedGridSize(harmonicCountX, harmonicCountY, "2D harmonic");
    auto map = std::make_shared<FftwCoeffMap2D>();
    map->fftIndices.resize(total);
    map->shifts.resize(total);
    for (int q = -My; q <= My; ++q) {
        const auto ky = periodicIndex(q, sampleCountY);
        for (int p = -Mx; p <= Mx; ++p) {
            const auto kx = periodicIndex(p, sampleCountX);
            const auto fftIndex = ky * static_cast<std::size_t>(sampleCountX) + kx;
            const Real shiftPhase = twoPi * (
                static_cast<Real>(p) *
                    (Real{0.5} - Real{0.5} / static_cast<Real>(sampleCountX)) +
                static_cast<Real>(q) *
                    (Real{0.5} - Real{0.5} / static_cast<Real>(sampleCountY)));
            const std::size_t coeffIndex =
                coeffIndex2d(p, q, harmonicCountX, harmonicCountY);
            map->fftIndices[coeffIndex] = fftIndex;
            map->shifts[coeffIndex] = Complex{std::cos(shiftPhase), std::sin(shiftPhase)};
        }
    }
    return map;
}

std::shared_ptr<const FftwCoeffMap1D> cachedFftwCoeffMap1d(int sampleCount,
                                                               int harmonicCount) {
    const FftwCoeffMap1DKey key{sampleCount, harmonicCount};
    {
        std::lock_guard<std::mutex> lock(fftwCoeffMapCacheMutex());
        auto& cache = fftwCoeffMap1dCache();
        const auto found = cache.find(key);
        if (found != cache.end()) {
            return found->second;
        }
    }

    auto map = makeFftwCoeffMap1d(sampleCount, harmonicCount);
    std::lock_guard<std::mutex> lock(fftwCoeffMapCacheMutex());
    auto& cache = fftwCoeffMap1dCache();
    const auto found = cache.find(key);
    if (found != cache.end()) {
        return found->second;
    }
    cache.emplace(key, map);
    return map;
}

std::shared_ptr<const FftwCoeffMap2D> cachedFftwCoeffMap2d(int sampleCountX,
                                                               int sampleCountY,
                                                               int harmonicCountX,
                                                               int harmonicCountY) {
    const FftwCoeffMap2DKey key{
        sampleCountX,
        sampleCountY,
        harmonicCountX,
        harmonicCountY};
    {
        std::lock_guard<std::mutex> lock(fftwCoeffMapCacheMutex());
        auto& cache = fftwCoeffMap2dCache();
        const auto found = cache.find(key);
        if (found != cache.end()) {
            return found->second;
        }
    }

    auto map = makeFftwCoeffMap2d(
        sampleCountX,
        sampleCountY,
        harmonicCountX,
        harmonicCountY);
    std::lock_guard<std::mutex> lock(fftwCoeffMapCacheMutex());
    auto& cache = fftwCoeffMap2dCache();
    const auto found = cache.find(key);
    if (found != cache.end()) {
        return found->second;
    }
    cache.emplace(key, map);
    return map;
}

std::vector<Complex> fftwCoeffsFromSamples(
    const std::vector<Complex>& samples,
    int sampleCount,
    int harmonicCount) {
    halfOrder(harmonicCount);
    const std::size_t S = static_cast<std::size_t>(sampleCount);
    std::vector<Complex> coeffs(static_cast<std::size_t>(harmonicCount));
    FftwBuffer in = makeFftwBuffer(S);
    FftwBuffer out = makeFftwBuffer(S);
    auto* inData = in.get();
    auto* outData = out.get();
    for (std::size_t s = 0; s < S; ++s) {
        inData[s][0] = std::real(samples[s]);
        inData[s][1] = std::imag(samples[s]);
    }
    cachedFftwPlan(false, sampleCount).execute(inData, outData);
    const Complex norm{static_cast<Real>(sampleCount), 0.0};
    const auto coeffMap = cachedFftwCoeffMap1d(sampleCount, harmonicCount);
    for (std::size_t i = 0; i < coeffMap->fftIndices.size(); ++i) {
        const auto k = coeffMap->fftIndices[i];
        coeffs[i] = Complex{outData[k][0], outData[k][1]} / norm;
    }
    return coeffs;
}

std::vector<Complex> fftwCoeffsFromSamples2d(
    const std::vector<Complex>& samples,
    int sampleCountX,
    int sampleCountY,
    int Nx,
    int Ny) {
    halfOrder(Nx);
    halfOrder(Ny);
    const auto S = checkedGridSize(sampleCountX, sampleCountY, "2D FFTW");
    std::vector<Complex> coeffs(checkedGridSize(Nx, Ny, "2D harmonic"));
    FftwBuffer in = makeFftwBuffer(S);
    FftwBuffer out = makeFftwBuffer(S);
    auto* inData = in.get();
    auto* outData = out.get();
    for (std::size_t s = 0; s < S; ++s) {
        inData[s][0] = std::real(samples[s]);
        inData[s][1] = std::imag(samples[s]);
    }
    cachedFftwPlan(true, sampleCountX, sampleCountY).execute(inData, outData);
    const Complex norm{static_cast<Real>(S), 0.0};
    const auto coeffMap = cachedFftwCoeffMap2d(sampleCountX, sampleCountY, Nx, Ny);
    for (std::size_t i = 0; i < coeffMap->fftIndices.size(); ++i) {
        const auto sampleIdx = coeffMap->fftIndices[i];
        coeffs[i] =
            coeffMap->shifts[i] * Complex{outData[sampleIdx][0], outData[sampleIdx][1]} /
            norm;
    }
    return coeffs;
}

#endif

constexpr std::size_t missingConvIndex = std::numeric_limits<std::size_t>::max();

struct RectangularConvIndexKey {
    int coeffCountX{};
    int coeffCountY{};
    int retainedCountX{};
    int retainedCountY{};

    bool operator<(const RectangularConvIndexKey& other) const {
        return std::tie(coeffCountX, coeffCountY, retainedCountX, retainedCountY) <
            std::tie(
                other.coeffCountX,
                other.coeffCountY,
                other.retainedCountX,
                other.retainedCountY);
    }
};

struct BasisConvIndexKey {
    int coeffCountX{};
    int coeffCountY{};
    std::vector<int> orderPairs;

    bool operator<(const BasisConvIndexKey& other) const {
        return std::tie(coeffCountX, coeffCountY, orderPairs) <
            std::tie(other.coeffCountX, other.coeffCountY, other.orderPairs);
    }
};

std::mutex& convIndexCacheMutex() {
    static std::mutex mutex;
    return mutex;
}

std::map<RectangularConvIndexKey, std::shared_ptr<const std::vector<std::size_t>>>&
rectangularConvIndexCache() {
    static std::map<RectangularConvIndexKey, std::shared_ptr<const std::vector<std::size_t>>> cache;
    return cache;
}

std::map<BasisConvIndexKey, std::shared_ptr<const std::vector<std::size_t>>>&
basisConvIndexCache() {
    static std::map<BasisConvIndexKey, std::shared_ptr<const std::vector<std::size_t>>> cache;
    return cache;
}

std::shared_ptr<const std::vector<std::size_t>> cachedRectangularConvIndices(
    int coeffCountX,
    int coeffCountY,
    int retainedCountX,
    int retainedCountY) {
    const RectangularConvIndexKey key{
        coeffCountX,
        coeffCountY,
        retainedCountX,
        retainedCountY};
    {
        std::lock_guard<std::mutex> lock(convIndexCacheMutex());
        auto& cache = rectangularConvIndexCache();
        const auto found = cache.find(key);
        if (found != cache.end()) {
            return found->second;
        }
    }

    const int coeffHalfX = halfOrder(coeffCountX);
    const int coeffHalfY = halfOrder(coeffCountY);
    const int retainedHalfX = halfOrder(retainedCountX);
    const int retainedHalfY = halfOrder(retainedCountY);
    const auto total = checkedGridSize(retainedCountX, retainedCountY, "retained harmonic");
    auto map = std::make_shared<std::vector<std::size_t>>(
        checkedSquareSize(total, "convolution index"),
        missingConvIndex);
    for (int ry = 0; ry < retainedCountY; ++ry) {
        const int rn = ry - retainedHalfY;
        for (int rx = 0; rx < retainedCountX; ++rx) {
            const int rm = rx - retainedHalfX;
            const auto r = harmonicIndex2d(rx, ry, retainedCountX);
            const auto rowBase = r * total;
            for (int cy = 0; cy < retainedCountY; ++cy) {
                const int cn = cy - retainedHalfY;
                for (int cx = 0; cx < retainedCountX; ++cx) {
                    const int cm = cx - retainedHalfX;
                    const int dp = rm - cm;
                    const int dq = rn - cn;
                    if (std::abs(dp) <= coeffHalfX && std::abs(dq) <= coeffHalfY) {
                        const auto c = harmonicIndex2d(cx, cy, retainedCountX);
                        (*map)[rowBase + c] = static_cast<std::size_t>(
                            (dq + coeffHalfY) * coeffCountX + (dp + coeffHalfX));
                    }
                }
            }
        }
    }

    std::lock_guard<std::mutex> lock(convIndexCacheMutex());
    auto& cache = rectangularConvIndexCache();
    const auto found = cache.find(key);
    if (found != cache.end()) {
        return found->second;
    }
    cache.emplace(key, map);
    return map;
}

BasisConvIndexKey basisConvIndexKey(int coeffCountX,
                                       int coeffCountY,
                                       const HarmonicBasis& basis) {
    BasisConvIndexKey key;
    key.coeffCountX = coeffCountX;
    key.coeffCountY = coeffCountY;
    key.orderPairs.reserve(2 * basis.orders.size());
    for (const auto& order : basis.orders) {
        key.orderPairs.push_back(order.m);
        key.orderPairs.push_back(order.n);
    }
    return key;
}

std::shared_ptr<const std::vector<std::size_t>> cachedBasisConvIndices(
    int coeffCountX,
    int coeffCountY,
    const HarmonicBasis& basis) {
    const BasisConvIndexKey key = basisConvIndexKey(coeffCountX, coeffCountY, basis);
    {
        std::lock_guard<std::mutex> lock(convIndexCacheMutex());
        auto& cache = basisConvIndexCache();
        const auto found = cache.find(key);
        if (found != cache.end()) {
            return found->second;
        }
    }

    const int coeffHalfX = halfOrder(coeffCountX);
    const int coeffHalfY = halfOrder(coeffCountY);
    const auto total = basis.orders.size();
    auto map = std::make_shared<std::vector<std::size_t>>(
        checkedSquareSize(total, "convolution index"),
        missingConvIndex);
    for (std::size_t r = 0; r < total; ++r) {
        const auto rowBase = r * total;
        for (std::size_t c = 0; c < total; ++c) {
            const int dp = basis.orders[r].m - basis.orders[c].m;
            const int dq = basis.orders[r].n - basis.orders[c].n;
            if (std::abs(dp) <= coeffHalfX && std::abs(dq) <= coeffHalfY) {
                (*map)[rowBase + c] = static_cast<std::size_t>(
                    (dq + coeffHalfY) * coeffCountX + (dp + coeffHalfX));
            }
        }
    }

    std::lock_guard<std::mutex> lock(convIndexCacheMutex());
    auto& cache = basisConvIndexCache();
    const auto found = cache.find(key);
    if (found != cache.end()) {
        return found->second;
    }
    cache.emplace(key, map);
    return map;
}

} // namespace

void fillScalarPol2dFactorizationFromSamples(
    std::array<std::array<Matrix, 3>, 3>& q,
    Matrix& zzInverse,
    const Matrix& directConv,
    const Matrix& reciprocalConv,
    const std::vector<Complex>& samples,
    int sampleCountX,
    int sampleCountY,
    const HarmonicBasis& basis) {
    const int coeffCountX = coeffCountForSpan(2 * basis.orderX);
    const int coeffCountY = coeffCountForSpan(2 * basis.orderY);
    fillScalarPol2dBlocks(
        q,
        zzInverse,
        directConv,
        reciprocalConv,
        samples,
        sampleCountX,
        sampleCountY,
        coeffCountX,
        coeffCountY,
        basis.size(),
        [&](const std::vector<Complex>& coefficients) {
            return convMatrix2d(
                coefficients,
                coeffCountX,
                coeffCountY,
                basis);
        });
}

void fillScalarPol2dFactorizationFromTangentSamples(
    std::array<std::array<Matrix, 3>, 3>& q,
    Matrix& zzInverse,
    const Matrix& directConv,
    const Matrix& reciprocalConv,
    const std::vector<Real>& tangentX,
    const std::vector<Real>& tangentY,
    int sampleCountX,
    int sampleCountY,
    const HarmonicBasis& basis) {
    const int coeffCountX = coeffCountForSpan(2 * basis.orderX);
    const int coeffCountY = coeffCountForSpan(2 * basis.orderY);
    const TangentProjectionSamples projection =
        tangentProjectionFromVectorSamples(
            tangentX,
            tangentY,
            sampleCountX,
            sampleCountY);
    fillScalarPol2dBlocksFromProjection(
        q,
        zzInverse,
        directConv,
        reciprocalConv,
        projection,
        sampleCountX,
        sampleCountY,
        coeffCountX,
        coeffCountY,
        basis.size(),
        [&](const std::vector<Complex>& coefficients) {
            std::vector<Complex> shifted = coefficients;
            const int halfX = coeffCountX / 2;
            const int halfY = coeffCountY / 2;
            // The periodic 1-form solve reconstructs this vector field on grid
            // vertices, while fourierCoeffsFromSamples2d interprets entries as
            // cell-centred samples.  Remove that half-cell phase offset.  Keep
            // the Fourier index orientation unchanged so the projector and the
            // analytic material convolution transform with the same phase when
            // the whole pattern is translated.
            for (int qy = -halfY; qy <= halfY; ++qy) {
                for (int p = -halfX; p <= halfX; ++p) {
                    shifted[coeffIndex2d(p, qy, coeffCountX, coeffCountY)] *=
                        std::exp(iu * pi *
                            (static_cast<Real>(p) / sampleCountX +
                             static_cast<Real>(qy) / sampleCountY));
                }
            }
            return convMatrix2d(
                shifted,
                coeffCountX,
                coeffCountY,
                basis);
        });
}

bool fourierUsesFftw() {
#ifdef RCWA_HAS_FFTW
    return true;
#else
    return false;
#endif
}

std::vector<Complex> fourierCoeffsUniform(Complex eps, int numHarmonics) {
    requireFiniteComplex(eps, "uniform Fourier value");
    const int M = halfOrder(numHarmonics);
    std::vector<Complex> coeffs(static_cast<std::size_t>(numHarmonics), Complex{});
    coeffs[static_cast<std::size_t>(M)] = eps;
    return coeffs;
}

std::vector<Complex> fourierCoeffsBinaryGrating(
    Real fillFactor,
    Complex epsRidge,
    Complex epsGroove,
    int numHarmonics,
    Real centerOffsetFraction) {
    return coeffsForBinary(
        fillFactor,
        epsRidge,
        epsGroove,
        numHarmonics,
        centerOffsetFraction);
}

std::vector<Complex> fourierCoeffsFromSamples(
    const std::vector<Complex>& epsSamples,
    int numHarmonics) {
    if (epsSamples.empty()) {
        throw std::invalid_argument("eps_samples must not be empty");
    }
    if (epsSamples.size() >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("eps_samples size exceeds FFTW integer range");
    }
    requireFiniteSamples(epsSamples, "eps_samples");
#ifdef RCWA_HAS_FFTW
    return fftwCoeffsFromSamples(
        epsSamples, static_cast<int>(epsSamples.size()), numHarmonics);
#else
    const int M = halfOrder(numHarmonics);
    const std::size_t S = epsSamples.size();
    std::vector<Complex> coeffs(static_cast<std::size_t>(numHarmonics));
    for (int p = -M; p <= M; ++p) {
        Complex sum{};
        for (std::size_t s = 0; s < S; ++s) {
            const Real x = static_cast<Real>(s) / static_cast<Real>(S);
            sum += epsSamples[s] * std::exp(Complex{0.0, -twoPi * p * x});
        }
        coeffs[static_cast<std::size_t>(p + M)] = sum / Complex{static_cast<Real>(S), 0.0};
    }
    return coeffs;
#endif
}

std::vector<HarmonicIndex> harmonicIndices2d(int Nx, int Ny) {
    const int Mx = halfOrder(Nx);
    const int My = halfOrder(Ny);
    std::vector<HarmonicIndex> out;
    out.reserve(checkedGridSize(Nx, Ny, "2D harmonic"));
    for (int ny = -My; ny <= My; ++ny) {
        for (int mx = -Mx; mx <= Mx; ++mx) {
            out.push_back({mx, ny});
        }
    }
    return out;
}

bool HarmonicBasis::is1dX() const noexcept {
    if (orders.empty()) {
        return false;
    }
    for (const auto& order : orders) {
        if (order.n != 0) {
            return false;
        }
    }
    return true;
}

int HarmonicBasis::centerIndex() const {
    for (std::size_t i = 0; i < orders.size(); ++i) {
        if (orders[i].m == 0 && orders[i].n == 0) {
            return static_cast<int>(i);
        }
    }
    throw std::invalid_argument("harmonic basis must include the zero order");
}

HarmonicBasis makeHarmonicBasisOrders(
    int orderX,
    int orderY,
    LatticeTruncation truncation) {
    if (orderX < 0 || orderY < 0) {
        throw std::invalid_argument("harmonic orders must be non-negative");
    }
    if (orderX == 0 && orderY == 0) {
        HarmonicBasis basis;
        basis.orders.push_back({0, 0});
        basis.truncation = truncation;
        return basis;
    }

    const std::size_t widthX =
        std::size_t{2} * static_cast<std::size_t>(orderX) + 1;
    const std::size_t widthY =
        std::size_t{2} * static_cast<std::size_t>(orderY) + 1;
    const std::size_t candidateCount = checkedProduct(
        widthX,
        widthY,
        "harmonic basis candidate");
    if (candidateCount > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "harmonic basis exceeds the supported integer index range");
    }

    HarmonicBasis basis;
    basis.truncation = truncation;
    basis.orders.reserve(candidateCount);

    for (int n = -orderY; n <= orderY; ++n) {
        for (int m = -orderX; m <= orderX; ++m) {
            bool keep = true;
            if (truncation == LatticeTruncation::Circular) {
                const Real mx = orderX == 0 ? Real{0.0}
                                             : static_cast<Real>(m) / static_cast<Real>(orderX);
                const Real ny = orderY == 0 ? Real{0.0}
                                             : static_cast<Real>(n) / static_cast<Real>(orderY);
                keep = mx * mx + ny * ny <= Real{1.0} + Real{1e-12};
            }
            if (keep) {
                basis.orders.push_back({m, n});
            }
        }
    }

    updateBasisOrders(basis);
    (void)basis.centerIndex();
    return basis;
}

HarmonicBasis makeHarmonicBasisCount(
    int harmonicCount,
    LatticeTruncation truncation) {
    if (harmonicCount <= 0) {
        throw std::invalid_argument("harmonic count must be positive");
    }
    if (harmonicCount == 1) {
        return makeHarmonicBasisOrders(0, 0, truncation);
    }

    if (truncation == LatticeTruncation::Parallelogramic) {
        int retainedWidth = static_cast<int>(
            std::floor(std::sqrt(static_cast<Real>(harmonicCount))));
        if (retainedWidth % 2 == 0) {
            --retainedWidth;
        }
        retainedWidth = std::max(retainedWidth, 1);
        const int order = retainedWidth / 2;
        return makeHarmonicBasisOrders(
            order,
            order,
            LatticeTruncation::Parallelogramic);
    }

    std::vector<HarmonicIndex> candidates;
    int order = 0;
    while (static_cast<int>(candidates.size()) < harmonicCount) {
        ++order;
        candidates.clear();
        const std::size_t width =
            std::size_t{2} * static_cast<std::size_t>(order) + 1;
        candidates.reserve(checkedProduct(width, width, "harmonic basis candidate"));
        for (int n = -order; n <= order; ++n) {
            for (int m = -order; m <= order; ++m) {
                if (truncation == LatticeTruncation::Parallelogramic ||
                    static_cast<std::int64_t>(m) * m +
                            static_cast<std::int64_t>(n) * n <=
                        static_cast<std::int64_t>(order) * order) {
                    candidates.push_back({m, n});
                }
            }
        }
    }

    std::stable_sort(
        candidates.begin(),
        candidates.end(),
        [](const HarmonicIndex& a, const HarmonicIndex& b) {
            const std::int64_t ra = static_cast<std::int64_t>(a.m) * a.m +
                static_cast<std::int64_t>(a.n) * a.n;
            const std::int64_t rb = static_cast<std::int64_t>(b.m) * b.m +
                static_cast<std::int64_t>(b.n) * b.n;
            if (ra != rb) {
                return ra < rb;
            }
            if (a.n != b.n) {
                return a.n < b.n;
            }
            return a.m < b.m;
        });
    std::size_t retained = static_cast<std::size_t>(harmonicCount);
    if (retained < candidates.size()) {
        const auto radiusSquared = [](const HarmonicIndex& h) {
            return static_cast<std::int64_t>(h.m) * h.m +
                static_cast<std::int64_t>(h.n) * h.n;
        };
        const std::int64_t excludedRadius = radiusSquared(candidates[retained]);
        while (retained > 1 &&
               radiusSquared(candidates[retained - 1]) == excludedRadius) {
            --retained;
        }
    }
    candidates.resize(retained);
    std::stable_sort(candidates.begin(), candidates.end(), [](const HarmonicIndex& a,
                                                              const HarmonicIndex& b) {
        if (a.n != b.n) {
            return a.n < b.n;
        }
        return a.m < b.m;
    });

    HarmonicBasis basis;
    basis.orders = std::move(candidates);
    basis.truncation = truncation;
    updateBasisOrders(basis);
    (void)basis.centerIndex();
    return basis;
}

std::vector<Complex> fourierCoeffsFromSamples2d(
    const std::vector<Complex>& samples,
    int sampleCountX,
    int sampleCountY,
    int Nx,
    int Ny) {
    if (sampleCountX <= 0 || sampleCountY <= 0) {
        throw std::invalid_argument("2D sample counts must be positive");
    }
    const auto expected = checkedGridSize(sampleCountX, sampleCountY, "2D");
    if (samples.size() != expected) {
        throw std::invalid_argument("2D sample array size must equal sample_count_x * sample_count_y");
    }
    requireFiniteSamples(samples, "2D sample array");
#ifdef RCWA_HAS_FFTW
    return fftwCoeffsFromSamples2d(samples, sampleCountX, sampleCountY, Nx, Ny);
#else
    const int Mx = halfOrder(Nx);
    const int My = halfOrder(Ny);
    std::vector<Complex> coeffs(checkedGridSize(Nx, Ny, "2D harmonic"));
    for (int q = -My; q <= My; ++q) {
        for (int p = -Mx; p <= Mx; ++p) {
            Complex sum{};
            for (int sy = 0; sy < sampleCountY; ++sy) {
                const Real y =
                    (static_cast<Real>(sy) + Real{0.5}) /
                        static_cast<Real>(sampleCountY) -
                    Real{0.5};
                for (int sx = 0; sx < sampleCountX; ++sx) {
                    const Real x =
                        (static_cast<Real>(sx) + Real{0.5}) /
                            static_cast<Real>(sampleCountX) -
                        Real{0.5};
                    const auto sampleIdx = static_cast<std::size_t>(sy) *
                        static_cast<std::size_t>(sampleCountX) +
                        static_cast<std::size_t>(sx);
                    const Real phase = -twoPi * (static_cast<Real>(p) * x + static_cast<Real>(q) * y);
                    sum += samples[sampleIdx] * std::exp(Complex{0.0, phase});
                }
            }
            coeffs[coeffIndex2d(p, q, Nx, Ny)] =
                sum / Complex{static_cast<Real>(expected), 0.0};
        }
    }
    return coeffs;
#endif
}

Matrix toeplitzConvMatrix(const std::vector<Complex>& coeffs) {
    return toeplitzConvMatrix(coeffs, static_cast<int>(coeffs.size()));
}

Matrix toeplitzConvMatrix(const std::vector<Complex>& coeffs, int retainedHarmonicCount) {
    const int Nc = static_cast<int>(coeffs.size());
    const int Mc = halfOrder(Nc);
    const int N = retainedHarmonicCount;
    halfOrder(N);
    Matrix out(static_cast<std::size_t>(N), static_cast<std::size_t>(N));
    auto& dst = out.data();
    for (int r = 0; r < N; ++r) {
        const auto rowBase = static_cast<std::size_t>(r) * static_cast<std::size_t>(N);
        for (int c = 0; c < N; ++c) {
            const int idx = r - c + Mc;
            if (idx >= 0 && idx < Nc) {
                dst[rowBase + static_cast<std::size_t>(c)] =
                    coeffs[static_cast<std::size_t>(idx)];
            }
        }
    }
    return out;
}

Matrix convMatrix2d(const std::vector<Complex>& coeffs, int Nx, int Ny) {
    return convMatrix2d(coeffs, Nx, Ny, Nx, Ny);
}

Matrix convMatrix2d(
    const std::vector<Complex>& coeffs,
    int coeffCountX,
    int coeffCountY,
    int retainedCountX,
    int retainedCountY) {
    halfOrder(coeffCountX);
    halfOrder(coeffCountY);
    halfOrder(retainedCountX);
    halfOrder(retainedCountY);
    const auto expected = checkedGridSize(
        coeffCountX,
        coeffCountY,
        "2D Fourier coefficient");
    if (coeffs.size() != expected) {
        throw std::invalid_argument("2D Fourier coefficient count must match coefficient grid");
    }
    const auto total = checkedGridSize(
        retainedCountX,
        retainedCountY,
        "retained harmonic");
    const auto indexMap = cachedRectangularConvIndices(
        coeffCountX,
        coeffCountY,
        retainedCountX,
        retainedCountY);
    Matrix out(total, total);
    const auto& indices = *indexMap;
    auto& dst = out.data();
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const std::size_t coeffIndex = indices[i];
        if (coeffIndex != missingConvIndex) {
            dst[i] = coeffs[coeffIndex];
        }
    }
    return out;
}

Matrix convMatrix2d(
    const std::vector<Complex>& coeffs,
    int coeffCountX,
    int coeffCountY,
    const HarmonicBasis& basis) {
    halfOrder(coeffCountX);
    halfOrder(coeffCountY);
    const auto expected = checkedGridSize(
        coeffCountX,
        coeffCountY,
        "2D Fourier coefficient");
    if (coeffs.size() != expected) {
        throw std::invalid_argument("2D Fourier coefficient count must match coefficient grid");
    }
    const auto total = basis.orders.size();
    const auto indexMap = cachedBasisConvIndices(coeffCountX, coeffCountY, basis);
    Matrix out(total, total);
    const auto& indices = *indexMap;
    auto& dst = out.data();
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const std::size_t coeffIndex = indices[i];
        if (coeffIndex != missingConvIndex) {
            dst[i] = coeffs[coeffIndex];
        }
    }
    return out;
}

TensorFourierMatrices tensorFourierMatricesUniform(
    const Tensor3& eps,
    const Tensor3& mu,
    int N) {
    TensorFourierMatrices out;
    const auto size = static_cast<std::size_t>(N);
    fillUniformTensorBlocks(out.eps, eps, size);
    fillUniformTensorBlocks(out.mu, mu, size);
    fillLiEpsQUniform(out, eps, N);
    fillLiMuQUniform(out, mu, N);
    return out;
}

TensorFourierMatrices tensorFourierMatricesUniform(
    const Tensor3& eps,
    const Tensor3& mu,
    const HarmonicBasis& basis) {
    TensorFourierMatrices out;
    fillUniformTensorBlocks(out.eps, eps, basis.size());
    fillUniformTensorBlocks(out.mu, mu, basis.size());
    fillLiEpsQUniform(out, eps, basis);
    fillLiMuQUniform(out, mu, basis);
    return out;
}

TensorFourierMatrices tensorFourierMatricesBinaryGrating(
    Real fillFactor,
    const Tensor3& epsRidge,
    const Tensor3& epsGroove,
    const Tensor3& muRidge,
    const Tensor3& muGroove,
    int N,
    Real centerOffsetFraction) {
    TensorFourierMatrices out;
    const int Nc = convolutionCoeffCount(N);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            out.eps[r][c] = toeplitzConvMatrix(
                fourierCoeffsBinaryGrating(
                    fillFactor,
                    epsRidge(r, c),
                    epsGroove(r, c),
                    Nc,
                    centerOffsetFraction),
                N);
            out.mu[r][c] = toeplitzConvMatrix(
                fourierCoeffsBinaryGrating(
                    fillFactor,
                    muRidge(r, c),
                    muGroove(r, c),
                    Nc,
                    centerOffsetFraction),
                N);
        }
    }
    fillLiEpsQBinary(out, fillFactor, epsRidge, epsGroove, N, centerOffsetFraction);
    fillLiMuQBinary(out, fillFactor, muRidge, muGroove, N, centerOffsetFraction);
    return out;
}

TensorFourierMatrices tensorFourierMatricesBinaryGrating2d(
    Real fillFactor,
    const Tensor3& epsRidge,
    const Tensor3& epsGroove,
    const Tensor3& muRidge,
    const Tensor3& muGroove,
    int retainedCountX,
    int retainedCountY,
    Real centerOffsetFraction) {
    const int coeffCountX = convolutionCoeffCount(retainedCountX);
    const int coeffCountY = convolutionCoeffCount(retainedCountY);

    TensorFourierMatrices out;
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            const auto epsCoeffs = lift1dCoeffsTo2d(
                fourierCoeffsBinaryGrating(
                    fillFactor,
                    epsRidge(r, c),
                    epsGroove(r, c),
                    coeffCountX,
                    centerOffsetFraction),
                coeffCountX,
                coeffCountY);
            const auto muCoeffs = lift1dCoeffsTo2d(
                fourierCoeffsBinaryGrating(
                    fillFactor,
                    muRidge(r, c),
                    muGroove(r, c),
                    coeffCountX,
                    centerOffsetFraction),
                coeffCountX,
                coeffCountY);
            out.eps[r][c] = convMatrix2d(
                epsCoeffs,
                coeffCountX,
                coeffCountY,
                retainedCountX,
                retainedCountY);
            out.mu[r][c] = convMatrix2d(
                muCoeffs,
                coeffCountX,
                coeffCountY,
                retainedCountX,
                retainedCountY);
        }
    }
    fillLiEpsQBinary2d(
        out,
        fillFactor,
        epsRidge,
        epsGroove,
        retainedCountX,
        retainedCountY,
        centerOffsetFraction);
    fillLiMuQBinary2d(
        out,
        fillFactor,
        muRidge,
        muGroove,
        retainedCountX,
        retainedCountY,
        centerOffsetFraction);
    return out;
}

void fillLiEpsQBinary(TensorFourierMatrices& out,
                          Real fillFactor,
                          const Tensor3& ridge,
                          const Tensor3& groove,
                          const HarmonicBasis& basis,
                          Real centerOffsetFraction) {
    const int coeffCountX = coeffCountForSpan(2 * basis.orderX);
    const int coeffCountY = coeffCountForSpan(2 * basis.orderY);
    auto conv = [&](Complex (*component)(const Tensor3&)) {
        const auto coeffs = lift1dCoeffsTo2d(
            fourierCoeffsBinaryGrating(
                fillFactor,
                component(ridge),
                component(groove),
                coeffCountX,
                centerOffsetFraction),
            coeffCountX,
            coeffCountY);
        return convMatrix2d(coeffs, coeffCountX, coeffCountY, basis);
    };
    fillLiEpsQFromConvolution(out, conv);
}

void fillLiMuQBinary(TensorFourierMatrices& out,
                         Real fillFactor,
                         const Tensor3& ridge,
                         const Tensor3& groove,
                         const HarmonicBasis& basis,
                         Real centerOffsetFraction) {
    const int coeffCountX = coeffCountForSpan(2 * basis.orderX);
    const int coeffCountY = coeffCountForSpan(2 * basis.orderY);
    auto conv = [&](Complex (*component)(const Tensor3&)) {
        const auto coeffs = lift1dCoeffsTo2d(
            fourierCoeffsBinaryGrating(
                fillFactor,
                component(ridge),
                component(groove),
                coeffCountX,
                centerOffsetFraction),
            coeffCountX,
            coeffCountY);
        return convMatrix2d(coeffs, coeffCountX, coeffCountY, basis);
    };
    fillLiMuQFromConvolution(out, conv);
}

TensorFourierMatrices tensorFourierMatricesBinaryGrating(
    Real fillFactor,
    const Tensor3& epsRidge,
    const Tensor3& epsGroove,
    const Tensor3& muRidge,
    const Tensor3& muGroove,
    const HarmonicBasis& basis,
    Real centerOffsetFraction) {
    const int coeffCountX = coeffCountForSpan(2 * basis.orderX);
    const int coeffCountY = coeffCountForSpan(2 * basis.orderY);

    TensorFourierMatrices out;
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            const auto epsCoeffs = lift1dCoeffsTo2d(
                fourierCoeffsBinaryGrating(
                    fillFactor,
                    epsRidge(r, c),
                    epsGroove(r, c),
                    coeffCountX,
                    centerOffsetFraction),
                coeffCountX,
                coeffCountY);
            const auto muCoeffs = lift1dCoeffsTo2d(
                fourierCoeffsBinaryGrating(
                    fillFactor,
                    muRidge(r, c),
                    muGroove(r, c),
                    coeffCountX,
                    centerOffsetFraction),
                coeffCountX,
                coeffCountY);
            out.eps[r][c] = convMatrix2d(epsCoeffs, coeffCountX, coeffCountY, basis);
            out.mu[r][c] = convMatrix2d(muCoeffs, coeffCountX, coeffCountY, basis);
        }
    }
    fillLiEpsQBinary(
        out, fillFactor, epsRidge, epsGroove, basis, centerOffsetFraction);
    fillLiMuQBinary(
        out, fillFactor, muRidge, muGroove, basis, centerOffsetFraction);
    return out;
}

TensorFourierMatrices tensorFourierMatricesFromSamples2d(
    const std::vector<Tensor3>& epsSamples,
    const std::vector<Tensor3>& muSamples,
    int sampleCountX,
    int sampleCountY,
    int Nx,
    int Ny) {
    const int coeffCountX = convolutionCoeffCount(Nx);
    const int coeffCountY = convolutionCoeffCount(Ny);
    return tensorFourierMatricesFromSamples2dImpl(
        epsSamples,
        muSamples,
        sampleCountX,
        sampleCountY,
        coeffCountX,
        coeffCountY,
        checkedGridSize(Nx, Ny, "2D harmonic"),
        Nx > 1,
        Ny > 1,
        [&](const std::vector<Complex>& coeffs) {
            return convMatrix2d(coeffs, coeffCountX, coeffCountY, Nx, Ny);
        },
        [&](const std::vector<Complex>& samples) {
            return convMatrix2d(
                fourierCoeffsFromSamples2d(
                    samples,
                    sampleCountX,
                    sampleCountY,
                    coeffCountX,
                    coeffCountY),
                coeffCountX,
                coeffCountY,
                Nx,
                Ny);
        });
}

TensorFourierMatrices tensorFourierMatricesFromSamples2d(
    const std::vector<Tensor3>& epsSamples,
    const std::vector<Tensor3>& muSamples,
    int sampleCountX,
    int sampleCountY,
    const HarmonicBasis& basis) {
    const int coeffCountX = coeffCountForSpan(2 * basis.orderX);
    const int coeffCountY = coeffCountForSpan(2 * basis.orderY);
    return tensorFourierMatricesFromSamples2dImpl(
        epsSamples,
        muSamples,
        sampleCountX,
        sampleCountY,
        coeffCountX,
        coeffCountY,
        basis.size(),
        basis.orderX > 0,
        basis.orderY > 0,
        [&](const std::vector<Complex>& coeffs) {
            return convMatrix2d(coeffs, coeffCountX, coeffCountY, basis);
        },
        [&](const std::vector<Complex>& samples) {
            return convMatrix2d(
                fourierCoeffsFromSamples2d(
                    samples,
                    sampleCountX,
                    sampleCountY,
                    coeffCountX,
                    coeffCountY),
                coeffCountX,
                coeffCountY,
                basis);
        });
}

TensorFourierMatrices tensorFourierMatricesFromIndexedSamples2d(
    const std::vector<Tensor3>& epsByMaterial,
    const std::vector<Tensor3>& muByMaterial,
    const std::vector<std::size_t>& sampleMaterialIndices,
    const std::vector<std::vector<Complex>>& materialIndicatorCoeffs,
    int sampleCountX,
    int sampleCountY,
    int coeffCountX,
    int coeffCountY,
    const HarmonicBasis& basis) {
    const auto expected = checkedGridSize(sampleCountX, sampleCountY, "indexed 2D tensor");
    if (sampleMaterialIndices.size() != expected) {
        throw std::invalid_argument(
            "indexed 2D material index size must equal sample_count_x * sample_count_y");
    }
    if (epsByMaterial.size() != materialIndicatorCoeffs.size() ||
        muByMaterial.size() != materialIndicatorCoeffs.size()) {
        throw std::invalid_argument(
            "indexed 2D material tensor tables must match the indicator slot count");
    }
    const auto coeffTotal = checkedGridSize(coeffCountX, coeffCountY, "indexed 2D Fourier");
    for (const auto& coeffs : materialIndicatorCoeffs) {
        if (coeffs.size() != coeffTotal) {
            throw std::invalid_argument(
                "indexed 2D material indicators must match the coefficient grid");
        }
    }

    IndexedSampleCoeffBuilder coeffBuilder(
        sampleMaterialIndices,
        materialIndicatorCoeffs);
    return tensorFourierMatricesFromSamples2dImpl(
        expandIndexedTensors(epsByMaterial, sampleMaterialIndices),
        expandIndexedTensors(muByMaterial, sampleMaterialIndices),
        sampleCountX,
        sampleCountY,
        coeffCountX,
        coeffCountY,
        basis.size(),
        basis.orderX > 0,
        basis.orderY > 0,
        [&](const std::vector<Complex>& coeffs) {
            return convMatrix2d(coeffs, coeffCountX, coeffCountY, basis);
        },
        [&](const std::vector<Complex>& samples) {
            return convMatrix2d(
                coeffBuilder(samples),
                coeffCountX,
                coeffCountY,
                basis);
        });
}

Matrix makeKxMatrix(Real kx0Normalized, Real gxNormalized, int N) {
    const int M = halfOrder(N);
    std::vector<Complex> d(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        const int m = i - M;
        d[static_cast<std::size_t>(i)] = Complex{kx0Normalized + m * gxNormalized, 0.0};
    }
    return Matrix::diagonal(d);
}

Matrix makeKyMatrix(Real ky0Normalized, int N) {
    halfOrder(N);
    std::vector<Complex> d(static_cast<std::size_t>(N), Complex{ky0Normalized, 0.0});
    return Matrix::diagonal(d);
}

Matrix makeKxMatrix2d(Real kx0Normalized, Real gxNormalized, int Nx, int Ny) {
    const auto indices = harmonicIndices2d(Nx, Ny);
    std::vector<Complex> d(indices.size());
    for (std::size_t i = 0; i < indices.size(); ++i) {
        d[i] = Complex{kx0Normalized + indices[i].m * gxNormalized, 0.0};
    }
    return Matrix::diagonal(d);
}

Matrix makeKyMatrix2d(Real ky0Normalized, Real gyNormalized, int Nx, int Ny) {
    const auto indices = harmonicIndices2d(Nx, Ny);
    std::vector<Complex> d(indices.size());
    for (std::size_t i = 0; i < indices.size(); ++i) {
        d[i] = Complex{ky0Normalized + indices[i].n * gyNormalized, 0.0};
    }
    return Matrix::diagonal(d);
}

Matrix makeKxMatrix(Real kx0Normalized, Real gxNormalized, const HarmonicBasis& basis) {
    std::vector<Complex> d(basis.orders.size());
    for (std::size_t i = 0; i < basis.orders.size(); ++i) {
        d[i] = Complex{kx0Normalized + basis.orders[i].m * gxNormalized, 0.0};
    }
    return Matrix::diagonal(d);
}

Matrix makeKyMatrix(Real ky0Normalized, Real gyNormalized, const HarmonicBasis& basis) {
    std::vector<Complex> d(basis.orders.size());
    for (std::size_t i = 0; i < basis.orders.size(); ++i) {
        d[i] = Complex{ky0Normalized + basis.orders[i].n * gyNormalized, 0.0};
    }
    return Matrix::diagonal(d);
}

} // namespace rcwa
