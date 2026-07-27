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

void requireFiniteSamples(const std::vector<Complex>& samples, const char* context) {
    for (const Complex value : samples) {
        if (!isFinite(value)) {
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

Matrix reciprocalScalarIdentityMatrix(Complex value,
                                         std::size_t n,
                                         const char* context) {
    if (std::abs(value) == Real{0.0}) {
        throw std::runtime_error(std::string(context) + " is singular");
    }
    return Matrix::scaledIdentity(n, Complex{1.0, 0.0} / value);
}

void fillUniformTensorBlocks(std::array<std::array<Matrix, 3>, 3>& blocks,
                                const Tensor3& tensor,
                                std::size_t n) {
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            blocks[r][c] = Matrix::scaledIdentity(n, tensor(r, c));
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
    requireFinite(ridge, "binary grating ridge value");
    requireFinite(groove, "binary grating groove value");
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

struct ReciprocalMetric2d {
    long double xWeight{};
    long double yWeight{};
};

ReciprocalMetric2d reciprocalMetric2d(Real periodXUm, Real periodYUm) {
    if (!(periodXUm > Real{0}) || !(periodYUm > Real{0}) ||
        !std::isfinite(periodXUm) || !std::isfinite(periodYUm)) {
        throw std::invalid_argument("harmonic-basis lattice periods must be positive and finite");
    }

    // The common reciprocal-length scale is irrelevant for ordering.  Scale
    // by the shorter real-space period so that both weights are in (0, 1]
    // and the comparison remains invariant if both periods change units.
    const long double px = static_cast<long double>(periodXUm);
    const long double py = static_cast<long double>(periodYUm);
    const long double minimumPeriod = std::min(px, py);
    const long double x = minimumPeriod / px;
    const long double y = minimumPeriod / py;
    return {x * x, y * y};
}

long double reciprocalRadiusSquared(const HarmonicIndex& index,
                                    const ReciprocalMetric2d& metric) {
    const long double m = static_cast<long double>(index.m);
    const long double n = static_cast<long double>(index.n);
    return m * m * metric.xWeight + n * n * metric.yWeight;
}

bool reciprocalRadiiEqual(long double a, long double b) {
    const long double scale = std::max({std::abs(a), std::abs(b), 1.0L});
    return std::abs(a - b) <=
        64.0L * std::numeric_limits<long double>::epsilon() * scale;
}

int estimatedCircularExtent(int harmonicCount,
                            long double periodRatio,
                            int maximumExtent) {
    const long double estimate =
        std::sqrt(static_cast<long double>(harmonicCount) * periodRatio /
                  static_cast<long double>(pi)) +
        2.0L;
    if (!std::isfinite(estimate) || estimate >= maximumExtent) {
        return maximumExtent;
    }
    return std::max(1, static_cast<int>(std::ceil(estimate)));
}

struct MetricHarmonicIndex {
    HarmonicIndex index;
    long double radiusSquared{};
};

std::vector<MetricHarmonicIndex> circularMetricCandidates(
    int harmonicCount,
    Real periodXUm,
    Real periodYUm) {
    const ReciprocalMetric2d metric = reciprocalMetric2d(periodXUm, periodYUm);
    const int maximumExtent = harmonicCount / 2;
    const long double px = static_cast<long double>(periodXUm);
    const long double py = static_cast<long double>(periodYUm);
    int extentX = estimatedCircularExtent(
        harmonicCount, px / py, maximumExtent);
    int extentY = estimatedCircularExtent(
        harmonicCount, py / px, maximumExtent);

    for (;;) {
        const std::size_t widthX =
            std::size_t{2} * static_cast<std::size_t>(extentX) + 1;
        const std::size_t widthY =
            std::size_t{2} * static_cast<std::size_t>(extentY) + 1;
        const std::size_t candidateCount = checkedProduct(
            widthX, widthY, "circular harmonic basis candidate");
        if (candidateCount >
            static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument(
                "circular harmonic basis candidate grid exceeds the supported index range");
        }

        std::vector<MetricHarmonicIndex> candidates;
        candidates.reserve(candidateCount);
        for (int n = -extentY; n <= extentY; ++n) {
            for (int m = -extentX; m <= extentX; ++m) {
                const HarmonicIndex index{m, n};
                candidates.push_back({
                    index,
                    reciprocalRadiusSquared(index, metric),
                });
            }
        }
        std::stable_sort(
            candidates.begin(),
            candidates.end(),
            [](const MetricHarmonicIndex& a, const MetricHarmonicIndex& b) {
                if (a.radiusSquared != b.radiusSquared) {
                    return a.radiusSquared < b.radiusSquared;
                }
                if (a.index.n != b.index.n) {
                    return a.index.n < b.index.n;
                }
                return a.index.m < b.index.m;
            });

        if (candidates.size() > static_cast<std::size_t>(harmonicCount)) {
            const long double excludedRadius =
                candidates[static_cast<std::size_t>(harmonicCount)].radiusSquared;
            const HarmonicIndex firstOutsideX{extentX + 1, 0};
            const HarmonicIndex firstOutsideY{0, extentY + 1};
            const long double outsideX =
                reciprocalRadiusSquared(firstOutsideX, metric);
            const long double outsideY =
                reciprocalRadiusSquared(firstOutsideY, metric);
            if (outsideX > excludedRadius && outsideY > excludedRadius &&
                !reciprocalRadiiEqual(outsideX, excludedRadius) &&
                !reciprocalRadiiEqual(outsideY, excludedRadius)) {
                return candidates;
            }

            bool grew = false;
            if ((outsideX < excludedRadius ||
                 reciprocalRadiiEqual(outsideX, excludedRadius)) &&
                extentX < maximumExtent) {
                extentX = std::min(maximumExtent, std::max(extentX + 1, 2 * extentX));
                grew = true;
            }
            if ((outsideY < excludedRadius ||
                 reciprocalRadiiEqual(outsideY, excludedRadius)) &&
                extentY < maximumExtent) {
                extentY = std::min(maximumExtent, std::max(extentY + 1, 2 * extentY));
                grew = true;
            }
            if (grew) {
                continue;
            }
        }

        if (extentX == maximumExtent && extentY == maximumExtent) {
            return candidates;
        }
        extentX = std::min(maximumExtent, std::max(extentX + 1, 2 * extentX));
        extentY = std::min(maximumExtent, std::max(extentY + 1, 2 * extentY));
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

std::vector<Complex> lift1dYCoeffsTo2d(
    const std::vector<Complex>& coeffs1d,
    int coeffCountX,
    int coeffCountY) {
    const int Mx = coeffCountX / 2;
    const int My = coeffCountY / 2;
    if (coeffs1d.size() != static_cast<std::size_t>(coeffCountY)) {
        throw std::invalid_argument(
            "1D coefficient count must match y coefficient grid");
    }
    std::vector<Complex> out(checkedGridSize(
        coeffCountX,
        coeffCountY,
        "2D Fourier coefficient"));
    for (int q = -My; q <= My; ++q) {
        out[static_cast<std::size_t>((q + My) * coeffCountX + Mx)] =
            coeffs1d[static_cast<std::size_t>(q + My)];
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

void annotateAnalyticLamellarApplicability(
    TensorFourierMatrices& tensors,
    Real fillFactor,
    const Tensor3& epsRidge,
    const Tensor3& epsGroove,
    const Tensor3& muRidge,
    const Tensor3& muGroove) {
    const bool noMaterialBoundary = fillFactor <= Real{0} || fillFactor >= Real{1} ||
        (epsRidge.v == epsGroove.v && muRidge.v == muGroove.v);
    const bool tensorMaterial = !tensorIsScalar(epsRidge) ||
        !tensorIsScalar(epsGroove) || !tensorIsScalar(muRidge) ||
        !tensorIsScalar(muGroove);
    tensors.metadata.tensorFactorizationApplicability =
        !noMaterialBoundary && tensorMaterial
        ? TensorFactorizationApplicability::CoordinateAligned
        : TensorFactorizationApplicability::NotApplicable;
    tensors.metadata.factorizationUsesSampledGeometry = false;
    tensors.metadata.requiresJointConvergence = false;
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

using TensorBlockMatrix = std::array<std::array<Matrix, 3>, 3>;

Tensor3 pointwiseLiMinus(const Tensor3& tensor,
                         std::size_t pivot,
                         const char* tensorName) {
    const Complex pivotValue = tensor(pivot, pivot);
    if (std::abs(pivotValue) == Real{0.0}) {
        throw std::runtime_error(
            std::string(tensorName) + " has a singular Li factorization pivot");
    }
    const Complex pivotInverse = Complex{1.0, 0.0} / pivotValue;
    Tensor3 out;
    out.v.fill(Complex{});
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            if (row == pivot && column == pivot) {
                out(row, column) = pivotInverse;
            } else if (row == pivot) {
                out(row, column) = pivotInverse * tensor(row, column);
            } else if (column == pivot) {
                out(row, column) = tensor(row, column) * pivotInverse;
            } else {
                out(row, column) = tensor(row, column) -
                    tensor(row, pivot) * pivotInverse * tensor(pivot, column);
            }
        }
    }
    return out;
}

TensorBlockMatrix blockLiTransform(const TensorBlockMatrix& tensor,
                                   std::size_t pivot,
                                   bool plus) {
    const Matrix pivotInverse = inverse(tensor[pivot][pivot]);
    TensorBlockMatrix out;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            if (row == pivot && column == pivot) {
                out[row][column] = pivotInverse;
            } else if (row == pivot) {
                out[row][column] = pivotInverse * tensor[row][column];
            } else if (column == pivot) {
                out[row][column] = tensor[row][column] * pivotInverse;
            } else {
                const Matrix correction =
                    tensor[row][pivot] * pivotInverse * tensor[pivot][column];
                out[row][column] = plus
                    ? tensor[row][column] + correction
                    : tensor[row][column] - correction;
            }
        }
    }
    return out;
}

std::vector<std::vector<Complex>> centeredFourierWeights(int sampleCount,
                                                          int coeffCount) {
    if (sampleCount <= 0) {
        throw std::invalid_argument("partial Fourier sample count must be positive");
    }
    const int halfCoeff = halfOrder(coeffCount);
    std::vector<std::vector<Complex>> weights(
        static_cast<std::size_t>(coeffCount),
        std::vector<Complex>(static_cast<std::size_t>(sampleCount)));
    const Real normalization = Real{1.0} / static_cast<Real>(sampleCount);
    for (int order = -halfCoeff; order <= halfCoeff; ++order) {
        auto& orderWeights = weights[static_cast<std::size_t>(order + halfCoeff)];
        for (int sample = 0; sample < sampleCount; ++sample) {
            const Real coordinate =
                (static_cast<Real>(sample) + Real{0.5}) /
                    static_cast<Real>(sampleCount) -
                Real{0.5};
            orderWeights[static_cast<std::size_t>(sample)] =
                normalization * std::exp(Complex{0.0, -twoPi * order * coordinate});
        }
    }
    return weights;
}

Matrix projectRectangularHarmonics(const Matrix& rectangular,
                                   int retainedCountX,
                                   int retainedCountY,
                                   const HarmonicBasis& basis) {
    const int orderX = halfOrder(retainedCountX);
    const int orderY = halfOrder(retainedCountY);
    const auto rectangularSize = checkedGridSize(
        retainedCountX,
        retainedCountY,
        "sequential Li rectangular harmonic");
    if (rectangular.rows() != rectangularSize ||
        rectangular.cols() != rectangularSize) {
        throw std::invalid_argument(
            "sequential Li projection requires a complete rectangular matrix");
    }

    std::vector<std::size_t> rectangularIndices;
    rectangularIndices.reserve(basis.size());
    for (const HarmonicIndex& order : basis.orders) {
        if (std::abs(order.m) > orderX || std::abs(order.n) > orderY) {
            throw std::invalid_argument(
                "requested harmonic lies outside the sequential Li envelope");
        }
        rectangularIndices.push_back(
            static_cast<std::size_t>(order.n + orderY) *
                static_cast<std::size_t>(retainedCountX) +
            static_cast<std::size_t>(order.m + orderX));
    }

    Matrix out(basis.size(), basis.size());
    for (std::size_t row = 0; row < basis.size(); ++row) {
        for (std::size_t column = 0; column < basis.size(); ++column) {
            out(row, column) = rectangular(
                rectangularIndices[row],
                rectangularIndices[column]);
        }
    }
    return out;
}

void fillSequentialLiQ2d(TensorBlockMatrix& q,
                         Matrix& zzInverse,
                         const std::vector<Tensor3>& samples,
                         int sampleCountX,
                         int sampleCountY,
                         const HarmonicBasis& basis,
                         const char* tensorName) {
    // Li, J. Opt. A 5 (2003), Eqs. (13)-(20): L2 L1 =
    // l2+ F2 l2- l1+ F1 l1-.  F1 is deliberately performed while x2
    // remains a sampled coordinate; the intermediate block inversions must
    // precede F2 and therefore cannot be replaced by one 2D convolution.
    const int retainedCountX = 2 * basis.orderX + 1;
    const int retainedCountY = 2 * basis.orderY + 1;
    const int coeffCountX = convolutionCoeffCount(retainedCountX);
    const int coeffCountY = convolutionCoeffCount(retainedCountY);
    const int coeffHalfX = halfOrder(coeffCountX);
    const int coeffHalfY = halfOrder(coeffCountY);
    const auto xWeights = centeredFourierWeights(sampleCountX, coeffCountX);
    const auto yWeights = centeredFourierWeights(sampleCountY, coeffCountY);

    std::vector<TensorBlockMatrix> afterL2Minus(
        static_cast<std::size_t>(sampleCountY));
    std::vector<Tensor3> pointwiseAfterL1Minus(
        static_cast<std::size_t>(sampleCountX));

    for (int sampleY = 0; sampleY < sampleCountY; ++sampleY) {
        for (int sampleX = 0; sampleX < sampleCountX; ++sampleX) {
            const std::size_t sampleIndex =
                static_cast<std::size_t>(sampleY) *
                    static_cast<std::size_t>(sampleCountX) +
                static_cast<std::size_t>(sampleX);
            pointwiseAfterL1Minus[static_cast<std::size_t>(sampleX)] =
                pointwiseLiMinus(samples[sampleIndex], 0, tensorName);
        }

        TensorBlockMatrix afterF1;
        for (std::size_t row = 0; row < 3; ++row) {
            for (std::size_t column = 0; column < 3; ++column) {
                std::vector<Complex> coefficients(
                    static_cast<std::size_t>(coeffCountX));
                for (int order = -coeffHalfX; order <= coeffHalfX; ++order) {
                    Complex coefficient{};
                    const auto& weights =
                        xWeights[static_cast<std::size_t>(order + coeffHalfX)];
                    for (int sampleX = 0; sampleX < sampleCountX; ++sampleX) {
                        coefficient +=
                            pointwiseAfterL1Minus[static_cast<std::size_t>(sampleX)](
                                row,
                                column) *
                            weights[static_cast<std::size_t>(sampleX)];
                    }
                    coefficients[static_cast<std::size_t>(order + coeffHalfX)] =
                        coefficient;
                }
                afterF1[row][column] =
                    toeplitzConvMatrix(coefficients, retainedCountX);
            }
        }

        const TensorBlockMatrix afterL1Plus =
            blockLiTransform(afterF1, 0, true);
        afterL2Minus[static_cast<std::size_t>(sampleY)] =
            blockLiTransform(afterL1Plus, 1, false);
    }

    TensorBlockMatrix afterF2;
    const auto rectangularSize = checkedGridSize(
        retainedCountX,
        retainedCountY,
        "sequential Li rectangular harmonic");
    for (std::size_t tensorRow = 0; tensorRow < 3; ++tensorRow) {
        for (std::size_t tensorColumn = 0; tensorColumn < 3; ++tensorColumn) {
            std::vector<Matrix> coefficientBlocks;
            coefficientBlocks.reserve(static_cast<std::size_t>(coeffCountY));
            for (int order = -coeffHalfY; order <= coeffHalfY; ++order) {
                Matrix coefficientBlock(
                    static_cast<std::size_t>(retainedCountX),
                    static_cast<std::size_t>(retainedCountX));
                auto& coefficientData = coefficientBlock.data();
                const auto& weights =
                    yWeights[static_cast<std::size_t>(order + coeffHalfY)];
                for (int sampleY = 0; sampleY < sampleCountY; ++sampleY) {
                    const auto& sampledData =
                        afterL2Minus[static_cast<std::size_t>(sampleY)]
                            [tensorRow][tensorColumn]
                                .data();
                    const Complex weight = weights[static_cast<std::size_t>(sampleY)];
                    for (std::size_t index = 0; index < coefficientData.size(); ++index) {
                        coefficientData[index] += weight * sampledData[index];
                    }
                }
                coefficientBlocks.push_back(std::move(coefficientBlock));
            }

            Matrix convolution(rectangularSize, rectangularSize);
            for (int harmonicRowY = 0;
                 harmonicRowY < retainedCountY;
                 ++harmonicRowY) {
                for (int harmonicColumnY = 0;
                     harmonicColumnY < retainedCountY;
                     ++harmonicColumnY) {
                    const int difference = harmonicRowY - harmonicColumnY;
                    const Matrix& block = coefficientBlocks[
                        static_cast<std::size_t>(difference + coeffHalfY)];
                    convolution.setBlock(
                        static_cast<std::size_t>(harmonicRowY) *
                            static_cast<std::size_t>(retainedCountX),
                        static_cast<std::size_t>(harmonicColumnY) *
                            static_cast<std::size_t>(retainedCountX),
                        block);
                }
            }
            afterF2[tensorRow][tensorColumn] = std::move(convolution);
        }
    }

    const TensorBlockMatrix rectangularQ = blockLiTransform(afterF2, 1, true);
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            q[row][column] = projectRectangularHarmonics(
                rectangularQ[row][column],
                retainedCountX,
                retainedCountY,
                basis);
        }
    }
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

template <typename ConvFromSamples>
void fillSampledMaterialFactorization(
    std::array<std::array<Matrix, 3>, 3>& direct,
    std::array<std::array<Matrix, 3>, 3>& q,
    Matrix& zzInverse,
    const std::vector<Tensor3>& samples,
    int sampleCountX,
    int sampleCountY,
    std::size_t retainedSize,
    const HarmonicBasis& basis,
    bool factorizeX,
    bool factorizeY,
    const char* tensorName,
    const char* zzName,
    ConvFromSamples& convFromSamples,
    bool* sequentialLiApplied) {
    if (sequentialLiApplied != nullptr) {
        *sequentialLiApplied = false;
    }
    Tensor3 uniform;
    if (tensorSamplesAreConstant(samples, &uniform)) {
        fillUniformTensorBlocks(direct, uniform, retainedSize);
        fillLiQUniform(q, zzInverse, uniform, retainedSize, zzName);
        return;
    }

    std::vector<Complex> scalarSamples;
    if (allScalarTensors(samples, &scalarSamples)) {
        const Matrix materialConv = convFromSamples(scalarSamples);
        fillIsotropicTensorBlocks(direct, materialConv, retainedSize);
        const bool dependsOnlyOnX =
            scalarSamplesDependOnlyOnX(scalarSamples, sampleCountX, sampleCountY);
        const bool dependsOnlyOnY =
            scalarSamplesDependOnlyOnY(scalarSamples, sampleCountX, sampleCountY);
        const bool xOnly = factorizeX && dependsOnlyOnX && !dependsOnlyOnY;
        const bool yOnly = factorizeY && dependsOnlyOnY && !dependsOnlyOnX;
        const Matrix reciprocalConv = (xOnly || yOnly)
            ? convFromSamples(reciprocalSamples(scalarSamples, tensorName))
            : materialConv;
        if (!xOnly && !yOnly && factorizeX && factorizeY) {
            fillSequentialLiQ2d(
                q,
                zzInverse,
                samples,
                sampleCountX,
                sampleCountY,
                basis,
                tensorName);
            if (sequentialLiApplied != nullptr) {
                *sequentialLiApplied = true;
            }
        } else {
            fillScalarLi2dBlocks(
                q,
                zzInverse,
                materialConv,
                reciprocalConv,
                xOnly,
                yOnly,
                retainedSize);
        }
        return;
    }

    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            direct[row][column] =
                convFromSamples(tensorComponentSamples(samples, row, column));
        }
    }
    auto tensorConv = [&](Complex (*fn)(const Tensor3&)) {
        return convFromSamples(tensorFunctionSamples(samples, fn));
    };
    const bool dependsOnlyOnX =
        tensorSamplesDependOnlyOnX(samples, sampleCountX, sampleCountY);
    const bool dependsOnlyOnY =
        tensorSamplesDependOnlyOnY(samples, sampleCountX, sampleCountY);
    const bool xOnly = factorizeX && dependsOnlyOnX && !dependsOnlyOnY;
    const bool yOnly = factorizeY && dependsOnlyOnY && !dependsOnlyOnX;
    if (xOnly) {
        fillLiQFromConvolution(q, zzInverse, tensorConv);
    } else if (yOnly) {
        fillYNormalLiQFromConvolution(q, zzInverse, tensorConv);
    } else if (factorizeX && factorizeY) {
        fillSequentialLiQ2d(
            q,
            zzInverse,
            samples,
            sampleCountX,
            sampleCountY,
            basis,
            tensorName);
        if (sequentialLiApplied != nullptr) {
            *sequentialLiApplied = true;
        }
    } else {
        fillDirectLiQFromTensorBlocks(q, zzInverse, direct);
    }
}

template <typename ConvFromSamples>
TensorFourierMatrices tensorFourierMatricesFromSamples2dImpl(
    const std::vector<Tensor3>& epsSamples,
    const std::vector<Tensor3>& muSamples,
    int sampleCountX,
    int sampleCountY,
    std::size_t retainedSize,
    const HarmonicBasis& basis,
    bool factorizeX,
    bool factorizeY,
    ConvFromSamples&& convFromSamples) {
    if (epsSamples.empty() || muSamples.empty()) {
        throw std::invalid_argument("2D tensor samples must not be empty");
    }
    const auto expected = checkedGridSize(sampleCountX, sampleCountY, "2D tensor");
    if (epsSamples.size() != expected || muSamples.size() != expected) {
        throw std::invalid_argument(
            "2D tensor sample sizes must equal sample_count_x * sample_count_y");
    }

    TensorFourierMatrices out;
    bool sequentialEpsilon = false;
    bool sequentialMu = false;
    fillSampledMaterialFactorization(
        out.eps,
        out.liEpsQ,
        out.liEpsQZzInverse,
        epsSamples,
        sampleCountX,
        sampleCountY,
        retainedSize,
        basis,
        factorizeX,
        factorizeY,
        "epsilon",
        "epsilon_zz",
        convFromSamples,
        &sequentialEpsilon);
    fillSampledMaterialFactorization(
        out.mu,
        out.liMuQ,
        out.liMuQZzInverse,
        muSamples,
        sampleCountX,
        sampleCountY,
        retainedSize,
        basis,
        factorizeX,
        factorizeY,
        "mu",
        "mu_zz",
        convFromSamples,
        &sequentialMu);
    out.metadata.sequentialLiFactorization2d = sequentialEpsilon || sequentialMu;
    Tensor3 uniformEpsilon;
    Tensor3 uniformMu;
    const bool uniformMaterial =
        tensorSamplesAreConstant(epsSamples, &uniformEpsilon) &&
        tensorSamplesAreConstant(muSamples, &uniformMu);
    const bool tensorMaterial = !allScalarTensors(epsSamples) ||
        !allScalarTensors(muSamples);
    out.metadata.tensorFactorizationApplicability =
        tensorMaterial && !uniformMaterial
        ? TensorFactorizationApplicability::Unknown
        : TensorFactorizationApplicability::NotApplicable;
    out.metadata.factorizationUsesSampledGeometry = !uniformMaterial;
    out.metadata.requiresJointConvergence = !uniformMaterial;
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
        checkedProduct(total, total, "convolution index"),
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
        checkedProduct(total, total, "convolution index"),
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

FourierFormulation effectiveFourierFormulation(
    const FourierConvergenceOptions& options) noexcept {
    if (options.subpixelSmoothing) {
        return FourierFormulation::Kottke;
    }
    if (!options.polarizationDecomposition) {
        return FourierFormulation::Default;
    }
    switch (options.polarizationBasis) {
    case PolarizationBasis::VectorField:
        return FourierFormulation::PolBasisVL;
    case PolarizationBasis::Normal:
        return FourierFormulation::PolBasisNV;
    case PolarizationBasis::Jones:
        return FourierFormulation::PolBasisJones;
    }
    return FourierFormulation::Default;
}

void validateFourierConvergenceOptions(const FourierConvergenceOptions& options) {
    if (options.resolution < 2 || options.resolution > 4096) {
        throw std::invalid_argument("Fourier formulation resolution must be in [2, 4096]");
    }
    if (options.lanczosPower < 1 || options.lanczosPower > 64) {
        throw std::invalid_argument("Lanczos smoothing power must be in [1, 64]");
    }
    if (!(options.lanczosWidth > Real{0.0}) ||
        !std::isfinite(options.lanczosWidth)) {
        throw std::invalid_argument("Lanczos smoothing width must be positive and finite");
    }
}

Real lanczosSmoothingFactor(const HarmonicBasis& basis,
                            int deltaOrderX,
                            int deltaOrderY,
                            Real periodXUm,
                            Real periodYUm,
                            const FourierConvergenceOptions& options) {
    validateFourierConvergenceOptions(options);
    if (!options.lanczosSmoothing ||
        (deltaOrderX == 0 && deltaOrderY == 0)) {
        return Real{1.0};
    }
    if (!(periodXUm > Real{0.0}) || !(periodYUm > Real{0.0}) ||
        !std::isfinite(periodXUm) || !std::isfinite(periodYUm)) {
        throw std::invalid_argument("Lanczos smoothing periods must be positive and finite");
    }

    const Real bx = Real{1.0} / periodXUm;
    const Real by = Real{1.0} / periodYUm;
    Real maximumRadius{};
    for (const HarmonicIndex order : basis.orders) {
        maximumRadius = std::max(
            maximumRadius,
            std::hypot(static_cast<Real>(order.m) * bx,
                       static_cast<Real>(order.n) * by));
    }
    const Real primitive = std::min(bx, by);
    const Real smoothingOrder =
        (maximumRadius + primitive) * options.lanczosWidth;
    const Real denominator = Real{2.0} * smoothingOrder + primitive;
    const Real radius = std::hypot(
        static_cast<Real>(deltaOrderX) * bx,
        static_cast<Real>(deltaOrderY) * by);
    const Real x = radius / denominator;
    const Real argument = twoPi * x;
    Real jinc = Real{1.0};
    if (std::abs(argument) >= Real{1e-6}) {
        jinc = Real{2.0} * std::cyl_bessel_j(Real{1.0}, argument) / argument;
    } else {
        const Real argument2 = argument * argument;
        jinc = Real{1.0} - argument2 / Real{8.0} +
            argument2 * argument2 / Real{192.0};
    }
    return std::pow(jinc, options.lanczosPower);
}

void applyLanczosSmoothing(Matrix& convolution,
                           const HarmonicBasis& basis,
                           Real periodXUm,
                           Real periodYUm,
                           const FourierConvergenceOptions& options) {
    if (!options.lanczosSmoothing) {
        return;
    }
    if (convolution.rows() != basis.size() ||
        convolution.cols() != basis.size()) {
        throw std::invalid_argument(
            "Lanczos smoothing convolution size must match the harmonic basis");
    }
    for (std::size_t row = 0; row < basis.size(); ++row) {
        for (std::size_t col = 0; col < basis.size(); ++col) {
            const int dm = basis.orders[row].m - basis.orders[col].m;
            const int dn = basis.orders[row].n - basis.orders[col].n;
            convolution(row, col) *= lanczosSmoothingFactor(
                basis, dm, dn, periodXUm, periodYUm, options);
        }
    }
}

bool fourierUsesFftw() {
#ifdef RCWA_HAS_FFTW
    return true;
#else
    return false;
#endif
}

std::vector<Complex> fourierCoeffsUniform(Complex eps, int numHarmonics) {
    requireFinite(eps, "uniform Fourier value");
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
    LatticeTruncation truncation,
    Real periodXUm,
    Real periodYUm) {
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

    const ReciprocalMetric2d metric = reciprocalMetric2d(periodXUm, periodYUm);
    long double circularCutoffSquared = 0.0L;
    if (truncation == LatticeTruncation::Circular) {
        if (orderX == 0) {
            circularCutoffSquared =
                static_cast<long double>(orderY) * orderY * metric.yWeight;
        } else if (orderY == 0) {
            circularCutoffSquared =
                static_cast<long double>(orderX) * orderX * metric.xWeight;
        } else {
            circularCutoffSquared = std::min(
                static_cast<long double>(orderX) * orderX * metric.xWeight,
                static_cast<long double>(orderY) * orderY * metric.yWeight);
        }
    }

    for (int n = -orderY; n <= orderY; ++n) {
        for (int m = -orderX; m <= orderX; ++m) {
            bool keep = true;
            if (truncation == LatticeTruncation::Circular) {
                const long double radiusSquared =
                    reciprocalRadiusSquared({m, n}, metric);
                keep = radiusSquared < circularCutoffSquared ||
                    reciprocalRadiiEqual(radiusSquared, circularCutoffSquared);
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
    LatticeTruncation truncation,
    Real periodXUm,
    Real periodYUm) {
    if (harmonicCount <= 0) {
        throw std::invalid_argument("harmonic count must be positive");
    }
    if (harmonicCount == 1) {
        return makeHarmonicBasisOrders(
            0, 0, truncation, periodXUm, periodYUm);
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
            LatticeTruncation::Parallelogramic,
            periodXUm,
            periodYUm);
    }

    std::vector<MetricHarmonicIndex> metricCandidates =
        circularMetricCandidates(harmonicCount, periodXUm, periodYUm);
    std::size_t retained = static_cast<std::size_t>(harmonicCount);
    if (retained < metricCandidates.size()) {
        const long double excludedRadius = metricCandidates[retained].radiusSquared;
        while (retained > 1 &&
               reciprocalRadiiEqual(
                   metricCandidates[retained - 1].radiusSquared,
                   excludedRadius)) {
            --retained;
        }
    }
    std::vector<HarmonicIndex> candidates;
    candidates.reserve(retained);
    for (std::size_t i = 0; i < retained; ++i) {
        candidates.push_back(metricCandidates[i].index);
    }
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
    out.metadata.tensorFactorizationApplicability =
        TensorFactorizationApplicability::NotApplicable;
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
    out.metadata.tensorFactorizationApplicability =
        TensorFactorizationApplicability::NotApplicable;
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
    annotateAnalyticLamellarApplicability(
        out, fillFactor, epsRidge, epsGroove, muRidge, muGroove);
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
    annotateAnalyticLamellarApplicability(
        out, fillFactor, epsRidge, epsGroove, muRidge, muGroove);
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
    annotateAnalyticLamellarApplicability(
        out, fillFactor, epsRidge, epsGroove, muRidge, muGroove);
    return out;
}

TensorFourierMatrices tensorFourierMatricesBinaryGratingY(
    Real fillFactor,
    const Tensor3& epsRidge,
    const Tensor3& epsGroove,
    const Tensor3& muRidge,
    const Tensor3& muGroove,
    const HarmonicBasis& basis,
    Real centerOffsetFraction) {
    const int coeffCountX = coeffCountForSpan(2 * basis.orderX);
    const int coeffCountY = coeffCountForSpan(2 * basis.orderY);
    const auto convolution = [&](const Tensor3& ridge,
                                 const Tensor3& groove,
                                 Complex (*component)(const Tensor3&)) {
        const auto coefficients = lift1dYCoeffsTo2d(
            fourierCoeffsBinaryGrating(
                fillFactor,
                component(ridge),
                component(groove),
                coeffCountY,
                centerOffsetFraction),
            coeffCountX,
            coeffCountY);
        return convMatrix2d(coefficients, coeffCountX, coeffCountY, basis);
    };

    TensorFourierMatrices out;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            const auto epsCoefficients = lift1dYCoeffsTo2d(
                fourierCoeffsBinaryGrating(
                    fillFactor,
                    epsRidge(row, column),
                    epsGroove(row, column),
                    coeffCountY,
                    centerOffsetFraction),
                coeffCountX,
                coeffCountY);
            const auto muCoefficients = lift1dYCoeffsTo2d(
                fourierCoeffsBinaryGrating(
                    fillFactor,
                    muRidge(row, column),
                    muGroove(row, column),
                    coeffCountY,
                    centerOffsetFraction),
                coeffCountX,
                coeffCountY);
            out.eps[row][column] = convMatrix2d(
                epsCoefficients, coeffCountX, coeffCountY, basis);
            out.mu[row][column] = convMatrix2d(
                muCoefficients, coeffCountX, coeffCountY, basis);
        }
    }
    auto epsConvolution = [&](Complex (*component)(const Tensor3&)) {
        return convolution(epsRidge, epsGroove, component);
    };
    auto muConvolution = [&](Complex (*component)(const Tensor3&)) {
        return convolution(muRidge, muGroove, component);
    };
    fillYNormalLiEpsQFromConvolution(out, epsConvolution);
    fillYNormalLiMuQFromConvolution(out, muConvolution);
    annotateAnalyticLamellarApplicability(
        out, fillFactor, epsRidge, epsGroove, muRidge, muGroove);
    return out;
}

TensorFourierMatrices tensorFourierMatricesBinaryGrating(
    Real fillFactor,
    const Tensor3& epsRidge,
    const Tensor3& epsGroove,
    const Tensor3& muRidge,
    const Tensor3& muGroove,
    const HarmonicBasis& basis,
    Real centerOffsetFraction,
    Real periodXUm,
    Real periodYUm,
    const FourierConvergenceOptions& options) {
    validateFourierConvergenceOptions(options);
    TensorFourierMatrices out = tensorFourierMatricesBinaryGrating(
        fillFactor,
        epsRidge,
        epsGroove,
        muRidge,
        muGroove,
        basis,
        centerOffsetFraction);

    if (options.lanczosSmoothing) {
        for (std::size_t row = 0; row < 3; ++row) {
            for (std::size_t col = 0; col < 3; ++col) {
                applyLanczosSmoothing(
                    out.eps[row][col], basis, periodXUm, periodYUm, options);
                applyLanczosSmoothing(
                    out.mu[row][col], basis, periodXUm, periodYUm, options);
            }
        }

        const int coeffCountX = coeffCountForSpan(2 * basis.orderX);
        const int coeffCountY = coeffCountForSpan(2 * basis.orderY);
        const auto smoothedConv = [&](const Tensor3& ridge,
                                      const Tensor3& groove,
                                      Complex (*component)(const Tensor3&)) {
            const auto coeffs = lift1dCoeffsTo2d(
                fourierCoeffsBinaryGrating(
                    fillFactor,
                    component(ridge),
                    component(groove),
                    coeffCountX,
                    centerOffsetFraction),
                coeffCountX,
                coeffCountY);
            Matrix convolution =
                convMatrix2d(coeffs, coeffCountX, coeffCountY, basis);
            applyLanczosSmoothing(
                convolution, basis, periodXUm, periodYUm, options);
            return convolution;
        };
        auto epsConv = [&](Complex (*component)(const Tensor3&)) {
            return smoothedConv(epsRidge, epsGroove, component);
        };
        auto muConv = [&](Complex (*component)(const Tensor3&)) {
            return smoothedConv(muRidge, muGroove, component);
        };
        fillLiEpsQFromConvolution(out, epsConv);
        fillLiMuQFromConvolution(out, muConv);
    }

    out.metadata.formulation = effectiveFourierFormulation(options);
    out.metadata.lanczosSmoothingApplied = options.lanczosSmoothing;
    out.metadata.formulationResolution = options.resolution;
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
    const HarmonicBasis basis = makeHarmonicBasisOrders(
        halfOrder(Nx),
        halfOrder(Ny),
        LatticeTruncation::Parallelogramic);
    return tensorFourierMatricesFromSamples2dImpl(
        epsSamples,
        muSamples,
        sampleCountX,
        sampleCountY,
        checkedGridSize(Nx, Ny, "2D harmonic"),
        basis,
        Nx > 1,
        Ny > 1,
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
        basis.size(),
        basis,
        basis.orderX > 0,
        basis.orderY > 0,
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
        basis.size(),
        basis,
        basis.orderX > 0,
        basis.orderY > 0,
        [&](const std::vector<Complex>& samples) {
            return convMatrix2d(
                coeffBuilder(samples),
                coeffCountX,
                coeffCountY,
                basis);
        });
}

DiagonalOperator makeKxOperator(Real kx0Normalized, Real gxNormalized, int N) {
    const int M = halfOrder(N);
    std::vector<Complex> d(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        const int m = i - M;
        d[static_cast<std::size_t>(i)] = Complex{kx0Normalized + m * gxNormalized, 0.0};
    }
    return DiagonalOperator(std::move(d));
}

DiagonalOperator makeKyOperator(Real ky0Normalized, int N) {
    halfOrder(N);
    std::vector<Complex> d(static_cast<std::size_t>(N), Complex{ky0Normalized, 0.0});
    return DiagonalOperator(std::move(d));
}

DiagonalOperator makeKxOperator2d(
    Real kx0Normalized,
    Real gxNormalized,
    int Nx,
    int Ny) {
    const auto indices = harmonicIndices2d(Nx, Ny);
    std::vector<Complex> d(indices.size());
    for (std::size_t i = 0; i < indices.size(); ++i) {
        d[i] = Complex{kx0Normalized + indices[i].m * gxNormalized, 0.0};
    }
    return DiagonalOperator(std::move(d));
}

DiagonalOperator makeKyOperator2d(
    Real ky0Normalized,
    Real gyNormalized,
    int Nx,
    int Ny) {
    const auto indices = harmonicIndices2d(Nx, Ny);
    std::vector<Complex> d(indices.size());
    for (std::size_t i = 0; i < indices.size(); ++i) {
        d[i] = Complex{ky0Normalized + indices[i].n * gyNormalized, 0.0};
    }
    return DiagonalOperator(std::move(d));
}

DiagonalOperator makeKxOperator(
    Real kx0Normalized,
    Real gxNormalized,
    const HarmonicBasis& basis) {
    std::vector<Complex> d(basis.orders.size());
    for (std::size_t i = 0; i < basis.orders.size(); ++i) {
        d[i] = Complex{kx0Normalized + basis.orders[i].m * gxNormalized, 0.0};
    }
    return DiagonalOperator(std::move(d));
}

DiagonalOperator makeKyOperator(
    Real ky0Normalized,
    Real gyNormalized,
    const HarmonicBasis& basis) {
    std::vector<Complex> d(basis.orders.size());
    for (std::size_t i = 0; i < basis.orders.size(); ++i) {
        d[i] = Complex{ky0Normalized + basis.orders[i].n * gyNormalized, 0.0};
    }
    return DiagonalOperator(std::move(d));
}

Matrix makeKxMatrix(Real kx0Normalized, Real gxNormalized, int N) {
    return makeKxOperator(kx0Normalized, gxNormalized, N).toDense();
}

Matrix makeKyMatrix(Real ky0Normalized, int N) {
    return makeKyOperator(ky0Normalized, N).toDense();
}

Matrix makeKxMatrix2d(Real kx0Normalized, Real gxNormalized, int Nx, int Ny) {
    return makeKxOperator2d(kx0Normalized, gxNormalized, Nx, Ny).toDense();
}

Matrix makeKyMatrix2d(Real ky0Normalized, Real gyNormalized, int Nx, int Ny) {
    return makeKyOperator2d(ky0Normalized, gyNormalized, Nx, Ny).toDense();
}

Matrix makeKxMatrix(
    Real kx0Normalized,
    Real gxNormalized,
    const HarmonicBasis& basis) {
    return makeKxOperator(kx0Normalized, gxNormalized, basis).toDense();
}

Matrix makeKyMatrix(
    Real ky0Normalized,
    Real gyNormalized,
    const HarmonicBasis& basis) {
    return makeKyOperator(ky0Normalized, gyNormalized, basis).toDense();
}

} // namespace rcwa
