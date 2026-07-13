#include "rcwa/pattern.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "rcwa/matrix.hpp"

namespace rcwa {

namespace {

void requirePositiveFinite(Real value, const char* name) {
    if (!(value > Real{0.0}) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be positive and finite");
    }
}

int checkedVertexCount(int count, int multiplier = 1) {
    if (count < 3 || count > 4096) {
        throw std::invalid_argument("polygon approximation vertex count must be in [3, 4096]");
    }
    if (multiplier > 1 && count > 4096 / multiplier) {
        throw std::invalid_argument("polygon approximation has too many vertices");
    }
    return count;
}

Real polygonSignedArea(const std::vector<Vec2>& vertices) {
    Real twiceArea{};
    const std::size_t count = vertices.size();
    for (std::size_t i = 0; i < count; ++i) {
        const Vec2& a = vertices[i];
        const Vec2& b = vertices[(i + 1) % count];
        twiceArea += a.x * b.y - b.x * a.y;
    }
    return Real{0.5} * twiceArea;
}

void validateRegion(const PatternRegion& region) {
    switch (region.shape) {
    case PatternRegionShape::Circle:
        if (!(region.radiusUm >= 0.0) || !std::isfinite(region.radiusUm)) {
            throw std::invalid_argument("pattern circle radius must be finite and non-negative");
        }
        break;
    case PatternRegionShape::Rectangle:
        if (!(region.halfwidthXUm >= 0.0) || !(region.halfwidthYUm >= 0.0) ||
            !std::isfinite(region.halfwidthXUm) || !std::isfinite(region.halfwidthYUm)) {
            throw std::invalid_argument("pattern rectangle halfwidths must be finite and non-negative");
        }
        break;
    case PatternRegionShape::Polygon:
        if (region.vertices.size() < 3) {
            throw std::invalid_argument("pattern polygon must contain at least three vertices");
        }
        for (const auto& vertex : region.vertices) {
            if (!std::isfinite(vertex.x) || !std::isfinite(vertex.y)) {
                throw std::invalid_argument("pattern polygon vertices must be finite");
            }
        }
        {
            Real minX = region.vertices.front().x;
            Real maxX = region.vertices.front().x;
            Real minY = region.vertices.front().y;
            Real maxY = region.vertices.front().y;
            for (const auto& vertex : region.vertices) {
                minX = std::min(minX, vertex.x);
                maxX = std::max(maxX, vertex.x);
                minY = std::min(minY, vertex.y);
                maxY = std::max(maxY, vertex.y);
            }
            const Real area = std::abs(polygonSignedArea(region.vertices));
            const Real areaScale = std::max(
                (maxX - minX) * (maxY - minY),
                std::numeric_limits<Real>::min());
            if (area <= Real{64.0} * std::numeric_limits<Real>::epsilon() * areaScale) {
                throw std::invalid_argument("pattern polygon area must be non-zero");
            }
        }
        break;
    }
}

bool insideCircle(const PatternRegion& region, Real x, Real y) {
    const Real dx = x - region.center.x;
    const Real dy = y - region.center.y;
    return dx * dx + dy * dy <= region.radiusUm * region.radiusUm;
}

bool insideRectangle(const PatternRegion& region, Real x, Real y) {
    const Real theta = -degToRad(region.angleDeg);
    const Real dx = x - region.center.x;
    const Real dy = y - region.center.y;
    const Real xr = dx * std::cos(theta) - dy * std::sin(theta);
    const Real yr = dx * std::sin(theta) + dy * std::cos(theta);
    return std::abs(xr) <= region.halfwidthXUm && std::abs(yr) <= region.halfwidthYUm;
}

bool insidePolygon(const PatternRegion& region, Real x, Real y) {
    bool inside = false;
    const std::size_t count = region.vertices.size();
    if (count < 3) {
        return false;
    }
    for (std::size_t i = 0, j = count - 1; i < count; j = i++) {
        const auto a = region.vertices[i];
        const auto b = region.vertices[j];
        const bool crosses = ((a.y > y) != (b.y > y)) &&
            (x < (b.x - a.x) * (y - a.y) / (b.y - a.y + Real{1e-300}) + a.x);
        if (crosses) {
            inside = !inside;
        }
    }
    return inside;
}

Real besselRatioJ1(Real x) {
    const Real ax = std::abs(x);
    if (ax < Real{1e-5}) {
        const Real x2 = x * x;
        return Real{1.0} - x2 / Real{8.0} + x2 * x2 / Real{192.0} - x2 * x2 * x2 / Real{9216.0};
    }
    return Real{2.0} * std::cyl_bessel_j(Real{1.0}, x) / x;
}

Real sincUnscaled(Real x) {
    const Real ax = std::abs(x);
    if (ax < Real{1e-6}) {
        const Real x2 = x * x;
        return Real{1.0} - x2 / Real{6.0} + x2 * x2 / Real{120.0} -
               x2 * x2 * x2 / Real{5040.0};
    }
    return std::sin(x) / x;
}

Complex diskIndicatorCoefficient(int dm,
                                   int dn,
                                   Real periodXUm,
                                   Real periodYUm,
                                   Real radiusUm,
                                   Real centerXUm,
                                   Real centerYUm) {
    const Real gx = twoPi * static_cast<Real>(dm) / periodXUm;
    const Real gy = twoPi * static_cast<Real>(dn) / periodYUm;
    const Real fill = pi * radiusUm * radiusUm / (periodXUm * periodYUm);
    const Real argument = std::sqrt(gx * gx + gy * gy) * radiusUm;
    const Real ratio = besselRatioJ1(argument);
    const Real phase = -(gx * centerXUm + gy * centerYUm);
    return Complex{fill * ratio * std::cos(phase), fill * ratio * std::sin(phase)};
}

Complex rectangleIndicatorCoefficient(int dm,
                                        int dn,
                                        Real periodXUm,
                                        Real periodYUm,
                                        Real centerXUm,
                                        Real centerYUm,
                                        Real angleDeg,
                                        Real halfwidthXUm,
                                        Real halfwidthYUm) {
    if (halfwidthXUm < Real{0.0} || halfwidthYUm < Real{0.0}) {
        throw std::invalid_argument("rectangle halfwidths must be non-negative");
    }
    const Real gx = twoPi * static_cast<Real>(dm) / periodXUm;
    const Real gy = twoPi * static_cast<Real>(dn) / periodYUm;
    const Real angle = degToRad(angleDeg);
    const Real ca = std::cos(angle);
    const Real sa = std::sin(angle);
    const Real gLocalX = gx * ca + gy * sa;
    const Real gLocalY = -gx * sa + gy * ca;
    const Real fill = Real{4.0} * halfwidthXUm * halfwidthYUm / (periodXUm * periodYUm);
    const Real window =
        sincUnscaled(gLocalX * halfwidthXUm) *
        sincUnscaled(gLocalY * halfwidthYUm);
    const Real phase = -(gx * centerXUm + gy * centerYUm);
    return Complex{fill * window * std::cos(phase), fill * window * std::sin(phase)};
}

Complex polygonIndicatorCoefficient(int dm,
                                      int dn,
                                      Real periodXUm,
                                      Real periodYUm,
                                      const std::vector<Vec2>& vertices) {
    if (vertices.size() < 3) {
        return {};
    }
    const Real cellArea = periodXUm * periodYUm;
    const Real signedArea = polygonSignedArea(vertices);
    if (std::abs(signedArea) <= Real{0.0}) {
        return {};
    }
    if (dm == 0 && dn == 0) {
        return {std::abs(signedArea) / cellArea, Real{0.0}};
    }

    const Real gx = twoPi * static_cast<Real>(dm) / periodXUm;
    const Real gy = twoPi * static_cast<Real>(dn) / periodYUm;
    const Real g2 = gx * gx + gy * gy;
    const bool reverse = signedArea < Real{0.0};
    const std::size_t count = vertices.size();
    const auto vertexAt = [&](std::size_t i) -> const Vec2& {
        return reverse ? vertices[count - 1 - i] : vertices[i];
    };

    Complex boundarySum{};
    for (std::size_t i = 0; i < count; ++i) {
        const Vec2& a = vertexAt(i);
        const Vec2& b = vertexAt((i + 1) % count);
        const Real dx = b.x - a.x;
        const Real dy = b.y - a.y;
        const Real phase0 = gx * a.x + gy * a.y;
        const Real phaseDelta = gx * dx + gy * dy;
        const Real phase = -(phase0 + Real{0.5} * phaseDelta);
        const Complex edgeAverage{
            std::cos(phase) * sincUnscaled(Real{0.5} * phaseDelta),
            std::sin(phase) * sincUnscaled(Real{0.5} * phaseDelta)};
        boundarySum += (gx * dy - gy * dx) * edgeAverage;
    }
    return (iu * boundarySum) / Complex{g2 * cellArea, Real{0.0}};
}

Complex regionIndicatorCoefficient(int dm,
                                     int dn,
                                     Real periodXUm,
                                     Real periodYUm,
                                     const PatternRegion& region) {
    switch (region.shape) {
    case PatternRegionShape::Circle:
        return diskIndicatorCoefficient(
            dm,
            dn,
            periodXUm,
            periodYUm,
            region.radiusUm,
            region.center.x,
            region.center.y);
    case PatternRegionShape::Rectangle:
        return rectangleIndicatorCoefficient(
            dm,
            dn,
            periodXUm,
            periodYUm,
            region.center.x,
            region.center.y,
            region.angleDeg,
            region.halfwidthXUm,
            region.halfwidthYUm);
    case PatternRegionShape::Polygon:
        return polygonIndicatorCoefficient(
            dm,
            dn,
            periodXUm,
            periodYUm,
            region.vertices);
    }
    return {};
}

Real cross(Vec2 a, Vec2 b, Vec2 c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

bool segmentsHaveProperIntersection(Vec2 a, Vec2 b, Vec2 c, Vec2 d) {
    const Real scale = std::max({
        Real{1.0},
        std::abs(a.x), std::abs(a.y),
        std::abs(b.x), std::abs(b.y),
        std::abs(c.x), std::abs(c.y),
        std::abs(d.x), std::abs(d.y)});
    const Real tol = Real{256.0} * std::numeric_limits<Real>::epsilon() * scale * scale;
    const Real o1 = cross(a, b, c);
    const Real o2 = cross(a, b, d);
    const Real o3 = cross(c, d, a);
    const Real o4 = cross(c, d, b);
    return ((o1 > tol && o2 < -tol) || (o1 < -tol && o2 > tol)) &&
           ((o3 > tol && o4 < -tol) || (o3 < -tol && o4 > tol));
}

bool polygonHasProperSelfIntersection(const std::vector<Vec2>& vertices) {
    const std::size_t count = vertices.size();
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t iNext = (i + 1) % count;
        for (std::size_t j = i + 1; j < count; ++j) {
            const std::size_t jNext = (j + 1) % count;
            if (i == j || iNext == j || jNext == i) {
                continue;
            }
            if (segmentsHaveProperIntersection(
                    vertices[i],
                    vertices[iNext],
                    vertices[j],
                    vertices[jNext])) {
                return true;
            }
        }
    }
    return false;
}

bool pointIsOnSegment(Vec2 a, Vec2 b, Vec2 p) {
    const Real scale = std::max({
        Real{1.0},
        std::abs(a.x), std::abs(a.y),
        std::abs(b.x), std::abs(b.y),
        std::abs(p.x), std::abs(p.y)});
    const Real tol = Real{256.0} * std::numeric_limits<Real>::epsilon() * scale * scale;
    if (std::abs(cross(a, b, p)) > tol) {
        return false;
    }
    return p.x >= std::min(a.x, b.x) - tol && p.x <= std::max(a.x, b.x) + tol &&
           p.y >= std::min(a.y, b.y) - tol && p.y <= std::max(a.y, b.y) + tol;
}

bool pointInsideOrOnPolygon(const std::vector<Vec2>& vertices, Vec2 point) {
    const std::size_t count = vertices.size();
    bool inside = false;
    for (std::size_t i = 0, j = count - 1; i < count; j = i++) {
        const Vec2& a = vertices[i];
        const Vec2& b = vertices[j];
        if (pointIsOnSegment(a, b, point)) {
            return true;
        }
        const bool crosses = ((a.y > point.y) != (b.y > point.y)) &&
            (point.x < (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x);
        if (crosses) {
            inside = !inside;
        }
    }
    return inside;
}

bool polygonsTouchOrOverlap(const std::vector<Vec2>& a, const std::vector<Vec2>& b) {
    for (std::size_t ia = 0; ia < a.size(); ++ia) {
        const Vec2& a0 = a[ia];
        const Vec2& a1 = a[(ia + 1) % a.size()];
        for (std::size_t ib = 0; ib < b.size(); ++ib) {
            const Vec2& b0 = b[ib];
            const Vec2& b1 = b[(ib + 1) % b.size()];
            if (segmentsHaveProperIntersection(a0, a1, b0, b1) ||
                pointIsOnSegment(a0, a1, b0) ||
                pointIsOnSegment(a0, a1, b1) ||
                pointIsOnSegment(b0, b1, a0) ||
                pointIsOnSegment(b0, b1, a1)) {
                return true;
            }
        }
    }
    for (const Vec2& vertex : a) {
        if (pointInsideOrOnPolygon(b, vertex)) {
            return true;
        }
    }
    for (const Vec2& vertex : b) {
        if (pointInsideOrOnPolygon(a, vertex)) {
            return true;
        }
    }
    return false;
}

std::size_t localCoeffIndex2d(int p, int q, int coeffCountX, int coeffCountY) {
    const int spanX = (coeffCountX - 1) / 2;
    const int spanY = (coeffCountY - 1) / 2;
    return static_cast<std::size_t>((q + spanY) * coeffCountX + (p + spanX));
}

Matrix scalarIdentityMatrix(Complex value, std::size_t n) {
    Matrix out(n, n);
    auto& data = out.data();
    for (std::size_t i = 0; i < n; ++i) {
        data[i * n + i] = value;
    }
    return out;
}

bool complexClose(Complex a, Complex b, Real tol = Real{1e-12}) {
    const Real scale = std::max({Real{1.0}, std::abs(a), std::abs(b)});
    return std::abs(a - b) <= tol * scale;
}

std::uint64_t hashMix(std::uint64_t seed, std::uint64_t value) {
    seed ^= value + std::uint64_t{0x9e3779b97f4a7c15} + (seed << 6) + (seed >> 2);
    return seed;
}

std::uint64_t hashReal(Real value) {
    std::uint64_t bits{};
    std::memcpy(&bits, &value, std::min(sizeof(bits), sizeof(value)));
    return bits;
}

std::uint64_t hashInt(std::uint64_t seed, std::uint64_t value) {
    return hashMix(seed, value);
}

std::uint64_t hashRealValue(std::uint64_t seed, Real value) {
    return hashMix(seed, hashReal(value));
}

std::uint64_t patternGeometryFingerprint(const PatternedLayer2D& layer,
                                           int sampleCountX,
                                           int sampleCountY,
                                           int coeffCountX,
                                           int coeffCountY) {
    std::uint64_t seed = std::uint64_t{1469598103934665603};
    seed = hashInt(seed, static_cast<std::uint64_t>(sampleCountX));
    seed = hashInt(seed, static_cast<std::uint64_t>(sampleCountY));
    seed = hashInt(seed, static_cast<std::uint64_t>(coeffCountX));
    seed = hashInt(seed, static_cast<std::uint64_t>(coeffCountY));
    seed = hashRealValue(seed, layer.periodXUm);
    seed = hashRealValue(seed, layer.periodYUm);
    seed = hashInt(seed, static_cast<std::uint64_t>(layer.regions.size()));
    for (const auto& region : layer.regions) {
        seed = hashInt(seed, static_cast<std::uint64_t>(region.shape));
        seed = hashRealValue(seed, region.center.x);
        seed = hashRealValue(seed, region.center.y);
        seed = hashRealValue(seed, region.angleDeg);
        seed = hashRealValue(seed, region.radiusUm);
        seed = hashRealValue(seed, region.halfwidthXUm);
        seed = hashRealValue(seed, region.halfwidthYUm);
        seed = hashInt(seed, static_cast<std::uint64_t>(region.vertices.size()));
        for (const auto& vertex : region.vertices) {
            seed = hashRealValue(seed, vertex.x);
            seed = hashRealValue(seed, vertex.y);
        }
    }
    return seed;
}

int patternedCoeffCountX(const HarmonicBasis& basis) {
    return 4 * basis.orderX + 1;
}

int patternedCoeffCountY(const HarmonicBasis& basis) {
    return 4 * basis.orderY + 1;
}

Complex reciprocalScalarValue(Complex value, const char* context) {
    if (std::abs(value) == Real{0.0}) {
        throw std::runtime_error(std::string(context) + " scalar value is singular");
    }
    return Complex{1.0, 0.0} / value;
}

template <typename CoeffFn>
Matrix scalarConvolutionFromCoefficients(const HarmonicBasis& basis, CoeffFn&& coeffFn) {
    const int coeffCountX = 4 * basis.orderX + 1;
    const int coeffCountY = 4 * basis.orderY + 1;
    const int spanX = (coeffCountX - 1) / 2;
    const int spanY = (coeffCountY - 1) / 2;
    std::vector<Complex> coeffs(
        static_cast<std::size_t>(coeffCountX * coeffCountY),
        Complex{});
    for (int q = -spanY; q <= spanY; ++q) {
        for (int p = -spanX; p <= spanX; ++p) {
            coeffs[localCoeffIndex2d(p, q, coeffCountX, coeffCountY)] =
                coeffFn(p, q);
        }
    }
    return convMatrix2d(coeffs, coeffCountX, coeffCountY, basis);
}

struct ScalarRegionValue {
    const PatternRegion* region{};
    Complex value{};
};

struct ScalarRegionDelta {
    const PatternRegion* region{};
    Complex delta{};
};

struct TensorRegionDelta {
    const PatternRegion* region{};
    Tensor3 epsDelta{};
    Tensor3 muDelta{};
};

Tensor3 tensorDifference(const Tensor3& a, const Tensor3& b) {
    Tensor3 out;
    for (std::size_t i = 0; i < out.v.size(); ++i) {
        out.v[i] = a.v[i] - b.v[i];
    }
    return out;
}

void addTensorInPlace(Tensor3& a, const Tensor3& b) {
    for (std::size_t i = 0; i < a.v.size(); ++i) {
        a.v[i] += b.v[i];
    }
}

Matrix scalarRegionDeltasConvolution(const HarmonicBasis& basis,
                                        Real periodXUm,
                                        Real periodYUm,
                                        const std::vector<ScalarRegionDelta>& terms,
                                        Complex background) {
    const int coeffCountX = 4 * basis.orderX + 1;
    const int coeffCountY = 4 * basis.orderY + 1;
    const int spanX = (coeffCountX - 1) / 2;
    const int spanY = (coeffCountY - 1) / 2;
    std::vector<Complex> coeffs(
        static_cast<std::size_t>(coeffCountX * coeffCountY),
        Complex{});
    for (int q = -spanY; q <= spanY; ++q) {
        for (int p = -spanX; p <= spanX; ++p) {
            Complex value = (p == 0 && q == 0) ? background : Complex{};
            for (const auto& term : terms) {
                value += term.delta * regionIndicatorCoefficient(
                    p,
                    q,
                    periodXUm,
                    periodYUm,
                    *term.region);
            }
            coeffs[localCoeffIndex2d(p, q, coeffCountX, coeffCountY)] = value;
        }
    }
    return convMatrix2d(coeffs, coeffCountX, coeffCountY, basis);
}

Matrix tensorRegionDeltasComponentConvolution(const HarmonicBasis& basis,
                                                  Real periodXUm,
                                                  Real periodYUm,
                                                  const std::vector<TensorRegionDelta>& terms,
                                                  const Tensor3& background,
                                                  std::size_t row,
                                                  std::size_t col,
                                                  bool epsilonComponent) {
    return scalarConvolutionFromCoefficients(basis, [&](int dm, int dn) {
        Complex value = (dm == 0 && dn == 0) ? background(row, col) : Complex{};
        for (const auto& term : terms) {
            const Tensor3& delta = epsilonComponent ? term.epsDelta : term.muDelta;
            value += delta(row, col) * regionIndicatorCoefficient(
                dm,
                dn,
                periodXUm,
                periodYUm,
                *term.region);
        }
        return value;
    });
}

void fillDirectTensorFactorization(TensorFourierMatrices& tensors) {
    tensors.liEpsQ = tensors.eps;
    tensors.liMuQ = tensors.mu;
    tensors.liEpsQZzInverse = inverse(tensors.liEpsQ[2][2]);
    tensors.liMuQZzInverse = inverse(tensors.liMuQ[2][2]);
}

TensorFourierMatrices tensorRegionDeltasTensors(const HarmonicBasis& basis,
                                                   Real periodXUm,
                                                   Real periodYUm,
                                                   const Tensor3& epsBackground,
                                                   const Tensor3& muBackground,
                                                   const std::vector<TensorRegionDelta>& terms) {
    TensorFourierMatrices tensors;
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            tensors.eps[r][c] = tensorRegionDeltasComponentConvolution(
                basis,
                periodXUm,
                periodYUm,
                terms,
                epsBackground,
                r,
                c,
                true);
            tensors.mu[r][c] = tensorRegionDeltasComponentConvolution(
                basis,
                periodXUm,
                periodYUm,
                terms,
                muBackground,
                r,
                c,
                false);
        }
    }
    fillDirectTensorFactorization(tensors);
    return tensors;
}

Matrix scalarRegionsConvolution(const HarmonicBasis& basis,
                                  Real periodXUm,
                                  Real periodYUm,
                                  const std::vector<ScalarRegionValue>& regions,
                                  Complex background) {
    const int coeffCountX = 4 * basis.orderX + 1;
    const int coeffCountY = 4 * basis.orderY + 1;
    const int spanX = (coeffCountX - 1) / 2;
    const int spanY = (coeffCountY - 1) / 2;
    std::vector<Complex> coeffs(
        static_cast<std::size_t>(coeffCountX * coeffCountY),
        Complex{});
    for (int q = -spanY; q <= spanY; ++q) {
        for (int p = -spanX; p <= spanX; ++p) {
            Complex value = (p == 0 && q == 0) ? background : Complex{};
            for (const auto& region : regions) {
                value += (region.value - background) * regionIndicatorCoefficient(
                    p,
                    q,
                    periodXUm,
                    periodYUm,
                    *region.region);
            }
            coeffs[localCoeffIndex2d(p, q, coeffCountX, coeffCountY)] = value;
        }
    }
    return convMatrix2d(coeffs, coeffCountX, coeffCountY, basis);
}

Matrix scalarRegionConvolution(const HarmonicBasis& basis,
                                 Real periodXUm,
                                 Real periodYUm,
                                 const PatternRegion& region,
                                 Complex background,
                                 Complex inclusion) {
    return scalarRegionsConvolution(
        basis,
        periodXUm,
        periodYUm,
        std::vector<ScalarRegionValue>{{&region, inclusion}},
        background);
}

struct AnalyticRectangleTangentProjection {
    Matrix xx;
    Matrix xy;
    Matrix yx;
    Matrix yy;
};

std::optional<AnalyticRectangleTangentProjection>
analyticConcentricSquareTangentProjection(
    const HarmonicBasis& basis,
    Real periodXUm,
    Real periodYUm,
    const std::vector<const PatternRegion*>& rectangles) {
    if (rectangles.empty()) {
        return std::nullopt;
    }

    // Build the minimum-Dirichlet-energy periodic tangent field in a Fourier
    // basis.  As in the S4 NVF construction, each component is constrained
    // only on the edge family to which it is tangential; constraining the
    // zero normal component on the other edge family overdetermines the
    // Dirichlet flow and gives the wrong Fourier projection.  The second
    // component follows by square symmetry.  All edge integrals are analytic.
    const Real cellHalfX = Real{0.5} * periodXUm;
    const Real cellHalfY = Real{0.5} * periodYUm;
    const Real scale = std::max({
        Real{1.0},
        periodXUm,
        periodYUm,
        rectangles.front()->halfwidthXUm,
        rectangles.front()->halfwidthYUm});
    const Real tol = Real{1e-12} * scale;
    if (std::abs(periodXUm - periodYUm) > tol) {
        return std::nullopt;
    }

    std::vector<Real> halfwidths;
    halfwidths.reserve(rectangles.size());
    for (const PatternRegion* rectangle : rectangles) {
        if (rectangle == nullptr ||
            rectangle->shape != PatternRegionShape::Rectangle ||
            std::abs(rectangle->angleDeg) > tol ||
            !(rectangle->halfwidthXUm > Real{0.0}) ||
            !(rectangle->halfwidthYUm > Real{0.0}) ||
            std::abs(rectangle->halfwidthXUm - rectangle->halfwidthYUm) > tol ||
            std::abs(rectangle->center.x) > tol ||
            std::abs(rectangle->center.y) > tol ||
            rectangle->halfwidthXUm > cellHalfX + tol ||
            rectangle->halfwidthYUm > cellHalfY + tol) {
            return std::nullopt;
        }
        halfwidths.push_back(rectangle->halfwidthXUm);
    }
    std::sort(halfwidths.begin(), halfwidths.end());
    for (std::size_t i = 1; i < halfwidths.size(); ++i) {
        if (std::abs(halfwidths[i] - halfwidths[i - 1]) <= tol) {
            return std::nullopt;
        }
    }

    const int retainedOrder = std::max(basis.orderX, basis.orderY);
    // Keep the auxiliary Fourier flow well above the retained material basis;
    // the normalized projector contains sharper corner content than the
    // unnormalized tangent field itself.  Raising this floor from 128 to 192
    // changes the high-Q 97-G square-hole benchmark by less than 6e-5.
    const int flowOrder = std::max(128, 2 * retainedOrder + 8);
    const int flowWidth = 2 * flowOrder + 1;
    const auto flowIndex = [flowOrder, flowWidth](int p, int q) {
        return static_cast<std::size_t>(
            (q + flowOrder) * flowWidth + (p + flowOrder));
    };
    std::vector<Complex> tangentX(
        static_cast<std::size_t>(flowWidth * flowWidth), Complex{});
    std::vector<Complex> tangentY(tangentX.size(), Complex{});
    struct FlowHarmonic {
        int p{};
        int q{};
        Real weight{};
    };
    std::vector<FlowHarmonic> flowHarmonics;
    flowHarmonics.reserve(tangentX.size() - 1);
    for (int q = -flowOrder; q <= flowOrder; ++q) {
        for (int p = -flowOrder; p <= flowOrder; ++p) {
            if (p == 0 && q == 0) {
                continue;
            }
            const Real gx = twoPi * static_cast<Real>(p) / periodXUm;
            const Real gy = twoPi * static_cast<Real>(q) / periodYUm;
            flowHarmonics.push_back({p, q, gx * gx + gy * gy});
        }
    }

    const int boundaryOrder = std::min(10, std::max(5, 2 * retainedOrder));
    const int testsPerEdge = 2 * boundaryOrder + 1;
    const int constraintCount =
        static_cast<int>(2 * halfwidths.size()) * testsPerEdge;
    Matrix constraints(
        static_cast<std::size_t>(constraintCount),
        flowHarmonics.size());
    Matrix rhs(static_cast<std::size_t>(constraintCount), 1);
    for (std::size_t boundary = 0; boundary < halfwidths.size(); ++boundary) {
        const Real a = halfwidths[boundary];
        for (int edge = 0; edge < 2; ++edge) {
            for (int r = -boundaryOrder; r <= boundaryOrder; ++r) {
                const int row =
                    (static_cast<int>(2 * boundary) + edge) * testsPerEdge +
                    r + boundaryOrder;
                if (r == 0) {
                    rhs(static_cast<std::size_t>(row), 0) = Complex{
                        edge == 0 ? -Real{2.0} * a : Real{2.0} * a,
                        0.0};
                }
                for (std::size_t column = 0;
                     column < flowHarmonics.size();
                     ++column) {
                    const auto& harmonic = flowHarmonics[column];
                    const Real gx =
                        twoPi * static_cast<Real>(harmonic.p) / periodXUm;
                    const Real gy =
                        twoPi * static_cast<Real>(harmonic.q) / periodYUm;
                    const Real edgeY = edge == 0 ? a : -a;
                    const Complex phase = std::exp(iu * gy * edgeY);
                    const Real integral = Real{2.0} * a *
                        sincUnscaled(gx * a - static_cast<Real>(r) * pi);
                    constraints(static_cast<std::size_t>(row), column) =
                        phase * integral;
                }
            }
        }
    }

    Matrix gram(
        static_cast<std::size_t>(constraintCount),
        static_cast<std::size_t>(constraintCount));
    for (int row = 0; row < constraintCount; ++row) {
        for (int column = 0; column < constraintCount; ++column) {
            Complex value{};
            for (std::size_t h = 0; h < flowHarmonics.size(); ++h) {
                value += constraints(static_cast<std::size_t>(row), h) *
                    std::conj(constraints(static_cast<std::size_t>(column), h)) /
                    flowHarmonics[h].weight;
            }
            gram(static_cast<std::size_t>(row), static_cast<std::size_t>(column)) =
                value;
        }
    }
    const Matrix multipliers = inverse(gram) * rhs;
    for (std::size_t h = 0; h < flowHarmonics.size(); ++h) {
        Complex coefficient{};
        for (int row = 0; row < constraintCount; ++row) {
            coefficient +=
                std::conj(constraints(static_cast<std::size_t>(row), h)) *
                multipliers(static_cast<std::size_t>(row), 0);
        }
        coefficient /= flowHarmonics[h].weight;
        const auto& harmonic = flowHarmonics[h];
        tangentX[flowIndex(harmonic.p, harmonic.q)] = coefficient;
    }
    for (const auto& harmonic : flowHarmonics) {
        tangentY[flowIndex(harmonic.p, harmonic.q)] =
            -tangentX[flowIndex(harmonic.q, harmonic.p)];
    }

    // Normalize the analytic Fourier-Galerkin tangent field before forming
    // its projection.  The only numerical integration here is piecewise
    // Gauss-Legendre quadrature of that analytic field; material indicators
    // and all rectangle edge constraints remain exact Fourier integrals.
    // The normalized projector is needed through twice the retained material
    // order.  A fixed 32-point rule under-integrates that projector once the
    // circular basis grows beyond roughly 600 harmonics and makes the
    // high-order sequence non-monotone.  Material indicators remain analytic;
    // this adaptive rule applies only to the auxiliary normalized NVF field.
    const int quadratureOrder = std::max(32, 2 * retainedOrder + 8);
    const auto appendGaussInterval = [quadratureOrder](
                                        Real lo,
                                        Real hi,
                                        std::vector<Real>& nodes,
                                        std::vector<Real>& weights) {
        if (!(hi > lo)) {
            return;
        }
        const Real midpoint = Real{0.5} * (lo + hi);
        const Real halfwidth = Real{0.5} * (hi - lo);
        for (int i = 0; i < quadratureOrder; ++i) {
            Real z = std::cos(
                pi * (static_cast<Real>(i) + Real{0.75}) /
                (static_cast<Real>(quadratureOrder) + Real{0.5}));
            Real derivative{};
            for (int iteration = 0; iteration < 32; ++iteration) {
                Real p0 = Real{1.0};
                Real p1 = z;
                for (int degree = 2; degree <= quadratureOrder; ++degree) {
                    const Real p2 =
                        ((Real{2.0} * degree - Real{1.0}) * z * p1 -
                         (degree - 1) * p0) /
                        degree;
                    p0 = p1;
                    p1 = p2;
                }
                derivative = quadratureOrder * (z * p1 - p0) /
                    (z * z - Real{1.0});
                const Real next = z - p1 / derivative;
                if (std::abs(next - z) <= Real{4.0} *
                        std::numeric_limits<Real>::epsilon()) {
                    z = next;
                    break;
                }
                z = next;
            }
            Real p0 = Real{1.0};
            Real p1 = z;
            for (int degree = 2; degree <= quadratureOrder; ++degree) {
                const Real p2 =
                    ((Real{2.0} * degree - Real{1.0}) * z * p1 -
                     (degree - 1) * p0) /
                    degree;
                p0 = p1;
                p1 = p2;
            }
            derivative = quadratureOrder * (z * p1 - p0) /
                (z * z - Real{1.0});
            nodes.push_back(midpoint + halfwidth * z);
            weights.push_back(
                halfwidth * Real{2.0} /
                ((Real{1.0} - z * z) * derivative * derivative));
        }
    };
    const auto makeQuadrature = [&](Real period) {
        std::pair<std::vector<Real>, std::vector<Real>> rule;
        std::vector<Real> cuts{
            -Real{0.5} * period,
            Real{0.0},
            Real{0.5} * period};
        cuts.reserve(2 * halfwidths.size() + 3);
        for (const Real a : halfwidths) {
            cuts.push_back(-a);
            cuts.push_back(a);
        }
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(
            std::unique(cuts.begin(), cuts.end(), [&](Real lhs, Real rightValue) {
                return std::abs(lhs - rightValue) <= tol;
            }),
            cuts.end());
        for (std::size_t interval = 0; interval + 1 < cuts.size(); ++interval) {
            appendGaussInterval(
                cuts[interval],
                cuts[interval + 1],
                rule.first,
                rule.second);
        }
        return rule;
    };
    const auto [xNodes, xWeights] = makeQuadrature(periodXUm);
    const auto [yNodes, yWeights] = makeQuadrature(periodYUm);
    const std::size_t nx = xNodes.size();
    const std::size_t ny = yNodes.size();

    std::vector<Complex> expX(
        static_cast<std::size_t>(flowWidth) * nx);
    std::vector<Complex> expY(
        static_cast<std::size_t>(flowWidth) * ny);
    for (int p = -flowOrder; p <= flowOrder; ++p) {
        for (std::size_t ix = 0; ix < nx; ++ix) {
            expX[static_cast<std::size_t>(p + flowOrder) * nx + ix] =
                std::exp(iu * twoPi * static_cast<Real>(p) * xNodes[ix] /
                         periodXUm);
        }
    }
    for (int q = -flowOrder; q <= flowOrder; ++q) {
        for (std::size_t iy = 0; iy < ny; ++iy) {
            expY[static_cast<std::size_t>(q + flowOrder) * ny + iy] =
                std::exp(iu * twoPi * static_cast<Real>(q) * yNodes[iy] /
                         periodYUm);
        }
    }

    const auto evaluateField = [&](const std::vector<Complex>& coefficients) {
        std::vector<Complex> xTransform(
            static_cast<std::size_t>(flowWidth) * nx,
            Complex{});
        for (int q = -flowOrder; q <= flowOrder; ++q) {
            for (std::size_t ix = 0; ix < nx; ++ix) {
                Complex value{};
                for (int p = -flowOrder; p <= flowOrder; ++p) {
                    value += coefficients[flowIndex(p, q)] *
                        expX[static_cast<std::size_t>(p + flowOrder) * nx + ix];
                }
                xTransform[static_cast<std::size_t>(q + flowOrder) * nx + ix] =
                    value;
            }
        }
        std::vector<Real> values(nx * ny);
        for (std::size_t iy = 0; iy < ny; ++iy) {
            for (std::size_t ix = 0; ix < nx; ++ix) {
                Complex value{};
                for (int q = -flowOrder; q <= flowOrder; ++q) {
                    value +=
                        xTransform[static_cast<std::size_t>(q + flowOrder) * nx + ix] *
                        expY[static_cast<std::size_t>(q + flowOrder) * ny + iy];
                }
                values[iy * nx + ix] = value.real();
            }
        }
        return values;
    };
    const std::vector<Real> tangentXValues = evaluateField(tangentX);
    const std::vector<Real> tangentYValues = evaluateField(tangentY);
    std::vector<Real> projectionXx(nx * ny);
    std::vector<Real> projectionXy(nx * ny);
    for (std::size_t iy = 0; iy < ny; ++iy) {
        for (std::size_t ix = 0; ix < nx; ++ix) {
            const std::size_t index = iy * nx + ix;
            const Real tx = tangentXValues[index];
            const Real ty = tangentYValues[index];
            const Real normSquared = tx * tx + ty * ty;
            if (normSquared > Real{1e-28}) {
                projectionXx[index] = tx * tx / normSquared;
                projectionXy[index] = tx * ty / normSquared;
            } else if (std::abs(yNodes[iy]) >= std::abs(xNodes[ix])) {
                projectionXx[index] = Real{1.0};
            }
        }
    }

    const int coefficientOrderX = 2 * basis.orderX;
    const int coefficientOrderY = 2 * basis.orderY;
    const int coefficientWidth = 2 * coefficientOrderX + 1;
    const auto coefficientIndex = [&](int dm, int dn) {
        return static_cast<std::size_t>(
            (dn + coefficientOrderY) * coefficientWidth +
            dm + coefficientOrderX);
    };
    const std::size_t coefficientCount =
        static_cast<std::size_t>(coefficientWidth) *
        static_cast<std::size_t>(2 * coefficientOrderY + 1);
    std::vector<Complex> coefficientsXx(coefficientCount);
    std::vector<Complex> coefficientsXy(coefficientCount);
    const Real inverseArea = Real{1.0} / (periodXUm * periodYUm);
    for (int dn = -coefficientOrderY; dn <= coefficientOrderY; ++dn) {
        for (int dm = -coefficientOrderX; dm <= coefficientOrderX; ++dm) {
            Complex xx{};
            Complex xy{};
            for (std::size_t iy = 0; iy < ny; ++iy) {
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    const Complex phase = std::exp(
                        -iu * twoPi *
                        (static_cast<Real>(dm) * xNodes[ix] / periodXUm +
                         static_cast<Real>(dn) * yNodes[iy] / periodYUm));
                    const Real weight = xWeights[ix] * yWeights[iy] * inverseArea;
                    const std::size_t index = iy * nx + ix;
                    xx += weight * projectionXx[index] * phase;
                    xy += weight * projectionXy[index] * phase;
                }
            }
            const std::size_t index = coefficientIndex(dm, dn);
            coefficientsXx[index] = xx;
            coefficientsXy[index] = xy;
        }
    }
    const Matrix normalizedTangentXx = scalarConvolutionFromCoefficients(
        basis,
        [&](int dm, int dn) { return coefficientsXx[coefficientIndex(dm, dn)]; });
    const Matrix normalizedTangentXy = scalarConvolutionFromCoefficients(
        basis,
        [&](int dm, int dn) { return coefficientsXy[coefficientIndex(dm, dn)]; });
    const Matrix normalizedTangentYy =
        Matrix::identity(basis.size()) - normalizedTangentXx;
    return AnalyticRectangleTangentProjection{
        normalizedTangentXx,
        normalizedTangentXy,
        normalizedTangentXy,
        normalizedTangentYy,
    };
}

struct AnalyticTangentSamples {
    std::vector<Real> x;
    std::vector<Real> y;
    int sampleCountX{};
    int sampleCountY{};
};

std::optional<AnalyticTangentSamples> discreteCircleTangentSamples(
    Real periodXUm,
    Real periodYUm,
    const std::vector<const PatternRegion*>& circles,
    int sampleCountX,
    int sampleCountY) {
    if (circles.empty() || sampleCountX <= 0 || sampleCountY <= 0) {
        return std::nullopt;
    }
    const Real scale = std::max({Real{1.0}, periodXUm, periodYUm});
    const Real geometryTol = Real{1e-12} * scale;
    for (const PatternRegion* circle : circles) {
        if (circle == nullptr || circle->shape != PatternRegionShape::Circle ||
            !(circle->radiusUm > Real{0.0})) {
            return std::nullopt;
        }
    }

    const std::size_t sampleTotal = static_cast<std::size_t>(sampleCountX) *
        static_cast<std::size_t>(sampleCountY);
    std::vector<Real> maskX(sampleTotal);
    std::vector<Real> maskY(sampleTotal);
    std::vector<Real> rhsX(sampleTotal);
    std::vector<Real> rhsY(sampleTotal);
    const Real dx = periodXUm / sampleCountX;
    const Real dy = periodYUm / sampleCountY;
    const auto index = [sampleCountX](int x, int y) {
        return static_cast<std::size_t>(y * sampleCountX + x);
    };
    const auto accumulateVertical = [&](Real x,
                                        Real y0,
                                        const PatternRegion& circle,
                                        Real centerX,
                                        Real centerY,
                                        Real* value,
                                        int* crossings) {
        const Real relativeX = x - centerX;
        const Real discriminant =
            circle.radiusUm * circle.radiusUm - relativeX * relativeX;
        if (discriminant < -geometryTol) {
            return;
        }
        const Real root = std::sqrt(std::max(Real{0.0}, discriminant));
        for (const Real relativeY : {root, -root}) {
            const Real intersectionY = centerY + relativeY;
            if (intersectionY >= y0 - geometryTol &&
                intersectionY <= y0 + dy + geometryTol) {
                *value += -dy * relativeY / circle.radiusUm;
                ++*crossings;
            }
            if (root <= geometryTol) {
                break;
            }
        }
    };
    const auto accumulateHorizontal = [&](Real x0,
                                          Real y,
                                          const PatternRegion& circle,
                                          Real centerX,
                                          Real centerY,
                                          Real* value,
                                          int* crossings) {
        const Real relativeY = y - centerY;
        const Real discriminant =
            circle.radiusUm * circle.radiusUm - relativeY * relativeY;
        if (discriminant < -geometryTol) {
            return;
        }
        const Real root = std::sqrt(std::max(Real{0.0}, discriminant));
        for (const Real relativeX : {root, -root}) {
            const Real intersectionX = centerX + relativeX;
            if (intersectionX >= x0 - geometryTol &&
                intersectionX <= x0 + dx + geometryTol) {
                *value += dx * relativeX / circle.radiusUm;
                ++*crossings;
            }
            if (root <= geometryTol) {
                break;
            }
        }
    };
    for (int y = 0; y < sampleCountY; ++y) {
        for (int x = 0; x < sampleCountX; ++x) {
            const Real verticalX =
                (static_cast<Real>(x) + Real{0.5}) * dx -
                Real{0.5} * periodXUm;
            const Real verticalY0 =
                (static_cast<Real>(y) - Real{0.5}) * dy -
                Real{0.5} * periodYUm;
            const Real horizontalX0 =
                (static_cast<Real>(x) - Real{0.5}) * dx -
                Real{0.5} * periodXUm;
            const Real horizontalY =
                (static_cast<Real>(y) + Real{0.5}) * dy -
                Real{0.5} * periodYUm;
            Real valueX{};
            Real valueY{};
            int crossingsX{};
            int crossingsY{};
            for (const PatternRegion* circle : circles) {
                for (int imageY = -1; imageY <= 1; ++imageY) {
                    for (int imageX = -1; imageX <= 1; ++imageX) {
                        const Real centerX = circle->center.x +
                            static_cast<Real>(imageX) * periodXUm;
                        const Real centerY = circle->center.y +
                            static_cast<Real>(imageY) * periodYUm;
                        accumulateVertical(
                            verticalX,
                            verticalY0,
                            *circle,
                            centerX,
                            centerY,
                            &valueX,
                            &crossingsX);
                        accumulateHorizontal(
                            horizontalX0,
                            horizontalY,
                            *circle,
                            centerX,
                            centerY,
                            &valueY,
                            &crossingsY);
                    }
                }
            }
            const std::size_t sample = index(x, y);
            if (crossingsX > 0) {
                maskX[sample] = Real{1.0};
                rhsX[sample] = valueX;
            }
            if (crossingsY > 0) {
                maskY[sample] = Real{1.0};
                rhsY[sample] = valueY;
            }
        }
    }

    const auto solveComponent = [&](const std::vector<Real>& mask,
                                    const std::vector<Real>& rhs,
                                    Real neighborWeightX,
                                    Real neighborWeightY) {
        const Real diagonalBase =
            Real{2.0} * (neighborWeightX + neighborWeightY);
        const Real damping = Real{1e-8};
        const auto apply = [&](const std::vector<Real>& input,
                               std::vector<Real>& output) {
            for (int y = 0; y < sampleCountY; ++y) {
                const int previousY = (y + sampleCountY - 1) % sampleCountY;
                const int nextY = (y + 1) % sampleCountY;
                for (int x = 0; x < sampleCountX; ++x) {
                    const int previousX = (x + sampleCountX - 1) % sampleCountX;
                    const int nextX = (x + 1) % sampleCountX;
                    const std::size_t sample = index(x, y);
                    output[sample] =
                        (diagonalBase + damping + mask[sample]) * input[sample] -
                        neighborWeightX *
                            (input[index(previousX, y)] + input[index(nextX, y)]) -
                        neighborWeightY *
                            (input[index(x, previousY)] + input[index(x, nextY)]);
                }
            }
        };
        const auto dotProduct = [](const std::vector<Real>& a,
                                   const std::vector<Real>& b) {
            Real value{};
            for (std::size_t i = 0; i < a.size(); ++i) {
                value += a[i] * b[i];
            }
            return value;
        };

        std::vector<Real> solution = rhs;
        std::vector<Real> residual(sampleTotal);
        std::vector<Real> preconditioned(sampleTotal);
        std::vector<Real> direction(sampleTotal);
        std::vector<Real> product(sampleTotal);
        apply(solution, product);
        for (std::size_t i = 0; i < sampleTotal; ++i) {
            residual[i] = rhs[i] - product[i];
        }
        const Real rhsNorm = std::max(
            std::sqrt(dotProduct(rhs, rhs)),
            Real{1.0});
        const Real tolerance =
            Real{1e-10} * static_cast<Real>(sampleTotal);
        Real previousRho{};
        const std::size_t iterationBudget = checkedProduct(
            sampleTotal,
            std::size_t{2},
            "circle tangent solver iteration");
        const int maxIterations = static_cast<int>(std::min(
            iterationBudget,
            static_cast<std::size_t>(std::numeric_limits<int>::max())));
        for (int iteration = 0; iteration < maxIterations; ++iteration) {
            for (std::size_t i = 0; i < sampleTotal; ++i) {
                preconditioned[i] = residual[i] /
                    (diagonalBase + damping + mask[i]);
            }
            const Real rho = dotProduct(residual, preconditioned);
            if (iteration == 0) {
                direction = preconditioned;
            } else {
                const Real beta = rho / previousRho;
                for (std::size_t i = 0; i < sampleTotal; ++i) {
                    direction[i] = preconditioned[i] + beta * direction[i];
                }
            }
            apply(direction, product);
            const Real denominator = dotProduct(direction, product);
            if (!(std::abs(denominator) > Real{0.0})) {
                break;
            }
            const Real alpha = rho / denominator;
            for (std::size_t i = 0; i < sampleTotal; ++i) {
                solution[i] += alpha * direction[i];
                residual[i] -= alpha * product[i];
            }
            if (std::sqrt(dotProduct(residual, residual)) / rhsNorm <= tolerance) {
                break;
            }
            previousRho = rho;
        }
        return solution;
    };

    const Real sampleCountXReal = static_cast<Real>(sampleCountX);
    const Real sampleCountYReal = static_cast<Real>(sampleCountY);
    const Real xNeighborWeight =
        (sampleCountXReal * sampleCountXReal) /
        (sampleCountYReal * sampleCountYReal);
    const Real yNeighborWeight = Real{1.0} / xNeighborWeight;
    const std::vector<Real> edgeX = solveComponent(
        maskX,
        rhsX,
        xNeighborWeight,
        Real{1.0});
    const std::vector<Real> edgeY = solveComponent(
        maskY,
        rhsY,
        Real{1.0},
        yNeighborWeight);
    std::vector<Real> tangentX(sampleTotal);
    std::vector<Real> tangentY(sampleTotal);
    for (int y = 0; y < sampleCountY; ++y) {
        const int nextY = (y + 1) % sampleCountY;
        for (int x = 0; x < sampleCountX; ++x) {
            const int nextX = (x + 1) % sampleCountX;
            const std::size_t sample = index(x, y);
            tangentX[sample] = Real{0.5} *
                (edgeX[sample] + edgeX[index(x, nextY)]);
            tangentY[sample] = Real{0.5} *
                (edgeY[sample] + edgeY[index(nextX, y)]);
        }
    }
    return AnalyticTangentSamples{
        std::move(tangentX),
        std::move(tangentY),
        sampleCountX,
        sampleCountY,
    };
}

void fillScalarAnalyticPol2dBlocks(
    std::array<std::array<Matrix, 3>, 3>& q,
    Matrix& zzInverse,
    const Matrix& directConv,
    const Matrix& reciprocalConv,
    const Matrix& tangentXx,
    const Matrix& tangentXy,
    const Matrix& tangentYx,
    const Matrix& tangentYy) {
    const std::size_t n = directConv.rows();
    if (directConv.cols() != n || reciprocalConv.rows() != n ||
        reciprocalConv.cols() != n || tangentXx.rows() != n ||
        tangentXx.cols() != n || tangentXy.rows() != n || tangentXy.cols() != n ||
        tangentYx.rows() != n || tangentYx.cols() != n || tangentYy.rows() != n ||
        tangentYy.cols() != n) {
        throw std::invalid_argument(
            "analytic 2D Li factorization blocks must have matching square sizes");
    }

    const Matrix inverseRule = inverse(reciprocalConv);
    const Matrix delta = inverseRule - directConv;
    const Matrix e2Xx = directConv + delta * tangentXx;
    const Matrix e2Xy = delta * tangentXy;
    const Matrix e2Yx = delta * tangentYx;
    const Matrix e2Yy = directConv + delta * tangentYy;
    const Matrix zero(n, n);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            q[r][c] = zero;
        }
    }
    q[0][0] = e2Yy;
    q[0][1] = -e2Yx;
    q[1][0] = -e2Xy;
    q[1][1] = e2Xx;
    q[2][2] = directConv;
    // D_z is eliminated through E_z = epsilon^{-1} D_z.  The corresponding
    // Li product is the convolution matrix [1/epsilon].
    zzInverse = reciprocalConv;

}

void fillIsotropicTensorBlocks(std::array<std::array<Matrix, 3>, 3>& blocks,
                               const Matrix& scalar,
                               std::size_t n);

TensorFourierMatrices scalarAnalyticRectangleTensors(
    const Matrix& epsConv,
    const Matrix& reciprocalEpsConv,
    const Matrix& tangentXx,
    const Matrix& tangentXy,
    const Matrix& tangentYx,
    const Matrix& tangentYy,
    bool hasUniformMu,
    Complex uniformMu,
    const Matrix& muConv,
    const Matrix& reciprocalMuConv) {
    TensorFourierMatrices tensors;
    const std::size_t n = epsConv.rows();
    fillIsotropicTensorBlocks(tensors.eps, epsConv, n);
    fillScalarAnalyticPol2dBlocks(
        tensors.liEpsQ,
        tensors.liEpsQZzInverse,
        epsConv,
        reciprocalEpsConv,
        tangentXx,
        tangentXy,
        tangentYx,
        tangentYy);

    if (hasUniformMu) {
        const Matrix muIdentity = scalarIdentityMatrix(uniformMu, n);
        const Matrix invMuIdentity = scalarIdentityMatrix(
            Complex{1.0, 0.0} / uniformMu,
            n);
        fillIsotropicTensorBlocks(tensors.mu, muIdentity, n);
        fillIsotropicTensorBlocks(tensors.liMuQ, muIdentity, n);
        tensors.liMuQZzInverse = invMuIdentity;
    } else {
        fillIsotropicTensorBlocks(tensors.mu, muConv, n);
        fillScalarAnalyticPol2dBlocks(
            tensors.liMuQ,
            tensors.liMuQZzInverse,
            muConv,
            reciprocalMuConv,
            tangentXx,
            tangentXy,
            tangentYx,
            tangentYy);
    }
    return tensors;
}

bool circleIsInsideAxisAlignedRectangle(const PatternRegion& circle,
                                             const PatternRegion& rectangle) {
    if (rectangle.shape != PatternRegionShape::Rectangle ||
        circle.shape != PatternRegionShape::Circle ||
        std::abs(rectangle.angleDeg) > Real{1e-12}) {
        return false;
    }
    return std::abs(circle.center.x - rectangle.center.x) + circle.radiusUm <=
               rectangle.halfwidthXUm + Real{1e-12} &&
           std::abs(circle.center.y - rectangle.center.y) + circle.radiusUm <=
               rectangle.halfwidthYUm + Real{1e-12};
}

bool circleIsInsideCircle(const PatternRegion& inner,
                             const PatternRegion& outer) {
    if (inner.shape != PatternRegionShape::Circle ||
        outer.shape != PatternRegionShape::Circle) {
        return false;
    }
    const Real dx = inner.center.x - outer.center.x;
    const Real dy = inner.center.y - outer.center.y;
    const Real distance = std::hypot(dx, dy);
    const Real scale = std::max({
        Real{1.0},
        std::abs(inner.center.x),
        std::abs(inner.center.y),
        std::abs(outer.center.x),
        std::abs(outer.center.y),
        inner.radiusUm,
        outer.radiusUm});
    return distance + inner.radiusUm <= outer.radiusUm + Real{1e-12} * scale;
}

bool pointIsInsideRectangleWithTolerance(const PatternRegion& rectangle, Vec2 point) {
    const Real theta = -degToRad(rectangle.angleDeg);
    const Real dx = point.x - rectangle.center.x;
    const Real dy = point.y - rectangle.center.y;
    const Real xr = dx * std::cos(theta) - dy * std::sin(theta);
    const Real yr = dx * std::sin(theta) + dy * std::cos(theta);
    const Real scale = std::max({
        Real{1.0},
        std::abs(rectangle.center.x),
        std::abs(rectangle.center.y),
        rectangle.halfwidthXUm,
        rectangle.halfwidthYUm});
    const Real tol = Real{1e-12} * scale;
    return std::abs(xr) <= rectangle.halfwidthXUm + tol &&
           std::abs(yr) <= rectangle.halfwidthYUm + tol;
}

Vec2 rectangleCorner(const PatternRegion& rectangle, Real sx, Real sy) {
    const Real theta = degToRad(rectangle.angleDeg);
    const Real ca = std::cos(theta);
    const Real sa = std::sin(theta);
    const Real localX = sx * rectangle.halfwidthXUm;
    const Real localY = sy * rectangle.halfwidthYUm;
    return {
        rectangle.center.x + localX * ca - localY * sa,
        rectangle.center.y + localX * sa + localY * ca};
}

std::vector<Vec2> rectangleVertices(const PatternRegion& rectangle) {
    return {
        rectangleCorner(rectangle, Real{-1.0}, Real{-1.0}),
        rectangleCorner(rectangle, Real{1.0}, Real{-1.0}),
        rectangleCorner(rectangle, Real{1.0}, Real{1.0}),
        rectangleCorner(rectangle, Real{-1.0}, Real{1.0}),
    };
}

Real pointSegmentDistance(Vec2 a, Vec2 b, Vec2 p) {
    const Real dx = b.x - a.x;
    const Real dy = b.y - a.y;
    const Real length2 = dx * dx + dy * dy;
    if (length2 <= Real{0.0}) {
        return std::hypot(p.x - a.x, p.y - a.y);
    }
    const Real t = std::clamp(
        ((p.x - a.x) * dx + (p.y - a.y) * dy) / length2,
        Real{0.0},
        Real{1.0});
    return std::hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

std::vector<Vec2> regionBoundaryVertices(const PatternRegion& region) {
    if (region.shape == PatternRegionShape::Rectangle) {
        return rectangleVertices(region);
    }
    if (region.shape == PatternRegionShape::Polygon) {
        return region.vertices;
    }
    return {};
}

bool circleTouchesOrOverlapsPolygon(const PatternRegion& circle,
                                        const std::vector<Vec2>& vertices) {
    const Real scale = std::max({
        Real{1.0},
        std::abs(circle.center.x),
        std::abs(circle.center.y),
        circle.radiusUm});
    const Real tol = Real{1e-12} * scale;
    if (pointInsideOrOnPolygon(vertices, circle.center)) {
        return true;
    }
    for (const Vec2& vertex : vertices) {
        if (std::hypot(vertex.x - circle.center.x, vertex.y - circle.center.y) <=
            circle.radiusUm + tol) {
            return true;
        }
    }
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        if (pointSegmentDistance(
                vertices[i],
                vertices[(i + 1) % vertices.size()],
                circle.center) <= circle.radiusUm + tol) {
            return true;
        }
    }
    return false;
}

bool regionsTouchOrOverlap(const PatternRegion& a, const PatternRegion& b) {
    if (a.shape == PatternRegionShape::Circle && b.shape == PatternRegionShape::Circle) {
        const Real scale = std::max({
            Real{1.0},
            std::abs(a.center.x),
            std::abs(a.center.y),
            std::abs(b.center.x),
            std::abs(b.center.y),
            a.radiusUm,
            b.radiusUm});
        const Real tol = Real{1e-12} * scale;
        return std::hypot(a.center.x - b.center.x, a.center.y - b.center.y) <=
               a.radiusUm + b.radiusUm + tol;
    }
    if (a.shape == PatternRegionShape::Circle) {
        return circleTouchesOrOverlapsPolygon(a, regionBoundaryVertices(b));
    }
    if (b.shape == PatternRegionShape::Circle) {
        return circleTouchesOrOverlapsPolygon(b, regionBoundaryVertices(a));
    }
    return polygonsTouchOrOverlap(regionBoundaryVertices(a), regionBoundaryVertices(b));
}

bool regionFitsPeriodicCell(const PatternRegion& region,
                               Real periodXUm,
                               Real periodYUm) {
    const Real tol = Real{1e-12} * std::max({Real{1.0}, periodXUm, periodYUm});
    const Real xMin = -Real{0.5} * periodXUm;
    const Real xMax = Real{0.5} * periodXUm;
    const Real yMin = -Real{0.5} * periodYUm;
    const Real yMax = Real{0.5} * periodYUm;
    if (region.shape == PatternRegionShape::Circle) {
        return region.center.x - region.radiusUm >= xMin - tol &&
               region.center.x + region.radiusUm <= xMax + tol &&
               region.center.y - region.radiusUm >= yMin - tol &&
               region.center.y + region.radiusUm <= yMax + tol;
    }
    const std::vector<Vec2> vertices = regionBoundaryVertices(region);
    for (const auto& vertex : vertices) {
        if (vertex.x < xMin - tol || vertex.x > xMax + tol ||
            vertex.y < yMin - tol || vertex.y > yMax + tol) {
            return false;
        }
    }
    return true;
}

bool regionIsSimpleForAnalyticUnion(const PatternRegion& region,
                                         Real periodXUm,
                                         Real periodYUm) {
    if (!regionFitsPeriodicCell(region, periodXUm, periodYUm)) {
        return false;
    }
    if (region.shape == PatternRegionShape::Polygon) {
        return !polygonHasProperSelfIntersection(region.vertices);
    }
    return true;
}

bool allRegionsAreSimpleForAnalytic(const PatternedLayer2D& layer) {
    for (const auto& region : layer.regions) {
        if (!regionIsSimpleForAnalyticUnion(
                region,
                layer.periodXUm,
                layer.periodYUm)) {
            return false;
        }
    }
    return true;
}

bool canUseDisjointRegionsAnalytic(const PatternedLayer2D& layer) {
    for (std::size_t i = 0; i < layer.regions.size(); ++i) {
        const PatternRegion& region = layer.regions[i];
        if (!regionIsSimpleForAnalyticUnion(
                region,
                layer.periodXUm,
                layer.periodYUm)) {
            return false;
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (regionsTouchOrOverlap(layer.regions[j], region)) {
                return false;
            }
        }
    }
    return true;
}

bool circleIsInsideRectangle(const PatternRegion& circle, const PatternRegion& rectangle) {
    if (circle.shape != PatternRegionShape::Circle ||
        rectangle.shape != PatternRegionShape::Rectangle) {
        return false;
    }
    const Real theta = -degToRad(rectangle.angleDeg);
    const Real dx = circle.center.x - rectangle.center.x;
    const Real dy = circle.center.y - rectangle.center.y;
    const Real xr = dx * std::cos(theta) - dy * std::sin(theta);
    const Real yr = dx * std::sin(theta) + dy * std::cos(theta);
    const Real scale = std::max({
        Real{1.0},
        std::abs(rectangle.center.x),
        std::abs(rectangle.center.y),
        rectangle.halfwidthXUm,
        rectangle.halfwidthYUm,
        circle.radiusUm});
    const Real tol = Real{1e-12} * scale;
    return std::abs(xr) + circle.radiusUm <= rectangle.halfwidthXUm + tol &&
           std::abs(yr) + circle.radiusUm <= rectangle.halfwidthYUm + tol;
}

bool verticesAreInsideCircle(const std::vector<Vec2>& vertices, const PatternRegion& circle) {
    const Real scale = std::max({
        Real{1.0},
        std::abs(circle.center.x),
        std::abs(circle.center.y),
        circle.radiusUm});
    const Real tol = Real{1e-12} * scale;
    for (const Vec2& vertex : vertices) {
        if (std::hypot(vertex.x - circle.center.x, vertex.y - circle.center.y) >
            circle.radiusUm + tol) {
            return false;
        }
    }
    return true;
}

bool verticesAreInsideRectangle(const std::vector<Vec2>& vertices,
                                   const PatternRegion& rectangle) {
    for (const Vec2& vertex : vertices) {
        if (!pointIsInsideRectangleWithTolerance(rectangle, vertex)) {
            return false;
        }
    }
    return true;
}

bool polygonVerticesAreInsidePolygon(const std::vector<Vec2>& inner,
                                         const std::vector<Vec2>& outer) {
    for (const Vec2& vertex : inner) {
        if (!pointInsideOrOnPolygon(outer, vertex)) {
            return false;
        }
    }
    for (std::size_t i = 0; i < inner.size(); ++i) {
        const Vec2& a0 = inner[i];
        const Vec2& a1 = inner[(i + 1) % inner.size()];
        for (std::size_t j = 0; j < outer.size(); ++j) {
            const Vec2& b0 = outer[j];
            const Vec2& b1 = outer[(j + 1) % outer.size()];
            if (segmentsHaveProperIntersection(a0, a1, b0, b1)) {
                return false;
            }
        }
    }
    return true;
}

bool circleIsInsidePolygon(const PatternRegion& circle,
                              const std::vector<Vec2>& polygonVertices) {
    const Real scale = std::max({
        Real{1.0},
        std::abs(circle.center.x),
        std::abs(circle.center.y),
        circle.radiusUm});
    const Real tol = Real{1e-12} * scale;
    if (!pointInsideOrOnPolygon(polygonVertices, circle.center)) {
        return false;
    }
    for (std::size_t i = 0; i < polygonVertices.size(); ++i) {
        if (pointSegmentDistance(
                polygonVertices[i],
                polygonVertices[(i + 1) % polygonVertices.size()],
                circle.center) < circle.radiusUm - tol) {
            return false;
        }
    }
    return true;
}

bool regionContainsRegion(const PatternRegion& inner, const PatternRegion& outer) {
    if (outer.shape == PatternRegionShape::Circle) {
        if (inner.shape == PatternRegionShape::Circle) {
            return circleIsInsideCircle(inner, outer);
        }
        return verticesAreInsideCircle(regionBoundaryVertices(inner), outer);
    }

    if (outer.shape == PatternRegionShape::Rectangle) {
        if (inner.shape == PatternRegionShape::Circle) {
            return circleIsInsideRectangle(inner, outer);
        }
        return verticesAreInsideRectangle(regionBoundaryVertices(inner), outer);
    }

    const std::vector<Vec2>& outerVertices = outer.vertices;
    if (inner.shape == PatternRegionShape::Circle) {
        return circleIsInsidePolygon(inner, outerVertices);
    }
    return polygonVerticesAreInsidePolygon(regionBoundaryVertices(inner), outerVertices);
}

bool buildTensorLaminarRegionTerms(const PatternedLayer2D& layer,
                                       Real wavelengthUm,
                                       Tensor3* epsBackground,
                                       Tensor3* muBackground,
                                       std::vector<TensorRegionDelta>* terms) {
    const auto [backgroundEpsTensor, backgroundMuTensor] =
        layer.background.tensors(wavelengthUm);
    *epsBackground = backgroundEpsTensor;
    *muBackground = backgroundMuTensor;
    terms->clear();
    terms->reserve(layer.regions.size());

    for (const auto& region : layer.regions) {
        if (!regionIsSimpleForAnalyticUnion(
                region,
                layer.periodXUm,
                layer.periodYUm)) {
            return false;
        }

        const auto [epsRegion, muRegion] = region.material.tensors(wavelengthUm);
        Tensor3 epsBase = *epsBackground;
        Tensor3 muBase = *muBackground;
        std::vector<TensorRegionDelta> nextTerms;
        nextTerms.reserve(terms->size() + 1);

        for (const auto& term : *terms) {
            const PatternRegion& existing = *term.region;
            if (!regionsTouchOrOverlap(existing, region)) {
                nextTerms.push_back(term);
                continue;
            }
            if (regionContainsRegion(existing, region)) {
                continue;
            }
            if (regionContainsRegion(region, existing)) {
                addTensorInPlace(epsBase, term.epsDelta);
                addTensorInPlace(muBase, term.muDelta);
                nextTerms.push_back(term);
                continue;
            }
            return false;
        }

        nextTerms.push_back({
            &region,
            tensorDifference(epsRegion, epsBase),
            tensorDifference(muRegion, muBase),
        });
        *terms = std::move(nextTerms);
    }

    return true;
}

// Scalar patterned layers use the dedicated analytic scalar path below.  The
// generic tensor-region builder is intentionally reserved for cases where at
// least one material has a genuinely anisotropic/non-scalar tensor; otherwise
// it would return first and bypass the 2-D Li factorization.
bool patternedLayerHasTensorBoundary(const PatternedLayer2D& layer,
                                      Real wavelengthUm) {
    const auto [backgroundEps, backgroundMu] =
        layer.background.tensors(wavelengthUm);
    if (!tensorIsScalar(backgroundEps) || !tensorIsScalar(backgroundMu)) {
        return true;
    }
    for (const auto& region : layer.regions) {
        const auto [eps, mu] = region.material.tensors(wavelengthUm);
        if (!tensorIsScalar(eps) || !tensorIsScalar(mu)) {
            return true;
        }
    }
    return false;
}

std::vector<ScalarRegionValue> reciprocalRegionValues(
    const std::vector<ScalarRegionValue>& regions,
    const char* context) {
    std::vector<ScalarRegionValue> out;
    out.reserve(regions.size());
    for (const auto& region : regions) {
        out.push_back({region.region, reciprocalScalarValue(region.value, context)});
    }
    return out;
}

enum class ScalarMaterialQuantity {
    Epsilon,
    Mu,
};

bool scalarMaterialQuantityValue(const Material& material,
                                    Real wavelengthUm,
                                    ScalarMaterialQuantity quantity,
                                    Complex* value) {
    const auto [eps, mu] = material.tensors(wavelengthUm);
    if (quantity == ScalarMaterialQuantity::Epsilon) {
        return tensorIsScalar(eps, value);
    }
    return tensorIsScalar(mu, value);
}

bool scalarMaterialReciprocalQuantityValue(const Material& material,
                                               Real wavelengthUm,
                                               ScalarMaterialQuantity quantity,
                                               Complex* value) {
    Complex raw{};
    if (!scalarMaterialQuantityValue(material, wavelengthUm, quantity, &raw)) {
        return false;
    }
    *value = reciprocalScalarValue(
        raw,
        quantity == ScalarMaterialQuantity::Epsilon ? "epsilon" : "mu");
    return true;
}

template <typename ValueFn>
bool buildScalarLaminarValueTerms(const PatternedLayer2D& layer,
                                      Real wavelengthUm,
                                      ValueFn&& valueFn,
                                      Complex* background,
                                      std::vector<ScalarRegionDelta>* terms) {
    if (!valueFn(layer.background, wavelengthUm, background)) {
        return false;
    }

    terms->clear();
    terms->reserve(layer.regions.size());

    for (const auto& region : layer.regions) {
        if (!regionIsSimpleForAnalyticUnion(
                region,
                layer.periodXUm,
                layer.periodYUm)) {
            return false;
        }

        Complex regionValue{};
        if (!valueFn(region.material, wavelengthUm, &regionValue)) {
            return false;
        }

        Complex base = *background;
        std::vector<ScalarRegionDelta> nextTerms;
        nextTerms.reserve(terms->size() + 1);

        for (const auto& term : *terms) {
            const PatternRegion& existing = *term.region;
            if (!regionsTouchOrOverlap(existing, region)) {
                nextTerms.push_back(term);
                continue;
            }
            if (regionContainsRegion(existing, region)) {
                continue;
            }
            if (regionContainsRegion(region, existing)) {
                base += term.delta;
                nextTerms.push_back(term);
                continue;
            }
            return false;
        }

        nextTerms.push_back({&region, regionValue - base});
        *terms = std::move(nextTerms);
    }

    return true;
}

bool buildScalarLaminarRegionTerms(const PatternedLayer2D& layer,
                                       Real wavelengthUm,
                                       Complex* epsBackground,
                                       Complex* muBackground,
                                       std::vector<ScalarRegionDelta>* epsTerms,
                                       std::vector<ScalarRegionDelta>* muTerms) {
    const auto [backgroundEpsTensor, backgroundMuTensor] =
        layer.background.tensors(wavelengthUm);
    if (!tensorIsScalar(backgroundEpsTensor, epsBackground) ||
        !tensorIsScalar(backgroundMuTensor, muBackground)) {
        return false;
    }

    epsTerms->clear();
    muTerms->clear();
    epsTerms->reserve(layer.regions.size());
    muTerms->reserve(layer.regions.size());

    for (const auto& region : layer.regions) {
        if (!regionIsSimpleForAnalyticUnion(
                region,
                layer.periodXUm,
                layer.periodYUm)) {
            return false;
        }

        Complex epsRegion{};
        Complex muRegion{};
        const auto [epsTensor, muTensor] = region.material.tensors(wavelengthUm);
        if (!tensorIsScalar(epsTensor, &epsRegion) ||
            !tensorIsScalar(muTensor, &muRegion)) {
            return false;
        }

        Complex epsBase = *epsBackground;
        Complex muBase = *muBackground;
        std::vector<ScalarRegionDelta> nextEpsTerms;
        std::vector<ScalarRegionDelta> nextMuTerms;
        nextEpsTerms.reserve(epsTerms->size() + 1);
        nextMuTerms.reserve(muTerms->size() + 1);

        for (std::size_t i = 0; i < epsTerms->size(); ++i) {
            const PatternRegion& existing = *(*epsTerms)[i].region;
            if (!regionsTouchOrOverlap(existing, region)) {
                nextEpsTerms.push_back((*epsTerms)[i]);
                nextMuTerms.push_back((*muTerms)[i]);
                continue;
            }
            if (regionContainsRegion(existing, region)) {
                continue;
            }
            if (regionContainsRegion(region, existing)) {
                epsBase += (*epsTerms)[i].delta;
                muBase += (*muTerms)[i].delta;
                nextEpsTerms.push_back((*epsTerms)[i]);
                nextMuTerms.push_back((*muTerms)[i]);
                continue;
            }
            return false;
        }

        nextEpsTerms.push_back({&region, epsRegion - epsBase});
        nextMuTerms.push_back({&region, muRegion - muBase});
        *epsTerms = std::move(nextEpsTerms);
        *muTerms = std::move(nextMuTerms);
    }

    return true;
}

bool rectangleIsInsideRectangle(const PatternRegion& inner,
                                   const PatternRegion& outer) {
    if (inner.shape != PatternRegionShape::Rectangle ||
        outer.shape != PatternRegionShape::Rectangle) {
        return false;
    }
    for (const Real sx : {Real{-1.0}, Real{1.0}}) {
        for (const Real sy : {Real{-1.0}, Real{1.0}}) {
            if (!pointIsInsideRectangleWithTolerance(
                    outer,
                    rectangleCorner(inner, sx, sy))) {
                return false;
            }
        }
    }
    return true;
}

Matrix scalarRectangleWithRectangleConvolution(const HarmonicBasis& basis,
                                                   Real periodXUm,
                                                   Real periodYUm,
                                                   const PatternRegion& outerRectangle,
                                                   const PatternRegion& innerRectangle,
                                                   Complex background,
                                                   Complex outerValue,
                                                   Complex innerValue) {
    return scalarConvolutionFromCoefficients(basis, [&](int dm, int dn) {
        Complex value{};
        if (dm == 0 && dn == 0) {
            value = background;
        }
        value += (outerValue - background) * rectangleIndicatorCoefficient(
                dm,
                dn,
                periodXUm,
                periodYUm,
                outerRectangle.center.x,
                outerRectangle.center.y,
                outerRectangle.angleDeg,
                outerRectangle.halfwidthXUm,
                outerRectangle.halfwidthYUm);
        value += (innerValue - outerValue) * rectangleIndicatorCoefficient(
                dm,
                dn,
                periodXUm,
                periodYUm,
                innerRectangle.center.x,
                innerRectangle.center.y,
                innerRectangle.angleDeg,
                innerRectangle.halfwidthXUm,
                innerRectangle.halfwidthYUm);
        return value;
    });
}

bool axisAlignedRectangleIntersection(const PatternRegion& a,
                                         const PatternRegion& b,
                                         PatternRegion* intersection) {
    constexpr Real tol = Real{1e-12};
    if (a.shape != PatternRegionShape::Rectangle ||
        b.shape != PatternRegionShape::Rectangle ||
        std::abs(a.angleDeg) > tol ||
        std::abs(b.angleDeg) > tol) {
        return false;
    }

    const Real left = std::max(
        a.center.x - a.halfwidthXUm,
        b.center.x - b.halfwidthXUm);
    const Real right = std::min(
        a.center.x + a.halfwidthXUm,
        b.center.x + b.halfwidthXUm);
    const Real bottom = std::max(
        a.center.y - a.halfwidthYUm,
        b.center.y - b.halfwidthYUm);
    const Real top = std::min(
        a.center.y + a.halfwidthYUm,
        b.center.y + b.halfwidthYUm);
    if (right <= left + tol || top <= bottom + tol) {
        return false;
    }

    *intersection = PatternRegion::rectangle(
        a.material,
        {Real{0.5} * (left + right), Real{0.5} * (bottom + top)},
        Real{0.0},
        {Real{0.5} * (right - left), Real{0.5} * (top - bottom)});
    return true;
}

Matrix scalarSameValueRectangleUnionConvolution(const HarmonicBasis& basis,
                                                     Real periodXUm,
                                                     Real periodYUm,
                                                     const PatternRegion& first,
                                                     const PatternRegion& second,
                                                     const PatternRegion* intersection,
                                                     Complex background,
                                                     Complex inclusion) {
    return scalarConvolutionFromCoefficients(basis, [&](int dm, int dn) {
        Complex indicator =
            rectangleIndicatorCoefficient(
                    dm,
                    dn,
                    periodXUm,
                    periodYUm,
                    first.center.x,
                    first.center.y,
                    first.angleDeg,
                    first.halfwidthXUm,
                    first.halfwidthYUm) +
            rectangleIndicatorCoefficient(
                    dm,
                    dn,
                    periodXUm,
                    periodYUm,
                    second.center.x,
                    second.center.y,
                    second.angleDeg,
                    second.halfwidthXUm,
                    second.halfwidthYUm);
        if (intersection != nullptr) {
            indicator -= rectangleIndicatorCoefficient(
                    dm,
                    dn,
                    periodXUm,
                    periodYUm,
                    intersection->center.x,
                    intersection->center.y,
                    intersection->angleDeg,
                    intersection->halfwidthXUm,
                    intersection->halfwidthYUm);
        }

        Complex value{};
        if (dm == 0 && dn == 0) {
            value = background;
        }
        value += (inclusion - background) * indicator;
        return value;
    });
}

Matrix scalarSameValueDisjointRectanglesConvolution(
    const HarmonicBasis& basis,
    Real periodXUm,
    Real periodYUm,
    const std::vector<const PatternRegion*>& rectangles,
    Complex background,
    Complex inclusion) {
    return scalarConvolutionFromCoefficients(basis, [&](int dm, int dn) {
        Complex indicator{};
        for (const PatternRegion* rectangle : rectangles) {
            indicator += rectangleIndicatorCoefficient(
                    dm,
                    dn,
                    periodXUm,
                    periodYUm,
                    rectangle->center.x,
                    rectangle->center.y,
                    rectangle->angleDeg,
                    rectangle->halfwidthXUm,
                    rectangle->halfwidthYUm);
        }

        Complex value{};
        if (dm == 0 && dn == 0) {
            value = background;
        }
        value += (inclusion - background) * indicator;
        return value;
    });
}

Matrix scalarCircleWithCircleConvolution(const HarmonicBasis& basis,
                                             Real periodXUm,
                                             Real periodYUm,
                                             const PatternRegion& outerCircle,
                                             const PatternRegion& innerCircle,
                                             Complex background,
                                             Complex outerValue,
                                             Complex innerValue) {
    return scalarConvolutionFromCoefficients(basis, [&](int dm, int dn) {
        Complex value{};
        if (dm == 0 && dn == 0) {
            value = background;
        }
        value += (outerValue - background) * diskIndicatorCoefficient(
                dm,
                dn,
                periodXUm,
                periodYUm,
                outerCircle.radiusUm,
                outerCircle.center.x,
                outerCircle.center.y);
        value += (innerValue - outerValue) * diskIndicatorCoefficient(
                dm,
                dn,
                periodXUm,
                periodYUm,
                innerCircle.radiusUm,
                innerCircle.center.x,
                innerCircle.center.y);
        return value;
    });
}

Matrix scalarRectangleWithCircleConvolution(const HarmonicBasis& basis,
                                                Real periodXUm,
                                                Real periodYUm,
                                                const PatternRegion& rectangle,
                                                const PatternRegion& circle,
                                                Complex background,
                                                Complex rectangleValue,
                                                Complex circleValue) {
    return scalarConvolutionFromCoefficients(basis, [&](int dm, int dn) {
        Complex value{};
        if (dm == 0 && dn == 0) {
            value = background;
        }
        value += (rectangleValue - background) * rectangleIndicatorCoefficient(
                dm,
                dn,
                periodXUm,
                periodYUm,
                rectangle.center.x,
                rectangle.center.y,
                rectangle.angleDeg,
                rectangle.halfwidthXUm,
                rectangle.halfwidthYUm);
        value += (circleValue - rectangleValue) * diskIndicatorCoefficient(
                dm,
                dn,
                periodXUm,
                periodYUm,
                circle.radiusUm,
                circle.center.x,
                circle.center.y);
        return value;
    });
}

void fillIsotropicTensorBlocks(std::array<std::array<Matrix, 3>, 3>& blocks,
                                  const Matrix& scalar,
                                  std::size_t n) {
    const Matrix zero(n, n);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            blocks[r][c] = (r == c) ? scalar : zero;
        }
    }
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
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            q[r][c] = zero;
        }
    }
    q[0][0] = factorizeX ? inverseRule : directConv;
    q[1][1] = factorizeY ? inverseRule : directConv;
    q[2][2] = directConv;
    zzInverse = inverse(directConv);
}

void fillTensorBlocksFromScalarShapes(TensorFourierMatrices& tensors,
                                           const Matrix& epsConv,
                                           const Matrix& invEpsConv,
                                           const Matrix& muConv,
                                           const Matrix& invMuConv,
                                           bool factorizeX,
                                           bool factorizeY) {
    const std::size_t n = epsConv.rows();
    fillIsotropicTensorBlocks(tensors.eps, epsConv, n);
    fillIsotropicTensorBlocks(tensors.mu, muConv, n);
    fillScalarLi2dBlocks(
        tensors.liEpsQ,
        tensors.liEpsQZzInverse,
        epsConv,
        invEpsConv,
        factorizeX,
        factorizeY,
        n);
    fillScalarLi2dBlocks(
        tensors.liMuQ,
        tensors.liMuQZzInverse,
        muConv,
        invMuConv,
        factorizeX,
        factorizeY,
        n);
}

void fillTensorBlocksFromScalarShapesUniformMu(TensorFourierMatrices& tensors,
                                                      const Matrix& epsConv,
                                                      const Matrix& invEpsConv,
                                                      Complex mu,
                                                      bool factorizeX,
                                                      bool factorizeY) {
    if (std::abs(mu) == Real{0.0}) {
        throw std::runtime_error("uniform scalar mu block is singular");
    }
    const std::size_t n = epsConv.rows();
    const Matrix muIdentity = scalarIdentityMatrix(mu, n);
    const Matrix invMuIdentity = scalarIdentityMatrix(Complex{1.0, 0.0} / mu, n);
    fillIsotropicTensorBlocks(tensors.eps, epsConv, n);
    fillIsotropicTensorBlocks(tensors.mu, muIdentity, n);
    fillScalarLi2dBlocks(
        tensors.liEpsQ,
        tensors.liEpsQZzInverse,
        epsConv,
        invEpsConv,
        factorizeX,
        factorizeY,
        n);
    fillIsotropicTensorBlocks(tensors.liMuQ, muIdentity, n);
    tensors.liMuQZzInverse = invMuIdentity;
}

template <typename MuConvFn, typename InvMuConvFn>
TensorFourierMatrices scalarShapeTensors(const Matrix& epsConv,
                                           const Matrix& invEpsConv,
                                           bool hasUniformMu,
                                           Complex uniformMu,
                                           bool factorizeX,
                                           bool factorizeY,
                                           MuConvFn&& muConvFn,
                                           InvMuConvFn&& invMuConvFn) {
    TensorFourierMatrices tensors;
    if (hasUniformMu) {
        fillTensorBlocksFromScalarShapesUniformMu(
            tensors,
            epsConv,
            invEpsConv,
            uniformMu,
            factorizeX,
            factorizeY);
    } else {
        const Matrix muConv = muConvFn();
        const Matrix invMuConv = (factorizeX || factorizeY) ? invMuConvFn() : muConv;
        fillTensorBlocksFromScalarShapes(
            tensors,
            epsConv,
            invEpsConv,
            muConv,
            invMuConv,
            factorizeX,
            factorizeY);
    }
    return tensors;
}

struct Interval1D {
    Real start{};
    Real end{};
};

enum class LamellarAxis {
    X,
    Y,
};

Complex centeredIntervalIndicatorCoefficient(int p,
                                                Real centerUm,
                                                Real widthUm,
                                                Real periodUm) {
    const Real fill = widthUm / periodUm;
    if (p == 0) {
        return {fill, 0.0};
    }
    const Real x = pi * static_cast<Real>(p) * fill;
    const Real amplitude = std::sin(x) / (pi * static_cast<Real>(p));
    const Real phase = -twoPi * static_cast<Real>(p) * centerUm / periodUm;
    return {amplitude * std::cos(phase), amplitude * std::sin(phase)};
}

std::vector<Complex> intervalCoefficients2d(const std::vector<Interval1D>& intervals,
                                              Real periodUm,
                                              int coeffCountX,
                                              int coeffCountY,
                                              Complex background,
                                              Complex inclusion,
                                              LamellarAxis axis) {
    const int span = ((axis == LamellarAxis::X) ? coeffCountX : coeffCountY) / 2;
    std::vector<Complex> coeffs(
        static_cast<std::size_t>(coeffCountX * coeffCountY),
        Complex{});
    for (int h = -span; h <= span; ++h) {
        Complex indicator{};
        for (const auto& interval : intervals) {
            const Real width = interval.end - interval.start;
            const Real center = Real{0.5} * (interval.start + interval.end);
            indicator += centeredIntervalIndicatorCoefficient(
                h, center, width, periodUm);
        }
        Complex value = h == 0 ? background : Complex{};
        value += (inclusion - background) * indicator;
        const int p = axis == LamellarAxis::X ? h : 0;
        const int q = axis == LamellarAxis::Y ? h : 0;
        coeffs[localCoeffIndex2d(p, q, coeffCountX, coeffCountY)] = value;
    }
    return coeffs;
}

bool tryFullHeightBinaryLamellarRectangles(const PatternedLayer2D& layer,
                                                const HarmonicBasis& basis,
                                                Real wavelengthUm,
                                                TensorFourierMatrices* out) {
    if (layer.regions.empty()) {
        return false;
    }

    Complex epsBackground{};
    Complex muBackground{};
    const auto [backgroundEpsTensor, backgroundMuTensor] =
        layer.background.tensors(wavelengthUm);
    if (!tensorIsScalar(backgroundEpsTensor, &epsBackground) ||
        !tensorIsScalar(backgroundMuTensor, &muBackground)) {
        return false;
    }

    constexpr Real tol = Real{1e-12};
    const Real xMin = -Real{0.5} * layer.periodXUm;
    const Real xMax = Real{0.5} * layer.periodXUm;
    const Real fullHeight = Real{0.5} * layer.periodYUm;
    std::vector<Interval1D> intervals;
    Complex epsInclusion{};
    Complex muInclusion{};
    bool hasInclusion = false;

    for (const auto& region : layer.regions) {
        if (region.shape != PatternRegionShape::Rectangle ||
            std::abs(region.angleDeg) > tol ||
            std::abs(region.halfwidthYUm - fullHeight) >
                tol * std::max(Real{1.0}, fullHeight) ||
            region.halfwidthXUm < Real{0.0}) {
            return false;
        }
        const auto [epsTensor, muTensor] = region.material.tensors(wavelengthUm);
        Complex epsRegion{};
        Complex muRegion{};
        if (!tensorIsScalar(epsTensor, &epsRegion) ||
            !tensorIsScalar(muTensor, &muRegion)) {
            return false;
        }
        if (!hasInclusion) {
            epsInclusion = epsRegion;
            muInclusion = muRegion;
            hasInclusion = true;
        } else if (std::abs(epsRegion - epsInclusion) > tol ||
                   std::abs(muRegion - muInclusion) > tol) {
            return false;
        }
        if (region.halfwidthXUm == Real{0.0}) {
            continue;
        }
        Interval1D interval{
            region.center.x - region.halfwidthXUm,
            region.center.x + region.halfwidthXUm,
        };
        if (interval.start < xMin - tol || interval.end > xMax + tol) {
            return false;
        }
        interval.start = std::max(interval.start, xMin);
        interval.end = std::min(interval.end, xMax);
        intervals.push_back(interval);
    }
    if (intervals.empty()) {
        return false;
    }
    std::sort(intervals.begin(), intervals.end(), [](const Interval1D& a, const Interval1D& b) {
        return a.start < b.start;
    });
    for (std::size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].start < intervals[i - 1].end - tol) {
            return false;
        }
    }

    const int coeffCountX = 4 * basis.orderX + 1;
    const int coeffCountY = 4 * basis.orderY + 1;
    const auto epsCoeffs = intervalCoefficients2d(
        intervals,
        layer.periodXUm,
        coeffCountX,
        coeffCountY,
        epsBackground,
        epsInclusion,
        LamellarAxis::X);
    const auto invEpsCoeffs = intervalCoefficients2d(
        intervals,
        layer.periodXUm,
        coeffCountX,
        coeffCountY,
        Complex{1.0, 0.0} / epsBackground,
        Complex{1.0, 0.0} / epsInclusion,
        LamellarAxis::X);

    const Matrix epsConv = convMatrix2d(epsCoeffs, coeffCountX, coeffCountY, basis);
    const Matrix invEpsConv =
        convMatrix2d(invEpsCoeffs, coeffCountX, coeffCountY, basis);

    fillIsotropicTensorBlocks(out->eps, epsConv, basis.size());
    const Matrix zero(basis.size(), basis.size());
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            out->liEpsQ[r][c] = zero;
            out->liMuQ[r][c] = zero;
        }
    }
    out->liEpsQ[0][0] = inverse(invEpsConv);
    out->liEpsQ[1][1] = epsConv;
    out->liEpsQ[2][2] = epsConv;
    out->liEpsQZzInverse = inverse(epsConv);

    if (complexClose(muBackground, muInclusion)) {
        const Matrix muIdentity = scalarIdentityMatrix(muBackground, basis.size());
        const Matrix invMuIdentity =
            scalarIdentityMatrix(Complex{1.0, 0.0} / muBackground, basis.size());
        fillIsotropicTensorBlocks(out->mu, muIdentity, basis.size());
        out->liMuQ[0][0] = muIdentity;
        out->liMuQ[1][1] = muIdentity;
        out->liMuQ[2][2] = muIdentity;
        out->liMuQZzInverse = invMuIdentity;
    } else {
        const auto muCoeffs = intervalCoefficients2d(
            intervals,
            layer.periodXUm,
            coeffCountX,
            coeffCountY,
            muBackground,
            muInclusion,
            LamellarAxis::X);
        const auto invMuCoeffs = intervalCoefficients2d(
            intervals,
            layer.periodXUm,
            coeffCountX,
            coeffCountY,
            Complex{1.0, 0.0} / muBackground,
            Complex{1.0, 0.0} / muInclusion,
            LamellarAxis::X);
        const Matrix muConv = convMatrix2d(muCoeffs, coeffCountX, coeffCountY, basis);
        const Matrix invMuConv =
            convMatrix2d(invMuCoeffs, coeffCountX, coeffCountY, basis);
        fillIsotropicTensorBlocks(out->mu, muConv, basis.size());
        out->liMuQ[0][0] = inverse(invMuConv);
        out->liMuQ[1][1] = muConv;
        out->liMuQ[2][2] = muConv;
        out->liMuQZzInverse = inverse(muConv);
    }
    return true;
}

bool tryFullWidthBinaryLamellarRectangles(const PatternedLayer2D& layer,
                                               const HarmonicBasis& basis,
                                               Real wavelengthUm,
                                               TensorFourierMatrices* out) {
    if (layer.regions.empty()) {
        return false;
    }

    Complex epsBackground{};
    Complex muBackground{};
    const auto [backgroundEpsTensor, backgroundMuTensor] =
        layer.background.tensors(wavelengthUm);
    if (!tensorIsScalar(backgroundEpsTensor, &epsBackground) ||
        !tensorIsScalar(backgroundMuTensor, &muBackground)) {
        return false;
    }

    constexpr Real tol = Real{1e-12};
    const Real yMin = -Real{0.5} * layer.periodYUm;
    const Real yMax = Real{0.5} * layer.periodYUm;
    const Real fullWidth = Real{0.5} * layer.periodXUm;
    std::vector<Interval1D> intervals;
    Complex epsInclusion{};
    Complex muInclusion{};
    bool hasInclusion = false;

    for (const auto& region : layer.regions) {
        if (region.shape != PatternRegionShape::Rectangle ||
            std::abs(region.angleDeg) > tol ||
            std::abs(region.halfwidthXUm - fullWidth) >
                tol * std::max(Real{1.0}, fullWidth) ||
            region.halfwidthYUm < Real{0.0}) {
            return false;
        }
        const auto [epsTensor, muTensor] = region.material.tensors(wavelengthUm);
        Complex epsRegion{};
        Complex muRegion{};
        if (!tensorIsScalar(epsTensor, &epsRegion) ||
            !tensorIsScalar(muTensor, &muRegion)) {
            return false;
        }
        if (!hasInclusion) {
            epsInclusion = epsRegion;
            muInclusion = muRegion;
            hasInclusion = true;
        } else if (std::abs(epsRegion - epsInclusion) > tol ||
                   std::abs(muRegion - muInclusion) > tol) {
            return false;
        }
        if (region.halfwidthYUm == Real{0.0}) {
            continue;
        }
        Interval1D interval{
            region.center.y - region.halfwidthYUm,
            region.center.y + region.halfwidthYUm,
        };
        if (interval.start < yMin - tol || interval.end > yMax + tol) {
            return false;
        }
        interval.start = std::max(interval.start, yMin);
        interval.end = std::min(interval.end, yMax);
        intervals.push_back(interval);
    }
    if (intervals.empty()) {
        return false;
    }
    std::sort(intervals.begin(), intervals.end(), [](const Interval1D& a, const Interval1D& b) {
        return a.start < b.start;
    });
    for (std::size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].start < intervals[i - 1].end - tol) {
            return false;
        }
    }

    const int coeffCountX = 4 * basis.orderX + 1;
    const int coeffCountY = 4 * basis.orderY + 1;
    const auto epsCoeffs = intervalCoefficients2d(
        intervals,
        layer.periodYUm,
        coeffCountX,
        coeffCountY,
        epsBackground,
        epsInclusion,
        LamellarAxis::Y);
    const auto invEpsCoeffs = intervalCoefficients2d(
        intervals,
        layer.periodYUm,
        coeffCountX,
        coeffCountY,
        Complex{1.0, 0.0} / epsBackground,
        Complex{1.0, 0.0} / epsInclusion,
        LamellarAxis::Y);

    const Matrix epsConv = convMatrix2d(epsCoeffs, coeffCountX, coeffCountY, basis);
    const Matrix invEpsConv =
        convMatrix2d(invEpsCoeffs, coeffCountX, coeffCountY, basis);

    fillIsotropicTensorBlocks(out->eps, epsConv, basis.size());
    const Matrix zero(basis.size(), basis.size());
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            out->liEpsQ[r][c] = zero;
            out->liMuQ[r][c] = zero;
        }
    }
    out->liEpsQ[0][0] = epsConv;
    out->liEpsQ[1][1] = inverse(invEpsConv);
    out->liEpsQ[2][2] = epsConv;
    out->liEpsQZzInverse = inverse(epsConv);

    if (complexClose(muBackground, muInclusion)) {
        const Matrix muIdentity = scalarIdentityMatrix(muBackground, basis.size());
        const Matrix invMuIdentity =
            scalarIdentityMatrix(Complex{1.0, 0.0} / muBackground, basis.size());
        fillIsotropicTensorBlocks(out->mu, muIdentity, basis.size());
        out->liMuQ[0][0] = muIdentity;
        out->liMuQ[1][1] = muIdentity;
        out->liMuQ[2][2] = muIdentity;
        out->liMuQZzInverse = invMuIdentity;
    } else {
        const auto muCoeffs = intervalCoefficients2d(
            intervals,
            layer.periodYUm,
            coeffCountX,
            coeffCountY,
            muBackground,
            muInclusion,
            LamellarAxis::Y);
        const auto invMuCoeffs = intervalCoefficients2d(
            intervals,
            layer.periodYUm,
            coeffCountX,
            coeffCountY,
            Complex{1.0, 0.0} / muBackground,
            Complex{1.0, 0.0} / muInclusion,
            LamellarAxis::Y);
        const Matrix muConv = convMatrix2d(muCoeffs, coeffCountX, coeffCountY, basis);
        const Matrix invMuConv =
            convMatrix2d(invMuCoeffs, coeffCountX, coeffCountY, basis);
        fillIsotropicTensorBlocks(out->mu, muConv, basis.size());
        out->liMuQ[0][0] = muConv;
        out->liMuQ[1][1] = inverse(invMuConv);
        out->liMuQ[2][2] = muConv;
        out->liMuQZzInverse = inverse(muConv);
    }
    return true;
}

} // namespace

std::vector<Vec2> regularEllipseVertices(Real radiusXUm,
                                           Real radiusYUm,
                                           int vertices) {
    requirePositiveFinite(radiusXUm, "ellipse radius_x");
    requirePositiveFinite(radiusYUm, "ellipse radius_y");
    checkedVertexCount(vertices);
    std::vector<Vec2> out;
    out.reserve(static_cast<std::size_t>(vertices));
    for (int i = 0; i < vertices; ++i) {
        const Real t = twoPi * static_cast<Real>(i) / static_cast<Real>(vertices);
        out.push_back({radiusXUm * std::cos(t), radiusYUm * std::sin(t)});
    }
    return out;
}

std::vector<Vec2> regularPolygonVertices(int sides, Real radiusUm) {
    if (sides < 3 || sides > 4096) {
        throw std::invalid_argument("regular polygon sides must be in [3, 4096]");
    }
    requirePositiveFinite(radiusUm, "regular polygon radius");
    std::vector<Vec2> out;
    out.reserve(static_cast<std::size_t>(sides));
    for (int i = 0; i < sides; ++i) {
        const Real t = twoPi * static_cast<Real>(i) / static_cast<Real>(sides);
        out.push_back({radiusUm * std::cos(t), radiusUm * std::sin(t)});
    }
    return out;
}

std::vector<Vec2> roundedRectangleVertices(Real halfwidthXUm,
                                             Real halfwidthYUm,
                                             Real cornerRadiusUm,
                                             int verticesPerCorner) {
    requirePositiveFinite(halfwidthXUm, "rounded rectangle halfwidth_x");
    requirePositiveFinite(halfwidthYUm, "rounded rectangle halfwidth_y");
    if (!(cornerRadiusUm >= Real{0.0}) || !std::isfinite(cornerRadiusUm)) {
        throw std::invalid_argument(
            "rounded rectangle corner_radius must be finite and non-negative");
    }
    const Real maxRadius = std::min(halfwidthXUm, halfwidthYUm);
    if (cornerRadiusUm > maxRadius) {
        throw std::invalid_argument("rounded rectangle corner_radius exceeds the smaller halfwidth");
    }
    checkedVertexCount(verticesPerCorner, 4);
    if (cornerRadiusUm == Real{0.0}) {
        return {
            {halfwidthXUm, halfwidthYUm},
            {-halfwidthXUm, halfwidthYUm},
            {-halfwidthXUm, -halfwidthYUm},
            {halfwidthXUm, -halfwidthYUm},
        };
    }

    std::vector<Vec2> out;
    out.reserve(static_cast<std::size_t>(4 * verticesPerCorner));
    const std::array<Vec2, 4> centers = {{
        {halfwidthXUm - cornerRadiusUm, halfwidthYUm - cornerRadiusUm},
        {-halfwidthXUm + cornerRadiusUm, halfwidthYUm - cornerRadiusUm},
        {-halfwidthXUm + cornerRadiusUm, -halfwidthYUm + cornerRadiusUm},
        {halfwidthXUm - cornerRadiusUm, -halfwidthYUm + cornerRadiusUm},
    }};
    const std::array<Real, 4> startAngles = {{
        Real{0.0},
        Real{0.5} * pi,
        pi,
        Real{1.5} * pi,
    }};
    for (std::size_t corner = 0; corner < centers.size(); ++corner) {
        for (int i = 0; i < verticesPerCorner; ++i) {
            const Real t = startAngles[corner] +
                Real{0.5} * pi * static_cast<Real>(i) /
                    static_cast<Real>(std::max(verticesPerCorner - 1, 1));
            out.push_back({
                centers[corner].x + cornerRadiusUm * std::cos(t),
                centers[corner].y + cornerRadiusUm * std::sin(t),
            });
        }
    }
    return out;
}

std::vector<Vec2> capsuleVertices(Real lengthUm,
                                   Real radiusUm,
                                   int verticesPerCap) {
    requirePositiveFinite(lengthUm, "capsule length");
    requirePositiveFinite(radiusUm, "capsule radius");
    if (lengthUm < Real{2.0} * radiusUm) {
        throw std::invalid_argument("capsule length must be at least 2 * radius");
    }
    checkedVertexCount(verticesPerCap, 2);
    const Real center = Real{0.5} * lengthUm - radiusUm;
    std::vector<Vec2> out;
    out.reserve(static_cast<std::size_t>(2 * verticesPerCap));
    for (int i = 0; i < verticesPerCap; ++i) {
        const Real t = -Real{0.5} * pi +
            pi * static_cast<Real>(i) /
                static_cast<Real>(std::max(verticesPerCap - 1, 1));
        out.push_back({center + radiusUm * std::cos(t), radiusUm * std::sin(t)});
    }
    for (int i = 0; i < verticesPerCap; ++i) {
        const Real t = Real{0.5} * pi +
            pi * static_cast<Real>(i) /
                static_cast<Real>(std::max(verticesPerCap - 1, 1));
        out.push_back({-center + radiusUm * std::cos(t), radiusUm * std::sin(t)});
    }
    return out;
}

PatternRegion PatternRegion::circle(Material material, Vec2 center, Real radiusUm) {
    PatternRegion out;
    out.shape = PatternRegionShape::Circle;
    out.material = std::move(material);
    out.center = center;
    out.radiusUm = radiusUm;
    validateRegion(out);
    return out;
}

PatternRegion PatternRegion::rectangle(Material material,
                                       Vec2 center,
                                       Real angleDeg,
                                       Vec2 halfwidthsUm) {
    PatternRegion out;
    out.shape = PatternRegionShape::Rectangle;
    out.material = std::move(material);
    out.center = center;
    out.angleDeg = angleDeg;
    out.halfwidthXUm = halfwidthsUm.x;
    out.halfwidthYUm = halfwidthsUm.y;
    validateRegion(out);
    return out;
}

PatternRegion PatternRegion::polygon(Material material,
                                     Vec2 center,
                                     Real angleDeg,
                                     std::vector<Vec2> vertices) {
    PatternRegion out;
    out.shape = PatternRegionShape::Polygon;
    out.material = std::move(material);
    out.center = center;
    out.angleDeg = angleDeg;
    out.vertices.reserve(vertices.size());
    const Real theta = degToRad(angleDeg);
    for (const auto& v : vertices) {
        const Real xr = v.x * std::cos(theta) - v.y * std::sin(theta);
        const Real yr = v.x * std::sin(theta) + v.y * std::cos(theta);
        out.vertices.push_back({center.x + xr, center.y + yr});
    }
    validateRegion(out);
    return out;
}

bool pointInsideRegion(const PatternRegion& region, Real xUm, Real yUm) {
    switch (region.shape) {
    case PatternRegionShape::Circle:
        return insideCircle(region, xUm, yUm);
    case PatternRegionShape::Rectangle:
        return insideRectangle(region, xUm, yUm);
    case PatternRegionShape::Polygon:
        return insidePolygon(region, xUm, yUm);
    }
    return false;
}

int recommendedPatternSampleCount(const HarmonicBasis& basis) {
    const int requiredX = 4 * basis.orderX + 1;
    const int requiredY = 4 * basis.orderY + 1;
    const int recommendedX = 8 * basis.orderX + 1;
    const int recommendedY = 8 * basis.orderY + 1;
    return std::max({requiredX, requiredY, recommendedX, recommendedY, 65});
}

bool tensorMaterialBoundaryAtWavelength(const PatternedLayer2D& layer, Real wavelengthUm) {
    if (layer.regions.empty()) {
        return false;
    }
    const auto [backgroundEps, backgroundMu] = layer.background.tensors(wavelengthUm);
    if (!tensorIsScalar(backgroundEps) || !tensorIsScalar(backgroundMu)) {
        return true;
    }
    for (const auto& region : layer.regions) {
        const auto [eps, mu] = region.material.tensors(wavelengthUm);
        if (!tensorIsScalar(eps) || !tensorIsScalar(mu)) {
            return true;
        }
    }
    return false;
}

int recommendedTensorPatternSampleCount(const HarmonicBasis& basis) {
    const int order = std::max(basis.orderX, basis.orderY);
    return std::max({recommendedPatternSampleCount(basis), 16 * order + 1, 129});
}

int recommendedPolPatternSampleCount(const HarmonicBasis& basis) {
    const int order = std::max(basis.orderX, basis.orderY);
    return std::max({recommendedPatternSampleCount(basis), 16 * order + 1, 129});
}

int recommendedPatternSampleCount(const PatternedLayer2D& layer,
                                     const HarmonicBasis& basis,
                                     Real wavelengthUm) {
    if (tensorMaterialBoundaryAtWavelength(layer, wavelengthUm)) {
        return recommendedTensorPatternSampleCount(basis);
    }
    if (basis.orderX > 0 && basis.orderY > 0 && !layer.regions.empty()) {
        return recommendedPolPatternSampleCount(basis);
    }
    return recommendedPatternSampleCount(basis);
}

std::size_t checkedPatternSampleTotal(int samplesX, int samplesY) {
    if (samplesX <= 0 || samplesY <= 0) {
        throw std::invalid_argument("patterned layer sample counts must be positive");
    }
    return checkedProduct(
        static_cast<std::size_t>(samplesX),
        static_cast<std::size_t>(samplesY),
        "patterned layer sample grid");
}

const Material& patternedMaterialAt(const PatternedLayer2D& layer, Real x, Real y) {
    for (auto it = layer.regions.rbegin(); it != layer.regions.rend(); ++it) {
        if (pointInsideRegion(*it, x, y)) {
            return it->material;
        }
    }
    return layer.background;
}

std::size_t patternedMaterialSlotAt(const PatternedLayer2D& layer, Real x, Real y) {
    for (std::size_t offset = 0; offset < layer.regions.size(); ++offset) {
        const std::size_t regionIndex = layer.regions.size() - 1 - offset;
        if (pointInsideRegion(layer.regions[regionIndex], x, y)) {
            return regionIndex + 1;
        }
    }
    return 0;
}

std::pair<std::vector<Tensor3>, std::vector<Tensor3>> patternedSlotTensors(
    const PatternedLayer2D& layer,
    Real wavelengthUm) {
    std::vector<Tensor3> eps;
    std::vector<Tensor3> mu;
    eps.reserve(layer.regions.size() + 1);
    mu.reserve(layer.regions.size() + 1);
    const auto [backgroundEps, backgroundMu] = layer.background.tensors(wavelengthUm);
    eps.push_back(backgroundEps);
    mu.push_back(backgroundMu);
    for (const auto& region : layer.regions) {
        const auto [regionEps, regionMu] = region.material.tensors(wavelengthUm);
        eps.push_back(regionEps);
        mu.push_back(regionMu);
    }
    return {std::move(eps), std::move(mu)};
}

bool geometryCacheMatchesLayer(const PatternedLayer2D& layer,
                                  const HarmonicBasis& basis,
                                  Real wavelengthUm,
                                  const PatternedLayer2DGeometryCache& cache) {
    const int coeffCountX = patternedCoeffCountX(basis);
    const int coeffCountY = patternedCoeffCountY(basis);
    const int recommended = recommendedPatternSampleCount(layer, basis, wavelengthUm);
    const int samplesX = layer.sampleCountX > 0 ? layer.sampleCountX : recommended;
    const int samplesY = layer.sampleCountY > 0 ? layer.sampleCountY : recommended;
    return cache.materialSlotCount == layer.regions.size() + 1 &&
           cache.sampleCountX == samplesX &&
           cache.sampleCountY == samplesY &&
           cache.coeffCountX == coeffCountX &&
           cache.coeffCountY == coeffCountY &&
           cache.sampleMaterialIndices.size() ==
               checkedPatternSampleTotal(cache.sampleCountX, cache.sampleCountY) &&
           cache.materialIndicatorCoeffs.size() == cache.materialSlotCount &&
           cache.geometryFingerprint == patternGeometryFingerprint(
               layer,
               cache.sampleCountX,
               cache.sampleCountY,
               coeffCountX,
               coeffCountY);
}

PeriodicLayer2D samplePatternedLayer2dWithCounts(const PatternedLayer2D& layer,
                                                      int samplesX,
                                                      int samplesY) {
    requirePositive(layer.periodXUm, "patterned layer period_x");
    requirePositive(layer.periodYUm, "patterned layer period_y");
    if (!std::isfinite(layer.thicknessUm) || layer.thicknessUm < 0.0) {
        throw std::invalid_argument("patterned layer thickness must be finite and non-negative");
    }
    const auto sampleTotal = checkedPatternSampleTotal(samplesX, samplesY);
    PeriodicLayer2D sampled;
    sampled.sampleCountX = samplesX;
    sampled.sampleCountY = samplesY;
    sampled.periodXUm = layer.periodXUm;
    sampled.periodYUm = layer.periodYUm;
    sampled.thicknessUm = layer.thicknessUm;
    sampled.cells.reserve(sampleTotal);
    for (const auto& region : layer.regions) {
        validateRegion(region);
    }

    for (int iy = 0; iy < samplesY; ++iy) {
        const Real y = ((iy + Real{0.5}) / samplesY - Real{0.5}) * layer.periodYUm;
        for (int ix = 0; ix < samplesX; ++ix) {
            const Real x = ((ix + Real{0.5}) / samplesX - Real{0.5}) * layer.periodXUm;
            sampled.cells.push_back(patternedMaterialAt(layer, x, y));
        }
    }
    return sampled;
}

PeriodicLayer2D samplePatternedLayer2d(const PatternedLayer2D& layer,
                                          const HarmonicBasis& basis) {
    const int samplesX = layer.sampleCountX > 0 ? layer.sampleCountX :
        recommendedPatternSampleCount(basis);
    const int samplesY = layer.sampleCountY > 0 ? layer.sampleCountY :
        recommendedPatternSampleCount(basis);
    return samplePatternedLayer2dWithCounts(layer, samplesX, samplesY);
}

PeriodicLayer2D samplePatternedLayer2d(const PatternedLayer2D& layer,
                                          const HarmonicBasis& basis,
                                          Real wavelengthUm) {
    const int recommended = recommendedPatternSampleCount(layer, basis, wavelengthUm);
    const int samplesX = layer.sampleCountX > 0 ? layer.sampleCountX : recommended;
    const int samplesY = layer.sampleCountY > 0 ? layer.sampleCountY : recommended;
    return samplePatternedLayer2dWithCounts(layer, samplesX, samplesY);
}

TensorFourierMatrices sampledPatternedLayerTensors(const PatternedLayer2D& layer,
                                                      const HarmonicBasis& basis,
                                                      Real wavelengthUm) {
    const int recommended = recommendedPatternSampleCount(layer, basis, wavelengthUm);
    const int samplesX = layer.sampleCountX > 0 ? layer.sampleCountX : recommended;
    const int samplesY = layer.sampleCountY > 0 ? layer.sampleCountY : recommended;
    const auto sampleTotal = checkedPatternSampleTotal(samplesX, samplesY);
    std::vector<Tensor3> epsSamples(sampleTotal);
    std::vector<Tensor3> muSamples(sampleTotal);
    std::size_t index = 0;
    for (int iy = 0; iy < samplesY; ++iy) {
        const Real y = ((iy + Real{0.5}) / samplesY - Real{0.5}) * layer.periodYUm;
        for (int ix = 0; ix < samplesX; ++ix) {
            const Real x = ((ix + Real{0.5}) / samplesX - Real{0.5}) * layer.periodXUm;
            const auto [eps, mu] = patternedMaterialAt(layer, x, y).tensors(wavelengthUm);
            epsSamples[index] = eps;
            muSamples[index] = mu;
            ++index;
        }
    }
    return tensorFourierMatricesFromSamples2d(
        epsSamples,
        muSamples,
        samplesX,
        samplesY,
        basis);
}

std::optional<TensorFourierMatrices> scalarAnalyticCircleTensors(
    const PatternedLayer2D& layer,
    const HarmonicBasis& basis,
    Real wavelengthUm,
    const std::vector<const PatternRegion*>& boundaries,
    const Matrix& epsConv,
    const Matrix& reciprocalEpsConv,
    bool hasUniformMu,
    Complex uniformMu,
    const Matrix& muConv,
    const Matrix& reciprocalMuConv) {
    const int recommended = recommendedPatternSampleCount(layer, basis, wavelengthUm);
    const int samplesX = std::max(layer.sampleCountX, recommended);
    const int samplesY = std::max(layer.sampleCountY, recommended);
    const auto tangent = discreteCircleTangentSamples(
        layer.periodXUm,
        layer.periodYUm,
        boundaries,
        samplesX,
        samplesY);
    if (!tangent) {
        return std::nullopt;
    }

    TensorFourierMatrices tensors;
    const std::size_t n = basis.size();
    fillIsotropicTensorBlocks(tensors.eps, epsConv, n);
    fillScalarPol2dFactorizationFromTangentSamples(
        tensors.liEpsQ,
        tensors.liEpsQZzInverse,
        epsConv,
        reciprocalEpsConv,
        tangent->x,
        tangent->y,
        tangent->sampleCountX,
        tangent->sampleCountY,
        basis);
    if (hasUniformMu) {
        const Matrix muIdentity = scalarIdentityMatrix(uniformMu, n);
        const Matrix reciprocalMuIdentity = scalarIdentityMatrix(
            Complex{1.0, 0.0} / uniformMu,
            n);
        fillIsotropicTensorBlocks(tensors.mu, muIdentity, n);
        fillIsotropicTensorBlocks(tensors.liMuQ, muIdentity, n);
        tensors.liMuQZzInverse = reciprocalMuIdentity;
    } else {
        fillIsotropicTensorBlocks(tensors.mu, muConv, n);
        fillScalarPol2dFactorizationFromTangentSamples(
            tensors.liMuQ,
            tensors.liMuQZzInverse,
            muConv,
            reciprocalMuConv,
            tangent->x,
            tangent->y,
            tangent->sampleCountX,
            tangent->sampleCountY,
            basis);
    }
    return tensors;
}

TensorFourierMatrices scalarAnalyticMaterialSampledPolTensors(
    const PatternedLayer2D& layer,
    const HarmonicBasis& basis,
    Real wavelengthUm,
    const Matrix& epsConv,
    const Matrix& reciprocalEpsConv,
    bool hasUniformMu,
    Complex uniformMu,
    const Matrix& muConv,
    const Matrix& reciprocalMuConv) {
    const int recommended = recommendedPatternSampleCount(layer, basis, wavelengthUm);
    // These samples construct only the auxiliary NVF projector; the material
    // Fourier matrices above remain analytic.  A user-requested coarse grid
    // must not silently collapse a genuine interface out of the Li rule.
    const int samplesX = std::max(layer.sampleCountX, recommended);
    const int samplesY = std::max(layer.sampleCountY, recommended);
    const auto sampleTotal = checkedPatternSampleTotal(samplesX, samplesY);
    std::vector<Complex> epsSamples;
    std::vector<Complex> muSamples;
    epsSamples.reserve(sampleTotal);
    if (!hasUniformMu) {
        muSamples.reserve(sampleTotal);
    }
    for (int iy = 0; iy < samplesY; ++iy) {
        const Real y =
            ((iy + Real{0.5}) / samplesY - Real{0.5}) * layer.periodYUm;
        for (int ix = 0; ix < samplesX; ++ix) {
            const Real x =
                ((ix + Real{0.5}) / samplesX - Real{0.5}) * layer.periodXUm;
            const auto [epsTensor, muTensor] =
                patternedMaterialAt(layer, x, y).tensors(wavelengthUm);
            Complex eps{};
            Complex mu{};
            if (!tensorIsScalar(epsTensor, &eps) ||
                !tensorIsScalar(muTensor, &mu)) {
                throw std::runtime_error(
                    "sampled Pol/NVF projection requires scalar material tensors");
            }
            epsSamples.push_back(eps);
            if (!hasUniformMu) {
                muSamples.push_back(mu);
            }
        }
    }

    TensorFourierMatrices tensors;
    const std::size_t n = basis.size();
    fillIsotropicTensorBlocks(tensors.eps, epsConv, n);
    fillScalarPol2dFactorizationFromSamples(
        tensors.liEpsQ,
        tensors.liEpsQZzInverse,
        epsConv,
        reciprocalEpsConv,
        epsSamples,
        samplesX,
        samplesY,
        basis);
    if (hasUniformMu) {
        const Matrix muIdentity = scalarIdentityMatrix(uniformMu, n);
        const Matrix reciprocalMuIdentity = scalarIdentityMatrix(
            Complex{1.0, 0.0} / uniformMu,
            n);
        fillIsotropicTensorBlocks(tensors.mu, muIdentity, n);
        fillIsotropicTensorBlocks(tensors.liMuQ, muIdentity, n);
        tensors.liMuQZzInverse = reciprocalMuIdentity;
    } else {
        fillIsotropicTensorBlocks(tensors.mu, muConv, n);
        fillScalarPol2dFactorizationFromSamples(
            tensors.liMuQ,
            tensors.liMuQZzInverse,
            muConv,
            reciprocalMuConv,
            muSamples,
            samplesX,
            samplesY,
            basis);
    }
    return tensors;
}

TensorFourierMatrices cachedSampledPatternedLayerTensors(
    const PatternedLayer2D& layer,
    const HarmonicBasis& basis,
    Real wavelengthUm,
    const PatternedLayer2DGeometryCache& cache) {
    if (!geometryCacheMatchesLayer(layer, basis, wavelengthUm, cache)) {
        return sampledPatternedLayerTensors(layer, basis, wavelengthUm);
    }
    auto [epsBySlot, muBySlot] = patternedSlotTensors(layer, wavelengthUm);
    return tensorFourierMatricesFromIndexedSamples2d(
        epsBySlot,
        muBySlot,
        cache.sampleMaterialIndices,
        cache.materialIndicatorCoeffs,
        cache.sampleCountX,
        cache.sampleCountY,
        cache.coeffCountX,
        cache.coeffCountY,
        basis);
}

PatternedLayer2DGeometryCache precomputePatternedLayer2dGeometry(
    const PatternedLayer2D& layer,
    const HarmonicBasis& basis,
    Real wavelengthUm) {
    requirePositive(layer.periodXUm, "patterned layer period_x");
    requirePositive(layer.periodYUm, "patterned layer period_y");
    if (!std::isfinite(layer.thicknessUm) || layer.thicknessUm < Real{0.0}) {
        throw std::invalid_argument("patterned layer thickness must be finite and non-negative");
    }
    for (const auto& region : layer.regions) {
        validateRegion(region);
    }

    const int recommended = recommendedPatternSampleCount(layer, basis, wavelengthUm);
    const int samplesX = layer.sampleCountX > 0 ? layer.sampleCountX : recommended;
    const int samplesY = layer.sampleCountY > 0 ? layer.sampleCountY : recommended;
    const auto sampleTotal = checkedPatternSampleTotal(samplesX, samplesY);
    const int coeffCountX = patternedCoeffCountX(basis);
    const int coeffCountY = patternedCoeffCountY(basis);
    const auto coeffTotal = static_cast<std::size_t>(coeffCountX) *
        static_cast<std::size_t>(coeffCountY);

    PatternedLayer2DGeometryCache cache;
    cache.materialSlotCount = layer.regions.size() + 1;
    cache.sampleCountX = samplesX;
    cache.sampleCountY = samplesY;
    cache.coeffCountX = coeffCountX;
    cache.coeffCountY = coeffCountY;
    cache.geometryFingerprint =
        patternGeometryFingerprint(layer, samplesX, samplesY, coeffCountX, coeffCountY);
    cache.sampleMaterialIndices.reserve(sampleTotal);

    for (int iy = 0; iy < samplesY; ++iy) {
        const Real y = ((iy + Real{0.5}) / samplesY - Real{0.5}) * layer.periodYUm;
        for (int ix = 0; ix < samplesX; ++ix) {
            const Real x = ((ix + Real{0.5}) / samplesX - Real{0.5}) * layer.periodXUm;
            cache.sampleMaterialIndices.push_back(patternedMaterialSlotAt(layer, x, y));
        }
    }

    cache.materialIndicatorCoeffs.reserve(cache.materialSlotCount);
    std::vector<Complex> indicator(sampleTotal);
    for (std::size_t slot = 0; slot < cache.materialSlotCount; ++slot) {
        std::fill(indicator.begin(), indicator.end(), Complex{});
        for (std::size_t i = 0; i < sampleTotal; ++i) {
            if (cache.sampleMaterialIndices[i] == slot) {
                indicator[i] = Complex{1.0, 0.0};
            }
        }
        auto coeffs = fourierCoeffsFromSamples2d(
            indicator,
            samplesX,
            samplesY,
            coeffCountX,
            coeffCountY);
        if (coeffs.size() != coeffTotal) {
            throw std::runtime_error("patterned layer geometry cache coefficient size mismatch");
        }
        cache.materialIndicatorCoeffs.push_back(std::move(coeffs));
    }
    return cache;
}

TensorFourierMatrices tensorFourierMatricesPatternedLayer2d(
    const PatternedLayer2D& layer,
    const HarmonicBasis& basis,
    Real wavelengthUm) {
    requirePositive(layer.periodXUm, "patterned layer period_x");
    requirePositive(layer.periodYUm, "patterned layer period_y");
    if (!std::isfinite(layer.thicknessUm) || layer.thicknessUm < 0.0) {
        throw std::invalid_argument("patterned layer thickness must be finite and non-negative");
    }

    for (const auto& region : layer.regions) {
        validateRegion(region);
    }
    const bool factorizeX = false;
    const bool factorizeY = false;

    if (layer.regions.empty()) {
        const auto [eps, mu] = layer.background.tensors(wavelengthUm);
        return tensorFourierMatricesUniform(eps, mu, basis);
    }

    if (layer.preferAnalytic) {
        TensorFourierMatrices lamellarTensors;
        if (tryFullHeightBinaryLamellarRectangles(
                layer,
                basis,
                wavelengthUm,
                &lamellarTensors)) {
            return lamellarTensors;
        }
        if (tryFullWidthBinaryLamellarRectangles(
                layer,
                basis,
                wavelengthUm,
                &lamellarTensors)) {
            return lamellarTensors;
        }

        Tensor3 epsBackgroundTensor;
        Tensor3 muBackgroundTensor;
        std::vector<TensorRegionDelta> tensorTerms;
        if (patternedLayerHasTensorBoundary(layer, wavelengthUm) &&
            buildTensorLaminarRegionTerms(
                layer,
                wavelengthUm,
                &epsBackgroundTensor,
                &muBackgroundTensor,
                &tensorTerms)) {
            return tensorRegionDeltasTensors(
                basis,
                layer.periodXUm,
                layer.periodYUm,
                epsBackgroundTensor,
                muBackgroundTensor,
                tensorTerms);
        }

        if (layer.regions.size() == 1) {
            const PatternRegion& region = layer.regions.front();
            Complex epsBackground{};
            Complex epsInclusion{};
            Complex muBackground{};
            Complex muInclusion{};
            const auto [backgroundEpsTensor, backgroundMuTensor] =
                layer.background.tensors(wavelengthUm);
            const auto [inclusionEpsTensor, inclusionMuTensor] =
                region.material.tensors(wavelengthUm);
            if (tensorIsScalar(backgroundEpsTensor, &epsBackground) &&
                tensorIsScalar(inclusionEpsTensor, &epsInclusion) &&
                tensorIsScalar(backgroundMuTensor, &muBackground) &&
                tensorIsScalar(inclusionMuTensor, &muInclusion) &&
                regionIsSimpleForAnalyticUnion(
                    region,
                    layer.periodXUm,
                    layer.periodYUm)) {
                const Matrix epsConv = scalarRegionConvolution(
                    basis,
                    layer.periodXUm,
                    layer.periodYUm,
                    region,
                    epsBackground,
                    epsInclusion);
                const Matrix reciprocalEpsConv = scalarRegionConvolution(
                    basis,
                    layer.periodXUm,
                    layer.periodYUm,
                    region,
                    reciprocalScalarValue(epsBackground, "epsilon"),
                    reciprocalScalarValue(epsInclusion, "epsilon"));
                const bool uniformMu = complexClose(muBackground, muInclusion);
                const Matrix muConv = uniformMu
                    ? Matrix{}
                    : scalarRegionConvolution(
                        basis,
                        layer.periodXUm,
                        layer.periodYUm,
                        region,
                        muBackground,
                        muInclusion);
                const Matrix reciprocalMuConv = uniformMu
                    ? Matrix{}
                    : scalarRegionConvolution(
                        basis,
                        layer.periodXUm,
                        layer.periodYUm,
                        region,
                        reciprocalScalarValue(muBackground, "mu"),
                        reciprocalScalarValue(muInclusion, "mu"));
                const auto analyticProjection =
                    analyticConcentricSquareTangentProjection(
                        basis,
                        layer.periodXUm,
                        layer.periodYUm,
                        {&region});
                if (analyticProjection) {
                    return scalarAnalyticRectangleTensors(
                        epsConv,
                        reciprocalEpsConv,
                        analyticProjection->xx,
                        analyticProjection->xy,
                        analyticProjection->yx,
                        analyticProjection->yy,
                        uniformMu,
                        muBackground,
                        muConv,
                        reciprocalMuConv);
                }

                if (region.shape == PatternRegionShape::Circle &&
                    (!complexClose(epsBackground, epsInclusion) ||
                     !complexClose(muBackground, muInclusion))) {
                    const auto circleTensors = scalarAnalyticCircleTensors(
                        layer,
                        basis,
                        wavelengthUm,
                        {&region},
                        epsConv,
                        reciprocalEpsConv,
                        uniformMu,
                        muBackground,
                        muConv,
                        reciprocalMuConv);
                    if (circleTensors) {
                        return *circleTensors;
                    }
                }

                return scalarAnalyticMaterialSampledPolTensors(
                    layer,
                    basis,
                    wavelengthUm,
                    epsConv,
                    reciprocalEpsConv,
                    uniformMu,
                    muBackground,
                    muConv,
                    reciprocalMuConv);
            }
        }

        const bool isNestedRectanglePair =
            layer.regions.size() == 2 &&
            rectangleIsInsideRectangle(layer.regions[1], layer.regions[0]) &&
            allRegionsAreSimpleForAnalytic(layer);
        const bool isNestedCirclePair =
            layer.regions.size() == 2 &&
            layer.regions[0].shape == PatternRegionShape::Circle &&
            layer.regions[1].shape == PatternRegionShape::Circle &&
            circleIsInsideCircle(layer.regions[1], layer.regions[0]) &&
            allRegionsAreSimpleForAnalytic(layer);
        const bool isRectangleWithInnerCirclePair =
            layer.regions.size() == 2 &&
            layer.regions[0].shape == PatternRegionShape::Rectangle &&
            layer.regions[1].shape == PatternRegionShape::Circle &&
            circleIsInsideAxisAlignedRectangle(
                layer.regions[1],
                layer.regions[0]) &&
            allRegionsAreSimpleForAnalytic(layer);
        const bool hasSpecializedNestedPair =
            isNestedRectanglePair ||
            isNestedCirclePair ||
            isRectangleWithInnerCirclePair;
        if (layer.regions.size() == 2 &&
            !isNestedRectanglePair &&
            layer.regions[0].shape == PatternRegionShape::Rectangle &&
            layer.regions[1].shape == PatternRegionShape::Rectangle &&
            std::abs(layer.regions[0].angleDeg) <= Real{1e-12} &&
            std::abs(layer.regions[1].angleDeg) <= Real{1e-12} &&
            allRegionsAreSimpleForAnalytic(layer)) {
            const PatternRegion& firstRectangle = layer.regions[0];
            const PatternRegion& secondRectangle = layer.regions[1];
            Complex epsBackground{};
            Complex epsFirst{};
            Complex epsSecond{};
            Complex muBackground{};
            Complex muFirst{};
            Complex muSecond{};
            const auto [backgroundEpsTensor, backgroundMuTensor] =
                layer.background.tensors(wavelengthUm);
            const auto [firstEpsTensor, firstMuTensor] =
                firstRectangle.material.tensors(wavelengthUm);
            const auto [secondEpsTensor, secondMuTensor] =
                secondRectangle.material.tensors(wavelengthUm);
            if (tensorIsScalar(backgroundEpsTensor, &epsBackground) &&
                tensorIsScalar(firstEpsTensor, &epsFirst) &&
                tensorIsScalar(secondEpsTensor, &epsSecond) &&
                tensorIsScalar(backgroundMuTensor, &muBackground) &&
                tensorIsScalar(firstMuTensor, &muFirst) &&
                tensorIsScalar(secondMuTensor, &muSecond) &&
                std::abs(epsFirst - epsSecond) <= Real{1e-12} &&
                std::abs(muFirst - muSecond) <= Real{1e-12}) {
                PatternRegion intersection;
                const bool hasIntersection = axisAlignedRectangleIntersection(
                    firstRectangle,
                    secondRectangle,
                    &intersection);
                const Matrix epsConv = scalarSameValueRectangleUnionConvolution(
                    basis,
                    layer.periodXUm,
                    layer.periodYUm,
                    firstRectangle,
                    secondRectangle,
                    hasIntersection ? &intersection : nullptr,
                    epsBackground,
                    epsFirst);
                const Matrix invEpsConv = epsConv;
                return scalarShapeTensors(
                    epsConv,
                    invEpsConv,
                    complexClose(muBackground, muFirst),
                    muBackground,
                    factorizeX,
                    factorizeY,
                    [&] {
                        return scalarSameValueRectangleUnionConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            firstRectangle,
                            secondRectangle,
                            hasIntersection ? &intersection : nullptr,
                            muBackground,
                            muFirst);
                    },
                    [&] {
                        return scalarSameValueRectangleUnionConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            firstRectangle,
                            secondRectangle,
                            hasIntersection ? &intersection : nullptr,
                            reciprocalScalarValue(muBackground, "mu"),
                            reciprocalScalarValue(muFirst, "mu"));
                    });
            }
        }

        if (layer.regions.size() >= 2 && !isNestedRectanglePair) {
            std::vector<const PatternRegion*> rectangles;
            rectangles.reserve(layer.regions.size());
            bool allAxisAlignedRectangles = true;
            bool hasPositiveAreaOverlap = false;
            for (const auto& region : layer.regions) {
                if (region.shape != PatternRegionShape::Rectangle ||
                    std::abs(region.angleDeg) > Real{1e-12}) {
                    allAxisAlignedRectangles = false;
                    break;
                }
                rectangles.push_back(&region);
            }
            if (allAxisAlignedRectangles) {
                for (std::size_t i = 0; i < rectangles.size(); ++i) {
                    for (std::size_t j = i + 1; j < rectangles.size(); ++j) {
                        PatternRegion ignored;
                        if (axisAlignedRectangleIntersection(
                                *rectangles[i],
                                *rectangles[j],
                                &ignored)) {
                            hasPositiveAreaOverlap = true;
                        }
                    }
                }
            }

            Complex epsBackground{};
            Complex epsInclusion{};
            Complex muBackground{};
            Complex muInclusion{};
            bool sameScalarInclusion = allAxisAlignedRectangles &&
                !hasPositiveAreaOverlap &&
                allRegionsAreSimpleForAnalytic(layer);
            if (sameScalarInclusion) {
                const auto [backgroundEpsTensor, backgroundMuTensor] =
                    layer.background.tensors(wavelengthUm);
                sameScalarInclusion =
                    tensorIsScalar(backgroundEpsTensor, &epsBackground) &&
                    tensorIsScalar(backgroundMuTensor, &muBackground);
            }
            if (sameScalarInclusion) {
                const auto [firstEpsTensor, firstMuTensor] =
                    rectangles.front()->material.tensors(wavelengthUm);
                sameScalarInclusion =
                    tensorIsScalar(firstEpsTensor, &epsInclusion) &&
                    tensorIsScalar(firstMuTensor, &muInclusion);
            }
            if (sameScalarInclusion) {
                for (const PatternRegion* rectangle : rectangles) {
                    Complex epsRegion{};
                    Complex muRegion{};
                    const auto [epsTensor, muTensor] =
                        rectangle->material.tensors(wavelengthUm);
                    sameScalarInclusion =
                        tensorIsScalar(epsTensor, &epsRegion) &&
                        tensorIsScalar(muTensor, &muRegion) &&
                        std::abs(epsRegion - epsInclusion) <= Real{1e-12} &&
                        std::abs(muRegion - muInclusion) <= Real{1e-12};
                    if (!sameScalarInclusion) {
                        break;
                    }
                }
            }
            if (sameScalarInclusion) {
                const Matrix epsConv = scalarSameValueDisjointRectanglesConvolution(
                    basis,
                    layer.periodXUm,
                    layer.periodYUm,
                    rectangles,
                    epsBackground,
                    epsInclusion);
                const Matrix invEpsConv = epsConv;
                return scalarShapeTensors(
                    epsConv,
                    invEpsConv,
                    complexClose(muBackground, muInclusion),
                    muBackground,
                    factorizeX,
                    factorizeY,
                    [&] {
                        return scalarSameValueDisjointRectanglesConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            rectangles,
                            muBackground,
                            muInclusion);
                    },
                    [&] {
                        return scalarSameValueDisjointRectanglesConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            rectangles,
                            reciprocalScalarValue(muBackground, "mu"),
                            reciprocalScalarValue(muInclusion, "mu"));
                    });
            }
        }

        if (layer.regions.size() >= 2 && canUseDisjointRegionsAnalytic(layer)) {
            Complex epsBackground{};
            Complex muBackground{};
            const auto [backgroundEpsTensor, backgroundMuTensor] =
                layer.background.tensors(wavelengthUm);
            bool scalarRegions =
                tensorIsScalar(backgroundEpsTensor, &epsBackground) &&
                tensorIsScalar(backgroundMuTensor, &muBackground);
            std::vector<ScalarRegionValue> epsRegions;
            std::vector<ScalarRegionValue> muRegions;
            epsRegions.reserve(layer.regions.size());
            muRegions.reserve(layer.regions.size());
            if (scalarRegions) {
                for (const auto& region : layer.regions) {
                    Complex epsRegion{};
                    Complex muRegion{};
                    const auto [epsTensor, muTensor] = region.material.tensors(wavelengthUm);
                    if (!tensorIsScalar(epsTensor, &epsRegion) ||
                        !tensorIsScalar(muTensor, &muRegion)) {
                        scalarRegions = false;
                        break;
                    }
                    epsRegions.push_back({&region, epsRegion});
                    muRegions.push_back({&region, muRegion});
                }
            }
            if (scalarRegions) {
                bool hasUniformMu = true;
                for (const auto& region : muRegions) {
                    if (!complexClose(region.value, muBackground)) {
                        hasUniformMu = false;
                        break;
                    }
                }
                const Matrix epsConv = scalarRegionsConvolution(
                    basis,
                    layer.periodXUm,
                    layer.periodYUm,
                    epsRegions,
                    epsBackground);
                const Matrix invEpsConv = epsConv;
                return scalarShapeTensors(
                    epsConv,
                    invEpsConv,
                    hasUniformMu,
                    muBackground,
                    factorizeX,
                    factorizeY,
                    [&] {
                        return scalarRegionsConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            muRegions,
                            muBackground);
                    },
                    [&] {
                        return scalarRegionsConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            reciprocalRegionValues(muRegions, "mu"),
                            reciprocalScalarValue(muBackground, "mu"));
                    });
            }
        }

        if (layer.regions.size() >= 2 && !hasSpecializedNestedPair) {
            Complex epsBackground{};
            Complex muBackground{};
            std::vector<ScalarRegionDelta> epsTerms;
            std::vector<ScalarRegionDelta> muTerms;
            if (buildScalarLaminarRegionTerms(
                    layer,
                    wavelengthUm,
                    &epsBackground,
                    &muBackground,
                    &epsTerms,
                    &muTerms)) {
                bool hasUniformMu = true;
                for (const auto& term : muTerms) {
                    if (!complexClose(term.delta, Complex{})) {
                        hasUniformMu = false;
                        break;
                    }
                }
                const Matrix epsConv = scalarRegionDeltasConvolution(
                    basis,
                    layer.periodXUm,
                    layer.periodYUm,
                    epsTerms,
                    epsBackground);
                const Matrix invEpsConv = epsConv;
                return scalarShapeTensors(
                    epsConv,
                    invEpsConv,
                    hasUniformMu,
                    muBackground,
                    factorizeX,
                    factorizeY,
                    [&] {
                        return scalarRegionDeltasConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            muTerms,
                            muBackground);
                    },
                    [&] {
                        Complex invMuBackground{};
                        std::vector<ScalarRegionDelta> invMuTerms;
                        if (!buildScalarLaminarValueTerms(
                                layer,
                                wavelengthUm,
                                [](const Material& material, Real wavelength, Complex* value) {
                                    return scalarMaterialReciprocalQuantityValue(
                                        material,
                                        wavelength,
                                        ScalarMaterialQuantity::Mu,
                                        value);
                                },
                                &invMuBackground,
                                &invMuTerms)) {
                            throw std::runtime_error("failed to build inverse mu terms");
                        }
                        return scalarRegionDeltasConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            invMuTerms,
                            invMuBackground);
                    });
            }
        }

        if (isNestedRectanglePair) {
            const PatternRegion& outerRectangle = layer.regions[0];
            const PatternRegion& innerRectangle = layer.regions[1];
            Complex epsBackground{};
            Complex epsOuter{};
            Complex epsInner{};
            Complex muBackground{};
            Complex muOuter{};
            Complex muInner{};
            const auto [backgroundEpsTensor, backgroundMuTensor] =
                layer.background.tensors(wavelengthUm);
            const auto [outerEpsTensor, outerMuTensor] =
                outerRectangle.material.tensors(wavelengthUm);
            const auto [innerEpsTensor, innerMuTensor] =
                innerRectangle.material.tensors(wavelengthUm);
            if (tensorIsScalar(backgroundEpsTensor, &epsBackground) &&
                tensorIsScalar(outerEpsTensor, &epsOuter) &&
                tensorIsScalar(innerEpsTensor, &epsInner) &&
                tensorIsScalar(backgroundMuTensor, &muBackground) &&
                tensorIsScalar(outerMuTensor, &muOuter) &&
                tensorIsScalar(innerMuTensor, &muInner)) {
                const Matrix epsConv = scalarRectangleWithRectangleConvolution(
                    basis,
                    layer.periodXUm,
                    layer.periodYUm,
                    outerRectangle,
                    innerRectangle,
                    epsBackground,
                    epsOuter,
                    epsInner);
                std::vector<const PatternRegion*> materialBoundaries;
                if (!complexClose(epsBackground, epsOuter) ||
                    !complexClose(muBackground, muOuter)) {
                    materialBoundaries.push_back(&outerRectangle);
                }
                if (!complexClose(epsOuter, epsInner) ||
                    !complexClose(muOuter, muInner)) {
                    materialBoundaries.push_back(&innerRectangle);
                }
                if (materialBoundaries.empty()) {
                    return tensorFourierMatricesUniform(
                        backgroundEpsTensor,
                        backgroundMuTensor,
                        basis);
                }
                const auto analyticProjection =
                    analyticConcentricSquareTangentProjection(
                        basis,
                        layer.periodXUm,
                        layer.periodYUm,
                        materialBoundaries);
                if (analyticProjection) {
                    const Matrix reciprocalEpsConv =
                        scalarRectangleWithRectangleConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            outerRectangle,
                            innerRectangle,
                            reciprocalScalarValue(epsBackground, "epsilon"),
                            reciprocalScalarValue(epsOuter, "epsilon"),
                            reciprocalScalarValue(epsInner, "epsilon"));
                    const bool uniformMu =
                        complexClose(muBackground, muOuter) &&
                        complexClose(muBackground, muInner);
                    const Matrix muConv = uniformMu
                        ? Matrix{}
                        : scalarRectangleWithRectangleConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            outerRectangle,
                            innerRectangle,
                            muBackground,
                            muOuter,
                            muInner);
                    const Matrix reciprocalMuConv = uniformMu
                        ? Matrix{}
                        : scalarRectangleWithRectangleConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            outerRectangle,
                            innerRectangle,
                            reciprocalScalarValue(muBackground, "mu"),
                            reciprocalScalarValue(muOuter, "mu"),
                            reciprocalScalarValue(muInner, "mu"));
                    return scalarAnalyticRectangleTensors(
                        epsConv,
                        reciprocalEpsConv,
                        analyticProjection->xx,
                        analyticProjection->xy,
                        analyticProjection->yx,
                        analyticProjection->yy,
                        uniformMu,
                        muBackground,
                        muConv,
                        reciprocalMuConv);
                }

                const Matrix invEpsConv = epsConv;
                return scalarShapeTensors(
                    epsConv,
                    invEpsConv,
                    complexClose(muBackground, muOuter) &&
                        complexClose(muBackground, muInner),
                    muBackground,
                    factorizeX,
                    factorizeY,
                    [&] {
                        return scalarRectangleWithRectangleConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            outerRectangle,
                            innerRectangle,
                            muBackground,
                            muOuter,
                            muInner);
                    },
                    [&] {
                        return scalarRectangleWithRectangleConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            outerRectangle,
                            innerRectangle,
                            reciprocalScalarValue(muBackground, "mu"),
                            reciprocalScalarValue(muOuter, "mu"),
                            reciprocalScalarValue(muInner, "mu"));
                    });
            }
        }

        if (isNestedCirclePair) {
            const PatternRegion& outerCircle = layer.regions[0];
            const PatternRegion& innerCircle = layer.regions[1];
            Complex epsBackground{};
            Complex epsOuter{};
            Complex epsInner{};
            Complex muBackground{};
            Complex muOuter{};
            Complex muInner{};
            const auto [backgroundEpsTensor, backgroundMuTensor] =
                layer.background.tensors(wavelengthUm);
            const auto [outerEpsTensor, outerMuTensor] =
                outerCircle.material.tensors(wavelengthUm);
            const auto [innerEpsTensor, innerMuTensor] =
                innerCircle.material.tensors(wavelengthUm);
            if (tensorIsScalar(backgroundEpsTensor, &epsBackground) &&
                tensorIsScalar(outerEpsTensor, &epsOuter) &&
                tensorIsScalar(innerEpsTensor, &epsInner) &&
                tensorIsScalar(backgroundMuTensor, &muBackground) &&
                tensorIsScalar(outerMuTensor, &muOuter) &&
                tensorIsScalar(innerMuTensor, &muInner)) {
                const Matrix epsConv = scalarCircleWithCircleConvolution(
                    basis,
                    layer.periodXUm,
                    layer.periodYUm,
                    outerCircle,
                    innerCircle,
                    epsBackground,
                    epsOuter,
                    epsInner);
                const Matrix reciprocalEpsConv =
                    scalarCircleWithCircleConvolution(
                        basis,
                        layer.periodXUm,
                        layer.periodYUm,
                        outerCircle,
                        innerCircle,
                        reciprocalScalarValue(epsBackground, "epsilon"),
                        reciprocalScalarValue(epsOuter, "epsilon"),
                        reciprocalScalarValue(epsInner, "epsilon"));
                const bool uniformMu =
                    complexClose(muBackground, muOuter) &&
                    complexClose(muBackground, muInner);
                const Matrix muConv = uniformMu
                    ? Matrix{}
                    : scalarCircleWithCircleConvolution(
                        basis,
                        layer.periodXUm,
                        layer.periodYUm,
                        outerCircle,
                        innerCircle,
                        muBackground,
                        muOuter,
                        muInner);
                const Matrix reciprocalMuConv = uniformMu
                    ? Matrix{}
                    : scalarCircleWithCircleConvolution(
                        basis,
                        layer.periodXUm,
                        layer.periodYUm,
                        outerCircle,
                        innerCircle,
                        reciprocalScalarValue(muBackground, "mu"),
                        reciprocalScalarValue(muOuter, "mu"),
                        reciprocalScalarValue(muInner, "mu"));
                std::vector<const PatternRegion*> materialBoundaries;
                if (!complexClose(epsBackground, epsOuter) ||
                    !complexClose(muBackground, muOuter)) {
                    materialBoundaries.push_back(&outerCircle);
                }
                if (!complexClose(epsOuter, epsInner) ||
                    !complexClose(muOuter, muInner)) {
                    materialBoundaries.push_back(&innerCircle);
                }
                if (materialBoundaries.empty()) {
                    return tensorFourierMatricesUniform(
                        backgroundEpsTensor,
                        backgroundMuTensor,
                        basis);
                }
                const auto circleTensors = scalarAnalyticCircleTensors(
                    layer,
                    basis,
                    wavelengthUm,
                    materialBoundaries,
                    epsConv,
                    reciprocalEpsConv,
                    uniformMu,
                    muBackground,
                    muConv,
                    reciprocalMuConv);
                if (circleTensors) {
                    return *circleTensors;
                }
                return scalarAnalyticMaterialSampledPolTensors(
                    layer,
                    basis,
                    wavelengthUm,
                    epsConv,
                    reciprocalEpsConv,
                    uniformMu,
                    muBackground,
                    muConv,
                    reciprocalMuConv);
            }
        }

        if (isRectangleWithInnerCirclePair) {
            const PatternRegion& rectangle = layer.regions[0];
            const PatternRegion& circle = layer.regions[1];
            Complex epsBackground{};
            Complex epsRectangle{};
            Complex epsCircle{};
            Complex muBackground{};
            Complex muRectangle{};
            Complex muCircle{};
            const auto [backgroundEpsTensor, backgroundMuTensor] =
                layer.background.tensors(wavelengthUm);
            const auto [rectangleEpsTensor, rectangleMuTensor] =
                rectangle.material.tensors(wavelengthUm);
            const auto [circleEpsTensor, circleMuTensor] =
                circle.material.tensors(wavelengthUm);
            if (tensorIsScalar(backgroundEpsTensor, &epsBackground) &&
                tensorIsScalar(rectangleEpsTensor, &epsRectangle) &&
                tensorIsScalar(circleEpsTensor, &epsCircle) &&
                tensorIsScalar(backgroundMuTensor, &muBackground) &&
                tensorIsScalar(rectangleMuTensor, &muRectangle) &&
                tensorIsScalar(circleMuTensor, &muCircle)) {
                const Matrix epsConv = scalarRectangleWithCircleConvolution(
                    basis,
                    layer.periodXUm,
                    layer.periodYUm,
                    rectangle,
                    circle,
                    epsBackground,
                    epsRectangle,
                    epsCircle);
                const Matrix reciprocalEpsConv =
                    scalarRectangleWithCircleConvolution(
                        basis,
                        layer.periodXUm,
                        layer.periodYUm,
                        rectangle,
                        circle,
                        reciprocalScalarValue(epsBackground, "epsilon"),
                        reciprocalScalarValue(epsRectangle, "epsilon"),
                        reciprocalScalarValue(epsCircle, "epsilon"));
                const bool uniformMu =
                    complexClose(muBackground, muRectangle) &&
                    complexClose(muBackground, muCircle);
                const Matrix muConv = uniformMu
                    ? Matrix{}
                    : scalarRectangleWithCircleConvolution(
                        basis,
                        layer.periodXUm,
                        layer.periodYUm,
                        rectangle,
                        circle,
                        muBackground,
                        muRectangle,
                        muCircle);
                const Matrix reciprocalMuConv = uniformMu
                    ? Matrix{}
                    : scalarRectangleWithCircleConvolution(
                        basis,
                        layer.periodXUm,
                        layer.periodYUm,
                        rectangle,
                        circle,
                        reciprocalScalarValue(muBackground, "mu"),
                        reciprocalScalarValue(muRectangle, "mu"),
                        reciprocalScalarValue(muCircle, "mu"));
                return scalarAnalyticMaterialSampledPolTensors(
                    layer,
                    basis,
                    wavelengthUm,
                    epsConv,
                    reciprocalEpsConv,
                    uniformMu,
                    muBackground,
                    muConv,
                    reciprocalMuConv);
            }
        }
    }

    if (layer.geometryCache) {
        return cachedSampledPatternedLayerTensors(
            layer,
            basis,
            wavelengthUm,
            *layer.geometryCache);
    }
    return sampledPatternedLayerTensors(layer, basis, wavelengthUm);
}

PrecomputedPeriodicLayer2D precomputePatternedLayer2d(const PatternedLayer2D& layer,
                                                         const HarmonicBasis& basis,
                                                         Real wavelengthUm) {
    PrecomputedPeriodicLayer2D out;
    out.tensors = tensorFourierMatricesPatternedLayer2d(layer, basis, wavelengthUm);
    out.periodXUm = layer.periodXUm;
    out.periodYUm = layer.periodYUm;
    out.thicknessUm = layer.thicknessUm;
    return out;
}

} // namespace rcwa
