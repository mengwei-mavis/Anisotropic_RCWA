#include "rcwa/pattern.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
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

        Tensor3 epsBackground;
        Tensor3 muBackground;
        std::vector<TensorRegionDelta> tensorTerms;
        if (buildTensorLaminarRegionTerms(
                layer,
                wavelengthUm,
                &epsBackground,
                &muBackground,
                &tensorTerms)) {
            return tensorRegionDeltasTensors(
                basis,
                layer.periodXUm,
                layer.periodYUm,
                epsBackground,
                muBackground,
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
                const Matrix invEpsConv = epsConv;
                return scalarShapeTensors(
                    epsConv,
                    invEpsConv,
                    complexClose(muBackground, muInclusion),
                    muBackground,
                    factorizeX,
                    factorizeY,
                    [&] {
                        return scalarRegionConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            region,
                            muBackground,
                            muInclusion);
                    },
                    [&] {
                        return scalarRegionConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            region,
                            reciprocalScalarValue(muBackground, "mu"),
                            reciprocalScalarValue(muInclusion, "mu"));
                    });
            }
        }

        if (layer.regions.size() == 2 &&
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

        if (layer.regions.size() >= 2) {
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

        if (layer.regions.size() >= 2) {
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

        if (layer.regions.size() == 2 &&
            layer.regions[0].shape == PatternRegionShape::Rectangle &&
            layer.regions[1].shape == PatternRegionShape::Rectangle &&
            rectangleIsInsideRectangle(layer.regions[1], layer.regions[0]) &&
            allRegionsAreSimpleForAnalytic(layer)) {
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

        if (layer.regions.size() == 2 &&
            layer.regions[0].shape == PatternRegionShape::Circle &&
            layer.regions[1].shape == PatternRegionShape::Circle &&
            circleIsInsideCircle(layer.regions[1], layer.regions[0]) &&
            allRegionsAreSimpleForAnalytic(layer)) {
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
                        return scalarCircleWithCircleConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            outerCircle,
                            innerCircle,
                            muBackground,
                            muOuter,
                            muInner);
                    },
                    [&] {
                        return scalarCircleWithCircleConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            outerCircle,
                            innerCircle,
                            reciprocalScalarValue(muBackground, "mu"),
                            reciprocalScalarValue(muOuter, "mu"),
                            reciprocalScalarValue(muInner, "mu"));
                    });
            }
        }

        if (layer.regions.size() == 2 &&
            layer.regions[0].shape == PatternRegionShape::Rectangle &&
            layer.regions[1].shape == PatternRegionShape::Circle &&
            circleIsInsideAxisAlignedRectangle(layer.regions[1], layer.regions[0]) &&
            allRegionsAreSimpleForAnalytic(layer)) {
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
                const Matrix invEpsConv = epsConv;
                return scalarShapeTensors(
                    epsConv,
                    invEpsConv,
                    complexClose(muBackground, muRectangle) &&
                        complexClose(muBackground, muCircle),
                    muBackground,
                    factorizeX,
                    factorizeY,
                    [&] {
                        return scalarRectangleWithCircleConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            rectangle,
                            circle,
                            muBackground,
                            muRectangle,
                            muCircle);
                    },
                    [&] {
                        return scalarRectangleWithCircleConvolution(
                            basis,
                            layer.periodXUm,
                            layer.periodYUm,
                            rectangle,
                            circle,
                            reciprocalScalarValue(muBackground, "mu"),
                            reciprocalScalarValue(muRectangle, "mu"),
                            reciprocalScalarValue(muCircle, "mu"));
                    });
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
