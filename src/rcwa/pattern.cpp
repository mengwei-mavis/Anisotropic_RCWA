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

void require_positive_finite(Real value, const char* name) {
    if (!(value > Real{0.0}) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be positive and finite");
    }
}

int checked_vertex_count(int count, int multiplier = 1) {
    if (count < 3 || count > 4096) {
        throw std::invalid_argument("polygon approximation vertex count must be in [3, 4096]");
    }
    if (multiplier > 1 && count > 4096 / multiplier) {
        throw std::invalid_argument("polygon approximation has too many vertices");
    }
    return count;
}

Real polygon_signed_area(const std::vector<Vec2>& vertices) {
    Real twice_area{};
    const std::size_t count = vertices.size();
    for (std::size_t i = 0; i < count; ++i) {
        const Vec2& a = vertices[i];
        const Vec2& b = vertices[(i + 1) % count];
        twice_area += a.x * b.y - b.x * a.y;
    }
    return Real{0.5} * twice_area;
}

void validate_region(const PatternRegion& region) {
    switch (region.shape) {
    case PatternRegionShape::Circle:
        if (!(region.radius_um >= 0.0) || !std::isfinite(region.radius_um)) {
            throw std::invalid_argument("pattern circle radius must be finite and non-negative");
        }
        break;
    case PatternRegionShape::Rectangle:
        if (!(region.halfwidth_x_um >= 0.0) || !(region.halfwidth_y_um >= 0.0) ||
            !std::isfinite(region.halfwidth_x_um) || !std::isfinite(region.halfwidth_y_um)) {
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
            Real min_x = region.vertices.front().x;
            Real max_x = region.vertices.front().x;
            Real min_y = region.vertices.front().y;
            Real max_y = region.vertices.front().y;
            for (const auto& vertex : region.vertices) {
                min_x = std::min(min_x, vertex.x);
                max_x = std::max(max_x, vertex.x);
                min_y = std::min(min_y, vertex.y);
                max_y = std::max(max_y, vertex.y);
            }
            const Real area = std::abs(polygon_signed_area(region.vertices));
            const Real area_scale = std::max(
                (max_x - min_x) * (max_y - min_y),
                std::numeric_limits<Real>::min());
            if (area <= Real{64.0} * std::numeric_limits<Real>::epsilon() * area_scale) {
                throw std::invalid_argument("pattern polygon area must be non-zero");
            }
        }
        break;
    }
}

bool inside_circle(const PatternRegion& region, Real x, Real y) {
    const Real dx = x - region.center.x;
    const Real dy = y - region.center.y;
    return dx * dx + dy * dy <= region.radius_um * region.radius_um;
}

bool inside_rectangle(const PatternRegion& region, Real x, Real y) {
    const Real theta = -deg_to_rad(region.angle_deg);
    const Real dx = x - region.center.x;
    const Real dy = y - region.center.y;
    const Real xr = dx * std::cos(theta) - dy * std::sin(theta);
    const Real yr = dx * std::sin(theta) + dy * std::cos(theta);
    return std::abs(xr) <= region.halfwidth_x_um && std::abs(yr) <= region.halfwidth_y_um;
}

bool inside_polygon(const PatternRegion& region, Real x, Real y) {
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

Real bessel_ratio_j1(Real x) {
    const Real ax = std::abs(x);
    if (ax < Real{1e-5}) {
        const Real x2 = x * x;
        return Real{1.0} - x2 / Real{8.0} + x2 * x2 / Real{192.0} - x2 * x2 * x2 / Real{9216.0};
    }
    return Real{2.0} * std::cyl_bessel_j(Real{1.0}, x) / x;
}

Real sinc_unscaled(Real x) {
    const Real ax = std::abs(x);
    if (ax < Real{1e-6}) {
        const Real x2 = x * x;
        return Real{1.0} - x2 / Real{6.0} + x2 * x2 / Real{120.0} -
               x2 * x2 * x2 / Real{5040.0};
    }
    return std::sin(x) / x;
}

Complex disk_indicator_coefficient(int dm,
                                   int dn,
                                   Real period_x_um,
                                   Real period_y_um,
                                   Real radius_um,
                                   Real center_x_um,
                                   Real center_y_um) {
    const Real gx = two_pi * static_cast<Real>(dm) / period_x_um;
    const Real gy = two_pi * static_cast<Real>(dn) / period_y_um;
    const Real fill = pi * radius_um * radius_um / (period_x_um * period_y_um);
    const Real argument = std::sqrt(gx * gx + gy * gy) * radius_um;
    const Real ratio = bessel_ratio_j1(argument);
    const Real phase = -(gx * center_x_um + gy * center_y_um);
    return Complex{fill * ratio * std::cos(phase), fill * ratio * std::sin(phase)};
}

Complex rectangle_indicator_coefficient(int dm,
                                        int dn,
                                        Real period_x_um,
                                        Real period_y_um,
                                        Real center_x_um,
                                        Real center_y_um,
                                        Real angle_deg,
                                        Real halfwidth_x_um,
                                        Real halfwidth_y_um) {
    if (halfwidth_x_um < Real{0.0} || halfwidth_y_um < Real{0.0}) {
        throw std::invalid_argument("rectangle halfwidths must be non-negative");
    }
    const Real gx = two_pi * static_cast<Real>(dm) / period_x_um;
    const Real gy = two_pi * static_cast<Real>(dn) / period_y_um;
    const Real angle = deg_to_rad(angle_deg);
    const Real ca = std::cos(angle);
    const Real sa = std::sin(angle);
    const Real g_local_x = gx * ca + gy * sa;
    const Real g_local_y = -gx * sa + gy * ca;
    const Real fill = Real{4.0} * halfwidth_x_um * halfwidth_y_um / (period_x_um * period_y_um);
    const Real window =
        sinc_unscaled(g_local_x * halfwidth_x_um) *
        sinc_unscaled(g_local_y * halfwidth_y_um);
    const Real phase = -(gx * center_x_um + gy * center_y_um);
    return Complex{fill * window * std::cos(phase), fill * window * std::sin(phase)};
}

Complex polygon_indicator_coefficient(int dm,
                                      int dn,
                                      Real period_x_um,
                                      Real period_y_um,
                                      const std::vector<Vec2>& vertices) {
    if (vertices.size() < 3) {
        return {};
    }
    const Real cell_area = period_x_um * period_y_um;
    const Real signed_area = polygon_signed_area(vertices);
    if (std::abs(signed_area) <= Real{0.0}) {
        return {};
    }
    if (dm == 0 && dn == 0) {
        return {std::abs(signed_area) / cell_area, Real{0.0}};
    }

    const Real gx = two_pi * static_cast<Real>(dm) / period_x_um;
    const Real gy = two_pi * static_cast<Real>(dn) / period_y_um;
    const Real g2 = gx * gx + gy * gy;
    const bool reverse = signed_area < Real{0.0};
    const std::size_t count = vertices.size();
    const auto vertex_at = [&](std::size_t i) -> const Vec2& {
        return reverse ? vertices[count - 1 - i] : vertices[i];
    };

    Complex boundary_sum{};
    for (std::size_t i = 0; i < count; ++i) {
        const Vec2& a = vertex_at(i);
        const Vec2& b = vertex_at((i + 1) % count);
        const Real dx = b.x - a.x;
        const Real dy = b.y - a.y;
        const Real phase0 = gx * a.x + gy * a.y;
        const Real phase_delta = gx * dx + gy * dy;
        const Real phase = -(phase0 + Real{0.5} * phase_delta);
        const Complex edge_average{
            std::cos(phase) * sinc_unscaled(Real{0.5} * phase_delta),
            std::sin(phase) * sinc_unscaled(Real{0.5} * phase_delta)};
        boundary_sum += (gx * dy - gy * dx) * edge_average;
    }
    return (iu * boundary_sum) / Complex{g2 * cell_area, Real{0.0}};
}

Complex region_indicator_coefficient(int dm,
                                     int dn,
                                     Real period_x_um,
                                     Real period_y_um,
                                     const PatternRegion& region) {
    switch (region.shape) {
    case PatternRegionShape::Circle:
        return disk_indicator_coefficient(
            dm,
            dn,
            period_x_um,
            period_y_um,
            region.radius_um,
            region.center.x,
            region.center.y);
    case PatternRegionShape::Rectangle:
        return rectangle_indicator_coefficient(
            dm,
            dn,
            period_x_um,
            period_y_um,
            region.center.x,
            region.center.y,
            region.angle_deg,
            region.halfwidth_x_um,
            region.halfwidth_y_um);
    case PatternRegionShape::Polygon:
        return polygon_indicator_coefficient(
            dm,
            dn,
            period_x_um,
            period_y_um,
            region.vertices);
    }
    return {};
}

Real cross(Vec2 a, Vec2 b, Vec2 c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

bool segments_have_proper_intersection(Vec2 a, Vec2 b, Vec2 c, Vec2 d) {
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

bool polygon_has_proper_self_intersection(const std::vector<Vec2>& vertices) {
    const std::size_t count = vertices.size();
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t i_next = (i + 1) % count;
        for (std::size_t j = i + 1; j < count; ++j) {
            const std::size_t j_next = (j + 1) % count;
            if (i == j || i_next == j || j_next == i) {
                continue;
            }
            if (segments_have_proper_intersection(
                    vertices[i],
                    vertices[i_next],
                    vertices[j],
                    vertices[j_next])) {
                return true;
            }
        }
    }
    return false;
}

bool point_is_on_segment(Vec2 a, Vec2 b, Vec2 p) {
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

bool point_inside_or_on_polygon(const std::vector<Vec2>& vertices, Vec2 point) {
    const std::size_t count = vertices.size();
    bool inside = false;
    for (std::size_t i = 0, j = count - 1; i < count; j = i++) {
        const Vec2& a = vertices[i];
        const Vec2& b = vertices[j];
        if (point_is_on_segment(a, b, point)) {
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

bool polygons_touch_or_overlap(const std::vector<Vec2>& a, const std::vector<Vec2>& b) {
    for (std::size_t ia = 0; ia < a.size(); ++ia) {
        const Vec2& a0 = a[ia];
        const Vec2& a1 = a[(ia + 1) % a.size()];
        for (std::size_t ib = 0; ib < b.size(); ++ib) {
            const Vec2& b0 = b[ib];
            const Vec2& b1 = b[(ib + 1) % b.size()];
            if (segments_have_proper_intersection(a0, a1, b0, b1) ||
                point_is_on_segment(a0, a1, b0) ||
                point_is_on_segment(a0, a1, b1) ||
                point_is_on_segment(b0, b1, a0) ||
                point_is_on_segment(b0, b1, a1)) {
                return true;
            }
        }
    }
    for (const Vec2& vertex : a) {
        if (point_inside_or_on_polygon(b, vertex)) {
            return true;
        }
    }
    for (const Vec2& vertex : b) {
        if (point_inside_or_on_polygon(a, vertex)) {
            return true;
        }
    }
    return false;
}

std::size_t local_coeff_index_2d(int p, int q, int coeff_count_x, int coeff_count_y) {
    const int span_x = (coeff_count_x - 1) / 2;
    const int span_y = (coeff_count_y - 1) / 2;
    return static_cast<std::size_t>((q + span_y) * coeff_count_x + (p + span_x));
}

Matrix scalar_identity_matrix(Complex value, std::size_t n) {
    Matrix out(n, n);
    auto& data = out.data();
    for (std::size_t i = 0; i < n; ++i) {
        data[i * n + i] = value;
    }
    return out;
}

bool complex_close(Complex a, Complex b, Real tol = Real{1e-12}) {
    const Real scale = std::max({Real{1.0}, std::abs(a), std::abs(b)});
    return std::abs(a - b) <= tol * scale;
}

std::uint64_t hash_mix(std::uint64_t seed, std::uint64_t value) {
    seed ^= value + std::uint64_t{0x9e3779b97f4a7c15} + (seed << 6) + (seed >> 2);
    return seed;
}

std::uint64_t hash_real(Real value) {
    std::uint64_t bits{};
    std::memcpy(&bits, &value, std::min(sizeof(bits), sizeof(value)));
    return bits;
}

std::uint64_t hash_int(std::uint64_t seed, std::uint64_t value) {
    return hash_mix(seed, value);
}

std::uint64_t hash_real_value(std::uint64_t seed, Real value) {
    return hash_mix(seed, hash_real(value));
}

std::uint64_t pattern_geometry_fingerprint(const PatternedLayer2D& layer,
                                           int sample_count_x,
                                           int sample_count_y,
                                           int coeff_count_x,
                                           int coeff_count_y) {
    std::uint64_t seed = std::uint64_t{1469598103934665603};
    seed = hash_int(seed, static_cast<std::uint64_t>(sample_count_x));
    seed = hash_int(seed, static_cast<std::uint64_t>(sample_count_y));
    seed = hash_int(seed, static_cast<std::uint64_t>(coeff_count_x));
    seed = hash_int(seed, static_cast<std::uint64_t>(coeff_count_y));
    seed = hash_real_value(seed, layer.period_x_um);
    seed = hash_real_value(seed, layer.period_y_um);
    seed = hash_int(seed, static_cast<std::uint64_t>(layer.regions.size()));
    for (const auto& region : layer.regions) {
        seed = hash_int(seed, static_cast<std::uint64_t>(region.shape));
        seed = hash_real_value(seed, region.center.x);
        seed = hash_real_value(seed, region.center.y);
        seed = hash_real_value(seed, region.angle_deg);
        seed = hash_real_value(seed, region.radius_um);
        seed = hash_real_value(seed, region.halfwidth_x_um);
        seed = hash_real_value(seed, region.halfwidth_y_um);
        seed = hash_int(seed, static_cast<std::uint64_t>(region.vertices.size()));
        for (const auto& vertex : region.vertices) {
            seed = hash_real_value(seed, vertex.x);
            seed = hash_real_value(seed, vertex.y);
        }
    }
    return seed;
}

int patterned_coeff_count_x(const HarmonicBasis& basis) {
    return 4 * basis.order_x + 1;
}

int patterned_coeff_count_y(const HarmonicBasis& basis) {
    return 4 * basis.order_y + 1;
}

Complex reciprocal_scalar_value(Complex value, const char* context) {
    if (std::abs(value) == Real{0.0}) {
        throw std::runtime_error(std::string(context) + " scalar value is singular");
    }
    return Complex{1.0, 0.0} / value;
}

template <typename CoeffFn>
Matrix scalar_convolution_from_coefficients(const HarmonicBasis& basis, CoeffFn&& coeff_fn) {
    const int coeff_count_x = 4 * basis.order_x + 1;
    const int coeff_count_y = 4 * basis.order_y + 1;
    const int span_x = (coeff_count_x - 1) / 2;
    const int span_y = (coeff_count_y - 1) / 2;
    std::vector<Complex> coeffs(
        static_cast<std::size_t>(coeff_count_x * coeff_count_y),
        Complex{});
    for (int q = -span_y; q <= span_y; ++q) {
        for (int p = -span_x; p <= span_x; ++p) {
            coeffs[local_coeff_index_2d(p, q, coeff_count_x, coeff_count_y)] =
                coeff_fn(p, q);
        }
    }
    return conv_matrix_2d(coeffs, coeff_count_x, coeff_count_y, basis);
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
    Tensor3 eps_delta{};
    Tensor3 mu_delta{};
};

Tensor3 tensor_difference(const Tensor3& a, const Tensor3& b) {
    Tensor3 out;
    for (std::size_t i = 0; i < out.v.size(); ++i) {
        out.v[i] = a.v[i] - b.v[i];
    }
    return out;
}

void add_tensor_in_place(Tensor3& a, const Tensor3& b) {
    for (std::size_t i = 0; i < a.v.size(); ++i) {
        a.v[i] += b.v[i];
    }
}

Matrix scalar_region_deltas_convolution(const HarmonicBasis& basis,
                                        Real period_x_um,
                                        Real period_y_um,
                                        const std::vector<ScalarRegionDelta>& terms,
                                        Complex background) {
    const int coeff_count_x = 4 * basis.order_x + 1;
    const int coeff_count_y = 4 * basis.order_y + 1;
    const int span_x = (coeff_count_x - 1) / 2;
    const int span_y = (coeff_count_y - 1) / 2;
    std::vector<Complex> coeffs(
        static_cast<std::size_t>(coeff_count_x * coeff_count_y),
        Complex{});
    for (int q = -span_y; q <= span_y; ++q) {
        for (int p = -span_x; p <= span_x; ++p) {
            Complex value = (p == 0 && q == 0) ? background : Complex{};
            for (const auto& term : terms) {
                value += term.delta * region_indicator_coefficient(
                    p,
                    q,
                    period_x_um,
                    period_y_um,
                    *term.region);
            }
            coeffs[local_coeff_index_2d(p, q, coeff_count_x, coeff_count_y)] = value;
        }
    }
    return conv_matrix_2d(coeffs, coeff_count_x, coeff_count_y, basis);
}

Matrix tensor_region_deltas_component_convolution(const HarmonicBasis& basis,
                                                  Real period_x_um,
                                                  Real period_y_um,
                                                  const std::vector<TensorRegionDelta>& terms,
                                                  const Tensor3& background,
                                                  std::size_t row,
                                                  std::size_t col,
                                                  bool epsilon_component) {
    return scalar_convolution_from_coefficients(basis, [&](int dm, int dn) {
        Complex value = (dm == 0 && dn == 0) ? background(row, col) : Complex{};
        for (const auto& term : terms) {
            const Tensor3& delta = epsilon_component ? term.eps_delta : term.mu_delta;
            value += delta(row, col) * region_indicator_coefficient(
                dm,
                dn,
                period_x_um,
                period_y_um,
                *term.region);
        }
        return value;
    });
}

void fill_direct_tensor_factorization(TensorFourierMatrices& tensors) {
    tensors.li_eps_q = tensors.eps;
    tensors.li_mu_q = tensors.mu;
    tensors.li_eps_q_zz_inverse = inverse(tensors.li_eps_q[2][2]);
    tensors.li_mu_q_zz_inverse = inverse(tensors.li_mu_q[2][2]);
}

TensorFourierMatrices tensor_region_deltas_tensors(const HarmonicBasis& basis,
                                                   Real period_x_um,
                                                   Real period_y_um,
                                                   const Tensor3& eps_background,
                                                   const Tensor3& mu_background,
                                                   const std::vector<TensorRegionDelta>& terms) {
    TensorFourierMatrices tensors;
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            tensors.eps[r][c] = tensor_region_deltas_component_convolution(
                basis,
                period_x_um,
                period_y_um,
                terms,
                eps_background,
                r,
                c,
                true);
            tensors.mu[r][c] = tensor_region_deltas_component_convolution(
                basis,
                period_x_um,
                period_y_um,
                terms,
                mu_background,
                r,
                c,
                false);
        }
    }
    fill_direct_tensor_factorization(tensors);
    return tensors;
}

Matrix scalar_regions_convolution(const HarmonicBasis& basis,
                                  Real period_x_um,
                                  Real period_y_um,
                                  const std::vector<ScalarRegionValue>& regions,
                                  Complex background) {
    const int coeff_count_x = 4 * basis.order_x + 1;
    const int coeff_count_y = 4 * basis.order_y + 1;
    const int span_x = (coeff_count_x - 1) / 2;
    const int span_y = (coeff_count_y - 1) / 2;
    std::vector<Complex> coeffs(
        static_cast<std::size_t>(coeff_count_x * coeff_count_y),
        Complex{});
    for (int q = -span_y; q <= span_y; ++q) {
        for (int p = -span_x; p <= span_x; ++p) {
            Complex value = (p == 0 && q == 0) ? background : Complex{};
            for (const auto& region : regions) {
                value += (region.value - background) * region_indicator_coefficient(
                    p,
                    q,
                    period_x_um,
                    period_y_um,
                    *region.region);
            }
            coeffs[local_coeff_index_2d(p, q, coeff_count_x, coeff_count_y)] = value;
        }
    }
    return conv_matrix_2d(coeffs, coeff_count_x, coeff_count_y, basis);
}

Matrix scalar_region_convolution(const HarmonicBasis& basis,
                                 Real period_x_um,
                                 Real period_y_um,
                                 const PatternRegion& region,
                                 Complex background,
                                 Complex inclusion) {
    return scalar_regions_convolution(
        basis,
        period_x_um,
        period_y_um,
        std::vector<ScalarRegionValue>{{&region, inclusion}},
        background);
}

bool circle_is_inside_axis_aligned_rectangle(const PatternRegion& circle,
                                             const PatternRegion& rectangle) {
    if (rectangle.shape != PatternRegionShape::Rectangle ||
        circle.shape != PatternRegionShape::Circle ||
        std::abs(rectangle.angle_deg) > Real{1e-12}) {
        return false;
    }
    return std::abs(circle.center.x - rectangle.center.x) + circle.radius_um <=
               rectangle.halfwidth_x_um + Real{1e-12} &&
           std::abs(circle.center.y - rectangle.center.y) + circle.radius_um <=
               rectangle.halfwidth_y_um + Real{1e-12};
}

bool circle_is_inside_circle(const PatternRegion& inner,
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
        inner.radius_um,
        outer.radius_um});
    return distance + inner.radius_um <= outer.radius_um + Real{1e-12} * scale;
}

bool point_is_inside_rectangle_with_tolerance(const PatternRegion& rectangle, Vec2 point) {
    const Real theta = -deg_to_rad(rectangle.angle_deg);
    const Real dx = point.x - rectangle.center.x;
    const Real dy = point.y - rectangle.center.y;
    const Real xr = dx * std::cos(theta) - dy * std::sin(theta);
    const Real yr = dx * std::sin(theta) + dy * std::cos(theta);
    const Real scale = std::max({
        Real{1.0},
        std::abs(rectangle.center.x),
        std::abs(rectangle.center.y),
        rectangle.halfwidth_x_um,
        rectangle.halfwidth_y_um});
    const Real tol = Real{1e-12} * scale;
    return std::abs(xr) <= rectangle.halfwidth_x_um + tol &&
           std::abs(yr) <= rectangle.halfwidth_y_um + tol;
}

Vec2 rectangle_corner(const PatternRegion& rectangle, Real sx, Real sy) {
    const Real theta = deg_to_rad(rectangle.angle_deg);
    const Real ca = std::cos(theta);
    const Real sa = std::sin(theta);
    const Real local_x = sx * rectangle.halfwidth_x_um;
    const Real local_y = sy * rectangle.halfwidth_y_um;
    return {
        rectangle.center.x + local_x * ca - local_y * sa,
        rectangle.center.y + local_x * sa + local_y * ca};
}

std::vector<Vec2> rectangle_vertices(const PatternRegion& rectangle) {
    return {
        rectangle_corner(rectangle, Real{-1.0}, Real{-1.0}),
        rectangle_corner(rectangle, Real{1.0}, Real{-1.0}),
        rectangle_corner(rectangle, Real{1.0}, Real{1.0}),
        rectangle_corner(rectangle, Real{-1.0}, Real{1.0}),
    };
}

Real point_segment_distance(Vec2 a, Vec2 b, Vec2 p) {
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

std::vector<Vec2> region_boundary_vertices(const PatternRegion& region) {
    if (region.shape == PatternRegionShape::Rectangle) {
        return rectangle_vertices(region);
    }
    if (region.shape == PatternRegionShape::Polygon) {
        return region.vertices;
    }
    return {};
}

bool circle_touches_or_overlaps_polygon(const PatternRegion& circle,
                                        const std::vector<Vec2>& vertices) {
    const Real scale = std::max({
        Real{1.0},
        std::abs(circle.center.x),
        std::abs(circle.center.y),
        circle.radius_um});
    const Real tol = Real{1e-12} * scale;
    if (point_inside_or_on_polygon(vertices, circle.center)) {
        return true;
    }
    for (const Vec2& vertex : vertices) {
        if (std::hypot(vertex.x - circle.center.x, vertex.y - circle.center.y) <=
            circle.radius_um + tol) {
            return true;
        }
    }
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        if (point_segment_distance(
                vertices[i],
                vertices[(i + 1) % vertices.size()],
                circle.center) <= circle.radius_um + tol) {
            return true;
        }
    }
    return false;
}

bool regions_touch_or_overlap(const PatternRegion& a, const PatternRegion& b) {
    if (a.shape == PatternRegionShape::Circle && b.shape == PatternRegionShape::Circle) {
        const Real scale = std::max({
            Real{1.0},
            std::abs(a.center.x),
            std::abs(a.center.y),
            std::abs(b.center.x),
            std::abs(b.center.y),
            a.radius_um,
            b.radius_um});
        const Real tol = Real{1e-12} * scale;
        return std::hypot(a.center.x - b.center.x, a.center.y - b.center.y) <=
               a.radius_um + b.radius_um + tol;
    }
    if (a.shape == PatternRegionShape::Circle) {
        return circle_touches_or_overlaps_polygon(a, region_boundary_vertices(b));
    }
    if (b.shape == PatternRegionShape::Circle) {
        return circle_touches_or_overlaps_polygon(b, region_boundary_vertices(a));
    }
    return polygons_touch_or_overlap(region_boundary_vertices(a), region_boundary_vertices(b));
}

bool region_fits_periodic_cell(const PatternRegion& region,
                               Real period_x_um,
                               Real period_y_um) {
    const Real tol = Real{1e-12} * std::max({Real{1.0}, period_x_um, period_y_um});
    const Real x_min = -Real{0.5} * period_x_um;
    const Real x_max = Real{0.5} * period_x_um;
    const Real y_min = -Real{0.5} * period_y_um;
    const Real y_max = Real{0.5} * period_y_um;
    if (region.shape == PatternRegionShape::Circle) {
        return region.center.x - region.radius_um >= x_min - tol &&
               region.center.x + region.radius_um <= x_max + tol &&
               region.center.y - region.radius_um >= y_min - tol &&
               region.center.y + region.radius_um <= y_max + tol;
    }
    const std::vector<Vec2> vertices = region_boundary_vertices(region);
    for (const auto& vertex : vertices) {
        if (vertex.x < x_min - tol || vertex.x > x_max + tol ||
            vertex.y < y_min - tol || vertex.y > y_max + tol) {
            return false;
        }
    }
    return true;
}

bool region_is_simple_for_analytic_union(const PatternRegion& region,
                                         Real period_x_um,
                                         Real period_y_um) {
    if (!region_fits_periodic_cell(region, period_x_um, period_y_um)) {
        return false;
    }
    if (region.shape == PatternRegionShape::Polygon) {
        return !polygon_has_proper_self_intersection(region.vertices);
    }
    return true;
}

bool all_regions_are_simple_for_analytic(const PatternedLayer2D& layer) {
    for (const auto& region : layer.regions) {
        if (!region_is_simple_for_analytic_union(
                region,
                layer.period_x_um,
                layer.period_y_um)) {
            return false;
        }
    }
    return true;
}

bool can_use_disjoint_regions_analytic(const PatternedLayer2D& layer) {
    for (std::size_t i = 0; i < layer.regions.size(); ++i) {
        const PatternRegion& region = layer.regions[i];
        if (!region_is_simple_for_analytic_union(
                region,
                layer.period_x_um,
                layer.period_y_um)) {
            return false;
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (regions_touch_or_overlap(layer.regions[j], region)) {
                return false;
            }
        }
    }
    return true;
}

bool circle_is_inside_rectangle(const PatternRegion& circle, const PatternRegion& rectangle) {
    if (circle.shape != PatternRegionShape::Circle ||
        rectangle.shape != PatternRegionShape::Rectangle) {
        return false;
    }
    const Real theta = -deg_to_rad(rectangle.angle_deg);
    const Real dx = circle.center.x - rectangle.center.x;
    const Real dy = circle.center.y - rectangle.center.y;
    const Real xr = dx * std::cos(theta) - dy * std::sin(theta);
    const Real yr = dx * std::sin(theta) + dy * std::cos(theta);
    const Real scale = std::max({
        Real{1.0},
        std::abs(rectangle.center.x),
        std::abs(rectangle.center.y),
        rectangle.halfwidth_x_um,
        rectangle.halfwidth_y_um,
        circle.radius_um});
    const Real tol = Real{1e-12} * scale;
    return std::abs(xr) + circle.radius_um <= rectangle.halfwidth_x_um + tol &&
           std::abs(yr) + circle.radius_um <= rectangle.halfwidth_y_um + tol;
}

bool vertices_are_inside_circle(const std::vector<Vec2>& vertices, const PatternRegion& circle) {
    const Real scale = std::max({
        Real{1.0},
        std::abs(circle.center.x),
        std::abs(circle.center.y),
        circle.radius_um});
    const Real tol = Real{1e-12} * scale;
    for (const Vec2& vertex : vertices) {
        if (std::hypot(vertex.x - circle.center.x, vertex.y - circle.center.y) >
            circle.radius_um + tol) {
            return false;
        }
    }
    return true;
}

bool vertices_are_inside_rectangle(const std::vector<Vec2>& vertices,
                                   const PatternRegion& rectangle) {
    for (const Vec2& vertex : vertices) {
        if (!point_is_inside_rectangle_with_tolerance(rectangle, vertex)) {
            return false;
        }
    }
    return true;
}

bool polygon_vertices_are_inside_polygon(const std::vector<Vec2>& inner,
                                         const std::vector<Vec2>& outer) {
    for (const Vec2& vertex : inner) {
        if (!point_inside_or_on_polygon(outer, vertex)) {
            return false;
        }
    }
    for (std::size_t i = 0; i < inner.size(); ++i) {
        const Vec2& a0 = inner[i];
        const Vec2& a1 = inner[(i + 1) % inner.size()];
        for (std::size_t j = 0; j < outer.size(); ++j) {
            const Vec2& b0 = outer[j];
            const Vec2& b1 = outer[(j + 1) % outer.size()];
            if (segments_have_proper_intersection(a0, a1, b0, b1)) {
                return false;
            }
        }
    }
    return true;
}

bool circle_is_inside_polygon(const PatternRegion& circle,
                              const std::vector<Vec2>& polygon_vertices) {
    const Real scale = std::max({
        Real{1.0},
        std::abs(circle.center.x),
        std::abs(circle.center.y),
        circle.radius_um});
    const Real tol = Real{1e-12} * scale;
    if (!point_inside_or_on_polygon(polygon_vertices, circle.center)) {
        return false;
    }
    for (std::size_t i = 0; i < polygon_vertices.size(); ++i) {
        if (point_segment_distance(
                polygon_vertices[i],
                polygon_vertices[(i + 1) % polygon_vertices.size()],
                circle.center) < circle.radius_um - tol) {
            return false;
        }
    }
    return true;
}

bool region_contains_region(const PatternRegion& inner, const PatternRegion& outer) {
    if (outer.shape == PatternRegionShape::Circle) {
        if (inner.shape == PatternRegionShape::Circle) {
            return circle_is_inside_circle(inner, outer);
        }
        return vertices_are_inside_circle(region_boundary_vertices(inner), outer);
    }

    if (outer.shape == PatternRegionShape::Rectangle) {
        if (inner.shape == PatternRegionShape::Circle) {
            return circle_is_inside_rectangle(inner, outer);
        }
        return vertices_are_inside_rectangle(region_boundary_vertices(inner), outer);
    }

    const std::vector<Vec2>& outer_vertices = outer.vertices;
    if (inner.shape == PatternRegionShape::Circle) {
        return circle_is_inside_polygon(inner, outer_vertices);
    }
    return polygon_vertices_are_inside_polygon(region_boundary_vertices(inner), outer_vertices);
}

bool build_tensor_laminar_region_terms(const PatternedLayer2D& layer,
                                       Real wavelength_um,
                                       Tensor3* eps_background,
                                       Tensor3* mu_background,
                                       std::vector<TensorRegionDelta>* terms) {
    const auto [background_eps_tensor, background_mu_tensor] =
        layer.background.tensors(wavelength_um);
    *eps_background = background_eps_tensor;
    *mu_background = background_mu_tensor;
    terms->clear();
    terms->reserve(layer.regions.size());

    for (const auto& region : layer.regions) {
        if (!region_is_simple_for_analytic_union(
                region,
                layer.period_x_um,
                layer.period_y_um)) {
            return false;
        }

        const auto [eps_region, mu_region] = region.material.tensors(wavelength_um);
        Tensor3 eps_base = *eps_background;
        Tensor3 mu_base = *mu_background;
        std::vector<TensorRegionDelta> next_terms;
        next_terms.reserve(terms->size() + 1);

        for (const auto& term : *terms) {
            const PatternRegion& existing = *term.region;
            if (!regions_touch_or_overlap(existing, region)) {
                next_terms.push_back(term);
                continue;
            }
            if (region_contains_region(existing, region)) {
                continue;
            }
            if (region_contains_region(region, existing)) {
                add_tensor_in_place(eps_base, term.eps_delta);
                add_tensor_in_place(mu_base, term.mu_delta);
                next_terms.push_back(term);
                continue;
            }
            return false;
        }

        next_terms.push_back({
            &region,
            tensor_difference(eps_region, eps_base),
            tensor_difference(mu_region, mu_base),
        });
        *terms = std::move(next_terms);
    }

    return true;
}

std::vector<ScalarRegionValue> reciprocal_region_values(
    const std::vector<ScalarRegionValue>& regions,
    const char* context) {
    std::vector<ScalarRegionValue> out;
    out.reserve(regions.size());
    for (const auto& region : regions) {
        out.push_back({region.region, reciprocal_scalar_value(region.value, context)});
    }
    return out;
}

enum class ScalarMaterialQuantity {
    Epsilon,
    Mu,
};

bool scalar_material_quantity_value(const Material& material,
                                    Real wavelength_um,
                                    ScalarMaterialQuantity quantity,
                                    Complex* value) {
    const auto [eps, mu] = material.tensors(wavelength_um);
    if (quantity == ScalarMaterialQuantity::Epsilon) {
        return tensor_is_scalar(eps, value);
    }
    return tensor_is_scalar(mu, value);
}

bool scalar_material_reciprocal_quantity_value(const Material& material,
                                               Real wavelength_um,
                                               ScalarMaterialQuantity quantity,
                                               Complex* value) {
    Complex raw{};
    if (!scalar_material_quantity_value(material, wavelength_um, quantity, &raw)) {
        return false;
    }
    *value = reciprocal_scalar_value(
        raw,
        quantity == ScalarMaterialQuantity::Epsilon ? "epsilon" : "mu");
    return true;
}

template <typename ValueFn>
bool build_scalar_laminar_value_terms(const PatternedLayer2D& layer,
                                      Real wavelength_um,
                                      ValueFn&& value_fn,
                                      Complex* background,
                                      std::vector<ScalarRegionDelta>* terms) {
    if (!value_fn(layer.background, wavelength_um, background)) {
        return false;
    }

    terms->clear();
    terms->reserve(layer.regions.size());

    for (const auto& region : layer.regions) {
        if (!region_is_simple_for_analytic_union(
                region,
                layer.period_x_um,
                layer.period_y_um)) {
            return false;
        }

        Complex region_value{};
        if (!value_fn(region.material, wavelength_um, &region_value)) {
            return false;
        }

        Complex base = *background;
        std::vector<ScalarRegionDelta> next_terms;
        next_terms.reserve(terms->size() + 1);

        for (const auto& term : *terms) {
            const PatternRegion& existing = *term.region;
            if (!regions_touch_or_overlap(existing, region)) {
                next_terms.push_back(term);
                continue;
            }
            if (region_contains_region(existing, region)) {
                continue;
            }
            if (region_contains_region(region, existing)) {
                base += term.delta;
                next_terms.push_back(term);
                continue;
            }
            return false;
        }

        next_terms.push_back({&region, region_value - base});
        *terms = std::move(next_terms);
    }

    return true;
}

bool build_scalar_laminar_region_terms(const PatternedLayer2D& layer,
                                       Real wavelength_um,
                                       Complex* eps_background,
                                       Complex* mu_background,
                                       std::vector<ScalarRegionDelta>* eps_terms,
                                       std::vector<ScalarRegionDelta>* mu_terms) {
    const auto [background_eps_tensor, background_mu_tensor] =
        layer.background.tensors(wavelength_um);
    if (!tensor_is_scalar(background_eps_tensor, eps_background) ||
        !tensor_is_scalar(background_mu_tensor, mu_background)) {
        return false;
    }

    eps_terms->clear();
    mu_terms->clear();
    eps_terms->reserve(layer.regions.size());
    mu_terms->reserve(layer.regions.size());

    for (const auto& region : layer.regions) {
        if (!region_is_simple_for_analytic_union(
                region,
                layer.period_x_um,
                layer.period_y_um)) {
            return false;
        }

        Complex eps_region{};
        Complex mu_region{};
        const auto [eps_tensor, mu_tensor] = region.material.tensors(wavelength_um);
        if (!tensor_is_scalar(eps_tensor, &eps_region) ||
            !tensor_is_scalar(mu_tensor, &mu_region)) {
            return false;
        }

        Complex eps_base = *eps_background;
        Complex mu_base = *mu_background;
        std::vector<ScalarRegionDelta> next_eps_terms;
        std::vector<ScalarRegionDelta> next_mu_terms;
        next_eps_terms.reserve(eps_terms->size() + 1);
        next_mu_terms.reserve(mu_terms->size() + 1);

        for (std::size_t i = 0; i < eps_terms->size(); ++i) {
            const PatternRegion& existing = *(*eps_terms)[i].region;
            if (!regions_touch_or_overlap(existing, region)) {
                next_eps_terms.push_back((*eps_terms)[i]);
                next_mu_terms.push_back((*mu_terms)[i]);
                continue;
            }
            if (region_contains_region(existing, region)) {
                continue;
            }
            if (region_contains_region(region, existing)) {
                eps_base += (*eps_terms)[i].delta;
                mu_base += (*mu_terms)[i].delta;
                next_eps_terms.push_back((*eps_terms)[i]);
                next_mu_terms.push_back((*mu_terms)[i]);
                continue;
            }
            return false;
        }

        next_eps_terms.push_back({&region, eps_region - eps_base});
        next_mu_terms.push_back({&region, mu_region - mu_base});
        *eps_terms = std::move(next_eps_terms);
        *mu_terms = std::move(next_mu_terms);
    }

    return true;
}

bool rectangle_is_inside_rectangle(const PatternRegion& inner,
                                   const PatternRegion& outer) {
    if (inner.shape != PatternRegionShape::Rectangle ||
        outer.shape != PatternRegionShape::Rectangle) {
        return false;
    }
    for (const Real sx : {Real{-1.0}, Real{1.0}}) {
        for (const Real sy : {Real{-1.0}, Real{1.0}}) {
            if (!point_is_inside_rectangle_with_tolerance(
                    outer,
                    rectangle_corner(inner, sx, sy))) {
                return false;
            }
        }
    }
    return true;
}

Matrix scalar_rectangle_with_rectangle_convolution(const HarmonicBasis& basis,
                                                   Real period_x_um,
                                                   Real period_y_um,
                                                   const PatternRegion& outer_rectangle,
                                                   const PatternRegion& inner_rectangle,
                                                   Complex background,
                                                   Complex outer_value,
                                                   Complex inner_value) {
    return scalar_convolution_from_coefficients(basis, [&](int dm, int dn) {
        Complex value{};
        if (dm == 0 && dn == 0) {
            value = background;
        }
        value += (outer_value - background) * rectangle_indicator_coefficient(
                dm,
                dn,
                period_x_um,
                period_y_um,
                outer_rectangle.center.x,
                outer_rectangle.center.y,
                outer_rectangle.angle_deg,
                outer_rectangle.halfwidth_x_um,
                outer_rectangle.halfwidth_y_um);
        value += (inner_value - outer_value) * rectangle_indicator_coefficient(
                dm,
                dn,
                period_x_um,
                period_y_um,
                inner_rectangle.center.x,
                inner_rectangle.center.y,
                inner_rectangle.angle_deg,
                inner_rectangle.halfwidth_x_um,
                inner_rectangle.halfwidth_y_um);
        return value;
    });
}

bool axis_aligned_rectangle_intersection(const PatternRegion& a,
                                         const PatternRegion& b,
                                         PatternRegion* intersection) {
    constexpr Real tol = Real{1e-12};
    if (a.shape != PatternRegionShape::Rectangle ||
        b.shape != PatternRegionShape::Rectangle ||
        std::abs(a.angle_deg) > tol ||
        std::abs(b.angle_deg) > tol) {
        return false;
    }

    const Real left = std::max(
        a.center.x - a.halfwidth_x_um,
        b.center.x - b.halfwidth_x_um);
    const Real right = std::min(
        a.center.x + a.halfwidth_x_um,
        b.center.x + b.halfwidth_x_um);
    const Real bottom = std::max(
        a.center.y - a.halfwidth_y_um,
        b.center.y - b.halfwidth_y_um);
    const Real top = std::min(
        a.center.y + a.halfwidth_y_um,
        b.center.y + b.halfwidth_y_um);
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

Matrix scalar_same_value_rectangle_union_convolution(const HarmonicBasis& basis,
                                                     Real period_x_um,
                                                     Real period_y_um,
                                                     const PatternRegion& first,
                                                     const PatternRegion& second,
                                                     const PatternRegion* intersection,
                                                     Complex background,
                                                     Complex inclusion) {
    return scalar_convolution_from_coefficients(basis, [&](int dm, int dn) {
        Complex indicator =
            rectangle_indicator_coefficient(
                    dm,
                    dn,
                    period_x_um,
                    period_y_um,
                    first.center.x,
                    first.center.y,
                    first.angle_deg,
                    first.halfwidth_x_um,
                    first.halfwidth_y_um) +
            rectangle_indicator_coefficient(
                    dm,
                    dn,
                    period_x_um,
                    period_y_um,
                    second.center.x,
                    second.center.y,
                    second.angle_deg,
                    second.halfwidth_x_um,
                    second.halfwidth_y_um);
        if (intersection != nullptr) {
            indicator -= rectangle_indicator_coefficient(
                    dm,
                    dn,
                    period_x_um,
                    period_y_um,
                    intersection->center.x,
                    intersection->center.y,
                    intersection->angle_deg,
                    intersection->halfwidth_x_um,
                    intersection->halfwidth_y_um);
        }

        Complex value{};
        if (dm == 0 && dn == 0) {
            value = background;
        }
        value += (inclusion - background) * indicator;
        return value;
    });
}

Matrix scalar_same_value_disjoint_rectangles_convolution(
    const HarmonicBasis& basis,
    Real period_x_um,
    Real period_y_um,
    const std::vector<const PatternRegion*>& rectangles,
    Complex background,
    Complex inclusion) {
    return scalar_convolution_from_coefficients(basis, [&](int dm, int dn) {
        Complex indicator{};
        for (const PatternRegion* rectangle : rectangles) {
            indicator += rectangle_indicator_coefficient(
                    dm,
                    dn,
                    period_x_um,
                    period_y_um,
                    rectangle->center.x,
                    rectangle->center.y,
                    rectangle->angle_deg,
                    rectangle->halfwidth_x_um,
                    rectangle->halfwidth_y_um);
        }

        Complex value{};
        if (dm == 0 && dn == 0) {
            value = background;
        }
        value += (inclusion - background) * indicator;
        return value;
    });
}

Matrix scalar_circle_with_circle_convolution(const HarmonicBasis& basis,
                                             Real period_x_um,
                                             Real period_y_um,
                                             const PatternRegion& outer_circle,
                                             const PatternRegion& inner_circle,
                                             Complex background,
                                             Complex outer_value,
                                             Complex inner_value) {
    return scalar_convolution_from_coefficients(basis, [&](int dm, int dn) {
        Complex value{};
        if (dm == 0 && dn == 0) {
            value = background;
        }
        value += (outer_value - background) * disk_indicator_coefficient(
                dm,
                dn,
                period_x_um,
                period_y_um,
                outer_circle.radius_um,
                outer_circle.center.x,
                outer_circle.center.y);
        value += (inner_value - outer_value) * disk_indicator_coefficient(
                dm,
                dn,
                period_x_um,
                period_y_um,
                inner_circle.radius_um,
                inner_circle.center.x,
                inner_circle.center.y);
        return value;
    });
}

Matrix scalar_rectangle_with_circle_convolution(const HarmonicBasis& basis,
                                                Real period_x_um,
                                                Real period_y_um,
                                                const PatternRegion& rectangle,
                                                const PatternRegion& circle,
                                                Complex background,
                                                Complex rectangle_value,
                                                Complex circle_value) {
    return scalar_convolution_from_coefficients(basis, [&](int dm, int dn) {
        Complex value{};
        if (dm == 0 && dn == 0) {
            value = background;
        }
        value += (rectangle_value - background) * rectangle_indicator_coefficient(
                dm,
                dn,
                period_x_um,
                period_y_um,
                rectangle.center.x,
                rectangle.center.y,
                rectangle.angle_deg,
                rectangle.halfwidth_x_um,
                rectangle.halfwidth_y_um);
        value += (circle_value - rectangle_value) * disk_indicator_coefficient(
                dm,
                dn,
                period_x_um,
                period_y_um,
                circle.radius_um,
                circle.center.x,
                circle.center.y);
        return value;
    });
}

void fill_isotropic_tensor_blocks(std::array<std::array<Matrix, 3>, 3>& blocks,
                                  const Matrix& scalar,
                                  std::size_t n) {
    const Matrix zero(n, n);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            blocks[r][c] = (r == c) ? scalar : zero;
        }
    }
}

void fill_scalar_li_2d_blocks(std::array<std::array<Matrix, 3>, 3>& q,
                              Matrix& zz_inverse,
                              const Matrix& direct_conv,
                              const Matrix& inverse_conv,
                              bool factorize_x,
                              bool factorize_y,
                              std::size_t n) {
    const Matrix inverse_rule = (factorize_x || factorize_y)
        ? inverse(inverse_conv)
        : direct_conv;
    const Matrix zero(n, n);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            q[r][c] = zero;
        }
    }
    q[0][0] = factorize_x ? inverse_rule : direct_conv;
    q[1][1] = factorize_y ? inverse_rule : direct_conv;
    q[2][2] = direct_conv;
    zz_inverse = inverse(direct_conv);
}

void fill_tensor_blocks_from_scalar_shapes(TensorFourierMatrices& tensors,
                                           const Matrix& eps_conv,
                                           const Matrix& inv_eps_conv,
                                           const Matrix& mu_conv,
                                           const Matrix& inv_mu_conv,
                                           bool factorize_x,
                                           bool factorize_y) {
    const std::size_t n = eps_conv.rows();
    fill_isotropic_tensor_blocks(tensors.eps, eps_conv, n);
    fill_isotropic_tensor_blocks(tensors.mu, mu_conv, n);
    fill_scalar_li_2d_blocks(
        tensors.li_eps_q,
        tensors.li_eps_q_zz_inverse,
        eps_conv,
        inv_eps_conv,
        factorize_x,
        factorize_y,
        n);
    fill_scalar_li_2d_blocks(
        tensors.li_mu_q,
        tensors.li_mu_q_zz_inverse,
        mu_conv,
        inv_mu_conv,
        factorize_x,
        factorize_y,
        n);
}

void fill_tensor_blocks_from_scalar_shapes_uniform_mu(TensorFourierMatrices& tensors,
                                                      const Matrix& eps_conv,
                                                      const Matrix& inv_eps_conv,
                                                      Complex mu,
                                                      bool factorize_x,
                                                      bool factorize_y) {
    if (std::abs(mu) == Real{0.0}) {
        throw std::runtime_error("uniform scalar mu block is singular");
    }
    const std::size_t n = eps_conv.rows();
    const Matrix mu_identity = scalar_identity_matrix(mu, n);
    const Matrix inv_mu_identity = scalar_identity_matrix(Complex{1.0, 0.0} / mu, n);
    fill_isotropic_tensor_blocks(tensors.eps, eps_conv, n);
    fill_isotropic_tensor_blocks(tensors.mu, mu_identity, n);
    fill_scalar_li_2d_blocks(
        tensors.li_eps_q,
        tensors.li_eps_q_zz_inverse,
        eps_conv,
        inv_eps_conv,
        factorize_x,
        factorize_y,
        n);
    fill_isotropic_tensor_blocks(tensors.li_mu_q, mu_identity, n);
    tensors.li_mu_q_zz_inverse = inv_mu_identity;
}

template <typename MuConvFn, typename InvMuConvFn>
TensorFourierMatrices scalar_shape_tensors(const Matrix& eps_conv,
                                           const Matrix& inv_eps_conv,
                                           bool has_uniform_mu,
                                           Complex uniform_mu,
                                           bool factorize_x,
                                           bool factorize_y,
                                           MuConvFn&& mu_conv_fn,
                                           InvMuConvFn&& inv_mu_conv_fn) {
    TensorFourierMatrices tensors;
    if (has_uniform_mu) {
        fill_tensor_blocks_from_scalar_shapes_uniform_mu(
            tensors,
            eps_conv,
            inv_eps_conv,
            uniform_mu,
            factorize_x,
            factorize_y);
    } else {
        const Matrix mu_conv = mu_conv_fn();
        const Matrix inv_mu_conv = (factorize_x || factorize_y) ? inv_mu_conv_fn() : mu_conv;
        fill_tensor_blocks_from_scalar_shapes(
            tensors,
            eps_conv,
            inv_eps_conv,
            mu_conv,
            inv_mu_conv,
            factorize_x,
            factorize_y);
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

Complex centered_interval_indicator_coefficient(int p,
                                                Real center_um,
                                                Real width_um,
                                                Real period_um) {
    const Real fill = width_um / period_um;
    if (p == 0) {
        return {fill, 0.0};
    }
    const Real x = pi * static_cast<Real>(p) * fill;
    const Real amplitude = std::sin(x) / (pi * static_cast<Real>(p));
    const Real phase = -two_pi * static_cast<Real>(p) * center_um / period_um;
    return {amplitude * std::cos(phase), amplitude * std::sin(phase)};
}

std::vector<Complex> interval_coefficients_2d(const std::vector<Interval1D>& intervals,
                                              Real period_um,
                                              int coeff_count_x,
                                              int coeff_count_y,
                                              Complex background,
                                              Complex inclusion,
                                              LamellarAxis axis) {
    const int span = ((axis == LamellarAxis::X) ? coeff_count_x : coeff_count_y) / 2;
    std::vector<Complex> coeffs(
        static_cast<std::size_t>(coeff_count_x * coeff_count_y),
        Complex{});
    for (int h = -span; h <= span; ++h) {
        Complex indicator{};
        for (const auto& interval : intervals) {
            const Real width = interval.end - interval.start;
            const Real center = Real{0.5} * (interval.start + interval.end);
            indicator += centered_interval_indicator_coefficient(
                h, center, width, period_um);
        }
        Complex value = h == 0 ? background : Complex{};
        value += (inclusion - background) * indicator;
        const int p = axis == LamellarAxis::X ? h : 0;
        const int q = axis == LamellarAxis::Y ? h : 0;
        coeffs[local_coeff_index_2d(p, q, coeff_count_x, coeff_count_y)] = value;
    }
    return coeffs;
}

bool try_full_height_binary_lamellar_rectangles(const PatternedLayer2D& layer,
                                                const HarmonicBasis& basis,
                                                Real wavelength_um,
                                                TensorFourierMatrices* out) {
    if (layer.regions.empty()) {
        return false;
    }

    Complex eps_background{};
    Complex mu_background{};
    const auto [background_eps_tensor, background_mu_tensor] =
        layer.background.tensors(wavelength_um);
    if (!tensor_is_scalar(background_eps_tensor, &eps_background) ||
        !tensor_is_scalar(background_mu_tensor, &mu_background)) {
        return false;
    }

    constexpr Real tol = Real{1e-12};
    const Real x_min = -Real{0.5} * layer.period_x_um;
    const Real x_max = Real{0.5} * layer.period_x_um;
    const Real full_height = Real{0.5} * layer.period_y_um;
    std::vector<Interval1D> intervals;
    Complex eps_inclusion{};
    Complex mu_inclusion{};
    bool has_inclusion = false;

    for (const auto& region : layer.regions) {
        if (region.shape != PatternRegionShape::Rectangle ||
            std::abs(region.angle_deg) > tol ||
            std::abs(region.halfwidth_y_um - full_height) >
                tol * std::max(Real{1.0}, full_height) ||
            region.halfwidth_x_um < Real{0.0}) {
            return false;
        }
        const auto [eps_tensor, mu_tensor] = region.material.tensors(wavelength_um);
        Complex eps_region{};
        Complex mu_region{};
        if (!tensor_is_scalar(eps_tensor, &eps_region) ||
            !tensor_is_scalar(mu_tensor, &mu_region)) {
            return false;
        }
        if (!has_inclusion) {
            eps_inclusion = eps_region;
            mu_inclusion = mu_region;
            has_inclusion = true;
        } else if (std::abs(eps_region - eps_inclusion) > tol ||
                   std::abs(mu_region - mu_inclusion) > tol) {
            return false;
        }
        if (region.halfwidth_x_um == Real{0.0}) {
            continue;
        }
        Interval1D interval{
            region.center.x - region.halfwidth_x_um,
            region.center.x + region.halfwidth_x_um,
        };
        if (interval.start < x_min - tol || interval.end > x_max + tol) {
            return false;
        }
        interval.start = std::max(interval.start, x_min);
        interval.end = std::min(interval.end, x_max);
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

    const int coeff_count_x = 4 * basis.order_x + 1;
    const int coeff_count_y = 4 * basis.order_y + 1;
    const auto eps_coeffs = interval_coefficients_2d(
        intervals,
        layer.period_x_um,
        coeff_count_x,
        coeff_count_y,
        eps_background,
        eps_inclusion,
        LamellarAxis::X);
    const auto inv_eps_coeffs = interval_coefficients_2d(
        intervals,
        layer.period_x_um,
        coeff_count_x,
        coeff_count_y,
        Complex{1.0, 0.0} / eps_background,
        Complex{1.0, 0.0} / eps_inclusion,
        LamellarAxis::X);

    const Matrix eps_conv = conv_matrix_2d(eps_coeffs, coeff_count_x, coeff_count_y, basis);
    const Matrix inv_eps_conv =
        conv_matrix_2d(inv_eps_coeffs, coeff_count_x, coeff_count_y, basis);

    fill_isotropic_tensor_blocks(out->eps, eps_conv, basis.size());
    const Matrix zero(basis.size(), basis.size());
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            out->li_eps_q[r][c] = zero;
            out->li_mu_q[r][c] = zero;
        }
    }
    out->li_eps_q[0][0] = inverse(inv_eps_conv);
    out->li_eps_q[1][1] = eps_conv;
    out->li_eps_q[2][2] = eps_conv;
    out->li_eps_q_zz_inverse = inverse(eps_conv);

    if (complex_close(mu_background, mu_inclusion)) {
        const Matrix mu_identity = scalar_identity_matrix(mu_background, basis.size());
        const Matrix inv_mu_identity =
            scalar_identity_matrix(Complex{1.0, 0.0} / mu_background, basis.size());
        fill_isotropic_tensor_blocks(out->mu, mu_identity, basis.size());
        out->li_mu_q[0][0] = mu_identity;
        out->li_mu_q[1][1] = mu_identity;
        out->li_mu_q[2][2] = mu_identity;
        out->li_mu_q_zz_inverse = inv_mu_identity;
    } else {
        const auto mu_coeffs = interval_coefficients_2d(
            intervals,
            layer.period_x_um,
            coeff_count_x,
            coeff_count_y,
            mu_background,
            mu_inclusion,
            LamellarAxis::X);
        const auto inv_mu_coeffs = interval_coefficients_2d(
            intervals,
            layer.period_x_um,
            coeff_count_x,
            coeff_count_y,
            Complex{1.0, 0.0} / mu_background,
            Complex{1.0, 0.0} / mu_inclusion,
            LamellarAxis::X);
        const Matrix mu_conv = conv_matrix_2d(mu_coeffs, coeff_count_x, coeff_count_y, basis);
        const Matrix inv_mu_conv =
            conv_matrix_2d(inv_mu_coeffs, coeff_count_x, coeff_count_y, basis);
        fill_isotropic_tensor_blocks(out->mu, mu_conv, basis.size());
        out->li_mu_q[0][0] = inverse(inv_mu_conv);
        out->li_mu_q[1][1] = mu_conv;
        out->li_mu_q[2][2] = mu_conv;
        out->li_mu_q_zz_inverse = inverse(mu_conv);
    }
    return true;
}

bool try_full_width_binary_lamellar_rectangles(const PatternedLayer2D& layer,
                                               const HarmonicBasis& basis,
                                               Real wavelength_um,
                                               TensorFourierMatrices* out) {
    if (layer.regions.empty()) {
        return false;
    }

    Complex eps_background{};
    Complex mu_background{};
    const auto [background_eps_tensor, background_mu_tensor] =
        layer.background.tensors(wavelength_um);
    if (!tensor_is_scalar(background_eps_tensor, &eps_background) ||
        !tensor_is_scalar(background_mu_tensor, &mu_background)) {
        return false;
    }

    constexpr Real tol = Real{1e-12};
    const Real y_min = -Real{0.5} * layer.period_y_um;
    const Real y_max = Real{0.5} * layer.period_y_um;
    const Real full_width = Real{0.5} * layer.period_x_um;
    std::vector<Interval1D> intervals;
    Complex eps_inclusion{};
    Complex mu_inclusion{};
    bool has_inclusion = false;

    for (const auto& region : layer.regions) {
        if (region.shape != PatternRegionShape::Rectangle ||
            std::abs(region.angle_deg) > tol ||
            std::abs(region.halfwidth_x_um - full_width) >
                tol * std::max(Real{1.0}, full_width) ||
            region.halfwidth_y_um < Real{0.0}) {
            return false;
        }
        const auto [eps_tensor, mu_tensor] = region.material.tensors(wavelength_um);
        Complex eps_region{};
        Complex mu_region{};
        if (!tensor_is_scalar(eps_tensor, &eps_region) ||
            !tensor_is_scalar(mu_tensor, &mu_region)) {
            return false;
        }
        if (!has_inclusion) {
            eps_inclusion = eps_region;
            mu_inclusion = mu_region;
            has_inclusion = true;
        } else if (std::abs(eps_region - eps_inclusion) > tol ||
                   std::abs(mu_region - mu_inclusion) > tol) {
            return false;
        }
        if (region.halfwidth_y_um == Real{0.0}) {
            continue;
        }
        Interval1D interval{
            region.center.y - region.halfwidth_y_um,
            region.center.y + region.halfwidth_y_um,
        };
        if (interval.start < y_min - tol || interval.end > y_max + tol) {
            return false;
        }
        interval.start = std::max(interval.start, y_min);
        interval.end = std::min(interval.end, y_max);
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

    const int coeff_count_x = 4 * basis.order_x + 1;
    const int coeff_count_y = 4 * basis.order_y + 1;
    const auto eps_coeffs = interval_coefficients_2d(
        intervals,
        layer.period_y_um,
        coeff_count_x,
        coeff_count_y,
        eps_background,
        eps_inclusion,
        LamellarAxis::Y);
    const auto inv_eps_coeffs = interval_coefficients_2d(
        intervals,
        layer.period_y_um,
        coeff_count_x,
        coeff_count_y,
        Complex{1.0, 0.0} / eps_background,
        Complex{1.0, 0.0} / eps_inclusion,
        LamellarAxis::Y);

    const Matrix eps_conv = conv_matrix_2d(eps_coeffs, coeff_count_x, coeff_count_y, basis);
    const Matrix inv_eps_conv =
        conv_matrix_2d(inv_eps_coeffs, coeff_count_x, coeff_count_y, basis);

    fill_isotropic_tensor_blocks(out->eps, eps_conv, basis.size());
    const Matrix zero(basis.size(), basis.size());
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            out->li_eps_q[r][c] = zero;
            out->li_mu_q[r][c] = zero;
        }
    }
    out->li_eps_q[0][0] = eps_conv;
    out->li_eps_q[1][1] = inverse(inv_eps_conv);
    out->li_eps_q[2][2] = eps_conv;
    out->li_eps_q_zz_inverse = inverse(eps_conv);

    if (complex_close(mu_background, mu_inclusion)) {
        const Matrix mu_identity = scalar_identity_matrix(mu_background, basis.size());
        const Matrix inv_mu_identity =
            scalar_identity_matrix(Complex{1.0, 0.0} / mu_background, basis.size());
        fill_isotropic_tensor_blocks(out->mu, mu_identity, basis.size());
        out->li_mu_q[0][0] = mu_identity;
        out->li_mu_q[1][1] = mu_identity;
        out->li_mu_q[2][2] = mu_identity;
        out->li_mu_q_zz_inverse = inv_mu_identity;
    } else {
        const auto mu_coeffs = interval_coefficients_2d(
            intervals,
            layer.period_y_um,
            coeff_count_x,
            coeff_count_y,
            mu_background,
            mu_inclusion,
            LamellarAxis::Y);
        const auto inv_mu_coeffs = interval_coefficients_2d(
            intervals,
            layer.period_y_um,
            coeff_count_x,
            coeff_count_y,
            Complex{1.0, 0.0} / mu_background,
            Complex{1.0, 0.0} / mu_inclusion,
            LamellarAxis::Y);
        const Matrix mu_conv = conv_matrix_2d(mu_coeffs, coeff_count_x, coeff_count_y, basis);
        const Matrix inv_mu_conv =
            conv_matrix_2d(inv_mu_coeffs, coeff_count_x, coeff_count_y, basis);
        fill_isotropic_tensor_blocks(out->mu, mu_conv, basis.size());
        out->li_mu_q[0][0] = mu_conv;
        out->li_mu_q[1][1] = inverse(inv_mu_conv);
        out->li_mu_q[2][2] = mu_conv;
        out->li_mu_q_zz_inverse = inverse(mu_conv);
    }
    return true;
}

} // namespace

std::vector<Vec2> regular_ellipse_vertices(Real radius_x_um,
                                           Real radius_y_um,
                                           int vertices) {
    require_positive_finite(radius_x_um, "ellipse radius_x");
    require_positive_finite(radius_y_um, "ellipse radius_y");
    checked_vertex_count(vertices);
    std::vector<Vec2> out;
    out.reserve(static_cast<std::size_t>(vertices));
    for (int i = 0; i < vertices; ++i) {
        const Real t = two_pi * static_cast<Real>(i) / static_cast<Real>(vertices);
        out.push_back({radius_x_um * std::cos(t), radius_y_um * std::sin(t)});
    }
    return out;
}

std::vector<Vec2> regular_polygon_vertices(int sides, Real radius_um) {
    if (sides < 3 || sides > 4096) {
        throw std::invalid_argument("regular polygon sides must be in [3, 4096]");
    }
    require_positive_finite(radius_um, "regular polygon radius");
    std::vector<Vec2> out;
    out.reserve(static_cast<std::size_t>(sides));
    for (int i = 0; i < sides; ++i) {
        const Real t = two_pi * static_cast<Real>(i) / static_cast<Real>(sides);
        out.push_back({radius_um * std::cos(t), radius_um * std::sin(t)});
    }
    return out;
}

std::vector<Vec2> rounded_rectangle_vertices(Real halfwidth_x_um,
                                             Real halfwidth_y_um,
                                             Real corner_radius_um,
                                             int vertices_per_corner) {
    require_positive_finite(halfwidth_x_um, "rounded rectangle halfwidth_x");
    require_positive_finite(halfwidth_y_um, "rounded rectangle halfwidth_y");
    if (!(corner_radius_um >= Real{0.0}) || !std::isfinite(corner_radius_um)) {
        throw std::invalid_argument(
            "rounded rectangle corner_radius must be finite and non-negative");
    }
    const Real max_radius = std::min(halfwidth_x_um, halfwidth_y_um);
    if (corner_radius_um > max_radius) {
        throw std::invalid_argument("rounded rectangle corner_radius exceeds the smaller halfwidth");
    }
    checked_vertex_count(vertices_per_corner, 4);
    if (corner_radius_um == Real{0.0}) {
        return {
            {halfwidth_x_um, halfwidth_y_um},
            {-halfwidth_x_um, halfwidth_y_um},
            {-halfwidth_x_um, -halfwidth_y_um},
            {halfwidth_x_um, -halfwidth_y_um},
        };
    }

    std::vector<Vec2> out;
    out.reserve(static_cast<std::size_t>(4 * vertices_per_corner));
    const std::array<Vec2, 4> centers = {{
        {halfwidth_x_um - corner_radius_um, halfwidth_y_um - corner_radius_um},
        {-halfwidth_x_um + corner_radius_um, halfwidth_y_um - corner_radius_um},
        {-halfwidth_x_um + corner_radius_um, -halfwidth_y_um + corner_radius_um},
        {halfwidth_x_um - corner_radius_um, -halfwidth_y_um + corner_radius_um},
    }};
    const std::array<Real, 4> start_angles = {{
        Real{0.0},
        Real{0.5} * pi,
        pi,
        Real{1.5} * pi,
    }};
    for (std::size_t corner = 0; corner < centers.size(); ++corner) {
        for (int i = 0; i < vertices_per_corner; ++i) {
            const Real t = start_angles[corner] +
                Real{0.5} * pi * static_cast<Real>(i) /
                    static_cast<Real>(std::max(vertices_per_corner - 1, 1));
            out.push_back({
                centers[corner].x + corner_radius_um * std::cos(t),
                centers[corner].y + corner_radius_um * std::sin(t),
            });
        }
    }
    return out;
}

std::vector<Vec2> capsule_vertices(Real length_um,
                                   Real radius_um,
                                   int vertices_per_cap) {
    require_positive_finite(length_um, "capsule length");
    require_positive_finite(radius_um, "capsule radius");
    if (length_um < Real{2.0} * radius_um) {
        throw std::invalid_argument("capsule length must be at least 2 * radius");
    }
    checked_vertex_count(vertices_per_cap, 2);
    const Real center = Real{0.5} * length_um - radius_um;
    std::vector<Vec2> out;
    out.reserve(static_cast<std::size_t>(2 * vertices_per_cap));
    for (int i = 0; i < vertices_per_cap; ++i) {
        const Real t = -Real{0.5} * pi +
            pi * static_cast<Real>(i) /
                static_cast<Real>(std::max(vertices_per_cap - 1, 1));
        out.push_back({center + radius_um * std::cos(t), radius_um * std::sin(t)});
    }
    for (int i = 0; i < vertices_per_cap; ++i) {
        const Real t = Real{0.5} * pi +
            pi * static_cast<Real>(i) /
                static_cast<Real>(std::max(vertices_per_cap - 1, 1));
        out.push_back({-center + radius_um * std::cos(t), radius_um * std::sin(t)});
    }
    return out;
}

PatternRegion PatternRegion::circle(Material material, Vec2 center, Real radius_um) {
    PatternRegion out;
    out.shape = PatternRegionShape::Circle;
    out.material = std::move(material);
    out.center = center;
    out.radius_um = radius_um;
    validate_region(out);
    return out;
}

PatternRegion PatternRegion::rectangle(Material material,
                                       Vec2 center,
                                       Real angle_deg,
                                       Vec2 halfwidths_um) {
    PatternRegion out;
    out.shape = PatternRegionShape::Rectangle;
    out.material = std::move(material);
    out.center = center;
    out.angle_deg = angle_deg;
    out.halfwidth_x_um = halfwidths_um.x;
    out.halfwidth_y_um = halfwidths_um.y;
    validate_region(out);
    return out;
}

PatternRegion PatternRegion::polygon(Material material,
                                     Vec2 center,
                                     Real angle_deg,
                                     std::vector<Vec2> vertices) {
    PatternRegion out;
    out.shape = PatternRegionShape::Polygon;
    out.material = std::move(material);
    out.center = center;
    out.angle_deg = angle_deg;
    out.vertices.reserve(vertices.size());
    const Real theta = deg_to_rad(angle_deg);
    for (const auto& v : vertices) {
        const Real xr = v.x * std::cos(theta) - v.y * std::sin(theta);
        const Real yr = v.x * std::sin(theta) + v.y * std::cos(theta);
        out.vertices.push_back({center.x + xr, center.y + yr});
    }
    validate_region(out);
    return out;
}

bool point_inside_region(const PatternRegion& region, Real x_um, Real y_um) {
    switch (region.shape) {
    case PatternRegionShape::Circle:
        return inside_circle(region, x_um, y_um);
    case PatternRegionShape::Rectangle:
        return inside_rectangle(region, x_um, y_um);
    case PatternRegionShape::Polygon:
        return inside_polygon(region, x_um, y_um);
    }
    return false;
}

int recommended_pattern_sample_count(const HarmonicBasis& basis) {
    const int required_x = 4 * basis.order_x + 1;
    const int required_y = 4 * basis.order_y + 1;
    const int recommended_x = 8 * basis.order_x + 1;
    const int recommended_y = 8 * basis.order_y + 1;
    return std::max({required_x, required_y, recommended_x, recommended_y, 65});
}

bool tensor_material_boundary_at_wavelength(const PatternedLayer2D& layer, Real wavelength_um) {
    if (layer.regions.empty()) {
        return false;
    }
    const auto [background_eps, background_mu] = layer.background.tensors(wavelength_um);
    if (!tensor_is_scalar(background_eps) || !tensor_is_scalar(background_mu)) {
        return true;
    }
    for (const auto& region : layer.regions) {
        const auto [eps, mu] = region.material.tensors(wavelength_um);
        if (!tensor_is_scalar(eps) || !tensor_is_scalar(mu)) {
            return true;
        }
    }
    return false;
}

int recommended_tensor_pattern_sample_count(const HarmonicBasis& basis) {
    const int order = std::max(basis.order_x, basis.order_y);
    return std::max({recommended_pattern_sample_count(basis), 16 * order + 1, 129});
}

int recommended_pol_pattern_sample_count(const HarmonicBasis& basis) {
    const int order = std::max(basis.order_x, basis.order_y);
    return std::max({recommended_pattern_sample_count(basis), 16 * order + 1, 129});
}

int recommended_pattern_sample_count(const PatternedLayer2D& layer,
                                     const HarmonicBasis& basis,
                                     Real wavelength_um) {
    if (tensor_material_boundary_at_wavelength(layer, wavelength_um)) {
        return recommended_tensor_pattern_sample_count(basis);
    }
    if (basis.order_x > 0 && basis.order_y > 0 && !layer.regions.empty()) {
        return recommended_pol_pattern_sample_count(basis);
    }
    return recommended_pattern_sample_count(basis);
}

std::size_t checked_pattern_sample_total(int samples_x, int samples_y) {
    if (samples_x <= 0 || samples_y <= 0) {
        throw std::invalid_argument("patterned layer sample counts must be positive");
    }
    return checked_product(
        static_cast<std::size_t>(samples_x),
        static_cast<std::size_t>(samples_y),
        "patterned layer sample grid");
}

const Material& patterned_material_at(const PatternedLayer2D& layer, Real x, Real y) {
    for (auto it = layer.regions.rbegin(); it != layer.regions.rend(); ++it) {
        if (point_inside_region(*it, x, y)) {
            return it->material;
        }
    }
    return layer.background;
}

std::size_t patterned_material_slot_at(const PatternedLayer2D& layer, Real x, Real y) {
    for (std::size_t offset = 0; offset < layer.regions.size(); ++offset) {
        const std::size_t region_index = layer.regions.size() - 1 - offset;
        if (point_inside_region(layer.regions[region_index], x, y)) {
            return region_index + 1;
        }
    }
    return 0;
}

std::pair<std::vector<Tensor3>, std::vector<Tensor3>> patterned_slot_tensors(
    const PatternedLayer2D& layer,
    Real wavelength_um) {
    std::vector<Tensor3> eps;
    std::vector<Tensor3> mu;
    eps.reserve(layer.regions.size() + 1);
    mu.reserve(layer.regions.size() + 1);
    const auto [background_eps, background_mu] = layer.background.tensors(wavelength_um);
    eps.push_back(background_eps);
    mu.push_back(background_mu);
    for (const auto& region : layer.regions) {
        const auto [region_eps, region_mu] = region.material.tensors(wavelength_um);
        eps.push_back(region_eps);
        mu.push_back(region_mu);
    }
    return {std::move(eps), std::move(mu)};
}

bool geometry_cache_matches_layer(const PatternedLayer2D& layer,
                                  const HarmonicBasis& basis,
                                  Real wavelength_um,
                                  const PatternedLayer2DGeometryCache& cache) {
    const int coeff_count_x = patterned_coeff_count_x(basis);
    const int coeff_count_y = patterned_coeff_count_y(basis);
    const int recommended = recommended_pattern_sample_count(layer, basis, wavelength_um);
    const int samples_x = layer.sample_count_x > 0 ? layer.sample_count_x : recommended;
    const int samples_y = layer.sample_count_y > 0 ? layer.sample_count_y : recommended;
    return cache.material_slot_count == layer.regions.size() + 1 &&
           cache.sample_count_x == samples_x &&
           cache.sample_count_y == samples_y &&
           cache.coeff_count_x == coeff_count_x &&
           cache.coeff_count_y == coeff_count_y &&
           cache.sample_material_indices.size() ==
               checked_pattern_sample_total(cache.sample_count_x, cache.sample_count_y) &&
           cache.material_indicator_coeffs.size() == cache.material_slot_count &&
           cache.geometry_fingerprint == pattern_geometry_fingerprint(
               layer,
               cache.sample_count_x,
               cache.sample_count_y,
               coeff_count_x,
               coeff_count_y);
}

PeriodicLayer2D sample_patterned_layer_2d_with_counts(const PatternedLayer2D& layer,
                                                      int samples_x,
                                                      int samples_y) {
    require_positive(layer.period_x_um, "patterned layer period_x");
    require_positive(layer.period_y_um, "patterned layer period_y");
    if (!std::isfinite(layer.thickness_um) || layer.thickness_um < 0.0) {
        throw std::invalid_argument("patterned layer thickness must be finite and non-negative");
    }
    const auto sample_total = checked_pattern_sample_total(samples_x, samples_y);
    PeriodicLayer2D sampled;
    sampled.sample_count_x = samples_x;
    sampled.sample_count_y = samples_y;
    sampled.period_x_um = layer.period_x_um;
    sampled.period_y_um = layer.period_y_um;
    sampled.thickness_um = layer.thickness_um;
    sampled.cells.reserve(sample_total);
    for (const auto& region : layer.regions) {
        validate_region(region);
    }

    for (int iy = 0; iy < samples_y; ++iy) {
        const Real y = ((iy + Real{0.5}) / samples_y - Real{0.5}) * layer.period_y_um;
        for (int ix = 0; ix < samples_x; ++ix) {
            const Real x = ((ix + Real{0.5}) / samples_x - Real{0.5}) * layer.period_x_um;
            sampled.cells.push_back(patterned_material_at(layer, x, y));
        }
    }
    return sampled;
}

PeriodicLayer2D sample_patterned_layer_2d(const PatternedLayer2D& layer,
                                          const HarmonicBasis& basis) {
    const int samples_x = layer.sample_count_x > 0 ? layer.sample_count_x :
        recommended_pattern_sample_count(basis);
    const int samples_y = layer.sample_count_y > 0 ? layer.sample_count_y :
        recommended_pattern_sample_count(basis);
    return sample_patterned_layer_2d_with_counts(layer, samples_x, samples_y);
}

PeriodicLayer2D sample_patterned_layer_2d(const PatternedLayer2D& layer,
                                          const HarmonicBasis& basis,
                                          Real wavelength_um) {
    const int recommended = recommended_pattern_sample_count(layer, basis, wavelength_um);
    const int samples_x = layer.sample_count_x > 0 ? layer.sample_count_x : recommended;
    const int samples_y = layer.sample_count_y > 0 ? layer.sample_count_y : recommended;
    return sample_patterned_layer_2d_with_counts(layer, samples_x, samples_y);
}

TensorFourierMatrices sampled_patterned_layer_tensors(const PatternedLayer2D& layer,
                                                      const HarmonicBasis& basis,
                                                      Real wavelength_um) {
    const int recommended = recommended_pattern_sample_count(layer, basis, wavelength_um);
    const int samples_x = layer.sample_count_x > 0 ? layer.sample_count_x : recommended;
    const int samples_y = layer.sample_count_y > 0 ? layer.sample_count_y : recommended;
    const auto sample_total = checked_pattern_sample_total(samples_x, samples_y);
    std::vector<Tensor3> eps_samples(sample_total);
    std::vector<Tensor3> mu_samples(sample_total);
    std::size_t index = 0;
    for (int iy = 0; iy < samples_y; ++iy) {
        const Real y = ((iy + Real{0.5}) / samples_y - Real{0.5}) * layer.period_y_um;
        for (int ix = 0; ix < samples_x; ++ix) {
            const Real x = ((ix + Real{0.5}) / samples_x - Real{0.5}) * layer.period_x_um;
            const auto [eps, mu] = patterned_material_at(layer, x, y).tensors(wavelength_um);
            eps_samples[index] = eps;
            mu_samples[index] = mu;
            ++index;
        }
    }
    return tensor_fourier_matrices_from_samples_2d(
        eps_samples,
        mu_samples,
        samples_x,
        samples_y,
        basis);
}

TensorFourierMatrices cached_sampled_patterned_layer_tensors(
    const PatternedLayer2D& layer,
    const HarmonicBasis& basis,
    Real wavelength_um,
    const PatternedLayer2DGeometryCache& cache) {
    if (!geometry_cache_matches_layer(layer, basis, wavelength_um, cache)) {
        return sampled_patterned_layer_tensors(layer, basis, wavelength_um);
    }
    auto [eps_by_slot, mu_by_slot] = patterned_slot_tensors(layer, wavelength_um);
    return tensor_fourier_matrices_from_indexed_samples_2d(
        eps_by_slot,
        mu_by_slot,
        cache.sample_material_indices,
        cache.material_indicator_coeffs,
        cache.sample_count_x,
        cache.sample_count_y,
        cache.coeff_count_x,
        cache.coeff_count_y,
        basis);
}

PatternedLayer2DGeometryCache precompute_patterned_layer_2d_geometry(
    const PatternedLayer2D& layer,
    const HarmonicBasis& basis,
    Real wavelength_um) {
    require_positive(layer.period_x_um, "patterned layer period_x");
    require_positive(layer.period_y_um, "patterned layer period_y");
    if (!std::isfinite(layer.thickness_um) || layer.thickness_um < Real{0.0}) {
        throw std::invalid_argument("patterned layer thickness must be finite and non-negative");
    }
    for (const auto& region : layer.regions) {
        validate_region(region);
    }

    const int recommended = recommended_pattern_sample_count(layer, basis, wavelength_um);
    const int samples_x = layer.sample_count_x > 0 ? layer.sample_count_x : recommended;
    const int samples_y = layer.sample_count_y > 0 ? layer.sample_count_y : recommended;
    const auto sample_total = checked_pattern_sample_total(samples_x, samples_y);
    const int coeff_count_x = patterned_coeff_count_x(basis);
    const int coeff_count_y = patterned_coeff_count_y(basis);
    const auto coeff_total = static_cast<std::size_t>(coeff_count_x) *
        static_cast<std::size_t>(coeff_count_y);

    PatternedLayer2DGeometryCache cache;
    cache.material_slot_count = layer.regions.size() + 1;
    cache.sample_count_x = samples_x;
    cache.sample_count_y = samples_y;
    cache.coeff_count_x = coeff_count_x;
    cache.coeff_count_y = coeff_count_y;
    cache.geometry_fingerprint =
        pattern_geometry_fingerprint(layer, samples_x, samples_y, coeff_count_x, coeff_count_y);
    cache.sample_material_indices.reserve(sample_total);

    for (int iy = 0; iy < samples_y; ++iy) {
        const Real y = ((iy + Real{0.5}) / samples_y - Real{0.5}) * layer.period_y_um;
        for (int ix = 0; ix < samples_x; ++ix) {
            const Real x = ((ix + Real{0.5}) / samples_x - Real{0.5}) * layer.period_x_um;
            cache.sample_material_indices.push_back(patterned_material_slot_at(layer, x, y));
        }
    }

    cache.material_indicator_coeffs.reserve(cache.material_slot_count);
    std::vector<Complex> indicator(sample_total);
    for (std::size_t slot = 0; slot < cache.material_slot_count; ++slot) {
        std::fill(indicator.begin(), indicator.end(), Complex{});
        for (std::size_t i = 0; i < sample_total; ++i) {
            if (cache.sample_material_indices[i] == slot) {
                indicator[i] = Complex{1.0, 0.0};
            }
        }
        auto coeffs = fourier_coeffs_from_samples_2d(
            indicator,
            samples_x,
            samples_y,
            coeff_count_x,
            coeff_count_y);
        if (coeffs.size() != coeff_total) {
            throw std::runtime_error("patterned layer geometry cache coefficient size mismatch");
        }
        cache.material_indicator_coeffs.push_back(std::move(coeffs));
    }
    return cache;
}

TensorFourierMatrices tensor_fourier_matrices_patterned_layer_2d(
    const PatternedLayer2D& layer,
    const HarmonicBasis& basis,
    Real wavelength_um) {
    require_positive(layer.period_x_um, "patterned layer period_x");
    require_positive(layer.period_y_um, "patterned layer period_y");
    if (!std::isfinite(layer.thickness_um) || layer.thickness_um < 0.0) {
        throw std::invalid_argument("patterned layer thickness must be finite and non-negative");
    }

    for (const auto& region : layer.regions) {
        validate_region(region);
    }
    const bool factorize_x = false;
    const bool factorize_y = false;

    if (layer.regions.empty()) {
        const auto [eps, mu] = layer.background.tensors(wavelength_um);
        return tensor_fourier_matrices_uniform(eps, mu, basis);
    }

    if (layer.prefer_analytic) {
        TensorFourierMatrices lamellar_tensors;
        if (try_full_height_binary_lamellar_rectangles(
                layer,
                basis,
                wavelength_um,
                &lamellar_tensors)) {
            return lamellar_tensors;
        }
        if (try_full_width_binary_lamellar_rectangles(
                layer,
                basis,
                wavelength_um,
                &lamellar_tensors)) {
            return lamellar_tensors;
        }

        Tensor3 eps_background;
        Tensor3 mu_background;
        std::vector<TensorRegionDelta> tensor_terms;
        if (build_tensor_laminar_region_terms(
                layer,
                wavelength_um,
                &eps_background,
                &mu_background,
                &tensor_terms)) {
            return tensor_region_deltas_tensors(
                basis,
                layer.period_x_um,
                layer.period_y_um,
                eps_background,
                mu_background,
                tensor_terms);
        }

        if (layer.regions.size() == 1) {
            const PatternRegion& region = layer.regions.front();
            Complex eps_background{};
            Complex eps_inclusion{};
            Complex mu_background{};
            Complex mu_inclusion{};
            const auto [background_eps_tensor, background_mu_tensor] =
                layer.background.tensors(wavelength_um);
            const auto [inclusion_eps_tensor, inclusion_mu_tensor] =
                region.material.tensors(wavelength_um);
            if (tensor_is_scalar(background_eps_tensor, &eps_background) &&
                tensor_is_scalar(inclusion_eps_tensor, &eps_inclusion) &&
                tensor_is_scalar(background_mu_tensor, &mu_background) &&
                tensor_is_scalar(inclusion_mu_tensor, &mu_inclusion) &&
                region_is_simple_for_analytic_union(
                    region,
                    layer.period_x_um,
                    layer.period_y_um)) {
                const Matrix eps_conv = scalar_region_convolution(
                    basis,
                    layer.period_x_um,
                    layer.period_y_um,
                    region,
                    eps_background,
                    eps_inclusion);
                const Matrix inv_eps_conv = eps_conv;
                return scalar_shape_tensors(
                    eps_conv,
                    inv_eps_conv,
                    complex_close(mu_background, mu_inclusion),
                    mu_background,
                    factorize_x,
                    factorize_y,
                    [&] {
                        return scalar_region_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            region,
                            mu_background,
                            mu_inclusion);
                    },
                    [&] {
                        return scalar_region_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            region,
                            reciprocal_scalar_value(mu_background, "mu"),
                            reciprocal_scalar_value(mu_inclusion, "mu"));
                    });
            }
        }

        if (layer.regions.size() == 2 &&
            layer.regions[0].shape == PatternRegionShape::Rectangle &&
            layer.regions[1].shape == PatternRegionShape::Rectangle &&
            std::abs(layer.regions[0].angle_deg) <= Real{1e-12} &&
            std::abs(layer.regions[1].angle_deg) <= Real{1e-12} &&
            all_regions_are_simple_for_analytic(layer)) {
            const PatternRegion& first_rectangle = layer.regions[0];
            const PatternRegion& second_rectangle = layer.regions[1];
            Complex eps_background{};
            Complex eps_first{};
            Complex eps_second{};
            Complex mu_background{};
            Complex mu_first{};
            Complex mu_second{};
            const auto [background_eps_tensor, background_mu_tensor] =
                layer.background.tensors(wavelength_um);
            const auto [first_eps_tensor, first_mu_tensor] =
                first_rectangle.material.tensors(wavelength_um);
            const auto [second_eps_tensor, second_mu_tensor] =
                second_rectangle.material.tensors(wavelength_um);
            if (tensor_is_scalar(background_eps_tensor, &eps_background) &&
                tensor_is_scalar(first_eps_tensor, &eps_first) &&
                tensor_is_scalar(second_eps_tensor, &eps_second) &&
                tensor_is_scalar(background_mu_tensor, &mu_background) &&
                tensor_is_scalar(first_mu_tensor, &mu_first) &&
                tensor_is_scalar(second_mu_tensor, &mu_second) &&
                std::abs(eps_first - eps_second) <= Real{1e-12} &&
                std::abs(mu_first - mu_second) <= Real{1e-12}) {
                PatternRegion intersection;
                const bool has_intersection = axis_aligned_rectangle_intersection(
                    first_rectangle,
                    second_rectangle,
                    &intersection);
                const Matrix eps_conv = scalar_same_value_rectangle_union_convolution(
                    basis,
                    layer.period_x_um,
                    layer.period_y_um,
                    first_rectangle,
                    second_rectangle,
                    has_intersection ? &intersection : nullptr,
                    eps_background,
                    eps_first);
                const Matrix inv_eps_conv = eps_conv;
                return scalar_shape_tensors(
                    eps_conv,
                    inv_eps_conv,
                    complex_close(mu_background, mu_first),
                    mu_background,
                    factorize_x,
                    factorize_y,
                    [&] {
                        return scalar_same_value_rectangle_union_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            first_rectangle,
                            second_rectangle,
                            has_intersection ? &intersection : nullptr,
                            mu_background,
                            mu_first);
                    },
                    [&] {
                        return scalar_same_value_rectangle_union_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            first_rectangle,
                            second_rectangle,
                            has_intersection ? &intersection : nullptr,
                            reciprocal_scalar_value(mu_background, "mu"),
                            reciprocal_scalar_value(mu_first, "mu"));
                    });
            }
        }

        if (layer.regions.size() >= 2) {
            std::vector<const PatternRegion*> rectangles;
            rectangles.reserve(layer.regions.size());
            bool all_axis_aligned_rectangles = true;
            bool has_positive_area_overlap = false;
            for (const auto& region : layer.regions) {
                if (region.shape != PatternRegionShape::Rectangle ||
                    std::abs(region.angle_deg) > Real{1e-12}) {
                    all_axis_aligned_rectangles = false;
                    break;
                }
                rectangles.push_back(&region);
            }
            if (all_axis_aligned_rectangles) {
                for (std::size_t i = 0; i < rectangles.size(); ++i) {
                    for (std::size_t j = i + 1; j < rectangles.size(); ++j) {
                        PatternRegion ignored;
                        if (axis_aligned_rectangle_intersection(
                                *rectangles[i],
                                *rectangles[j],
                                &ignored)) {
                            has_positive_area_overlap = true;
                        }
                    }
                }
            }

            Complex eps_background{};
            Complex eps_inclusion{};
            Complex mu_background{};
            Complex mu_inclusion{};
            bool same_scalar_inclusion = all_axis_aligned_rectangles &&
                !has_positive_area_overlap &&
                all_regions_are_simple_for_analytic(layer);
            if (same_scalar_inclusion) {
                const auto [background_eps_tensor, background_mu_tensor] =
                    layer.background.tensors(wavelength_um);
                same_scalar_inclusion =
                    tensor_is_scalar(background_eps_tensor, &eps_background) &&
                    tensor_is_scalar(background_mu_tensor, &mu_background);
            }
            if (same_scalar_inclusion) {
                const auto [first_eps_tensor, first_mu_tensor] =
                    rectangles.front()->material.tensors(wavelength_um);
                same_scalar_inclusion =
                    tensor_is_scalar(first_eps_tensor, &eps_inclusion) &&
                    tensor_is_scalar(first_mu_tensor, &mu_inclusion);
            }
            if (same_scalar_inclusion) {
                for (const PatternRegion* rectangle : rectangles) {
                    Complex eps_region{};
                    Complex mu_region{};
                    const auto [eps_tensor, mu_tensor] =
                        rectangle->material.tensors(wavelength_um);
                    same_scalar_inclusion =
                        tensor_is_scalar(eps_tensor, &eps_region) &&
                        tensor_is_scalar(mu_tensor, &mu_region) &&
                        std::abs(eps_region - eps_inclusion) <= Real{1e-12} &&
                        std::abs(mu_region - mu_inclusion) <= Real{1e-12};
                    if (!same_scalar_inclusion) {
                        break;
                    }
                }
            }
            if (same_scalar_inclusion) {
                const Matrix eps_conv = scalar_same_value_disjoint_rectangles_convolution(
                    basis,
                    layer.period_x_um,
                    layer.period_y_um,
                    rectangles,
                    eps_background,
                    eps_inclusion);
                const Matrix inv_eps_conv = eps_conv;
                return scalar_shape_tensors(
                    eps_conv,
                    inv_eps_conv,
                    complex_close(mu_background, mu_inclusion),
                    mu_background,
                    factorize_x,
                    factorize_y,
                    [&] {
                        return scalar_same_value_disjoint_rectangles_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            rectangles,
                            mu_background,
                            mu_inclusion);
                    },
                    [&] {
                        return scalar_same_value_disjoint_rectangles_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            rectangles,
                            reciprocal_scalar_value(mu_background, "mu"),
                            reciprocal_scalar_value(mu_inclusion, "mu"));
                    });
            }
        }

        if (layer.regions.size() >= 2 && can_use_disjoint_regions_analytic(layer)) {
            Complex eps_background{};
            Complex mu_background{};
            const auto [background_eps_tensor, background_mu_tensor] =
                layer.background.tensors(wavelength_um);
            bool scalar_regions =
                tensor_is_scalar(background_eps_tensor, &eps_background) &&
                tensor_is_scalar(background_mu_tensor, &mu_background);
            std::vector<ScalarRegionValue> eps_regions;
            std::vector<ScalarRegionValue> mu_regions;
            eps_regions.reserve(layer.regions.size());
            mu_regions.reserve(layer.regions.size());
            if (scalar_regions) {
                for (const auto& region : layer.regions) {
                    Complex eps_region{};
                    Complex mu_region{};
                    const auto [eps_tensor, mu_tensor] = region.material.tensors(wavelength_um);
                    if (!tensor_is_scalar(eps_tensor, &eps_region) ||
                        !tensor_is_scalar(mu_tensor, &mu_region)) {
                        scalar_regions = false;
                        break;
                    }
                    eps_regions.push_back({&region, eps_region});
                    mu_regions.push_back({&region, mu_region});
                }
            }
            if (scalar_regions) {
                bool has_uniform_mu = true;
                for (const auto& region : mu_regions) {
                    if (!complex_close(region.value, mu_background)) {
                        has_uniform_mu = false;
                        break;
                    }
                }
                const Matrix eps_conv = scalar_regions_convolution(
                    basis,
                    layer.period_x_um,
                    layer.period_y_um,
                    eps_regions,
                    eps_background);
                const Matrix inv_eps_conv = eps_conv;
                return scalar_shape_tensors(
                    eps_conv,
                    inv_eps_conv,
                    has_uniform_mu,
                    mu_background,
                    factorize_x,
                    factorize_y,
                    [&] {
                        return scalar_regions_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            mu_regions,
                            mu_background);
                    },
                    [&] {
                        return scalar_regions_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            reciprocal_region_values(mu_regions, "mu"),
                            reciprocal_scalar_value(mu_background, "mu"));
                    });
            }
        }

        if (layer.regions.size() >= 2) {
            Complex eps_background{};
            Complex mu_background{};
            std::vector<ScalarRegionDelta> eps_terms;
            std::vector<ScalarRegionDelta> mu_terms;
            if (build_scalar_laminar_region_terms(
                    layer,
                    wavelength_um,
                    &eps_background,
                    &mu_background,
                    &eps_terms,
                    &mu_terms)) {
                bool has_uniform_mu = true;
                for (const auto& term : mu_terms) {
                    if (!complex_close(term.delta, Complex{})) {
                        has_uniform_mu = false;
                        break;
                    }
                }
                const Matrix eps_conv = scalar_region_deltas_convolution(
                    basis,
                    layer.period_x_um,
                    layer.period_y_um,
                    eps_terms,
                    eps_background);
                const Matrix inv_eps_conv = eps_conv;
                return scalar_shape_tensors(
                    eps_conv,
                    inv_eps_conv,
                    has_uniform_mu,
                    mu_background,
                    factorize_x,
                    factorize_y,
                    [&] {
                        return scalar_region_deltas_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            mu_terms,
                            mu_background);
                    },
                    [&] {
                        Complex inv_mu_background{};
                        std::vector<ScalarRegionDelta> inv_mu_terms;
                        if (!build_scalar_laminar_value_terms(
                                layer,
                                wavelength_um,
                                [](const Material& material, Real wavelength, Complex* value) {
                                    return scalar_material_reciprocal_quantity_value(
                                        material,
                                        wavelength,
                                        ScalarMaterialQuantity::Mu,
                                        value);
                                },
                                &inv_mu_background,
                                &inv_mu_terms)) {
                            throw std::runtime_error("failed to build inverse mu terms");
                        }
                        return scalar_region_deltas_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            inv_mu_terms,
                            inv_mu_background);
                    });
            }
        }

        if (layer.regions.size() == 2 &&
            layer.regions[0].shape == PatternRegionShape::Rectangle &&
            layer.regions[1].shape == PatternRegionShape::Rectangle &&
            rectangle_is_inside_rectangle(layer.regions[1], layer.regions[0]) &&
            all_regions_are_simple_for_analytic(layer)) {
            const PatternRegion& outer_rectangle = layer.regions[0];
            const PatternRegion& inner_rectangle = layer.regions[1];
            Complex eps_background{};
            Complex eps_outer{};
            Complex eps_inner{};
            Complex mu_background{};
            Complex mu_outer{};
            Complex mu_inner{};
            const auto [background_eps_tensor, background_mu_tensor] =
                layer.background.tensors(wavelength_um);
            const auto [outer_eps_tensor, outer_mu_tensor] =
                outer_rectangle.material.tensors(wavelength_um);
            const auto [inner_eps_tensor, inner_mu_tensor] =
                inner_rectangle.material.tensors(wavelength_um);
            if (tensor_is_scalar(background_eps_tensor, &eps_background) &&
                tensor_is_scalar(outer_eps_tensor, &eps_outer) &&
                tensor_is_scalar(inner_eps_tensor, &eps_inner) &&
                tensor_is_scalar(background_mu_tensor, &mu_background) &&
                tensor_is_scalar(outer_mu_tensor, &mu_outer) &&
                tensor_is_scalar(inner_mu_tensor, &mu_inner)) {
                const Matrix eps_conv = scalar_rectangle_with_rectangle_convolution(
                    basis,
                    layer.period_x_um,
                    layer.period_y_um,
                    outer_rectangle,
                    inner_rectangle,
                    eps_background,
                    eps_outer,
                    eps_inner);
                const Matrix inv_eps_conv = eps_conv;
                return scalar_shape_tensors(
                    eps_conv,
                    inv_eps_conv,
                    complex_close(mu_background, mu_outer) &&
                        complex_close(mu_background, mu_inner),
                    mu_background,
                    factorize_x,
                    factorize_y,
                    [&] {
                        return scalar_rectangle_with_rectangle_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            outer_rectangle,
                            inner_rectangle,
                            mu_background,
                            mu_outer,
                            mu_inner);
                    },
                    [&] {
                        return scalar_rectangle_with_rectangle_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            outer_rectangle,
                            inner_rectangle,
                            reciprocal_scalar_value(mu_background, "mu"),
                            reciprocal_scalar_value(mu_outer, "mu"),
                            reciprocal_scalar_value(mu_inner, "mu"));
                    });
            }
        }

        if (layer.regions.size() == 2 &&
            layer.regions[0].shape == PatternRegionShape::Circle &&
            layer.regions[1].shape == PatternRegionShape::Circle &&
            circle_is_inside_circle(layer.regions[1], layer.regions[0]) &&
            all_regions_are_simple_for_analytic(layer)) {
            const PatternRegion& outer_circle = layer.regions[0];
            const PatternRegion& inner_circle = layer.regions[1];
            Complex eps_background{};
            Complex eps_outer{};
            Complex eps_inner{};
            Complex mu_background{};
            Complex mu_outer{};
            Complex mu_inner{};
            const auto [background_eps_tensor, background_mu_tensor] =
                layer.background.tensors(wavelength_um);
            const auto [outer_eps_tensor, outer_mu_tensor] =
                outer_circle.material.tensors(wavelength_um);
            const auto [inner_eps_tensor, inner_mu_tensor] =
                inner_circle.material.tensors(wavelength_um);
            if (tensor_is_scalar(background_eps_tensor, &eps_background) &&
                tensor_is_scalar(outer_eps_tensor, &eps_outer) &&
                tensor_is_scalar(inner_eps_tensor, &eps_inner) &&
                tensor_is_scalar(background_mu_tensor, &mu_background) &&
                tensor_is_scalar(outer_mu_tensor, &mu_outer) &&
                tensor_is_scalar(inner_mu_tensor, &mu_inner)) {
                const Matrix eps_conv = scalar_circle_with_circle_convolution(
                    basis,
                    layer.period_x_um,
                    layer.period_y_um,
                    outer_circle,
                    inner_circle,
                    eps_background,
                    eps_outer,
                    eps_inner);
                const Matrix inv_eps_conv = eps_conv;
                return scalar_shape_tensors(
                    eps_conv,
                    inv_eps_conv,
                    complex_close(mu_background, mu_outer) &&
                        complex_close(mu_background, mu_inner),
                    mu_background,
                    factorize_x,
                    factorize_y,
                    [&] {
                        return scalar_circle_with_circle_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            outer_circle,
                            inner_circle,
                            mu_background,
                            mu_outer,
                            mu_inner);
                    },
                    [&] {
                        return scalar_circle_with_circle_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            outer_circle,
                            inner_circle,
                            reciprocal_scalar_value(mu_background, "mu"),
                            reciprocal_scalar_value(mu_outer, "mu"),
                            reciprocal_scalar_value(mu_inner, "mu"));
                    });
            }
        }

        if (layer.regions.size() == 2 &&
            layer.regions[0].shape == PatternRegionShape::Rectangle &&
            layer.regions[1].shape == PatternRegionShape::Circle &&
            circle_is_inside_axis_aligned_rectangle(layer.regions[1], layer.regions[0]) &&
            all_regions_are_simple_for_analytic(layer)) {
            const PatternRegion& rectangle = layer.regions[0];
            const PatternRegion& circle = layer.regions[1];
            Complex eps_background{};
            Complex eps_rectangle{};
            Complex eps_circle{};
            Complex mu_background{};
            Complex mu_rectangle{};
            Complex mu_circle{};
            const auto [background_eps_tensor, background_mu_tensor] =
                layer.background.tensors(wavelength_um);
            const auto [rectangle_eps_tensor, rectangle_mu_tensor] =
                rectangle.material.tensors(wavelength_um);
            const auto [circle_eps_tensor, circle_mu_tensor] =
                circle.material.tensors(wavelength_um);
            if (tensor_is_scalar(background_eps_tensor, &eps_background) &&
                tensor_is_scalar(rectangle_eps_tensor, &eps_rectangle) &&
                tensor_is_scalar(circle_eps_tensor, &eps_circle) &&
                tensor_is_scalar(background_mu_tensor, &mu_background) &&
                tensor_is_scalar(rectangle_mu_tensor, &mu_rectangle) &&
                tensor_is_scalar(circle_mu_tensor, &mu_circle)) {
                const Matrix eps_conv = scalar_rectangle_with_circle_convolution(
                    basis,
                    layer.period_x_um,
                    layer.period_y_um,
                    rectangle,
                    circle,
                    eps_background,
                    eps_rectangle,
                    eps_circle);
                const Matrix inv_eps_conv = eps_conv;
                return scalar_shape_tensors(
                    eps_conv,
                    inv_eps_conv,
                    complex_close(mu_background, mu_rectangle) &&
                        complex_close(mu_background, mu_circle),
                    mu_background,
                    factorize_x,
                    factorize_y,
                    [&] {
                        return scalar_rectangle_with_circle_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            rectangle,
                            circle,
                            mu_background,
                            mu_rectangle,
                            mu_circle);
                    },
                    [&] {
                        return scalar_rectangle_with_circle_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            rectangle,
                            circle,
                            reciprocal_scalar_value(mu_background, "mu"),
                            reciprocal_scalar_value(mu_rectangle, "mu"),
                            reciprocal_scalar_value(mu_circle, "mu"));
                    });
            }
        }
    }

    if (layer.geometry_cache) {
        return cached_sampled_patterned_layer_tensors(
            layer,
            basis,
            wavelength_um,
            *layer.geometry_cache);
    }
    return sampled_patterned_layer_tensors(layer, basis, wavelength_um);
}

PrecomputedPeriodicLayer2D precompute_patterned_layer_2d(const PatternedLayer2D& layer,
                                                         const HarmonicBasis& basis,
                                                         Real wavelength_um) {
    PrecomputedPeriodicLayer2D out;
    out.tensors = tensor_fourier_matrices_patterned_layer_2d(layer, basis, wavelength_um);
    out.period_x_um = layer.period_x_um;
    out.period_y_um = layer.period_y_um;
    out.thickness_um = layer.thickness_um;
    return out;
}

} // namespace rcwa
