#include "rcwa/pattern.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "rcwa/matrix.hpp"

namespace rcwa {

namespace {

bool is_scalar_material(const Material& material, Real wavelength_um, Complex* epsilon = nullptr) {
    return tensor_is_scalar(material.tensors(wavelength_um).first, epsilon);
}

void require_positive(Real value, const char* name) {
    if (!(value > 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be a positive finite value");
    }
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
        break;
    }
}

Real deg_to_rad(Real deg) {
    return deg * pi / Real{180.0};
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

Matrix scalar_circle_convolution(const HarmonicBasis& basis,
                                 Real period_x_um,
                                 Real period_y_um,
                                 const PatternRegion& circle,
                                 Complex background,
                                 Complex inclusion) {
    Matrix out(basis.size(), basis.size());
    for (std::size_t r = 0; r < basis.orders.size(); ++r) {
        for (std::size_t c = 0; c < basis.orders.size(); ++c) {
            const int dm = basis.orders[r].m - basis.orders[c].m;
            const int dn = basis.orders[r].n - basis.orders[c].n;
            Complex value{};
            if (dm == 0 && dn == 0) {
                value = background;
            }
            value += (inclusion - background) * disk_indicator_coefficient(
                dm,
                dn,
                period_x_um,
                period_y_um,
                circle.radius_um,
                circle.center.x,
                circle.center.y);
            out(r, c) = value;
        }
    }
    return out;
}

Matrix scalar_rectangle_convolution(const HarmonicBasis& basis,
                                    Real period_x_um,
                                    Real period_y_um,
                                    const PatternRegion& rectangle,
                                    Complex background,
                                    Complex inclusion) {
    Matrix out(basis.size(), basis.size());
    for (std::size_t r = 0; r < basis.orders.size(); ++r) {
        for (std::size_t c = 0; c < basis.orders.size(); ++c) {
            const int dm = basis.orders[r].m - basis.orders[c].m;
            const int dn = basis.orders[r].n - basis.orders[c].n;
            Complex value{};
            if (dm == 0 && dn == 0) {
                value = background;
            }
            value += (inclusion - background) * rectangle_indicator_coefficient(
                dm,
                dn,
                period_x_um,
                period_y_um,
                rectangle.center.x,
                rectangle.center.y,
                rectangle.angle_deg,
                rectangle.halfwidth_x_um,
                rectangle.halfwidth_y_um);
            out(r, c) = value;
        }
    }
    return out;
}

Matrix scalar_rectangle_with_rectangle_convolution(const HarmonicBasis& basis,
                                                   Real period_x_um,
                                                   Real period_y_um,
                                                   const PatternRegion& outer_rectangle,
                                                   const PatternRegion& inner_rectangle,
                                                   Complex background,
                                                   Complex outer_value,
                                                   Complex inner_value) {
    Matrix out(basis.size(), basis.size());
    for (std::size_t r = 0; r < basis.orders.size(); ++r) {
        for (std::size_t c = 0; c < basis.orders.size(); ++c) {
            const int dm = basis.orders[r].m - basis.orders[c].m;
            const int dn = basis.orders[r].n - basis.orders[c].n;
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
            out(r, c) = value;
        }
    }
    return out;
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
    Matrix out(basis.size(), basis.size());
    for (std::size_t r = 0; r < basis.orders.size(); ++r) {
        for (std::size_t c = 0; c < basis.orders.size(); ++c) {
            const int dm = basis.orders[r].m - basis.orders[c].m;
            const int dn = basis.orders[r].n - basis.orders[c].n;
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
            out(r, c) = value;
        }
    }
    return out;
}

Matrix scalar_same_value_disjoint_rectangles_convolution(
    const HarmonicBasis& basis,
    Real period_x_um,
    Real period_y_um,
    const std::vector<const PatternRegion*>& rectangles,
    Complex background,
    Complex inclusion) {
    Matrix out(basis.size(), basis.size());
    for (std::size_t r = 0; r < basis.orders.size(); ++r) {
        for (std::size_t c = 0; c < basis.orders.size(); ++c) {
            const int dm = basis.orders[r].m - basis.orders[c].m;
            const int dn = basis.orders[r].n - basis.orders[c].n;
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
            out(r, c) = value;
        }
    }
    return out;
}

Matrix scalar_circle_with_circle_convolution(const HarmonicBasis& basis,
                                             Real period_x_um,
                                             Real period_y_um,
                                             const PatternRegion& outer_circle,
                                             const PatternRegion& inner_circle,
                                             Complex background,
                                             Complex outer_value,
                                             Complex inner_value) {
    Matrix out(basis.size(), basis.size());
    for (std::size_t r = 0; r < basis.orders.size(); ++r) {
        for (std::size_t c = 0; c < basis.orders.size(); ++c) {
            const int dm = basis.orders[r].m - basis.orders[c].m;
            const int dn = basis.orders[r].n - basis.orders[c].n;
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
            out(r, c) = value;
        }
    }
    return out;
}

Matrix scalar_rectangle_with_circle_convolution(const HarmonicBasis& basis,
                                                Real period_x_um,
                                                Real period_y_um,
                                                const PatternRegion& rectangle,
                                                const PatternRegion& circle,
                                                Complex background,
                                                Complex rectangle_value,
                                                Complex circle_value) {
    Matrix out(basis.size(), basis.size());
    for (std::size_t r = 0; r < basis.orders.size(); ++r) {
        for (std::size_t c = 0; c < basis.orders.size(); ++c) {
            const int dm = basis.orders[r].m - basis.orders[c].m;
            const int dn = basis.orders[r].n - basis.orders[c].n;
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
            out(r, c) = value;
        }
    }
    return out;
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

void fill_tensor_blocks_from_scalar_shapes(TensorFourierMatrices& tensors,
                                           const Matrix& eps_conv,
                                           const Matrix& mu_conv) {
    fill_isotropic_tensor_blocks(tensors.eps, eps_conv, eps_conv.rows());
    fill_isotropic_tensor_blocks(tensors.mu, mu_conv, mu_conv.rows());
    fill_isotropic_tensor_blocks(tensors.li_eps_q, eps_conv, eps_conv.rows());
    tensors.li_eps_q_zz_inverse = inverse(eps_conv);
}

struct Interval1D {
    Real start{};
    Real end{};
};

std::size_t local_coeff_index_2d(int p, int q, int coeff_count_x, int coeff_count_y) {
    const int span_x = (coeff_count_x - 1) / 2;
    const int span_y = (coeff_count_y - 1) / 2;
    return static_cast<std::size_t>((q + span_y) * coeff_count_x + (p + span_x));
}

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
                                              Real period_x_um,
                                              int coeff_count_x,
                                              int coeff_count_y,
                                              Complex background,
                                              Complex inclusion) {
    const int span_x = (coeff_count_x - 1) / 2;
    std::vector<Complex> coeffs(
        static_cast<std::size_t>(coeff_count_x * coeff_count_y),
        Complex{});
    for (int p = -span_x; p <= span_x; ++p) {
        Complex indicator{};
        for (const auto& interval : intervals) {
            const Real width = interval.end - interval.start;
            const Real center = Real{0.5} * (interval.start + interval.end);
            indicator += centered_interval_indicator_coefficient(
                p, center, width, period_x_um);
        }
        Complex value = p == 0 ? background : Complex{};
        value += (inclusion - background) * indicator;
        coeffs[local_coeff_index_2d(p, 0, coeff_count_x, coeff_count_y)] = value;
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
        if (std::abs(mu_region - mu_background) > tol) {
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
        intervals, layer.period_x_um, coeff_count_x, coeff_count_y, eps_background, eps_inclusion);
    const auto mu_coeffs = interval_coefficients_2d(
        intervals, layer.period_x_um, coeff_count_x, coeff_count_y, mu_background, mu_inclusion);
    const auto inv_eps_coeffs = interval_coefficients_2d(
        intervals,
        layer.period_x_um,
        coeff_count_x,
        coeff_count_y,
        Complex{1.0, 0.0} / eps_background,
        Complex{1.0, 0.0} / eps_inclusion);

    const Matrix eps_conv = conv_matrix_2d(eps_coeffs, coeff_count_x, coeff_count_y, basis);
    const Matrix mu_conv = conv_matrix_2d(mu_coeffs, coeff_count_x, coeff_count_y, basis);
    const Matrix inv_eps_conv =
        conv_matrix_2d(inv_eps_coeffs, coeff_count_x, coeff_count_y, basis);

    fill_isotropic_tensor_blocks(out->eps, eps_conv, basis.size());
    fill_isotropic_tensor_blocks(out->mu, mu_conv, basis.size());
    const Matrix zero(basis.size(), basis.size());
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            out->li_eps_q[r][c] = zero;
        }
    }
    out->li_eps_q[0][0] = inverse(inv_eps_conv);
    out->li_eps_q[1][1] = eps_conv;
    out->li_eps_q[2][2] = eps_conv;
    out->li_eps_q_zz_inverse = inverse(eps_conv);
    return true;
}

} // namespace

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

PeriodicLayer2D sample_patterned_layer_2d(const PatternedLayer2D& layer,
                                          const HarmonicBasis& basis) {
    require_positive(layer.period_x_um, "patterned layer period_x");
    require_positive(layer.period_y_um, "patterned layer period_y");
    if (!std::isfinite(layer.thickness_um) || layer.thickness_um < 0.0) {
        throw std::invalid_argument("patterned layer thickness must be finite and non-negative");
    }
    const int samples_x = layer.sample_count_x > 0 ? layer.sample_count_x :
        recommended_pattern_sample_count(basis);
    const int samples_y = layer.sample_count_y > 0 ? layer.sample_count_y :
        recommended_pattern_sample_count(basis);
    PeriodicLayer2D sampled;
    sampled.sample_count_x = samples_x;
    sampled.sample_count_y = samples_y;
    sampled.period_x_um = layer.period_x_um;
    sampled.period_y_um = layer.period_y_um;
    sampled.thickness_um = layer.thickness_um;
    sampled.cells.reserve(static_cast<std::size_t>(samples_x * samples_y));
    for (const auto& region : layer.regions) {
        validate_region(region);
    }

    for (int iy = 0; iy < samples_y; ++iy) {
        const Real y = ((iy + Real{0.5}) / samples_y - Real{0.5}) * layer.period_y_um;
        for (int ix = 0; ix < samples_x; ++ix) {
            const Real x = ((ix + Real{0.5}) / samples_x - Real{0.5}) * layer.period_x_um;
            Material material = layer.background;
            for (auto it = layer.regions.rbegin(); it != layer.regions.rend(); ++it) {
                if (point_inside_region(*it, x, y)) {
                    material = it->material;
                    break;
                }
            }
            sampled.cells.push_back(std::move(material));
        }
    }
    return sampled;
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

    Complex common_mu{};
    if (!tensor_is_scalar(layer.background.mu_tensor(wavelength_um), &common_mu)) {
        throw std::runtime_error("patterned layer requires scalar permeability in the background");
    }
    for (const auto& region : layer.regions) {
        validate_region(region);
        Complex mu_region{};
        if (!tensor_is_scalar(region.material.mu_tensor(wavelength_um), &mu_region)) {
            throw std::runtime_error("patterned layer supports tensor epsilon with scalar permeability only");
        }
        if (std::abs(mu_region - common_mu) > Real{1e-12}) {
            throw std::runtime_error("patterned layer requires one common scalar permeability");
        }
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
                tensor_is_scalar(inclusion_mu_tensor, &mu_inclusion)) {
                const Matrix eps_conv = region.shape == PatternRegionShape::Circle
                    ? scalar_circle_convolution(
                        basis,
                        layer.period_x_um,
                        layer.period_y_um,
                        region,
                        eps_background,
                        eps_inclusion)
                    : region.shape == PatternRegionShape::Rectangle
                        ? scalar_rectangle_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            region,
                            eps_background,
                            eps_inclusion)
                        : Matrix{};
                if (eps_conv.rows() != 0) {
                    const Matrix mu_conv = region.shape == PatternRegionShape::Circle
                        ? scalar_circle_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            region,
                            mu_background,
                            mu_inclusion)
                        : scalar_rectangle_convolution(
                            basis,
                            layer.period_x_um,
                            layer.period_y_um,
                            region,
                            mu_background,
                            mu_inclusion);
                    TensorFourierMatrices tensors;
                    fill_tensor_blocks_from_scalar_shapes(tensors, eps_conv, mu_conv);
                    return tensors;
                }
            }
        }

        if (layer.regions.size() == 2 &&
            layer.regions[0].shape == PatternRegionShape::Rectangle &&
            layer.regions[1].shape == PatternRegionShape::Rectangle &&
            std::abs(layer.regions[0].angle_deg) <= Real{1e-12} &&
            std::abs(layer.regions[1].angle_deg) <= Real{1e-12}) {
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
                const Matrix mu_conv = scalar_same_value_rectangle_union_convolution(
                    basis,
                    layer.period_x_um,
                    layer.period_y_um,
                    first_rectangle,
                    second_rectangle,
                    has_intersection ? &intersection : nullptr,
                    mu_background,
                    mu_first);

                TensorFourierMatrices tensors;
                fill_tensor_blocks_from_scalar_shapes(tensors, eps_conv, mu_conv);
                return tensors;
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
                !has_positive_area_overlap;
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
                const Matrix mu_conv = scalar_same_value_disjoint_rectangles_convolution(
                    basis,
                    layer.period_x_um,
                    layer.period_y_um,
                    rectangles,
                    mu_background,
                    mu_inclusion);

                TensorFourierMatrices tensors;
                fill_tensor_blocks_from_scalar_shapes(tensors, eps_conv, mu_conv);
                return tensors;
            }
        }

        if (layer.regions.size() == 2 &&
            layer.regions[0].shape == PatternRegionShape::Rectangle &&
            layer.regions[1].shape == PatternRegionShape::Rectangle &&
            rectangle_is_inside_rectangle(layer.regions[1], layer.regions[0])) {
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
                const Matrix mu_conv = scalar_rectangle_with_rectangle_convolution(
                    basis,
                    layer.period_x_um,
                    layer.period_y_um,
                    outer_rectangle,
                    inner_rectangle,
                    mu_background,
                    mu_outer,
                    mu_inner);

                TensorFourierMatrices tensors;
                fill_tensor_blocks_from_scalar_shapes(tensors, eps_conv, mu_conv);
                return tensors;
            }
        }

        if (layer.regions.size() == 2 &&
            layer.regions[0].shape == PatternRegionShape::Circle &&
            layer.regions[1].shape == PatternRegionShape::Circle &&
            circle_is_inside_circle(layer.regions[1], layer.regions[0])) {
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
                const Matrix mu_conv = scalar_circle_with_circle_convolution(
                    basis,
                    layer.period_x_um,
                    layer.period_y_um,
                    outer_circle,
                    inner_circle,
                    mu_background,
                    mu_outer,
                    mu_inner);

                TensorFourierMatrices tensors;
                fill_tensor_blocks_from_scalar_shapes(tensors, eps_conv, mu_conv);
                return tensors;
            }
        }

        if (layer.regions.size() == 2 &&
            layer.regions[0].shape == PatternRegionShape::Rectangle &&
            layer.regions[1].shape == PatternRegionShape::Circle &&
            circle_is_inside_axis_aligned_rectangle(layer.regions[1], layer.regions[0])) {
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
                const Matrix mu_conv = scalar_rectangle_with_circle_convolution(
                    basis,
                    layer.period_x_um,
                    layer.period_y_um,
                    rectangle,
                    circle,
                    mu_background,
                    mu_rectangle,
                    mu_circle);

                TensorFourierMatrices tensors;
                fill_tensor_blocks_from_scalar_shapes(tensors, eps_conv, mu_conv);
                return tensors;
            }
        }
    }

    const PeriodicLayer2D sampled = sample_patterned_layer_2d(layer, basis);
    std::vector<Tensor3> eps_samples(sampled.cells.size());
    std::vector<Tensor3> mu_samples(sampled.cells.size());
    for (std::size_t i = 0; i < sampled.cells.size(); ++i) {
        const auto [eps, mu] = sampled.cells[i].tensors(wavelength_um);
        eps_samples[i] = eps;
        mu_samples[i] = mu;
    }
    TensorFourierMatrices tensors = tensor_fourier_matrices_from_samples_2d(
        eps_samples,
        mu_samples,
        sampled.sample_count_x,
        sampled.sample_count_y,
        basis);
    return tensors;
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
