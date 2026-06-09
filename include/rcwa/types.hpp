#pragma once

#include <complex>
#include <cstddef>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace rcwa {

#ifdef RCWA_SINGLE_PRECISION
using Real = float;
#else
using Real = double;
#endif
using Complex = std::complex<Real>;

inline constexpr Complex iu{Real{0.0}, Real{1.0}};
inline constexpr Real pi = static_cast<Real>(3.141592653589793238462643383279502884);
inline constexpr Real two_pi = Real{2.0} * pi;
inline constexpr Real eta0 = static_cast<Real>(376.730313668);

inline constexpr Real deg_to_rad(Real deg) {
    return deg * pi / Real{180.0};
}

inline Complex bounded_exp(Complex exponent) {
    const Real real = std::real(exponent);
    const Real imag = std::imag(exponent);
    if (real > Real{0.0}) {
        return {std::cos(imag), std::sin(imag)};
    }
    if (real < std::log(std::numeric_limits<Real>::min())) {
        return {};
    }
    return std::exp(exponent);
}

inline void require_positive(Real value, const char* name) {
    if (!(value > Real{0.0}) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be a positive finite value");
    }
}

inline void require_finite(Real value, const char* name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be finite");
    }
}

inline std::size_t checked_product(std::size_t a, std::size_t b, const char* context) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(std::string(context) + " count is too large");
    }
    return a * b;
}

struct Vec2 {
    Real x{};
    Real y{};

    constexpr Vec2() = default;
    constexpr Vec2(Real x_, Real y_) : x(x_), y(y_) {}
    constexpr Vec2 operator+(Vec2 o) const { return {x + o.x, y + o.y}; }
    constexpr Vec2 operator*(Real s) const { return {x * s, y * s}; }
};

struct Vec3 {
    Real x{};
    Real y{};
    Real z{};

    constexpr Vec3() = default;
    constexpr Vec3(Real x_, Real y_, Real z_) : x(x_), y(y_), z(z_) {}
};

struct HarmonicIndex {
    int m{};
    int n{};
};

enum class Polarization {
    TE,
    TM,
    Both,
    LCP,
    RCP,
};

enum class LatticeTruncation {
    Circular,
    Parallelogramic,
};

inline std::string to_string(Polarization p) {
    switch (p) {
        case Polarization::TE: return "TE";
        case Polarization::TM: return "TM";
        case Polarization::Both: return "Both";
        case Polarization::LCP: return "LCP";
        case Polarization::RCP: return "RCP";
    }
    return "Unknown";
}

struct Lattice {
    Vec2 a1{1.0, 0.0};
    Vec2 a2{0.0, 1.0};

    static Lattice periodic_x(Real period_um) {
        return {{period_um, 0.0}, {0.0, 1.0}};
    }

    static Lattice periodic_xy(Real Lx, Real Ly) {
        return {{Lx, 0.0}, {0.0, Ly}};
    }
};

} // namespace rcwa
