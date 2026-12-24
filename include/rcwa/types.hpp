#pragma once

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace rcwa {

using Real = double;
using Complex = std::complex<Real>;
static_assert(sizeof(Real) == 8 && std::numeric_limits<Real>::is_iec559 &&
              std::numeric_limits<Real>::digits == 53, "sRCWA requires IEEE 754 binary64");

inline constexpr Complex iu{Real{0.0}, Real{1.0}};
inline constexpr Real pi = static_cast<Real>(3.141592653589793238462643383279502884);
inline constexpr Real twoPi = Real{2.0} * pi;

inline constexpr Real degToRad(Real deg) {
    return deg * pi / Real{180.0};
}

inline Complex boundedExp(Complex exponent) {
    const Real real = std::real(exponent);
    const Real imag = std::imag(exponent);
    if (!std::isfinite(real) || !std::isfinite(imag)) {
        throw std::runtime_error("complex exponential received a non-finite exponent");
    }
    if (real > std::log(std::numeric_limits<Real>::max())) {
        throw std::overflow_error("complex exponential magnitude exceeds floating-point range");
    }
    if (real < std::log(std::numeric_limits<Real>::min())) {
        return {};
    }
    return std::exp(exponent);
}

inline void requirePositive(Real value, const char* name) {
    if (!(value > Real{0.0}) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be a positive finite value");
    }
}

inline void requireFinite(Real value, const char* name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be finite");
    }
}

[[nodiscard]] inline bool isFinite(Complex value) {
    return std::isfinite(std::real(value)) && std::isfinite(std::imag(value));
}

inline void requireFinite(Complex value, const char* name) {
    if (!isFinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be finite");
    }
}

inline std::size_t checkedProduct(std::size_t a, std::size_t b, const char* context) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(std::string(context) + " count is too large");
    }
    return a * b;
}

inline std::size_t checkedGridSize(int x, int y, const char* context) {
    if (x <= 0 || y <= 0) {
        throw std::invalid_argument(std::string(context) + " dimensions must be positive");
    }
    return checkedProduct(
        static_cast<std::size_t>(x),
        static_cast<std::size_t>(y),
        context);
}

struct Vec2 {
    Real x{};
    Real y{};

    constexpr Vec2() = default;
    constexpr Vec2(Real xValue, Real yValue) : x(xValue), y(yValue) {}
};

struct Vec3 {
    Real x{};
    Real y{};
    Real z{};

    constexpr Vec3() = default;
    constexpr Vec3(Real xValue, Real yValue, Real zValue) : x(xValue), y(yValue), z(zValue) {}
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

struct PolarizationAmplitudes {
    Complex te{};
    Complex tm{};
};

// Normalized Jones amplitudes in the solver's TE/TM modal basis.  Keeping this
// map in one place prevents the stack solver and the incident-field builder
// from drifting apart on the LCP/RCP phase convention.
[[nodiscard]] inline PolarizationAmplitudes polarizationAmplitudes(Polarization pol) {
    const Complex unit{1.0 / std::sqrt(Real{2.0}), 0.0};
    switch (pol) {
    case Polarization::TE:
        return {{1.0, 0.0}, {}};
    case Polarization::TM:
        return {{}, {1.0, 0.0}};
    case Polarization::Both:
        return {unit, unit};
    case Polarization::LCP:
        return {unit, iu * unit};
    case Polarization::RCP:
        return {unit, -iu * unit};
    }
    throw std::invalid_argument("unsupported polarization");
}

inline std::string toString(Polarization p) {
    switch (p) {
        case Polarization::TE: return "TE";
        case Polarization::TM: return "TM";
        case Polarization::Both: return "Both";
        case Polarization::LCP: return "LCP";
        case Polarization::RCP: return "RCP";
    }
    return "Unknown";
}

}
