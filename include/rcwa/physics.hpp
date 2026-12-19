#pragma once

#include <utility>
#include <vector>

#include "rcwa/material.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

namespace detail {
[[nodiscard]] std::pair<std::vector<Real>, std::vector<Real>> gaussLegendre(int order);
[[nodiscard]] Complex validatedScalarIncidentIndex(Complex epsilon, Complex mu);
}

// Physical s/p electric amplitudes, including evanescent waves; H is Z0 H.
[[nodiscard]] std::array<Complex, 4> physicalPlaneWaveTangentialState(
    Complex kx, Complex ky, Complex kz, Complex epsilon, Complex mu, bool te);

// Jones [s,p] -> real Mueller [I,Q,U,V], both row-major. Convention:
// Q=|s|^2-|p|^2, U=2 Re(conj(s)*p), V=2 Im(conj(s)*p).
// M maps input Stokes to output Stokes, retaining absolute intensity.
// A power-normalized Jones matrix produces power-normalized Stokes output.
[[nodiscard]] std::array<Real,16> jonesToMueller(const std::array<Complex,4>& jones);

// V10's default Maystre sheet for complex transverse continuation:
// arg(q) in (-pi/4, 3*pi/4], with the cut at arg(q^2) = -pi/2.
[[nodiscard]] Complex modalContinuationSqrt(Complex squaredWaveNumber);

// Normalized longitudinal wave number q = kz/k0 for an isotropic medium:
// q^2 = epsilon*mu - kx^2 - ky^2.
// Decaying root, or forward energy flow for lossless propagation (q<0 in
// a double-negative medium). Complex Bloch continuation uses its own sheet.
[[nodiscard]] Complex isotropicLongitudinalWaveNumber(
    Complex epsilon,
    Complex mu,
    Complex kxNormalized,
    Complex kyNormalized);

// Validate the incident half-space required for real-power normalization and
// return its positive real refractive index.
[[nodiscard]] Complex validatedIncidentIndex(const Material& superstrate,
                                              Real wavelengthUm);

struct IsotropicWaveProperties {
    Complex q{};
    Complex teAdmittance{}; // q/mu; at ky=0, -H_x/E_y
    Complex tmAdmittance{}; // epsilon/q; at ky=0, H_y/E_x
};

// TE/TM modal admittances follow directly from Maxwell's curl equations.
// Singular q is rejected instead of silently manufacturing a nonphysical mode.
[[nodiscard]] IsotropicWaveProperties isotropicWaveProperties(
    Complex epsilon,
    Complex mu,
    Complex kxNormalized,
    Complex kyNormalized);

struct FresnelAmplitudes {
    Complex reflection{};
    Complex transmission{};
    Real reflectance{};
    Real transmittance{};
};

// Interface amplitudes for a single TE or TM incident diffraction order.  The
// admittance convention is Y_TE=q/mu and Y_TM=epsilon/q, so
// r=(Y1-Y2)/(Y1+Y2), t=2Y1/(Y1+Y2).
// Transmission is the tangential electric amplitude. A nonzero-material
// exit port at q=0 uses its finite E/H boundary limit (zero normal power).
[[nodiscard]] FresnelAmplitudes isotropicInterface(
    Complex epsilon1,
    Complex mu1,
    Complex epsilon2,
    Complex mu2,
    Complex kxNormalized,
    Complex kyNormalized,
    Polarization polarization);

struct IsotropicFilm {
    Complex epsilon{};
    Complex mu{1.0, 0.0};
    Real thicknessUm{};
};

// Stable scalar scattering recurrence for a finite isotropic stack and one
// TE/TM incident channel.  It cascades interfaces from substrate to incidence
// using exp(i*kz*d), avoiding the exponentially large intermediate entries of
// a characteristic matrix in thick absorbing films.
// Supports an exactly grazing exit port with nonzero epsilon and mu.
[[nodiscard]] FresnelAmplitudes isotropicFilmStack(
    Complex superstrateEpsilon,
    Complex superstrateMu,
    Complex substrateEpsilon,
    Complex substrateMu,
    const std::vector<IsotropicFilm>& films,
    Complex kxNormalized,
    Complex kyNormalized,
    Real wavelengthUm,
    Polarization polarization);

namespace detail {
// Return both channels in TE, TM order, sharing longitudinal propagation.
[[nodiscard]] std::array<FresnelAmplitudes, 2> isotropicFilmChannels(
    Complex topEpsilon, Complex topMu, Complex bottomEpsilon, Complex bottomMu,
    const std::vector<IsotropicFilm>& films, Complex kx, Complex ky, Real wavelengthUm);
}

// Outgoing square-root branch for exp(-i omega t): Im(q)>=0, with Re(q)>=0
// for the remaining lossless propagating case.
[[nodiscard]] Complex outgoingSqrt(Complex qSquared);

// Nonmagnetic planar TM surface mode, corresponding to RETICOLO retguide.
// kx/ky and transverse q are normalized by k0; material inputs are epsilon,
// not refractive index. Metal occupies z<0: the transverse factors are
// exp(-i*k0*metalQ*z) and exp(i*k0*dielectricQ*z). beta uses the principal
// square root; q uses the existing modal-continuation branch. A finite
// algebraic root need not be a bound surface mode (check bound).
struct SurfacePlasmonResult {
    Complex beta{}, metalQ{}, dielectricQ{};
    Real boundaryResidual{};
    bool bound{};
    // Intensity 1/e lengths (um), attenuation in dB/mm. Infinite lengths
    // represent lossless propagation or a nondecaying transverse branch.
    Real propagationLengthUm{}, metalPenetrationUm{}, dielectricPenetrationUm{};
    // Unit-interface magnetic-field convention of retguide. Integrated flux
    // and Lorentz product are NaN for an unbound root.
    Real attenuationDbPerMm{}, poynting{};
    Complex lorentzIntegral{};
};
[[nodiscard]] SurfacePlasmonResult planarSurfacePlasmon(
    Complex metalEpsilon, Complex dielectricEpsilon, Real wavelengthUm,
    Complex kyNormalized = {});

}
