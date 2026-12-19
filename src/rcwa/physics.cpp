#include "rcwa/physics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace rcwa {

namespace detail {
std::pair<std::vector<Real>, std::vector<Real>> gaussLegendre(int order) {
    if (order < 1) throw std::invalid_argument("Gauss order must be positive");
    std::vector<Real> nodes(order), weights(order);
    for (int i=0; i<(order+1)/2; ++i) {
        Real root=std::cos(pi*(i+Real{.75})/(order+Real{.5}));
        Real derivative{};
        for (int iteration=0; iteration<32; ++iteration) {
            Real p0=1, p1=root;
            for (int j=2; j<=order; ++j) {
                const Real next=((2*j-1)*root*p1-(j-1)*p0)/j;
                p0=p1; p1=next;
            }
            derivative=order*(root*p1-p0)/(root*root-1);
            const Real change=p1/derivative;
            root-=change;
            if (std::abs(change)<Real{8}*std::numeric_limits<Real>::epsilon()) break;
            if (iteration==31) throw std::runtime_error("Gauss-Legendre quadrature did not converge");
        }
        const Real weight=Real{2}/((Real{1}-root*root)*derivative*derivative);
        nodes[i]=-root; nodes[order-1-i]=root;
        weights[i]=weights[order-1-i]=weight;
    }
    return {std::move(nodes),std::move(weights)};
}
}

std::array<Complex, 4> physicalPlaneWaveTangentialState(Complex kx,
                                                            Complex ky,
                                                            Complex kz,
                                                            Complex eps,
                                                            Complex mu,
                                                            bool te) {
    const Complex kp = std::sqrt(kx * kx + ky * ky);
    Complex sx{};
    Complex sy{1.0, 0.0};
    if (std::abs(kp) >= 1e-14) {
        sx = -ky / kp;
        sy = kx / kp;
    }

    if (te) {
        return {
            sx,
            sy,
            -kz * sy / mu,
            kz * sx / mu,
        };
    }

    const Complex n = outgoingSqrt(eps * mu);
    const Complex px = sy * kz / n;
    const Complex py = -sx * kz / n;
    const Complex pz = (sx * ky - sy * kx) / n;
    return {
        px,
        py,
        (ky * pz - kz * py) / mu,
        (kz * px - kx * pz) / mu,
    };
}


std::array<Real,16> jonesToMueller(const std::array<Complex,4>& jones) {
    for (const auto value:jones) requireFinite(value,"Jones coefficient");
    // C = <e e^H> = (I sigma0+Q sigma1+U sigma2+V sigma3)/2;
    // propagate C_out=J C_in J^H. SCATMECH (6c497588), mueller.cpp,
    // uses the same Jones-to-Stokes construction with its own Jones storage.
    const std::array<std::array<Complex,4>,4> basis{{
        {1,0,0,1}, {1,0,0,-1}, {0,1,1,0}, {0,-iu,iu,0}}};
    std::array<Real,16> result{};
    for (std::size_t column=0;column<4;++column) {
        std::array<Complex,4> coherence{};
        for (std::size_t r=0;r<2;++r) for (std::size_t c=0;c<2;++c)
            for (std::size_t a=0;a<2;++a) for (std::size_t b=0;b<2;++b)
                coherence[2*r+c] += Real{.5}*jones[2*r+a]*basis[column][2*a+b]*
                                    std::conj(jones[2*c+b]);
        result[column] = (coherence[0]+coherence[3]).real();
        result[4+column] = (coherence[0]-coherence[3]).real();
        result[8+column] = Real{2}*coherence[1].real();
        result[12+column] = -Real{2}*coherence[1].imag();
    }
    for (const Real value:result) requireFinite(value,"Mueller coefficient");
    return result;
}

Complex modalContinuationSqrt(Complex squaredWaveNumber) {
    // Rotation of the mathematical root, equivalent to V10 retsqrt(x,-1).
    return std::exp(iu * pi / Real{4}) * std::sqrt(-iu * squaredWaveNumber);
}

SurfacePlasmonResult planarSurfacePlasmon(Complex metalEpsilon,
    Complex dielectricEpsilon, Real wavelengthUm, Complex kyNormalized) {
    requireFinite(metalEpsilon, "metal epsilon");
    requireFinite(dielectricEpsilon, "dielectric epsilon");
    requireFinite(kyNormalized, "normalized ky");
    requirePositive(wavelengthUm, "wavelength");
    const auto sum = metalEpsilon + dielectricEpsilon;
    const Real scale = std::max(std::abs(metalEpsilon), std::abs(dielectricEpsilon));
    if (scale == 0 || std::abs(sum) <= std::numeric_limits<Real>::epsilon()*scale ||
        metalEpsilon == Complex{} || dielectricEpsilon == Complex{})
        throw std::domain_error("planar surface mode is singular for zero epsilon or epsilon_m+epsilon_d=0");
    const auto transverseSquared = metalEpsilon * (dielectricEpsilon / sum);
    SurfacePlasmonResult result;
    result.beta = std::sqrt(transverseSquared - kyNormalized*kyNormalized);
    // Algebraically epsilon-beta_parallel^2, without cancellation near the
    // dielectric light line for a highly conducting metal.
    result.metalQ = modalContinuationSqrt(metalEpsilon * (metalEpsilon / sum));
    result.dielectricQ = modalContinuationSqrt(dielectricEpsilon * (dielectricEpsilon / sum));
    requireFinite(result.beta, "surface propagation constant");
    requireFinite(result.metalQ, "metal transverse wave number");
    requireFinite(result.dielectricQ, "dielectric transverse wave number");
    const auto metalTerm = result.metalQ / metalEpsilon;
    const auto dielectricTerm = result.dielectricQ / dielectricEpsilon;
    const Real norm = std::abs(metalTerm) + std::abs(dielectricTerm);
    if (norm == 0 || result.beta == Complex{} ||
        result.metalQ == Complex{} || result.dielectricQ == Complex{})
        throw std::domain_error("planar surface mode is singular at cutoff");
    result.boundaryResidual = std::abs(metalTerm + dielectricTerm) / norm;
    result.bound = result.boundaryResidual <= 128*std::numeric_limits<Real>::epsilon() &&
                   result.metalQ.imag() > 0 && result.dielectricQ.imag() > 0;
    const Real k0 = twoPi / wavelengthUm;
    const auto length = [k0](Complex waveNumber) {
        const Real decay = std::abs(waveNumber.imag());
        return decay == 0 ? std::numeric_limits<Real>::infinity() : 1/(2*k0*decay);
    };
    result.propagationLengthUm = length(result.beta);
    result.metalPenetrationUm = length(result.metalQ);
    result.dielectricPenetrationUm = length(result.dielectricQ);
    result.attenuationDbPerMm = 20*k0*std::abs(result.beta.imag())*1000/std::log(Real{10});
    const Complex fluxFactor = transverseSquared / result.beta;
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    // RETICOLO's unit-interface magnetic-field convention. Only a bound mode
    // has convergent half-space integrals; expose NaN for an algebraic root.
    result.poynting = result.bound ?
        std::real(fluxFactor / metalEpsilon)/(4*k0*result.metalQ.imag()) +
        std::real(fluxFactor / dielectricEpsilon)/(4*k0*result.dielectricQ.imag()) : nan;
    result.lorentzIntegral = result.bound ? iu*fluxFactor/k0 *
        (Complex{1}/(metalEpsilon*result.metalQ) +
         Complex{1}/(dielectricEpsilon*result.dielectricQ)) : Complex{nan,nan};
    return result;
}

namespace {

Complex checkedRatio(Complex numerator, Complex denominator, const char* name) {
    // A scalar division is not singular merely because its denominator is
    // small in absolute units (or its finite quotient is large).
    if (denominator == Complex{}) {
        throw std::domain_error(std::string(name) + " has a zero denominator");
    }
    const Complex result = numerator / denominator;
    requireFinite(result, name);
    return result;
}

struct IsotropicPortState {
    Complex electric;
    Complex magnetic;
};

IsotropicPortState isotropicPortState(Complex epsilon, Complex mu,
                                      Complex kx, Complex ky,
                                      Polarization polarization) {
    const Complex q = isotropicLongitudinalWaveNumber(epsilon, mu, kx, ky);
    // A homogeneous E/H pair retains the critical-angle limit without
    // dividing by q. Zero mu or simultaneous epsilon=q=0 still needs a
    // separately specified constitutive limit.
    if (mu == Complex{} || (epsilon == Complex{} && q == Complex{})) {
        throw std::domain_error("isotropic exit port has a singular constitutive limit");
    }
    IsotropicPortState port;
    if (polarization == Polarization::TE) {
        port = {mu, q};
    } else if (polarization == Polarization::TM) {
        port = {q, epsilon};
    } else {
        throw std::invalid_argument("isotropic exit port expects one coherent TE or TM channel");
    }
    const Real scale = std::max(std::abs(port.electric), std::abs(port.magnetic));
    port.electric /= scale;
    port.magnetic /= scale;
    return port;
}

Real transmittedPower(Complex incidentAdmittance, const IsotropicPortState& port,
                      Complex amplitude) {
    const Real incoming = incidentAdmittance.real();
    const Real outgoing = std::real(port.magnetic * std::conj(port.electric));
    return incoming > 0 && outgoing > 0
        ? outgoing / incoming * std::norm(amplitude) : Real{0};
}

struct FilmPhase {
    Complex phase, cosine, sineOverQ;
};

// Scaling by exp(i*delta) keeps thick passive films bounded.
FilmPhase filmPhase(const IsotropicFilm& film, Complex transverseSquared, Real k0) {
    const Complex q = outgoingSqrt(film.epsilon*film.mu - transverseSquared);
    const Real distance = k0*film.thicknessUm;
    const Complex delta = q*distance;
    const Complex phase = boundedExp(iu*delta);
    const Complex cosine = (Complex{1} + phase*phase)/Real{2};
    Complex sineOverQ;
    if (std::abs(delta) < Real{1e-3}) {
        const Complex square = delta*delta;
        sineOverQ = distance*phase*(Complex{1} - square/Real{6} + square*square/Real{120});
    } else {
        sineOverQ = (phase*phase - Complex{1})/(Real{2}*iu*q);
    }
    return {phase, cosine, sineOverQ};
}

struct FilmChannel {
    IsotropicPortState substrate;
    Complex yi;
    Real reference;
    Complex reflection, transmission;

    FilmChannel(IsotropicPortState port, Complex admittance)
        : substrate(port), yi(admittance), reference(std::abs(yi)) {
        // Match incident admittance even at very small Y. Keep the E/H
        // pair coefficient so TM stays finite at an exit cutoff.
        requirePositive(reference, "film reference admittance");
        const Complex electric = reference * substrate.electric;
        const Complex sum = electric + substrate.magnetic;
        reflection = checkedRatio(electric-substrate.magnetic, sum, "film exit reflection");
        transmission = checkedRatio(Real{2}*reference, sum, "film exit transmission");
    }

    void append(const FilmPhase& propagation, Complex electric, Complex magnetic) {
        const auto& [phase, cosine, sineOverQ] = propagation;
        const Complex b = -iu*reference*electric*sineOverQ;
        const Complex c = -iu*magnetic*sineOverQ/reference;
        const Complex sum = Real{2}*cosine + b + c;
        const Complex r = checkedRatio(b-c, sum, "film reflection");
        const Complex t = checkedRatio(Real{2}*phase, sum, "film transmission");
        const Complex denominator = Complex{1} - r*reflection;
        transmission = checkedRatio(t*transmission, denominator, "film cascade transmission");
        reflection = r + checkedRatio(t*t*reflection, denominator, "film cascade reflection");
    }

    FresnelAmplitudes finish() {
        const Complex entrance = yi/reference;
        const Complex entranceSum = entrance + Complex{1};
        const Complex r = checkedRatio(entrance-Complex{1}, entranceSum, "film entrance reflection");
        const Complex t = checkedRatio(Real{2}*entrance, entranceSum, "film entrance transmission");
        const Complex reverseT = checkedRatio(Complex{2}, entranceSum, "film entrance reverse transmission");
        const Complex denominator = Complex{1} + r*reflection;
        transmission = checkedRatio(t*transmission, denominator, "film stack transmission");
        reflection = r + checkedRatio(reverseT*t*reflection, denominator, "film stack reflection");

        return {reflection, substrate.electric * transmission, std::norm(reflection),
                transmittedPower(yi, substrate, transmission)};
    }
};

template<class Append>
void cascadeFilms(const std::vector<IsotropicFilm>& films, Complex transverseSquared,
                  Real wavelengthUm, Append append) {
    const Real k0 = twoPi / wavelengthUm;
    for (auto film = films.rbegin(); film != films.rend(); ++film) {
        requireFinite(film->epsilon, "film epsilon");
        requireFinite(film->mu, "film mu");
        if (film->thicknessUm < Real{0} || !std::isfinite(film->thicknessUm))
            throw std::invalid_argument("film thickness must be finite and non-negative");
        if (film->thicknessUm == 0) continue;
        const auto ratio = [&](Complex material) {
            return transverseSquared == Complex{} ? Complex{} :
                checkedRatio(transverseSquared, material, "film transverse constitutive ratio");
        };
        append(filmPhase(*film, transverseSquared, k0), *film, ratio);
    }
}

}

Complex isotropicLongitudinalWaveNumber(Complex epsilon,
                                        Complex mu,
                                        Complex kxNormalized,
                                        Complex kyNormalized) {
    requireFinite(epsilon, "epsilon");
    requireFinite(mu, "mu");
    requireFinite(kxNormalized, "normalized kx");
    requireFinite(kyNormalized, "normalized ky");
    Complex q = outgoingSqrt(epsilon * mu -
                             kxNormalized * kxNormalized -
                             kyNormalized * kyNormalized);
    // In a lossless double-negative medium the forward energy flux has
    // negative phase velocity. This is also the limit of infinitesimal
    // passive loss; the mathematical positive root would give Y_TE,Y_TM<0.
    // Evanescent waves retain the decaying branch.
    if (q.imag() == Real{0} && epsilon.imag() == Real{0} && mu.imag() == Real{0} &&
        epsilon.real() < Real{0} && mu.real() < Real{0}) {
        q = -q;
    }
    return q;
}

Complex validatedIncidentIndex(const Material& superstrate, Real wavelengthUm) {
    const auto [epsilon, mu] = superstrate.tensors(wavelengthUm);
    Complex epsilonScalar{};
    Complex muScalar{};
    if (!tensorIsScalar(epsilon, &epsilonScalar) ||
        !tensorIsScalar(mu, &muScalar)) {
        throw std::invalid_argument(
            "incident superstrate must be an isotropic scalar material");
    }
    return detail::validatedScalarIncidentIndex(epsilonScalar, muScalar);
}

Complex detail::validatedScalarIncidentIndex(Complex epsilonScalar, Complex muScalar) {
    const Real materialScale = std::max({Real{1}, std::abs(epsilonScalar), std::abs(muScalar)});
#ifdef RCWA_SINGLE_PRECISION
    const Real lossTolerance = Real{1e-5f};
#else
    const Real lossTolerance = Real{1e-12};
#endif
    if (std::abs(std::imag(epsilonScalar)) > lossTolerance * materialScale ||
        std::abs(std::imag(muScalar)) > lossTolerance * materialScale) {
        throw std::invalid_argument(
            "incident superstrate must be lossless; injection from a lossy or active "
            "half-space has no unambiguous far-field power normalization");
    }
    const Complex index = outgoingSqrt(epsilonScalar * muScalar);
    if (!isFinite(index) ||
        std::abs(std::imag(index)) > lossTolerance * std::max(Real{1}, std::abs(index)) ||
        !(std::real(index) > Real{0})) {
        throw std::invalid_argument(
            "incident superstrate must have a positive real refractive index");
    }
    return {std::real(index), Real{0}};
}

IsotropicWaveProperties isotropicWaveProperties(Complex epsilon,
                                                Complex mu,
                                                Complex kxNormalized,
                                                Complex kyNormalized) {
    const Complex q = isotropicLongitudinalWaveNumber(
        epsilon, mu, kxNormalized, kyNormalized);
    if (q == Complex{}) {
        throw std::domain_error("isotropic modal admittance is singular at q=0");
    }
    return {q, checkedRatio(q, mu, "TE modal admittance"),
            checkedRatio(epsilon, q, "TM modal admittance")};
}

FresnelAmplitudes isotropicInterface(Complex epsilon1,
                                     Complex mu1,
                                     Complex epsilon2,
                                     Complex mu2,
                                     Complex kxNormalized,
                                     Complex kyNormalized,
                                     Polarization polarization) {
    const auto first = isotropicWaveProperties(
        epsilon1, mu1, kxNormalized, kyNormalized);
    const auto port = isotropicPortState(
        epsilon2, mu2, kxNormalized, kyNormalized, polarization);
    const Complex y1 = polarization == Polarization::TE
        ? first.teAdmittance : first.tmAdmittance;
    const Complex incident = y1 * port.electric;
    const Complex denominator = incident + port.magnetic;
    const Complex r = checkedRatio(incident - port.magnetic, denominator, "Fresnel reflection");
    const Complex amplitude = checkedRatio(Real{2} * y1, denominator, "Fresnel transmission");
    return {r, port.electric * amplitude, std::norm(r), transmittedPower(y1, port, amplitude)};
}

FresnelAmplitudes isotropicFilmStack(Complex superstrateEpsilon,
                                     Complex superstrateMu,
                                     Complex substrateEpsilon,
                                     Complex substrateMu,
                                     const std::vector<IsotropicFilm>& films,
                                     Complex kxNormalized,
                                     Complex kyNormalized,
                                     Real wavelengthUm,
                                     Polarization polarization) {
    requirePositive(wavelengthUm, "wavelength");
    if (polarization != Polarization::TE && polarization != Polarization::TM)
        throw std::invalid_argument("isotropicFilmStack expects one coherent TE or TM channel");
    const auto incident = isotropicWaveProperties(
        superstrateEpsilon, superstrateMu, kxNormalized, kyNormalized);
    const auto substrate = isotropicPortState(
        substrateEpsilon, substrateMu, kxNormalized, kyNormalized, polarization);
    const Complex yi = polarization == Polarization::TE ? incident.teAdmittance : incident.tmAdmittance;
    FilmChannel channel(substrate, yi);
    const Complex transverse = kxNormalized*kxNormalized + kyNormalized*kyNormalized;
    if (polarization == Polarization::TE) {
        cascadeFilms(films, transverse, wavelengthUm, [&](const auto& phase, const auto& f, auto ratio) {
            channel.append(phase, f.mu, f.epsilon - ratio(f.mu));
        });
    } else {
        cascadeFilms(films, transverse, wavelengthUm, [&](const auto& phase, const auto& f, auto ratio) {
            channel.append(phase, f.mu - ratio(f.epsilon), f.epsilon);
        });
    }
    return channel.finish();
}

std::array<FresnelAmplitudes, 2> detail::isotropicFilmChannels(
    Complex topEpsilon, Complex topMu, Complex bottomEpsilon, Complex bottomMu,
    const std::vector<IsotropicFilm>& films, Complex kx, Complex ky, Real wavelengthUm) {
    requirePositive(wavelengthUm, "wavelength");
    const auto incident = isotropicWaveProperties(topEpsilon, topMu, kx, ky);
    FilmChannel te(isotropicPortState(bottomEpsilon, bottomMu, kx, ky, Polarization::TE),
                   incident.teAdmittance);
    FilmChannel tm(isotropicPortState(bottomEpsilon, bottomMu, kx, ky, Polarization::TM),
                   incident.tmAdmittance);
    cascadeFilms(films, kx*kx + ky*ky, wavelengthUm, [&](const auto& phase, const auto& f, auto ratio) {
        te.append(phase, f.mu, f.epsilon - ratio(f.mu));
        tm.append(phase, f.mu - ratio(f.epsilon), f.epsilon);
    });
    return {te.finish(), tm.finish()};
}

Complex outgoingSqrt(Complex qSquared) {
    if (!isFinite(qSquared)) {
        throw std::invalid_argument(
            std::string("longitudinal wave-number square must be finite"));
    }
    Complex q = std::sqrt(qSquared);
    // RETICOLO's retsqrt(x, 0) uses the outgoing Petit cut: attenuation
    // (Im(q) > 0) has priority, and only the exactly lossless branch is
    // oriented toward +Re(q).  Do not introduce a tolerance here; an
    // infinitesimal material loss must select the same side of the cut.
    if (std::imag(q) < Real{0.0} ||
        (std::imag(q) == Real{0.0} && std::real(q) < Real{0.0})) {
        q = -q;
    }
    return q;
}

}
