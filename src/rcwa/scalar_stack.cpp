#include "rcwa/scalar_stack.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

#include "rcwa/physics.hpp"
#include "rcwa/solver.hpp"

namespace rcwa {

namespace {

bool scalarMaterial(const Material& material,
                    Real wavelengthUm,
                    Complex& epsilon,
                    Complex& mu) {
    const auto tensors = material.tensors(wavelengthUm);
    return tensorIsScalar(tensors.first, &epsilon) &&
           tensorIsScalar(tensors.second, &mu);
}

bool appendUniformScalarLayer(const LayerSpec& spec,
                              Real wavelengthUm,
                              std::vector<IsotropicFilm>& films) {
    const auto* layer = std::get_if<UniformLayer>(&spec);
    if (layer == nullptr || layer->thicknessUm < Real{0} ||
        !std::isfinite(layer->thicknessUm)) {
        return false;
    }
    Complex epsilon{};
    Complex mu{};
    if (!scalarMaterial(layer->material, wavelengthUm, epsilon, mu)) {
        return false;
    }
    films.push_back({epsilon, mu, layer->thicknessUm});
    return true;
}

struct ScalarStackInput {
    Complex superstrateEpsilon{};
    Complex superstrateMu{};
    Complex substrateEpsilon{};
    Complex substrateMu{};
    Complex kxNormalized{};
    Complex kyNormalized{};
    std::vector<IsotropicFilm> films;
};

std::optional<ScalarStackInput> makeScalarStackInput(
    const SolverState& state,
    Real wavelengthUm,
    Real thetaDeg,
    Real phiDeg) {
    requirePositive(wavelengthUm, "wavelength");
    requireFinite(thetaDeg, "theta_deg");
    requireFinite(phiDeg, "phi_deg");
    if (std::abs(thetaDeg) >= Real{90}) {
        throw std::invalid_argument(
            "theta_deg must be strictly between -90 and 90 degrees");
    }

    ScalarStackInput input;
    if (!scalarMaterial(
            state.superstrate,
            wavelengthUm,
            input.superstrateEpsilon,
            input.superstrateMu) ||
        !scalarMaterial(
            state.substrate,
            wavelengthUm,
            input.substrateEpsilon,
            input.substrateMu)) {
        return std::nullopt;
    }

    input.films.reserve(state.layers.size());
    for (const LayerSpec& layer : state.layers) {
        if (!appendUniformScalarLayer(layer, wavelengthUm, input.films)) {
            return std::nullopt;
        }
    }

    const Real theta = degToRad(thetaDeg);
    const Real phi = degToRad(std::remainder(phiDeg, Real{360}));
    const Real incidentIndex = std::real(
        detail::validatedScalarIncidentIndex(input.superstrateEpsilon, input.superstrateMu));
    const Real transverseIndex = incidentIndex * std::sin(theta);
    input.kxNormalized = {
        transverseIndex * std::cos(phi), Real{0}};
    input.kyNormalized = {
        transverseIndex * std::sin(phi), Real{0}};
    const Real mirrorTolerance=128*std::numeric_limits<Real>::epsilon()*std::max(Real{1},incidentIndex);
    if ((state.computation.symmetry.xUm && std::abs(input.kxNormalized)>mirrorTolerance) ||
        (state.computation.symmetry.yUm && std::abs(input.kyNormalized)>mirrorTolerance))
        throw std::invalid_argument("mirror plane requires an invariant Bloch wavevector");
    return input;
}

template<class Result, class Store>
std::optional<std::vector<Result>> solveScalarResponses(
    const SolverState& state,
    Real wavelengthUm,
    Real thetaDeg,
    Real phiDeg,
    const std::vector<Polarization>& polarizations, Store store) {
    const auto input = makeScalarStackInput(state, wavelengthUm, thetaDeg, phiDeg);
    if (!input) return std::nullopt;
    std::vector<Result> results;
    results.reserve(polarizations.size());
    if (polarizations.empty()) return results;

    const auto first = polarizations.front();
    const bool single = (first == Polarization::TE || first == Polarization::TM) &&
        std::all_of(polarizations.begin(), polarizations.end(), [first](auto p) { return p == first; });
    if (single) {
        const auto response = isotropicFilmStack(input->superstrateEpsilon, input->superstrateMu,
            input->substrateEpsilon, input->substrateMu, input->films, input->kxNormalized,
            input->kyNormalized, wavelengthUm, first);
        for (std::size_t i = 0; i < polarizations.size(); ++i)
            store(results.emplace_back(), response.reflectance, response.transmittance);
        return results;
    }

    const auto [te, tm] = detail::isotropicFilmChannels(input->superstrateEpsilon, input->superstrateMu,
        input->substrateEpsilon, input->substrateMu, input->films, input->kxNormalized,
        input->kyNormalized, wavelengthUm);
    const auto meanR = Real{.5} * (te.reflectance + tm.reflectance);
    const auto meanT = Real{.5} * (te.transmittance + tm.transmittance);
    for (auto pol : polarizations) {
        auto& result = results.emplace_back();
        switch (pol) {
        case Polarization::TE: store(result, te.reflectance, te.transmittance); break;
        case Polarization::TM: store(result, tm.reflectance, tm.transmittance); break;
        default: store(result, meanR, meanT); break;
        }
    }
    return results;
}

template<class Result>
void setPower(Result& out, Real r, Real t) {
    out.R0 = out.rTotal = r;
    out.T0 = out.tTotal = t;
    out.conservation = r + t;
}

}

std::optional<std::vector<DiffractionResult>> solveUniformScalarSpectra(
    const SolverState& state,
    const StackGeometry& geometry,
    Real wavelengthUm,
    Real thetaDeg,
    Real phiDeg,
    const std::vector<Polarization>& polarizations) {
    return solveScalarResponses<DiffractionResult>(state, wavelengthUm, thetaDeg, phiDeg,
        polarizations, [&](DiffractionResult& result, Real r, Real t) {
            setPower(result, r, t);
            result.R.resize(geometry.totalHarmonics);
            result.T.resize(geometry.totalHarmonics);
            result.R[geometry.centerIdx] = r;
            result.T[geometry.centerIdx] = t;
        });
}

std::optional<std::vector<DiffractionTotals>> solveUniformScalarTotals(
    const SolverState& state,
    Real wavelengthUm,
    Real thetaDeg,
    Real phiDeg,
    const std::vector<Polarization>& polarizations) {
    return solveScalarResponses<DiffractionTotals>(state, wavelengthUm, thetaDeg, phiDeg,
        polarizations, setPower<DiffractionTotals>);
}

}
