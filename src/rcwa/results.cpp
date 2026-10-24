#include "rcwa/results.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "rcwa/geometry.hpp"
#include "rcwa/physics.hpp"

namespace rcwa {

std::vector<DiffractionMuellerResult> diffractionMuellerFromJones(
    const std::vector<DiffractionJonesResult>& rows) {
    std::vector<DiffractionMuellerResult> result;
    result.reserve(rows.size());
    for (const auto& row:rows) {
        DiffractionMuellerResult out;
        out.order=row.order; out.reflected=row.reflected;
        out.propagating=row.propagating; out.fromBottom=row.fromBottom;
        out.kNormalized=row.kNormalized; out.thetaDeg=row.thetaDeg; out.phiDeg=row.phiDeg;
        if (std::all_of(row.powerJones.begin(),row.powerJones.end(),isFinite)) {
            out.mueller=jonesToMueller(row.powerJones);
        } else if (row.propagating || !std::isfinite(row.efficiency[0]) ||
                   !std::isfinite(row.efficiency[1])) {
            out.mueller.fill(std::numeric_limits<Real>::quiet_NaN());
        }
        result.push_back(std::move(out));
    }
    return result;
}

namespace {

template <typename Result>
void setResultMetadata(Result& result,
                       int centerIdx,
                       int totalHarmonics,
                       Real wavelengthUm,
                       Real thetaDeg,
                       Real phiDeg) {
    result.centerIdx = centerIdx;
    result.wavelengthUm = wavelengthUm;
    result.thetaDeg = thetaDeg;
    result.phiDeg = phiDeg;
    result.N = totalHarmonics;
}

template <typename Result, typename Geometry>
void setResultMetadata(Result& result,
                       const Geometry& geometry,
                       Real wavelengthUm,
                       Real thetaDeg,
                       Real phiDeg) {
    setResultMetadata(
        result,
        geometry.centerIdx,
        geometry.totalHarmonics,
        wavelengthUm,
        thetaDeg,
        phiDeg);
}

} // namespace

SParameterResult makeSParameterResult(SMatrix scattering,
                                      const StackGeometry& geometry,
                                      Real wavelengthUm,
                                      Real thetaDeg,
                                      Real phiDeg) {
    SParameterResult result;
    result.S11 = std::move(scattering.S11);
    result.S12 = std::move(scattering.S12);
    result.S21 = std::move(scattering.S21);
    result.S22 = std::move(scattering.S22);
    result.orders = geometry.basis.orders;
    setResultMetadata(result, geometry, wavelengthUm, thetaDeg, phiDeg);
    return result;
}

namespace {

SpectrumResult makeSpectrumResultImpl(int centerIdx,
                                      int totalHarmonics,
                                      DiffractionResult d,
                                      Real wavelengthUm,
                                      Real thetaDeg,
                                      Real phiDeg) {
    SpectrumResult result;
    result.rOrders = std::move(d.R);
    result.tOrders = std::move(d.T);
    result.R0 = d.R0;
    result.T0 = d.T0;
    result.rTotal = d.rTotal;
    result.tTotal = d.tTotal;
    result.conservation = d.conservation;
    setResultMetadata(
        result, centerIdx, totalHarmonics, wavelengthUm, thetaDeg, phiDeg);
    return result;
}

} // namespace

SpectrumResult makeSpectrumResult(const PreparedStack& stack,
                                  DiffractionResult d,
                                  Real wavelengthUm,
                                  Real thetaDeg,
                                  Real phiDeg) {
    return makeSpectrumResultImpl(
        stack.centerIdx,
        stack.totalHarmonics,
        std::move(d),
        wavelengthUm,
        thetaDeg,
        phiDeg);
}

SpectrumResult makeSpectrumResult(const StackGeometry& geometry,
                                  DiffractionResult d,
                                  Real wavelengthUm,
                                  Real thetaDeg,
                                  Real phiDeg) {
    return makeSpectrumResultImpl(
        geometry.centerIdx,
        geometry.totalHarmonics,
        std::move(d),
        wavelengthUm,
        thetaDeg,
        phiDeg);
}

namespace {

SpectrumTotalsResult makeSpectrumTotalsResultImpl(int centerIdx,
                                                  int totalHarmonics,
                                                  DiffractionTotals d,
                                                  Real wavelengthUm,
                                                  Real thetaDeg,
                                                  Real phiDeg) {
    SpectrumTotalsResult result;
    result.R0 = d.R0;
    result.T0 = d.T0;
    result.rTotal = d.rTotal;
    result.tTotal = d.tTotal;
    result.conservation = d.conservation;
    setResultMetadata(result, centerIdx, totalHarmonics, wavelengthUm, thetaDeg, phiDeg);
    return result;
}

} // namespace

SpectrumTotalsResult makeSpectrumTotalsResult(const PreparedStack& stack,
                                              DiffractionTotals d,
                                              Real wavelengthUm,
                                              Real thetaDeg,
                                              Real phiDeg) {
    return makeSpectrumTotalsResultImpl(
        stack.centerIdx,
        stack.totalHarmonics,
        std::move(d),
        wavelengthUm,
        thetaDeg,
        phiDeg);
}

SpectrumTotalsResult makeSpectrumTotalsResult(
    const StackGeometry& geometry,
    DiffractionTotals d,
    Real wavelengthUm,
    Real thetaDeg,
    Real phiDeg) {
    return makeSpectrumTotalsResultImpl(
        geometry.centerIdx,
        geometry.totalHarmonics,
        std::move(d),
        wavelengthUm,
        thetaDeg,
        phiDeg);
}

ZeroOrderAmplitudeResult makeZeroOrderAmplitudeResult(
    const PreparedStack& stack,
    ZeroOrderAmplitudes amplitudes,
    Real wavelengthUm,
    Real thetaDeg,
    Real phiDeg) {
    ZeroOrderAmplitudeResult result;
    result.R = std::move(amplitudes.R);
    result.T = std::move(amplitudes.T);
    setResultMetadata(result, stack, wavelengthUm, thetaDeg, phiDeg);
    return result;
}

DirectionalThermalChannelResult makeDirectionalThermalChannelResult(
    const std::array<ThermalChannelPower, 4>& powers,
    const PreparedStack& stack,
    Real wavelengthUm,
    Real thetaDeg,
    Real phiDeg) {
    return {
        powers[0].absorption,
        powers[1].absorption,
        powers[0].emissivity,
        powers[1].emissivity,
        powers[0].incident,
        powers[1].incident,
        powers[0].outgoing,
        powers[1].outgoing,
        powers[2].absorption,
        powers[3].absorption,
        powers[2].emissivity,
        powers[3].emissivity,
        powers[2].incident,
        powers[3].incident,
        powers[2].outgoing,
        powers[3].outgoing,
        stack.centerIdx,
        wavelengthUm,
        thetaDeg,
        phiDeg,
        stack.totalHarmonics,
    };
}

} // namespace rcwa
