#pragma once

#include <array>
#include <vector>

#include "rcwa/matrix.hpp"
#include "rcwa/smatrix.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

struct PreparedStack;
struct StackGeometry;

// Per-order and total diffraction efficiencies for one wavelength/incidence solve.
struct SpectrumResult {
    std::vector<Real> rOrders;
    std::vector<Real> tOrders;
    int centerIdx{};

    Real R0{};
    Real T0{};
    Real rTotal{};
    Real tTotal{};
    Real conservation{};

    Real wavelengthUm{};
    Real thetaDeg{};
    Real phiDeg{};
    int N{};
};

// Lightweight spectrum result for scans that only need zero-order and totals.
struct SpectrumTotalsResult {
    int centerIdx{};

    Real R0{};
    Real T0{};
    Real rTotal{};
    Real tTotal{};
    Real conservation{};

    Real wavelengthUm{};
    Real thetaDeg{};
    Real phiDeg{};
    int N{};
};

// Dense scattering matrix for the retained TE/TM diffraction channels.
struct SParameterResult {
    Matrix S11;
    Matrix S12;
    Matrix S21;
    Matrix S22;
    std::vector<HarmonicIndex> orders;
    int centerIdx{};

    Real wavelengthUm{};
    Real thetaDeg{};
    Real phiDeg{};
    int N{};
};

// Row-major 2x2 matrices: output (s,p), input (s,p), with unit electric
// incident amplitudes. Power-normalized entries are NaN for nonradiative ports.
struct DiffractionJonesResult {
    HarmonicIndex order;
    bool reflected{}, propagating{};
    std::array<Complex, 3> kNormalized{};
    std::array<Complex, 4> jones{}, powerJones{};
    Real thetaDeg{}, phiDeg{};
    bool fromBottom{};
    // Columns are unit-electric TE/TM incidence; rows are Cartesian x/y/z.
    std::array<Complex, 6> electric{}, magnetic{};
    // Total efficiency per input polarization and row-major (output,input)
    // s/p power decomposition. Lossless evanescent channels carry zero power;
    // absorbing output media have NaN efficiencies (physical E/H remain valid).
    std::array<Real, 2> efficiency{};
    std::array<Real, 4> polarizationEfficiency{};
};

struct DiffractionMuellerResult {
    HarmonicIndex order;
    bool reflected{}, propagating{}, fromBottom{};
    std::array<Complex,3> kNormalized{};
    Real thetaDeg{}, phiDeg{};
    // Row-major power Mueller matrix in local [I,Q,U,V] s/p coordinates.
    // Zero for lossless evanescent orders; NaN for unsupported power ports
    // (including absorbing output media), as in DiffractionJonesResult.
    std::array<Real,16> mueller{};
};
[[nodiscard]] std::vector<DiffractionMuellerResult> diffractionMuellerFromJones(
    const std::vector<DiffractionJonesResult>& rows);

// Coherent zero-order reflection/transmission amplitude matrices.
struct ZeroOrderAmplitudeResult {
    Matrix R;
    Matrix T;
    int centerIdx{};

    Real wavelengthUm{};
    Real thetaDeg{};
    Real phiDeg{};
    int N{};
};

// Directional absorptivity/emissivity for the zero-order TE/TM and coherent
// LCP/RCP channels above the stack.
struct DirectionalThermalChannelResult {
    Real teAbsorptivity{};
    Real tmAbsorptivity{};
    Real teEmissivity{};
    Real tmEmissivity{};
    Real teIncidentScattering{};
    Real tmIncidentScattering{};
    Real teOutgoingScattering{};
    Real tmOutgoingScattering{};
    Real lcpAbsorptivity{};
    Real rcpAbsorptivity{};
    Real lcpEmissivity{};
    Real rcpEmissivity{};
    Real lcpIncidentScattering{};
    Real rcpIncidentScattering{};
    Real lcpOutgoingScattering{};
    Real rcpOutgoingScattering{};
    int centerIdx{};

    Real wavelengthUm{};
    Real thetaDeg{};
    Real phiDeg{};
    int N{};
};

struct SpectrumThermalBatchResult {
    std::vector<SpectrumTotalsResult> spectra;
    std::vector<DirectionalThermalChannelResult> thermalChannels;
};

// Result shapers consume solved data; they never prepare a stack or solve it.
[[nodiscard]] SParameterResult makeSParameterResult(
    SMatrix scattering,
    const StackGeometry& geometry,
    Real wavelengthUm,
    Real thetaDeg,
    Real phiDeg);
[[nodiscard]] SpectrumResult makeSpectrumResult(const PreparedStack& stack,
                                                 DiffractionResult d,
                                                 Real wavelengthUm,
                                                 Real thetaDeg,
                                                 Real phiDeg);
[[nodiscard]] SpectrumResult makeSpectrumResult(const StackGeometry& geometry,
                                                 DiffractionResult d,
                                                 Real wavelengthUm,
                                                 Real thetaDeg,
                                                 Real phiDeg);
[[nodiscard]] SpectrumTotalsResult makeSpectrumTotalsResult(
    const PreparedStack& stack,
    DiffractionTotals d,
    Real wavelengthUm,
    Real thetaDeg,
    Real phiDeg);
[[nodiscard]] SpectrumTotalsResult makeSpectrumTotalsResult(
    const StackGeometry& geometry,
    DiffractionTotals d,
    Real wavelengthUm,
    Real thetaDeg,
    Real phiDeg);
[[nodiscard]] ZeroOrderAmplitudeResult makeZeroOrderAmplitudeResult(
    const PreparedStack& stack,
    ZeroOrderAmplitudes amplitudes,
    Real wavelengthUm,
    Real thetaDeg,
    Real phiDeg);
[[nodiscard]] DirectionalThermalChannelResult makeDirectionalThermalChannelResult(
    const std::array<ThermalChannelPower, 4>& powers,
    const PreparedStack& stack,
    Real wavelengthUm,
    Real thetaDeg,
    Real phiDeg);

} // namespace rcwa
