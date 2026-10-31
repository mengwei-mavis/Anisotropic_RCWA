#pragma once

#include "rcwa/solver.hpp"
#include <functional>

namespace rcwa {

// All bodies are ordered in global +z, with their original tensor coordinates.
// Interior exterior media must be vacuum. Non-vacuum outer halfspaces belong
// to the adjacent body's isothermal reservoir. Vacuum outer ports are separate
// top/bottom environment reservoirs, appended after the bodies in that order.
struct ThermalBody {
    SolverState state;
    Vec2 shiftUm{};
};

struct ThermalTransmission {
    // [gap profile][wavelength][k point][source reservoir][receiver reservoir].
    std::vector<Real> total, te, tm, balanceResidual;
    std::vector<Real> wavelengthsUm;
    std::vector<Vec2> wavevectorsUmInv;
    std::vector<std::vector<Real>> gapsUm;
    std::vector<std::string> reservoirs;
};

struct ThermalExchange {
    Matrix directed, conductance;
    std::vector<Real> net, photonsNet;
};

struct ThermalField {
    std::vector<Matrix> correlation;
    std::vector<Real> loss;
};

// Immutable one-(omega,k) scattering snapshot. Gap/shift scans reuse Maxwell
// solves; noise propagation retains cross-port and polarization correlations.
class ThermalPoint {
public:
    [[nodiscard]] ThermalTransmission transmission(const std::vector<std::vector<Real>>& gapsUm) const;
    // Physical [Ex,Ey,Ez,Hx,Hy,Hz] correlations per dω/(2π) d²k/(2π)².
    // z is measured from the upper face of the selected vacuum gap, in um.
    [[nodiscard]] std::vector<Matrix> gapCorrelation(const std::vector<Real>& gapsUm,
        std::size_t gap, const std::vector<Vec3>& pointsUm,
        const std::vector<Real>& temperaturesK) const;
    [[nodiscard]] std::vector<Matrix> gapCrossCorrelation(const std::vector<Real>& gapsUm,
        std::size_t gap, const std::vector<Vec3>& pointsUm, std::size_t otherGap,
        const std::vector<Vec3>& otherPointsUm, const std::vector<Real>& temperaturesK) const;
    // Excess over global equilibrium at this body's temperature; loss is net heating in W/m^3 per spectral measure.
    [[nodiscard]] ThermalField bodyExcess(const std::vector<Real>& gapsUm, std::size_t body,
        const std::vector<Vec3>& pointsUm, const std::vector<Real>& temperaturesK) const;
private:
    struct Data;
    std::shared_ptr<const Data> mData;
    explicit ThermalPoint(std::shared_ptr<const Data> data) : mData(std::move(data)) {}
    friend class ThermalSystem;
};

class ThermalSystem {
public:
    ThermalSystem(std::vector<ThermalBody> bodies, std::vector<Real> gapsUm);
    [[nodiscard]] ThermalPoint prepare(Real wavelengthUm, Vec2 wavevectorUmInv) const;
    [[nodiscard]] ThermalTransmission transmission(const std::vector<Real>& wavelengthsUm,
        const std::vector<Vec2>& wavevectorsUmInv,
        const std::vector<std::vector<Real>>& gapProfilesUm = {}, int workers = 1) const;
    [[nodiscard]] const std::vector<Real>& gaps() const noexcept;
    [[nodiscard]] bool planar() const;
private:
    struct Data;
    std::shared_ptr<const Data> mData;
};

// Partition an existing stack into independently thermalized contiguous layer
// groups. Zero vacuum gaps reconnect the exact physical interfaces. No second
// layer solver is introduced; halfspaces remain attached to end groups.
[[nodiscard]] std::vector<ThermalBody> thermalLayerGroups(
    const ThermalBody& body, const std::vector<std::size_t>& boundaries);

[[nodiscard]] Real planckEnergy(Real omegaRadS, Real temperatureK);
[[nodiscard]] Real planckTemperatureDerivative(Real omegaRadS, Real temperatureK);
// kWeights integrate physical dkx*dky in um^-2, without (2π)^-2.
// Returns K(omega) in m^-2, ordered [gap][wavelength][source][receiver].
[[nodiscard]] std::vector<Real> integrateThermalWavevectors(
    const ThermalTransmission& transmission, const std::vector<Real>& kWeights);
// omegaWeights integrate dω in rad/s (without (2π)^-1). Optical properties
// are frozen at the state used to compute kernels. Off-diagonal conductance
// is d(net power_receiver)/dT_source; diagonal includes all outgoing channels.
[[nodiscard]] ThermalExchange integrateThermalExchange(
    const std::vector<Real>& omegaRadS, const std::vector<Real>& omegaWeights,
    const std::vector<Real>& kernelsPerM2, const std::vector<Real>& temperaturesK);

using ThermalFunction = std::function<std::vector<Real>(Real, const std::vector<Real>&)>;

struct ThermalBalance {
    std::vector<Real> temperatures, residual;
    Matrix jacobian;
    std::size_t iterations{}, evaluations{};
};

struct ThermalHistory {
    std::vector<Real> temperatures;
    std::size_t accepted{}, rejected{}, evaluations{};
};

[[nodiscard]] ThermalBalance solveThermalBalance(const ThermalFunction& power,
    std::vector<Real> temperatures, const std::vector<std::size_t>& fixed,
    Real time = 0, Real tolerance = 1e-6, int maxIterations = 40);
// Rate returns dT/dt in K/s. Fixed reservoirs retain their initial temperature.
[[nodiscard]] ThermalHistory evolveThermalTemperatures(const ThermalFunction& rate,
    std::vector<Real> temperatures, const std::vector<std::size_t>& fixed,
    const std::vector<Real>& times, Real absoluteTolerance = 1e-3,
    Real relativeTolerance = 1e-5, Real maxStep = 0, std::size_t maxSteps = 10000);

struct ThermalIntegral {
    std::vector<Real> value, error;
    std::size_t evaluations{}, intervals{};
    bool converged{};
};

[[nodiscard]] ThermalIntegral integrateThermalAdaptive(
    const std::function<std::vector<Real>(Real)>& evaluate, const std::vector<Real>& edges,
    Real absoluteTolerance, Real relativeTolerance, std::size_t maxIntervals = 256);

}
