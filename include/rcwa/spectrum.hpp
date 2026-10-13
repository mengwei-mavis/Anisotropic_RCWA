#pragma once

#include "rcwa/results.hpp"
#include <array>
#include <functional>
#include <optional>
#include <string>
#include <utility>

namespace rcwa {

struct ConvergenceStep {
    std::vector<Complex> values;
    Real absoluteChange{}, scaledChange{};
    bool accepted{};
};
struct ConvergenceResult {
    std::vector<ConvergenceStep> history;
    bool converged{};
};
// Compare every observable against every member of the preceding stable window.
// Values must describe the same physical samples at all levels. This estimates
// observed refinement stability, not error against an unknown exact solution.
[[nodiscard]] ConvergenceResult convergenceScan(
    const std::function<std::vector<Complex>(std::size_t)>& evaluate, std::size_t levels,
    Real absoluteTolerance=1e-4, Real relativeTolerance=1e-3,
    std::size_t stableSteps=2, bool stopOnConvergence=true);

// Batch request item for angle scans where each angle can use a different polarization.
struct SpectrumAnglePolarization {
    Real thetaDeg{};
    Polarization polarization{Polarization::TE};
};

struct DirectionalSpectrumRow {
    Real wavelength{}, theta{}, phi{};
    int harmonics{};
    std::string polarization;
    Real reflection{}, transmission{}, absorption{}, emissivity{}, incidentScattering{};
};
struct PairedSpectrumRow {
    DirectionalSpectrumRow forward, reverse;
    Real emissivitySame{}, emissivityReverse{}, contrast{}, conservation{}, reverseConservation{};
};
[[nodiscard]] std::vector<PairedSpectrumRow>
combineDirectionalSpectra(const std::vector<DirectionalSpectrumRow> &spectrum,
                          const std::vector<DirectionalSpectrumRow> &forwardChannels,
                          const std::vector<DirectionalSpectrumRow> &reverseChannels, Real forwardAngle,
                          Real reverseAngle);

struct RootOptions {
    Real tolerance{1e-11}, residualTolerance{1e-10};
    int maxIterations{60};
    std::optional<std::array<Real, 4>> bounds;
    bool analytic{true};
};
void validateRootOptions(const RootOptions& options);
struct RootResult {
    Complex root{}, value{};
    Real residual{}, error{};
    int iterations{};
    bool converged{};
    std::string status;
    std::vector<std::pair<Complex, Complex>> history;
};
using ComplexFunction = std::function<Complex(Complex)>;
[[nodiscard]] RootResult findComplexRoot(const ComplexFunction &, std::vector<Complex> seeds,
                                         const RootOptions &options = {});
struct RootAttempt {
    bool pole{}, accepted{};
    RootResult result;
};
struct ZerosPolesResult {
    std::vector<Complex> zeros, poles;
    std::vector<RootAttempt> attempts;
};
[[nodiscard]] ZerosPolesResult findZerosPoles(const ComplexFunction &, std::array<Real, 4> bounds,
                                              int zeroAttempts = 12, int poleAttempts = 12,
                                              unsigned seed = 0, RootOptions options = {});
[[nodiscard]] int contourCount(const ComplexFunction &, const std::vector<Complex> &contour,
                               Real maxPhaseStep = pi / 2);
[[nodiscard]] Real qualityFactor(Complex pole, bool wavelength = false);
[[nodiscard]] std::pair<Complex, Real>
qualityFromThicknessPoles(const std::vector<Complex> &wavelengths, const std::vector<Complex> &poles,
                          std::optional<Real> height = std::nullopt);
struct PeakMetrics {
    Real wavelengthUm{}, value{}, fwhmUm{}, leftHalfMaxUm{}, rightHalfMaxUm{};
};
[[nodiscard]] PeakMetrics measurePeak(const std::vector<Real> &x, const std::vector<Real> &y,
                                      std::optional<std::array<Real, 2>> window = std::nullopt);

} // namespace rcwa
