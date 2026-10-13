#pragma once

#include <vector>

#include "rcwa/field.hpp"
#include "rcwa/excitation.hpp"
#include "rcwa/geometry.hpp"
#include "rcwa/spectrum.hpp"
#include "rcwa/smatrix.hpp"
#include "rcwa/types.hpp"
#include "rcwa/modes.hpp"
#include "rcwa/prepared.hpp"

namespace rcwa {

// Mutable configuration behind RcwaSolver. It is declared here because solver,
// spectrum, and field implementations are intentionally split across files.
struct SolverState {
    Real wavelengthUm{0.633};
    Real thetaDeg{0.0};
    Real phiDeg{0.0};
    int harmonicCount{11};
    int orderX{0};
    int orderY{0};
    bool harmonicCountMode{true};
    LatticeTruncation truncation{LatticeTruncation::Circular};
    Polarization pol{Polarization::TE};
    FourierConvergenceOptions fourierOptions{};
    FieldReconstruction fieldReconstruction{FieldReconstruction::Fourier};
    ComputationOptions computation;
    std::optional<HarmonicRanges> harmonicRanges;
    std::optional<Vec2> periodUm;
    Material superstrate{Material::air()};
    Material substrate{Material::air()};
    std::vector<LayerSpec> layers;
};

// Public facade for configuring an RCWA stack and evaluating spectra, amplitudes,
// S-parameters, and field planes. Geometry allocation and modal stack preparation
// live behind the facade in geometry.cpp so new layer types can extend one route.
class RcwaSolver {
public:
    void setComputationOptions(ComputationOptions options);
    void setHarmonicRanges(HarmonicRanges ranges);
    [[nodiscard]] ModeSolution getLayerEigenmodes(std::size_t layer,Vec2 period,Complex bx=0,Complex by=0) const;
    [[nodiscard]] ModeSolution getBlochModes(Vec2 period,Complex bx=0,Complex by=0,int branch=0,bool fieldData=true,bool derivatives=false) const;
    [[nodiscard]] const SolverState& state() const noexcept { return mState; }
    void setWavelength(Real lambdaUm);
    void setPeriod(Vec2 periodUm);
    void setIncidence(Real thetaDeg, Real phiDeg = 0.0);
    void setHarmonicCount(
        int harmonicCount,
        LatticeTruncation truncation = LatticeTruncation::Circular);
    void setHarmonicOrders(
        int orderX,
        int orderY,
        LatticeTruncation truncation = LatticeTruncation::Circular);
    void setPolarization(Polarization pol);
    void setFieldReconstruction(FieldReconstruction value) { mState.fieldReconstruction = value; }
    void setFourierConvergenceOptions(FourierConvergenceOptions options);
    [[nodiscard]] const FourierConvergenceOptions& fourierConvergenceOptions() const;

    void setSuperstrate(Material m);
    void setSubstrate(Material m);

    void addLayer(LayerSpec layer);
    void addUniformLayer(Material mat, Real thicknessUm);
    void addGratingLayer(GratingLayer g);
    void addAdaptiveTaperedGratingLayer(AdaptiveTaperedGratingLayer layer);
    void addAdaptiveProfiledGratingLayer(AdaptiveProfiledGratingLayer layer);
    void addPeriodicLayer2d(PeriodicLayer2D layer);
    void addPatternedLayer2d(PatternedLayer2D layer);
    void addConductorLayer(ConductorLayer layer);
    void addPrecomputedPeriodicLayer2d(PrecomputedPeriodicLayer2D layer);
    void addPrecomputedPeriodicLayer2d(PrecomputedPeriodicLayer2DPtr layer);
    void clearLayers();

    [[nodiscard]] PreparedStackSolver prepareStackSolver() const;

    [[nodiscard]] SpectrumResult solveSpectrumOnly() const;
    [[nodiscard]] SpectrumResult solveSpectrumWithPerfectBoundary(
        PerfectBoundary boundary) const;
    [[nodiscard]] std::vector<SpectrumResult> solveSpectrumOnlyForPolarizations(
        const std::vector<Polarization>& polarizations) const;
    [[nodiscard]] std::vector<SpectrumResult> solveSpectrumBatchOnly(
        const std::vector<Real>& wavelengthsUm,
        const std::vector<Polarization>& polarizations) const;
    [[nodiscard]] std::vector<SpectrumResult> solveSpectrumBatchOnly(
        const std::vector<Real>& wavelengthsUm,
        const std::vector<Polarization>& polarizations,
        int workers) const;
    [[nodiscard]] std::vector<SpectrumResult> solveSpectrumBatchForAngles(
        const std::vector<Real>& thetaDegs,
        Real phiDeg,
        const std::vector<Real>& wavelengthsUm,
        const std::vector<Polarization>& polarizations) const;
    [[nodiscard]] std::vector<SpectrumResult> solveSpectrumBatchForAngles(
        const std::vector<Real>& thetaDegs,
        Real phiDeg,
        const std::vector<Real>& wavelengthsUm,
        const std::vector<Polarization>& polarizations,
        int workers) const;
    [[nodiscard]] std::vector<SpectrumResult> solveSpectrumBatchForAnglePolarizations(
        const std::vector<SpectrumAnglePolarization>& requests,
        Real phiDeg,
        const std::vector<Real>& wavelengthsUm) const;
    [[nodiscard]] std::vector<SpectrumResult> solveSpectrumBatchForAnglePolarizations(
        const std::vector<SpectrumAnglePolarization>& requests,
        Real phiDeg,
        const std::vector<Real>& wavelengthsUm,
        int workers) const;
    [[nodiscard]] std::vector<SpectrumTotalsResult> solveSpectrumBatchTotalsOnly(
        const std::vector<Real>& wavelengthsUm,
        const std::vector<Polarization>& polarizations) const;
    [[nodiscard]] std::vector<SpectrumTotalsResult> solveSpectrumBatchTotalsOnly(
        const std::vector<Real>& wavelengthsUm,
        const std::vector<Polarization>& polarizations,
        int workers) const;
    [[nodiscard]] std::vector<SpectrumTotalsResult> solveSpectrumBatchTotalsForAngles(
        const std::vector<Real>& thetaDegs,
        Real phiDeg,
        const std::vector<Real>& wavelengthsUm,
        const std::vector<Polarization>& polarizations) const;
    [[nodiscard]] std::vector<SpectrumTotalsResult> solveSpectrumBatchTotalsForAngles(
        const std::vector<Real>& thetaDegs,
        Real phiDeg,
        const std::vector<Real>& wavelengthsUm,
        const std::vector<Polarization>& polarizations,
        int workers) const;
    [[nodiscard]] std::vector<SpectrumTotalsResult>
    solveSpectrumBatchTotalsForAnglePolarizations(
        const std::vector<SpectrumAnglePolarization>& requests,
        Real phiDeg,
        const std::vector<Real>& wavelengthsUm) const;
    [[nodiscard]] std::vector<SpectrumTotalsResult>
    solveSpectrumBatchTotalsForAnglePolarizations(
        const std::vector<SpectrumAnglePolarization>& requests,
        Real phiDeg,
        const std::vector<Real>& wavelengthsUm,
        int workers) const;
    [[nodiscard]] SParameterResult solveSParameters() const;
    // Repeat the finite cell without expanding its geometry. Identical exterior
    // tensors ensure that adjacent cells share the same reference port basis.
    [[nodiscard]] SParameterResult solveRepeatedSParameters(std::uint64_t repetitions) const;
    [[nodiscard]] std::vector<DiffractionJonesResult> solveDiffractionJones(
        bool fromBottom = false, HarmonicIndex incidentOrder = {}) const;
    // Reticolo res2-style bidirectional result. One stack preparation supplies
    // both top and bottom incident ports; each row contains TE/TM efficiencies
    // and the complete output-s/p Jones matrix for that retained order.
    [[nodiscard]] std::vector<DiffractionJonesResult> solveDiffractionJonesBoth(
        HarmonicIndex incidentOrder = {}) const;
    [[nodiscard]] SParameterResult solveSParametersWithPerfectBoundary(
        PerfectBoundary boundary) const;
    [[nodiscard]] SParameterResult solveSParametersAnalyticContinuation(
        Complex blochKxReduced,
        Complex blochKyReduced,
        std::optional<Vec2> periodUm = std::nullopt) const;
    [[nodiscard]] SParameterResult solveSParametersAnalyticContinuationAtGamma() const;
    [[nodiscard]] SpectrumResult findAbsorptivityPeak(
        Real wavelengthMinUm,
        Real wavelengthMaxUm,
        Polarization polarization,
        int gridPoints = 65,
        int refinements = 5,
        int workers = 1) const;
    [[nodiscard]] ZeroOrderAmplitudeResult solveZeroOrderAmplitudes() const;
    [[nodiscard]] std::vector<ZeroOrderAmplitudeResult> solveZeroOrderAmplitudesBatchOnly(
        const std::vector<Real>& wavelengthsUm) const;
    [[nodiscard]] std::vector<ZeroOrderAmplitudeResult> solveZeroOrderAmplitudesBatchOnly(
        const std::vector<Real>& wavelengthsUm,
        int workers) const;
    [[nodiscard]] DirectionalThermalChannelResult solveDirectionalThermalChannels() const;
    [[nodiscard]] std::vector<DirectionalThermalChannelResult>
    solveDirectionalThermalChannelsBatchOnly(const std::vector<Real>& wavelengthsUm) const;
    [[nodiscard]] std::vector<DirectionalThermalChannelResult>
    solveDirectionalThermalChannelsBatchOnly(const std::vector<Real>& wavelengthsUm,
                                               int workers) const;
    [[nodiscard]] SpectrumThermalBatchResult solveSpectrumThermalBatchForAngles(
        const std::vector<Real>& thetaDegs,
        Real phiDeg,
        const std::vector<Real>& wavelengthsUm,
        const std::vector<Polarization>& polarizations,
        int workers) const;
    [[nodiscard]] std::vector<PairedSpectrumRow> solveForwardReverseSpectrum(
        const std::vector<Real>& wavelengths, const std::vector<Polarization>& polarizations,
        const std::vector<Real>& angles, Real phiDeg, int workersPerAngle = 0) const;
    // Native source response, including host materials and Bloch/BZ sampling.
    [[nodiscard]] Matrix solveSourceResponse(const std::vector<CurrentSource>& sources,
        Real planeOffset, int quadrature = 16, std::array<Complex, 2> bloch = {},
        std::array<int, 2> blochPoints = {}, int workers = 1) const;
    [[nodiscard]] SourceObservables solveSourceObservables(const std::vector<CurrentSource>& sources,
        std::array<Real,2> bloch = {}, const AbsorptionOptions& options = {},
        bool referenceSelf = false, std::array<int,2> blochPoints = {}) const;
    [[nodiscard]] FieldPlaneResult solveFieldPlane(const FieldPlaneRequest& request) const;
    [[nodiscard]] FieldPlaneResult solveFieldPlane(const FieldPlaneRequest& request,
        const PlaneWaveExcitation& excitation) const;
    [[nodiscard]] FieldGridResult solveFieldGrid(const FieldPlaneRequest& request) const;
    [[nodiscard]] FieldGridResult solveFieldGrid(const FieldPlaneRequest& request,
        const PlaneWaveExcitation& excitation) const;
    [[nodiscard]] SpectrumResult solveIncidentSpectrum(const PlaneWaveExcitation& excitation) const;
    // Pure geometry/material evaluation; no modal solve or Fourier matrices.
    [[nodiscard]] std::vector<MaterialSample> sampleMaterials(const std::vector<Vec3>& points) const;
    [[nodiscard]] FieldGridResult solveExcitedFieldGrid(const FieldPlaneRequest& request,
                                                       const FieldExcitation& excitation) const;
    [[nodiscard]] std::vector<PowerDensity> solveExcitedPowerDensity(
        const std::vector<Vec3>& points, const FieldExcitation& excitation) const;
    // Coherent power in the central cell, including lateral flux and source
    // sheets strictly inside each original layer. Fractions are undefined.
    [[nodiscard]] std::vector<LayerAbsorption> solveExcitedLayerAbsorption(
        const FieldExcitation& excitation, const AbsorptionOptions& options = {}) const;
    [[nodiscard]] std::vector<DiffractionAmplitude> solveDiffractionAmplitudes(
        Complex sAmplitude = 1, Complex pAmplitude = 0) const;
    [[nodiscard]] std::vector<DiffractionAmplitude> solveDiffractionAmplitudes(
        const PlaneWaveExcitation& excitation) const;
    // layerIndex=-1: superstrate; layers.size(): substrate. zOffset measured
    // from that region's top interface. Incident electric s/p amplitudes.
    [[nodiscard]] PowerFluxResult solvePowerFlux(int layerIndex, Real zOffset,
        Complex sAmplitude = 1, Complex pAmplitude = 0) const;
    [[nodiscard]] PowerFluxResult solvePowerFlux(int layerIndex, Real zOffset,
        const PlaneWaveExcitation& excitation) const;
    [[nodiscard]] std::vector<PowerDensity> solvePowerDensity(
        const std::vector<Vec3>& points, Complex sAmplitude = 1, Complex pAmplitude = 0) const;
    [[nodiscard]] std::vector<PowerDensity> solvePowerDensity(
        const std::vector<Vec3>& points, const PlaneWaveExcitation& excitation) const;
    [[nodiscard]] std::vector<LayerAbsorption> solveLayerAbsorption(
        int gaussX = 10, int gaussY = 10, int gaussZ = 16,
        Complex sAmplitude = 1, Complex pAmplitude = 0,
        std::optional<Vec2> periodUm = std::nullopt) const;
    [[nodiscard]] std::vector<LayerAbsorption> solveLayerAbsorption(
        int gaussX, int gaussY, int gaussZ, const PlaneWaveExcitation& excitation,
        std::optional<Vec2> periodUm = std::nullopt) const;
    [[nodiscard]] std::vector<LayerAbsorption> solveLayerAbsorption(
        const AbsorptionOptions& options, const PlaneWaveExcitation& excitation,
        std::optional<Vec2> periodUm = std::nullopt) const;
    [[nodiscard]] FieldPlaneRequest makeFieldPlaneRequest(
        const FieldSamplingOptions& options = {}) const;

private:
    SolverState mState;
};

} // namespace rcwa
