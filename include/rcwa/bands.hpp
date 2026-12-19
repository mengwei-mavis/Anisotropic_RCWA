#pragma once

#include "rcwa/modes.hpp"

namespace rcwa {

struct ReciprocalPath {
    std::size_t dimension{};
    std::vector<Real> points;
    std::vector<Real> distance;
    std::vector<std::size_t> vertexIndices;
};

// Shared sampling for periodic-crystal and open-slab band paths.
// Reciprocal basis vectors are stored by row.
[[nodiscard]] ReciprocalPath reciprocalPath(const std::vector<std::vector<Real>>& vertices,
                                            int pointsPerSegment,
                                            const std::vector<std::vector<Real>>& reciprocalVectors = {});

struct GuidedSlabSpectrum {
    Polarization polarization;
    std::vector<std::array<int, 3>> indices;
    std::vector<Real> k0;
};

struct GuidedSlabResult {
    ReciprocalPath path;
    std::vector<HarmonicIndex> harmonics;
    std::vector<GuidedSlabSpectrum> spectra;
};

[[nodiscard]] GuidedSlabResult guidedSlabBands(Vec2 period,Real thickness,Real core,
                                               Real top,Real bottom,
                                               const std::vector<std::vector<Real>>& vertices,
                                               int pointsPerSegment,int harmonics,
                                               Polarization polarization);

struct MetasurfaceOptions {
    int quadrature{8};
    Real minimumOverlap{.5};
    bool storeModes{};
    std::vector<Complex> seeds; // Empty selects contour discovery. Otherwise k0 in rad/um.
    std::size_t seedPoint{};
};

struct ResonanceBandResult {
    ReciprocalPath path;
    std::size_t bandCount{};
    // Point-major, then seed/band. Failed roots are NaN and carry a status.
    std::vector<Complex> k0;
    std::vector<Real> qualityFactors, k0Errors, residuals, overlaps;
    std::vector<bool> resolved;
    std::vector<std::string> status, qualityStatus;
    std::vector<std::optional<ResonanceMode>> modes;
    std::vector<std::string> searchStatus;
    std::vector<std::size_t> rootCounts, contourEvaluations, candidateCounts;
};

[[nodiscard]] ResonanceBandResult metasurfaceBands(const ResonanceProblem& problem,
                                                   const std::vector<std::vector<Real>>& vertices,
                                                   int pointsPerSegment,
                                                   std::array<Real, 2> range,
                                                   Real depth,
                                                   const MetasurfaceOptions& options = {});

struct BandTrackingOptions {
    bool track{true}, unwrap{true};
    Real degeneracyTolerance{1e-7}; // dimensionless Bloch phase separation
    Real minimumOverlap{.5};       // squared subspace projection
};
struct BandFrame {
    Real periodZUm{}, wavelengthUm{};
    std::vector<Complex> kz;
    Matrix transportVectors;
    std::vector<std::size_t> modeIndices, clusterSizes;
    std::vector<int> clusterIds;
    std::vector<Real> overlaps, residuals;
    std::vector<bool> finite, resolved;
};

// A globally optimal one-to-one assignment, not a greedy nearest eigenvalue.
[[nodiscard]] std::vector<std::size_t> minimumCostAssignment(const Matrix& costs);
[[nodiscard]] BandFrame trackBandFrame(const ModeSolution& solution,
                                       const BandTrackingOptions& options = {},
                                       const BandFrame* previous = nullptr);

}
