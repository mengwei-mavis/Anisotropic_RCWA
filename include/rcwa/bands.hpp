#pragma once
#include "rcwa/modes.hpp"

namespace rcwa {
struct ReciprocalPath {
    std::size_t dimension{};
    std::vector<Real> points; // Point-major reduced coordinates.
    std::vector<Real> distance; // Cartesian distance when reciprocal vectors are given.
    std::vector<std::size_t> vertexIndices;
};
// Shared sampling for periodic-crystal and open-slab band paths. Basis vectors are rows.
[[nodiscard]] ReciprocalPath reciprocalPath(const std::vector<std::vector<Real>>& vertices,
    int pointsPerSegment, const std::vector<std::vector<Real>>& reciprocalVectors = {});

struct ResonanceBandOptions {
    RootOptions root;
    Real minimumOverlap{.5}, duplicateTolerance{1e-6};
    bool storeModes{false};
    std::size_t seedPoint{0}; // Sampled path index; continue in both directions.
    bool adaptiveReference{false}; // Re-anchor outgoing channels at each local seed.
    std::optional<std::array<Real,2>> searchRange; // Real k0 window, not plot limits.
};
struct ResonanceBandResult {
    std::vector<Vec2> blochVectors;
    std::vector<Real> distance;
    std::vector<std::size_t> vertexIndices;
    std::size_t bandCount{};
    // Point-major, then seed/band. Failed roots are NaN and carry a status.
    std::vector<Complex> k0;
    std::vector<Real> qualityFactors, residuals, overlaps;
    std::vector<bool> resolved;
    std::vector<std::string> status;
    std::vector<std::optional<ResonanceMode>> modes;
};
[[nodiscard]] ResonanceBandResult resonanceBands(const ResonanceProblem& problem,
    const std::vector<Vec2>& vertices, int pointsPerSegment,
    const std::vector<Complex>& seeds, const ResonanceBandOptions& options = {});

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
    const BandTrackingOptions& options={},const BandFrame* previous=nullptr);

struct GroupVelocityOptions {
    Real relativeStep{1e-4};
    Real tolerance{1e-4};
};
struct GroupVelocityResult {
    // Rows are modes, columns x,y,z. Real group velocity is only reported for
    // resolved locally propagating modes; complex derivatives remain separate.
    Matrix dispersionVelocityOverC, groupVelocityOverC, kzDerivatives;
    Matrix modeVectors;
    std::vector<Real> estimatedError;
    std::vector<bool> derivativeValid, propagating;
    std::vector<std::string> status;
};
// Fixed physical kx,ky for the k0 derivative. All material dispersion is
// evaluated at the perturbed frequency. Center must include left QZ vectors.
[[nodiscard]] GroupVelocityResult cellGroupVelocity(const SolverState& state,
    Vec2 period,Complex bx,Complex by,const ModeSolution& center,
    const GroupVelocityOptions& options={});
} // namespace rcwa
