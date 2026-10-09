#pragma once
#include "rcwa/modes.hpp"

namespace rcwa {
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
