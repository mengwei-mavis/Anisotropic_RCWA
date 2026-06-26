#pragma once

#include <memory>
#include <variant>
#include <vector>

#include "rcwa/fourier.hpp"
#include "rcwa/layer.hpp"
#include "rcwa/material.hpp"
#include "rcwa/matrix.hpp"
#include "rcwa/pattern.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

struct SolverState;

// A homogeneous finite layer in the z stack.
struct UniformLayer {
    Material material;
    Real thickness_um{};
};

// A binary lamellar grating with x-periodic ridges and a shared y lattice.
struct GratingLayer {
    Material material_ridge;
    Material material_groove;
    Real fill_factor{0.5};
    Real period_um{1.0};
    Real period_y_um{1.0};
    Real ridge_offset_um{0.0};
    Real thickness_um{0.3};
};

// A tapered grating facade that expands into explicit lamellar slices.
struct AdaptiveTaperedGratingLayer {
    Material material_ridge;
    Material material_groove;
    Real top_fill_factor{0.5};
    Real bottom_fill_factor{0.5};
    Real period_um{1.0};
    Real period_y_um{1.0};
    Real ridge_offset_um{0.0};
    Real thickness_um{0.3};
    Real fill_step_tolerance{0.02};
    int min_slices{1};
    int max_slices{256};
};

struct FillFactorProfilePoint {
    Real z_fraction{};
    Real fill_factor{};
};

// A profile-driven grating facade that expands into explicit lamellar slices.
struct AdaptiveProfiledGratingLayer {
    Material material_ridge;
    Material material_groove;
    std::vector<FillFactorProfilePoint> fill_profile;
    Real period_um{1.0};
    Real period_y_um{1.0};
    Real ridge_offset_um{0.0};
    Real thickness_um{0.3};
    Real fill_step_tolerance{0.02};
    int min_slices{1};
    int max_slices{256};
};

[[nodiscard]] int adaptive_tapered_grating_slice_count(Real top_fill_factor,
                                                       Real bottom_fill_factor,
                                                       Real fill_step_tolerance,
                                                       int min_slices,
                                                       int max_slices);
[[nodiscard]] Real adaptive_tapered_grating_midpoint_fill(Real top_fill_factor,
                                                         Real bottom_fill_factor,
                                                         int slice,
                                                         int slices);
[[nodiscard]] std::vector<GratingLayer> expand_adaptive_tapered_grating_layer(
    const AdaptiveTaperedGratingLayer& layer);
[[nodiscard]] int adaptive_profiled_grating_slice_count(
    const std::vector<FillFactorProfilePoint>& fill_profile,
    Real fill_step_tolerance,
    int min_slices,
    int max_slices);
[[nodiscard]] Real adaptive_profiled_grating_fill_at(
    const std::vector<FillFactorProfilePoint>& fill_profile,
    Real z_fraction);
[[nodiscard]] std::vector<GratingLayer> expand_adaptive_profiled_grating_layer(
    const AdaptiveProfiledGratingLayer& layer);

// Every finite z-stack entry is normalized into one of these explicit layer forms.
using LayerSpec = std::variant<
    UniformLayer,
    GratingLayer,
    PeriodicLayer2D,
    PatternedLayer2D,
    PrecomputedPeriodicLayer2DPtr>;

// Shared x/y lattice inferred from every periodic layer in one finite stack.
struct StackLattice {
    Real period_x_um{1.0};
    Real period_y_um{1.0};
    bool has_periodic_layer{false};
};

// Geometry and modal state prepared for one wavelength/incidence solve.
struct PreparedStack {
    Matrix Kx;
    Matrix Ky;
    std::vector<LayerModes> media;
    HarmonicBasis basis;
    int total_harmonics{};
    int center_idx{};
    StackLattice lattice;
};

// Solved modal amplitudes for reflected/transmitted waves and finite layers.
struct StackAmplitudes {
    Matrix reflected;
    Matrix transmitted;
    std::vector<Matrix> layer_down_top;
    std::vector<Matrix> layer_up_bottom;
};

struct LocatedDepth {
    int layer_index{};
    Real z_local_um{};
};

using PeriodicTensorCache = std::vector<std::shared_ptr<const TensorFourierMatrices>>;

// The immutable harmonic/lattice geometry shared by all wavelengths in a stack builder.
struct StackGeometry {
    HarmonicBasis basis;
    StackLattice lattice;
    int total_harmonics{};
    int center_idx{};
};

// Builds wavelength-specific PreparedStack objects from reusable stack geometry.
class StackBuilder {
public:
    StackBuilder(int harmonic_count,
                 int order_x,
                 int order_y,
                 bool harmonic_count_mode,
                 LatticeTruncation truncation,
                 const std::vector<LayerSpec>& layers);

    [[nodiscard]] const StackGeometry& geometry() const noexcept { return geometry_; }
    [[nodiscard]] bool has_periodic_layers() const;
    [[nodiscard]] PeriodicTensorCache make_periodic_tensor_cache(Real wavelength_um) const;
    [[nodiscard]] PeriodicTensorCache make_periodic_tensor_cache(
        Real wavelength_um,
        const PeriodicTensorCache* static_cache) const;
    [[nodiscard]] PeriodicTensorCache make_static_periodic_cache(
        Real reference_wavelength_um) const;
    [[nodiscard]] PreparedStack prepare(Real wavelength_um,
                                        Real theta_deg,
                                        Real phi_deg,
                                        const Material& superstrate,
                                        const Material& substrate,
                                        const PeriodicTensorCache* periodic_cache = nullptr) const;

private:
    const std::vector<LayerSpec>& layers_;
    StackGeometry geometry_;
};

[[nodiscard]] PreparedStack prepare_stack(Real wavelength_um,
                                          Real theta_deg,
                                          Real phi_deg,
                                          int harmonic_count,
                                          int order_x,
                                          int order_y,
                                          bool harmonic_count_mode,
                                          LatticeTruncation truncation,
                                          const Material& superstrate,
                                          const Material& substrate,
                                          const std::vector<LayerSpec>& layers);
[[nodiscard]] StackBuilder make_stack_builder(const SolverState& s);
[[nodiscard]] PreparedStack prepare_stack_from_state(
    const SolverState& s,
    const StackBuilder& builder,
    Real wavelength_um,
    Real theta_deg,
    Real phi_deg,
    const PeriodicTensorCache* periodic_cache = nullptr);
[[nodiscard]] PreparedStack prepare_stack_from_state(const SolverState& s);

[[nodiscard]] TensorFourierMatrices tensor_matrices_for_layer(const LayerSpec& spec,
                                                              const HarmonicBasis& basis,
                                                              Real wavelength_um);
[[nodiscard]] std::vector<Real> finite_layer_thicknesses(const std::vector<LayerSpec>& layers);
[[nodiscard]] LocatedDepth locate_depth_in_finite_stack(const std::vector<Real>& thicknesses,
                                                        Real z_um);
[[nodiscard]] StackAmplitudes solve_stack_amplitudes(const PreparedStack& stack,
                                                     Polarization pol);
[[nodiscard]] StackAmplitudes solve_stack_amplitudes(const PreparedStack& stack,
                                                     const Matrix& incident_amplitudes);
[[nodiscard]] std::vector<Complex> diagonal_entries(const Matrix& m);
[[nodiscard]] Matrix make_incident_amplitudes(std::size_t total_harmonics,
                                              int center_idx,
                                              Polarization pol);

} // namespace rcwa
