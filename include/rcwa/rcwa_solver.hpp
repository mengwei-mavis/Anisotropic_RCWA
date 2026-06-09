#pragma once

#include <memory>
#include <variant>
#include <vector>

#include "rcwa/field.hpp"
#include "rcwa/layer.hpp"
#include "rcwa/material.hpp"
#include "rcwa/pattern.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

struct SolverState;

struct UniformLayer {
    Material material;
    Real thickness_um{};
};

struct GratingLayer {
    Material material_ridge;
    Material material_groove;
    Real fill_factor{0.5};
    Real period_um{1.0};
    Real period_y_um{1.0};
    Real ridge_offset_um{0.0};
    Real thickness_um{0.3};
};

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

using LayerSpec = std::variant<
    UniformLayer,
    GratingLayer,
    PeriodicLayer2D,
    PatternedLayer2D,
    PrecomputedPeriodicLayer2DPtr>;

struct SpectrumResult {
    std::vector<Real> R_orders;
    std::vector<Real> T_orders;
    int center_idx{};

    Real R0{};
    Real T0{};
    Real R_total{};
    Real T_total{};
    Real conservation{};

    Real wavelength_um{};
    Real theta_deg{};
    Real phi_deg{};
    int N{};
};

struct SpectrumTotalsResult {
    int center_idx{};

    Real R0{};
    Real T0{};
    Real R_total{};
    Real T_total{};
    Real conservation{};

    Real wavelength_um{};
    Real theta_deg{};
    Real phi_deg{};
    int N{};
};

struct SpectrumAnglePolarization {
    Real theta_deg{};
    Polarization polarization{Polarization::TE};
};

struct SParameterResult {
    Matrix S11;
    Matrix S12;
    Matrix S21;
    Matrix S22;
    std::vector<HarmonicIndex> orders;
    int center_idx{};

    Real wavelength_um{};
    Real theta_deg{};
    Real phi_deg{};
    int N{};
};

struct ZeroOrderAmplitudeResult {
    Matrix R;
    Matrix T;
    int center_idx{};

    Real wavelength_um{};
    Real theta_deg{};
    Real phi_deg{};
    int N{};
};

class RcwaSolver {
public:
    RcwaSolver();
    RcwaSolver(const RcwaSolver& other);
    RcwaSolver& operator=(const RcwaSolver& other);
    RcwaSolver(RcwaSolver&& other) noexcept;
    RcwaSolver& operator=(RcwaSolver&& other) noexcept;
    ~RcwaSolver();

    void set_wavelength(Real lambda_um);
    void set_incidence(Real theta_deg, Real phi_deg = 0.0);
    void set_harmonic_count(
        int harmonic_count,
        LatticeTruncation truncation = LatticeTruncation::Circular);
    void set_harmonic_orders(
        int order_x,
        int order_y,
        LatticeTruncation truncation = LatticeTruncation::Circular);
    void set_polarization(Polarization pol);

    void set_superstrate(Material m);
    void set_substrate(Material m);

    void add_layer(LayerSpec layer);
    void add_uniform_layer(Material mat, Real thickness_um);
    void add_grating_layer(GratingLayer g);
    void add_adaptive_tapered_grating_layer(AdaptiveTaperedGratingLayer layer);
    void add_adaptive_profiled_grating_layer(AdaptiveProfiledGratingLayer layer);
    void add_periodic_layer_2d(PeriodicLayer2D layer);
    void add_patterned_layer_2d(PatternedLayer2D layer);
    void add_precomputed_periodic_layer_2d(PrecomputedPeriodicLayer2D layer);
    void add_precomputed_periodic_layer_2d(PrecomputedPeriodicLayer2DPtr layer);
    void clear_layers();

    [[nodiscard]] SpectrumResult solve() const;
    [[nodiscard]] SpectrumResult solve_spectrum_only() const;
    [[nodiscard]] std::vector<SpectrumResult> solve_spectrum_only_for_polarizations(
        const std::vector<Polarization>& polarizations) const;
    [[nodiscard]] std::vector<SpectrumResult> solve_spectrum_batch_only(
        const std::vector<Real>& wavelengths_um,
        const std::vector<Polarization>& polarizations) const;
    [[nodiscard]] std::vector<SpectrumResult> solve_spectrum_batch_only(
        const std::vector<Real>& wavelengths_um,
        const std::vector<Polarization>& polarizations,
        int workers) const;
    [[nodiscard]] std::vector<SpectrumResult> solve_spectrum_batch_for_angles(
        const std::vector<Real>& theta_degs,
        Real phi_deg,
        const std::vector<Real>& wavelengths_um,
        const std::vector<Polarization>& polarizations) const;
    [[nodiscard]] std::vector<SpectrumResult> solve_spectrum_batch_for_angles(
        const std::vector<Real>& theta_degs,
        Real phi_deg,
        const std::vector<Real>& wavelengths_um,
        const std::vector<Polarization>& polarizations,
        int workers) const;
    [[nodiscard]] std::vector<SpectrumResult> solve_spectrum_batch_for_angle_polarizations(
        const std::vector<SpectrumAnglePolarization>& requests,
        Real phi_deg,
        const std::vector<Real>& wavelengths_um) const;
    [[nodiscard]] std::vector<SpectrumResult> solve_spectrum_batch_for_angle_polarizations(
        const std::vector<SpectrumAnglePolarization>& requests,
        Real phi_deg,
        const std::vector<Real>& wavelengths_um,
        int workers) const;
    [[nodiscard]] std::vector<SpectrumTotalsResult> solve_spectrum_batch_totals_only(
        const std::vector<Real>& wavelengths_um,
        const std::vector<Polarization>& polarizations) const;
    [[nodiscard]] std::vector<SpectrumTotalsResult> solve_spectrum_batch_totals_only(
        const std::vector<Real>& wavelengths_um,
        const std::vector<Polarization>& polarizations,
        int workers) const;
    [[nodiscard]] std::vector<SpectrumTotalsResult> solve_spectrum_batch_totals_for_angles(
        const std::vector<Real>& theta_degs,
        Real phi_deg,
        const std::vector<Real>& wavelengths_um,
        const std::vector<Polarization>& polarizations) const;
    [[nodiscard]] std::vector<SpectrumTotalsResult> solve_spectrum_batch_totals_for_angles(
        const std::vector<Real>& theta_degs,
        Real phi_deg,
        const std::vector<Real>& wavelengths_um,
        const std::vector<Polarization>& polarizations,
        int workers) const;
    [[nodiscard]] std::vector<SpectrumTotalsResult>
    solve_spectrum_batch_totals_for_angle_polarizations(
        const std::vector<SpectrumAnglePolarization>& requests,
        Real phi_deg,
        const std::vector<Real>& wavelengths_um) const;
    [[nodiscard]] std::vector<SpectrumTotalsResult>
    solve_spectrum_batch_totals_for_angle_polarizations(
        const std::vector<SpectrumAnglePolarization>& requests,
        Real phi_deg,
        const std::vector<Real>& wavelengths_um,
        int workers) const;
    [[nodiscard]] SParameterResult solve_s_parameters() const;
    [[nodiscard]] ZeroOrderAmplitudeResult solve_zero_order_amplitudes() const;
    [[nodiscard]] std::vector<ZeroOrderAmplitudeResult> solve_zero_order_amplitudes_batch_only(
        const std::vector<Real>& wavelengths_um) const;
    [[nodiscard]] std::vector<ZeroOrderAmplitudeResult> solve_zero_order_amplitudes_batch_only(
        const std::vector<Real>& wavelengths_um,
        int workers) const;
    [[nodiscard]] FieldPlaneResult solve_field_plane(const FieldPlaneRequest& request) const;

private:
    template <typename Result, typename RunBatch>
    [[nodiscard]] std::vector<Result> solve_spectrum_batch_for_angles_with(
        const std::vector<Real>& theta_degs,
        Real phi_deg,
        const std::vector<Real>& wavelengths_um,
        const std::vector<Polarization>& polarizations,
        int workers,
        RunBatch&& run_batch) const;

    [[nodiscard]] SolverState& state();
    [[nodiscard]] const SolverState& state() const;

    std::unique_ptr<SolverState> state_;
};

} // namespace rcwa
