#pragma once

#include <memory>
#include <vector>

#include "rcwa/field.hpp"
#include "rcwa/geometry.hpp"
#include "rcwa/matrix.hpp"
#include "rcwa/smatrix.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

// Mutable configuration behind RcwaSolver. It is declared here because solver,
// spectrum, and field implementations are intentionally split across files.
struct SolverState {
    Real wavelength_um{0.633};
    Real theta_deg{0.0};
    Real phi_deg{0.0};
    int harmonic_count{11};
    int order_x{0};
    int order_y{0};
    bool harmonic_count_mode{true};
    LatticeTruncation truncation{LatticeTruncation::Circular};
    Polarization pol{Polarization::TE};
    Material superstrate{Material::air()};
    Material substrate{Material::air()};
    std::vector<LayerSpec> layers;
};

// Per-order and total diffraction efficiencies for one wavelength/incidence solve.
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

// Lightweight spectrum result for scans that only need zero-order and totals.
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

// Batch request item for angle scans where each angle can use a different polarization.
struct SpectrumAnglePolarization {
    Real theta_deg{};
    Polarization polarization{Polarization::TE};
};

// Dense scattering matrix for the retained TE/TM diffraction channels.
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

// Coherent zero-order reflection/transmission amplitude matrices.
struct ZeroOrderAmplitudeResult {
    Matrix R;
    Matrix T;
    int center_idx{};

    Real wavelength_um{};
    Real theta_deg{};
    Real phi_deg{};
    int N{};
};

// Result shapers and spectrum runners shared by split implementation files.
[[nodiscard]] SpectrumResult make_spectrum_result(const PreparedStack& stack,
                                                  DiffractionResult d,
                                                  Real wavelength_um,
                                                  Real theta_deg,
                                                  Real phi_deg);
[[nodiscard]] SpectrumTotalsResult make_spectrum_totals_result(const PreparedStack& stack,
                                                               DiffractionTotals d,
                                                               Real wavelength_um,
                                                               Real theta_deg,
                                                               Real phi_deg);
[[nodiscard]] ZeroOrderAmplitudeResult make_zero_order_amplitude_result(
    const PreparedStack& stack,
    ZeroOrderAmplitudes amplitudes,
    Real wavelength_um,
    Real theta_deg,
    Real phi_deg);

[[nodiscard]] std::vector<SpectrumResult> run_spectrum_batch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    std::vector<Polarization> polarizations,
    int workers);

[[nodiscard]] std::vector<SpectrumResult> run_angle_pol_batch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    int workers);

[[nodiscard]] std::vector<SpectrumTotalsResult> run_spectrum_totals_batch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    std::vector<Polarization> polarizations,
    int workers);

[[nodiscard]] std::vector<SpectrumTotalsResult> run_angle_pol_totals_batch(
    const StackBuilder& builder,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    int workers);

// Public facade for configuring an RCWA stack and evaluating spectra, amplitudes,
// S-parameters, and field planes. Geometry allocation and modal stack preparation
// live behind the facade in geometry.cpp so new layer types can extend one route.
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
    template <typename Result>
    [[nodiscard]] std::vector<Result> solve_spectrum_batch_only_with(
        const std::vector<Real>& wavelengths_um,
        const std::vector<Polarization>& polarizations,
        int workers) const;

    template <typename Result>
    [[nodiscard]] std::vector<Result> solve_spectrum_batch_for_angles_with(
        const std::vector<Real>& theta_degs,
        Real phi_deg,
        const std::vector<Real>& wavelengths_um,
        const std::vector<Polarization>& polarizations,
        int workers) const;

    template <typename Result>
    [[nodiscard]] std::vector<Result> solve_spectrum_batch_for_angle_polarizations_with(
        const std::vector<SpectrumAnglePolarization>& requests,
        Real phi_deg,
        const std::vector<Real>& wavelengths_um,
        int workers) const;

    [[nodiscard]] SolverState& state();
    [[nodiscard]] const SolverState& state() const;

    std::unique_ptr<SolverState> state_;
};

} // namespace rcwa
