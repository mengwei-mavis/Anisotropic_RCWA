#pragma once

#include <vector>

#include "rcwa/layer.hpp"
#include "rcwa/matrix.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

struct SMatrix {
    Matrix S11;
    Matrix S12;
    Matrix S21;
    Matrix S22;
};

struct DiffractionResult {
    std::vector<Real> R;
    std::vector<Real> T;
    Real R0{};
    Real T0{};
    Real R_total{};
    Real T_total{};
    Real conservation{};
};

struct DiffractionTotals {
    Real R0{};
    Real T0{};
    Real R_total{};
    Real T_total{};
    Real conservation{};
};

struct ZeroOrderAmplitudes {
    Matrix R;
    Matrix T;
};

std::vector<DiffractionResult> compute_stack_efficiencies_for_polarizations(
    const std::vector<LayerModes>& media,
    int harmonic_count,
    int center_idx,
    const std::vector<Polarization>& polarizations
);

std::vector<DiffractionTotals> compute_stack_totals_for_polarizations(
    const std::vector<LayerModes>& media,
    int harmonic_count,
    int center_idx,
    const std::vector<Polarization>& polarizations
);

[[nodiscard]] SMatrix compute_stack_smatrix(const std::vector<LayerModes>& media);
[[nodiscard]] ZeroOrderAmplitudes compute_zero_order_amplitudes(
    const std::vector<LayerModes>& media,
    int harmonic_count,
    int center_idx);

} // namespace rcwa
