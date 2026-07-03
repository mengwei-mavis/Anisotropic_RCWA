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
    Real rTotal{};
    Real tTotal{};
    Real conservation{};
};

struct DiffractionTotals {
    Real R0{};
    Real T0{};
    Real rTotal{};
    Real tTotal{};
    Real conservation{};
};

struct ZeroOrderAmplitudes {
    Matrix R;
    Matrix T;
};

std::vector<DiffractionResult> computeStackEfficienciesForPolarizations(
    const std::vector<LayerModes>& media,
    int harmonicCount,
    int centerIdx,
    const std::vector<Polarization>& polarizations
);

std::vector<DiffractionTotals> computeStackTotalsForPolarizations(
    const std::vector<LayerModes>& media,
    int harmonicCount,
    int centerIdx,
    const std::vector<Polarization>& polarizations
);

[[nodiscard]] SMatrix computeStackSmatrix(const std::vector<LayerModes>& media);
[[nodiscard]] ZeroOrderAmplitudes computeZeroOrderAmplitudes(
    const std::vector<LayerModes>& media,
    int harmonicCount,
    int centerIdx);

} // namespace rcwa
