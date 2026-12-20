#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <cstdint>
#include <vector>

#include "rcwa/layer.hpp"
#include "rcwa/matrix.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

namespace detail {
using DifferentiableSBlocks=std::array<MatrixTape::Id,4>; // S11,S12,S21,S22
[[nodiscard]] DifferentiableSBlocks differentiableTransferToScattering(MatrixTape& tape,MatrixTape::Id transfer);
[[nodiscard]] DifferentiableSBlocks differentiableCascade(MatrixTape& tape,
    const DifferentiableSBlocks& upper,const DifferentiableSBlocks& lower);
// ports is a nonsingular reference basis, with forward columns followed by backward columns.
[[nodiscard]] DifferentiableSBlocks differentiableLayerScattering(MatrixTape& tape,
    MatrixTape::Id state,MatrixTape::Id thickness,Real wavelength,const Matrix& ports,
    int minimumDoublings,int& usedDoublings);
}

struct SMatrix {
    Matrix S11;
    Matrix S12;
    Matrix S21;
    Matrix S22;
};

struct TruncatedScattering {
    SMatrix scattering;
    std::vector<std::size_t> retainedDown, retainedUp;
    Real cutoff{};
};

// Independent lists for incoming/outgoing top/bottom modal channels, zero based.
// External selection is exact with all omitted incident amplitudes set to zero.
[[nodiscard]] SMatrix selectScatteringPorts(const SMatrix& s,
    const std::vector<std::size_t>& topIn, const std::vector<std::size_t>& bottomIn,
    const std::vector<std::size_t>& topOut, const std::vector<std::size_t>& bottomOut);
[[nodiscard]] SMatrix cascadeSelectedPorts(const SMatrix& upper, const SMatrix& lower);

// Fixed ordered modal bases, reusable for any nonnegative finite-layer heights.
// Interfaces are factored once. Ordinary layers need only O(N) propagation
// data and uniform runs retain per-harmonic 2x2 blocks. Apertures share frozen
// transverse couplings but rebuild thickness-dependent face/group constraints.
class ThicknessScatteringPlan {
public:
    ThicknessScatteringPlan(const std::vector<LayerModes>& media, Real wavelengthUm);
    [[nodiscard]] SMatrix evaluate(const std::vector<Real>& thicknessesUm) const;
    // Analytic continuation in layer thickness with fixed modal branches.
    [[nodiscard]] SMatrix evaluateComplex(const std::vector<Complex>& thicknessesUm) const;
    // Exact exterior projection; all interior modes remain connected. Returns
    // nullopt when large coefficients require the full conditioning path.
    [[nodiscard]] std::optional<SMatrix> tryEvaluateSelected(const std::vector<Real>& thicknessesUm,
        const std::vector<std::size_t>& topIn,const std::vector<std::size_t>& bottomIn,
        const std::vector<std::size_t>& topOut,const std::vector<std::size_t>& bottomOut) const;
    [[nodiscard]] TruncatedScattering evaluateTruncated(const std::vector<Real>& thicknessesUm,
                                                        Real cutoff) const;
    [[nodiscard]] std::size_t layerCount() const noexcept;

private:
    [[nodiscard]] std::optional<SMatrix> evaluateImpl(const std::vector<Complex>& thicknessesUm,
        const std::array<const std::vector<std::size_t>*,4>* selection) const;
    struct Data;
    std::shared_ptr<const Data> mData;
};

// Generalized continuity constraints, following RETICOLO retgs/retss.
// n1/n2 count top/bottom incoming channels; n3/n4 count outgoing channels.
// G1 and G2 have the same number of rows, including redundant constraints.
struct GMatrix {
    Matrix G1;
    Matrix G2;
    std::size_t n1{};
    std::size_t n2{};
    std::size_t n3{};
    std::size_t n4{};
};

enum class PerfectBoundary {
    PEC,
    PMC,
};

// Exact one-port modal reflection at an infinite perfect conductor.  PEC
// enforces tangential E=0 and PMC enforces tangential H=0; no finite-loss
// approximation is used.
[[nodiscard]] Matrix computePerfectBoundaryReflection(
    const LayerModes& terminatingLayer,
    PerfectBoundary boundary);

// Eliminate the lower port of a two-port S matrix with a modal termination
// R.  This is the Redheffer one-port reduction used for V10's infinite-metal
// branches.
[[nodiscard]] Matrix terminateSMatrixAtBottom(
    const SMatrix& smatrix,
    const Matrix& bottomReflection);

// G1*[top incoming; bottom outgoing] = G2*[top outgoing; bottom incoming].
// Conversions support rectangular ports and redundant constraints. G->S
// rejects inconsistent constraints and nonunique external outgoing amplitudes.
[[nodiscard]] GMatrix sMatrixToGMatrix(const SMatrix& smatrix);
[[nodiscard]] SMatrix gMatrixToSMatrix(const GMatrix& gmatrix);
// Eliminate only internal amplitudes by a left-nullspace projection, as in
// V10 retss's G route. No intermediate S or transmission inverse is formed.
[[nodiscard]] GMatrix cascadeGMatrix(const GMatrix& upper, const GMatrix& lower);

// Translate the physical object by shiftUm, using exp(+i*k.r) harmonics.
// Ports must share one complete harmonic list, with either N scalar channels
// or 2N channels ordered [polarization 1 orders; polarization 2 orders].
// The common Bloch phase cancels; no eigensolve or matrix inverse is needed.
[[nodiscard]] SMatrix translateSMatrix(SMatrix scattering,
    const std::vector<HarmonicIndex>& orders, Vec2 shiftUm, Vec2 periodUm);
[[nodiscard]] GMatrix translateGMatrix(GMatrix constraints,
    const std::vector<HarmonicIndex>& orders, Vec2 shiftUm, Vec2 periodUm);

// Forward transfer in this library's scattering convention:
// [a_bottom;b_bottom] = T [a_top;b_top]. Requires invertible S12;
// Bloch analysis uses QZ directly and does not require this conversion.
[[nodiscard]] Matrix sMatrixToTransferMatrix(const SMatrix& smatrix);
[[nodiscard]] SMatrix transferMatrixToSMatrix(const Matrix& transfer);

struct BlochModeResult {
    std::vector<Complex> multipliers;
    Matrix vectors;
    std::vector<Complex> alpha, beta;
    std::vector<Real> residuals;
};

// Same reference port basis at both boundaries. vectors=[a_top;b_top],
// F(z+h)=multiplier*F(z). QZ avoids inverting a transmission block.
[[nodiscard]] BlochModeResult computeBlochModes(const SMatrix& cell);

struct DiffractionResult {
    std::vector<Real> R;
    std::vector<Real> T;
    Real R0{};
    Real T0{};
    Real rTotal{};
    Real tTotal{};
    Real conservation{};
};

namespace detail {
// Two zero-order incident columns, with independently selected output rows.
[[nodiscard]] std::vector<DiffractionResult> selectedEfficiencies(
    const std::vector<LayerModes>& media, int harmonicCount, int centerIdx,
    const std::vector<Polarization>& polarizations, const SMatrix& selected,
    const std::vector<std::size_t>& reflected, const std::vector<std::size_t>& transmitted);
}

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

// Power-normalized emissivity into every upward channel of the superstrate.
// The entries are the row deficiencies of the complete two-port scattering
// matrix, including incidence from both exterior half spaces.
struct TopDirectionalThermalChannels {
    std::vector<Real> absorptivity;
    std::vector<Real> emissivity;
    std::vector<Real> incidentScattering;
    std::vector<Real> outgoingScattering;
    // Off-diagonal TE/TM entries of I-S^H S and I-S S^H for equal
    // diffraction-order indices.  These retain the coherence required to
    // project a thermal channel onto LCP/RCP instead of averaging TE/TM.
    std::vector<Complex> teTmAbsorptivityCoherence;
    std::vector<Complex> teTmEmissivityCoherence;
};

// Power projection in TE, TM, LCP, RCP order, retaining TE/TM coherence.
struct ThermalChannelPower {
    Real absorption{}, emissivity{}, incident{}, outgoing{};
};
[[nodiscard]] std::array<ThermalChannelPower, 4> projectThermalChannels(
    const TopDirectionalThermalChannels& channels, std::size_t harmonicCount,
    std::size_t centerIndex);

struct SpectrumThermalChannels {
    std::vector<DiffractionTotals> spectra;
    TopDirectionalThermalChannels thermal;
};

std::vector<DiffractionResult> computeStackEfficienciesForPolarizations(
    const std::vector<LayerModes>& media,
    int harmonicCount,
    int centerIdx,
    const std::vector<Polarization>& polarizations
);

std::vector<DiffractionResult> computeStackEfficienciesForPolarizations(
    const std::vector<LayerModes>& media,
    int harmonicCount,
    int centerIdx,
    const std::vector<Polarization>& polarizations,
    const SMatrix& smatrix);

std::vector<DiffractionTotals> computeStackTotalsForPolarizations(
    const std::vector<LayerModes>& media,
    int harmonicCount,
    int centerIdx,
    const std::vector<Polarization>& polarizations
);

std::vector<DiffractionTotals> computeStackTotalsForPolarizations(
    const std::vector<LayerModes>& media,
    int harmonicCount,
    int centerIdx,
    const std::vector<Polarization>& polarizations,
    const SMatrix& smatrix
);

[[nodiscard]] SpectrumThermalChannels
computeStackTotalsAndTopDirectionalThermalChannels(
    const std::vector<LayerModes>& media,
    int harmonicCount,
    int centerIdx,
    const std::vector<Polarization>& polarizations);

[[nodiscard]] SMatrix computeStackSmatrix(const std::vector<LayerModes>& media);
// Conditioning guard shared by full and prepared spectrum routes.
[[nodiscard]] bool requiresStackAmplitudeSolve(const SMatrix& smatrix);
// Connected ports must share the identical ordered modal basis.
[[nodiscard]] SMatrix cascadeSMatrix(const SMatrix& upper, const SMatrix& lower);
// O(log repetitions) Redheffer products; zero returns the through connection.
[[nodiscard]] SMatrix repeatSMatrix(SMatrix cell, std::uint64_t repetitions);
[[nodiscard]] ZeroOrderAmplitudes computeZeroOrderAmplitudes(
    const std::vector<LayerModes>& media,
    int harmonicCount,
    int centerIdx);
[[nodiscard]] TopDirectionalThermalChannels computeTopDirectionalThermalChannels(
    const std::vector<LayerModes>& media,
    const SMatrix& smatrix);

// Tables are sample-major, flattening all remaining axes into columns.
[[nodiscard]] Matrix interpolateScattering(const std::vector<Real> &samples, const Matrix &table,
                                           const std::vector<Real> &points, std::size_t matrixRows,
                                           std::size_t matrixColumns,
                                           const std::string &method = "cubic",
                                           const std::string &representation = "reciprocal",
                                           std::optional<std::size_t> reference = std::nullopt);

struct PreparedStack;

// Uniform tangential sheet conductivity (xx,xy,yx,yy), in siemens.
// Interface 0 is above the first finite layer, L is below the last.
struct ConductiveSheet {
    std::size_t interfaceIndex{};
    std::array<Complex,4> sigma{};
};

inline constexpr Real sheetImpedanceScale = Real{376.730313668};

// Solved modal amplitudes for reflected/transmitted waves and finite layers.
struct StackAmplitudes {
    Matrix reflected;
    Matrix transmitted;
    std::vector<Matrix> layerDownTop;
    std::vector<Matrix> layerUpBottom;
    // Populated by aperture-source solves; complete physical waveguide states.
    std::vector<Matrix> aperture;
    std::vector<Matrix> interfaceAbove, interfaceBelow;
};

[[nodiscard]] StackAmplitudes solveStackAmplitudes(const PreparedStack& stack,
                                                     Polarization pol);
[[nodiscard]] StackAmplitudes solveStackAmplitudes(const PreparedStack& stack,
                                                     const Matrix& incidentAmplitudes);
// jumps[i] is F_below-F_above at interface i, F=(Ex,Ey,Hx,Hy).
// Multiple right-hand sides share one factorization; all inputs have matching columns.
[[nodiscard]] StackAmplitudes solveStackAmplitudes(const PreparedStack& stack,
    const Matrix& topIncident, const Matrix& bottomIncident, const std::vector<Matrix>& jumps);

[[nodiscard]] StackAmplitudes solveSheetAmplitudes(const PreparedStack& stack,
    const Matrix& topIncident, const Matrix& bottomIncident,
    const std::vector<ConductiveSheet>& sheets, SMatrix* scattering);

}
