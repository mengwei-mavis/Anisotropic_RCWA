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
// Interfaces are factored once. Evaluation stores only O(N) propagation data
// per layer; it neither copies eigenvectors nor repeats eig/interface solves.
// Uniform runs retain per-harmonic 2x2 scattering blocks.
class ThicknessScatteringPlan {
public:
    ThicknessScatteringPlan(const std::vector<LayerModes>& media, Real wavelengthUm);
    [[nodiscard]] SMatrix evaluate(const std::vector<Real>& thicknessesUm) const;
    // Analytic continuation in layer thickness with fixed modal branches.
    [[nodiscard]] SMatrix evaluateComplex(const std::vector<Complex>& thicknessesUm) const;
    [[nodiscard]] TruncatedScattering evaluateTruncated(const std::vector<Real>& thicknessesUm,
                                                        Real cutoff) const;
    [[nodiscard]] std::size_t layerCount() const noexcept;

private:
    struct Data;
    std::shared_ptr<const Data> mData;
};

// RETICOLO's generalized (G) matrix representation.  A G matrix stores the
// two continuity equations separately from the S-matrix port partition.  The
// four dimensions are retained because retgs.m carries them explicitly:
// n1/n2 are the top/bottom incident dimensions and n3/n4 are the top/bottom
// output dimensions.  The standard RCWA stack has n1=n2=n3=n4, but keeping
// the metadata makes conversions unambiguous and matches V10's convention.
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

[[nodiscard]] Matrix computeStackReflectionWithPerfectBoundary(
    const std::vector<LayerModes>& media,
    PerfectBoundary boundary);

// RETICOLO retgs.m conversions.  G->S requires the square continuity solve
// used by V10 and therefore validates n2==n4 (the usual two-port case).
[[nodiscard]] GMatrix sMatrixToGMatrix(const SMatrix& smatrix);
[[nodiscard]] SMatrix gMatrixToSMatrix(const GMatrix& gmatrix);

// Forward transfer in this library's scattering convention:
// [a_bottom;b_bottom] = T [a_top;b_top]. Requires invertible S12;
// Bloch analysis uses QZ directly and does not require this conversion.
[[nodiscard]] Matrix sMatrixToTransferMatrix(const SMatrix& smatrix);
[[nodiscard]] SMatrix transferMatrixToSMatrix(const Matrix& transfer);

struct BlochModeResult {
    // Kept for source compatibility; no unstable transfer matrix is formed.
    Matrix transfer;
    std::vector<Complex> multipliers;
    Matrix vectors;
    std::vector<Complex> alpha, beta;
    std::vector<Real> residuals;
    Matrix leftVectors, pencilA, pencilB;
};

// Same reference port basis at both boundaries. vectors=[a_top;b_top],
// F(z+h)=multiplier*F(z). QZ avoids inverting a transmission block.
[[nodiscard]] BlochModeResult computeBlochModes(const SMatrix& cell,bool leftVectors=false);
[[nodiscard]] std::pair<Matrix,Matrix> blochPencil(const SMatrix& cell);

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

// Solved modal amplitudes for reflected/transmitted waves and finite layers.
struct StackAmplitudes {
    Matrix reflected;
    Matrix transmitted;
    std::vector<Matrix> layerDownTop;
    std::vector<Matrix> layerUpBottom;
};

[[nodiscard]] StackAmplitudes solveStackAmplitudes(const PreparedStack& stack,
                                                     Polarization pol);
[[nodiscard]] StackAmplitudes solveStackAmplitudes(const PreparedStack& stack,
                                                     const Matrix& incidentAmplitudes);
// jumps[i] is F_below-F_above at interface i, F=(Ex,Ey,Hx,Hy).
[[nodiscard]] StackAmplitudes solveStackAmplitudes(const PreparedStack& stack,
    const Matrix& topIncident, const Matrix& bottomIncident, const std::vector<Matrix>& jumps);

} // namespace rcwa
