#pragma once

#include "rcwa/material.hpp"
#include "rcwa/smatrix.hpp"

namespace rcwa {

// Rectangular waveguide opening in an ideal conductor. Full widths greater
// than the period (including +infinity) denote an unbounded slit direction.
// A width equal to the period retains conducting walls at the cell boundary.
struct ConductorAperture {
    Material material{Material::vacuum()};
    Vec2 center{};
    Vec2 widthsUm{0.5, 0.5};
    // Maximum standing-wave indices; zero selects 2 * Fourier order + 1 (V10 default).
    int modeOrderX{};
    int modeOrderY{};
};

struct ConductorLayer {
    Real periodXUm{1};
    Real periodYUm{1};
    Real thicknessUm{0.1};
    PerfectBoundary boundary{PerfectBoundary::PEC};
    // Empty = solid plate. Openings must not overlap, including periodic images.
    std::vector<ConductorAperture> apertures;
};

struct ConductorMode {
    std::size_t aperture{};
    bool te{};
    bool tem{};
    int mx{}, my{};
    Complex kx{}, ky{}, normalization{};
    Complex epsilon{}, mu{}, gamma{};
};

struct ConductorCoupling {
    Matrix overlap, dual;
    Matrix upOverlap, downOverlap, admittance;
    Matrix plusRhs, minusRhs;
    Matrix wallTop, wallBottom, portModes;
};

// Internal port amplitudes use a nonsingular homogeneous reference medium.
// plus/minus map these port inputs to cutoff-regularized waveguide amplitudes.
struct ConductorModalData {
    ConductorLayer layer;
    Real wavelengthUm{};
    Complex blochKx{}, blochKy{};
    HarmonicBasis basis;
    DiagonalOperator kx, ky;
    std::vector<ConductorMode> modes;
    Complex propagationThicknessUm{};
    std::shared_ptr<const ConductorCoupling> coupling;
    Matrix plus;
    Matrix minus;
};

void validateConductorLayer(const ConductorLayer& layer);
[[nodiscard]] LayerModes computeConductorModes(
    const ConductorLayer& layer, const HarmonicBasis& basis,
    const DiagonalOperator& kx, const DiagonalOperator& ky, Real wavelengthUm);
// Reuse aperture modes and transverse overlaps; detach per-call field maps.
// Complex thickness is an analytic S continuation, not a physical field domain.
void updateConductorPropagation(LayerModes& modes, Complex thicknessUm);
// Replace runs of touching conductors by one Fourier-field constraint solve.
// Layer entries and per-layer field maps are retained for depth reconstruction.
void connectConductorLayers(std::vector<LayerModes>& media);
// C F = V a at a physical aperture face, a=(plus,minus). Both faces
// retain cutoff-regularized amplitudes and the same Fourier test space.
[[nodiscard]] std::pair<Matrix,Matrix> conductorFaceConstraints(
    const ConductorModalData& data, bool bottom);
[[nodiscard]] Matrix conductorAmplitudes(const ConductorModalData& data,
    const Matrix& topIncident, const Matrix& bottomIncident);
// Ex, Ey, Ez, Hx, Hy, Hz; fields in the conductor are identically zero.
[[nodiscard]] std::array<Complex, 6> conductorFieldAt(
    const ConductorModalData& data, const Matrix& amplitudes,
    Real xUm, Real yUm, Real zLocalUm);
// Signed forward/backward and net cell-average flux. Real Bloch wavevectors
// give orthonormal aperture transverse profiles; no spatial quadrature needed.
// At exact waveguide cutoff only net flux is defined (directions are NaN).
[[nodiscard]] std::array<Real, 3> conductorPowerFlux(
    const ConductorModalData& data, const Matrix& amplitudes, Real zLocalUm);

} // namespace rcwa
