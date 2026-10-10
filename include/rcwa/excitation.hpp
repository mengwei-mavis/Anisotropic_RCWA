#pragma once

#include "rcwa/geometry.hpp"
#include "rcwa/matrix.hpp"
#include <functional>

namespace rcwa {

enum class SourceProfile { Point, Gaussian, Rectangle };

// Physical electric amplitudes in s, p=s x k/n at the incident interface.
// order selects a retained harmonic at the configured Bloch wavevector.
struct PlaneWaveExcitation {
    Complex sAmplitude{1}, pAmplitude{};
    bool fromBottom{};
    HarmonicIndex order{};
};

[[nodiscard]] PlaneWaveExcitation planeWavePolarization(Polarization polarization);

// exp(-i omega t), z points down, H is impedance-normalized.
// curl E = i*k0*mu*H - M; curl H = -i*k0*epsilon*E + J.
// Currents are integrated over x,y,z, not multiplied by the unit-cell area.
struct CurrentSource {
    Vec3 positionUm{};
    std::array<Complex, 3> electric{}, magnetic{};
    SourceProfile profile{SourceProfile::Point};
    Vec2 widthsUm{1, 1}; // Gaussian 1/e amplitude radii; rectangle full widths
    // Required for normal currents exactly on a material interface or inside
    // a patterned layer. It defines the microscopic embedding medium.
    std::optional<Material> host;
    // Transform of a normalized centered profile, evaluated in cycles/um.
    // Replaces the built-in envelope; evaluated once for the entire basis.
    std::function<std::vector<Complex>(const std::vector<std::array<Complex, 2>>&)> fourierTransform;
    // Alternatively, integrated centered Fourier currents [Jx,Jy,Jz,Mx,My,Mz].
    // Unlisted orders are zero. Position supplies the translation phase.
    std::vector<HarmonicIndex> orders;
    std::vector<std::array<Complex, 6>> coefficients;
};

[[nodiscard]] Matrix sourceFourierCurrents(const CurrentSource& source,
    const PreparedStack& stack, Real wavelengthUm);

// A coherent plane wave with specified physical tangential electric field at
// z=referenceZUm. kx/ky are normalized by the vacuum wavenumber.
struct IncidentWave {
    Complex kx{}, ky{};
    Real referenceZUm{};
    Complex ex{}, ey{};
    bool fromBottom{};
};

struct BeamExcitation {
    SourceProfile profile{SourceProfile::Gaussian};
    Vec2 widthsUm{1, 1};
    Vec3 centerUm{};
    Vec2 carrierNormalized{};
    Complex ex{1}, ey{};
    bool fromBottom{};
    // Disk of propagating transverse wavevectors: |k_parallel| <= NA*k0.
    Real numericalAperture{0.9};
    int radialPoints{12}, azimuthalPoints{48};
};

struct FourierIncidentField {
    std::array<Complex,2> blochReduced{};
    std::vector<HarmonicIndex> orders;
    std::vector<std::array<Complex,2>> electric;
    Real referenceZUm{};
    bool fromBottom{};
};

struct FieldExcitation {
    std::optional<Vec2> periodUm; // Required lattice for uniform-only stacks; otherwise checked.
    std::vector<IncidentWave> waves;
    std::vector<BeamExcitation> beams;
    std::vector<CurrentSource> sources;
    std::vector<FourierIncidentField> fourierFields;
    std::array<Complex,2> sourceBlochReduced{};
    // 0: one Bloch-periodic source solve. >0: midpoint integration across
    // the first Brillouin zone, approximating one isolated source distribution.
    int sourceBlochPointsX{}, sourceBlochPointsY{};
};

[[nodiscard]] std::vector<IncidentWave> beamAngularSpectrum(const BeamExcitation& beam,
                                                           Real wavelengthUm);
[[nodiscard]] Matrix sourceFieldJump(const CurrentSource& source, const PreparedStack& stack,
                                    Real wavelengthUm, const Material* defaultHost = nullptr);
[[nodiscard]] std::vector<LayerSpec> splitLayersAtSources(
    const std::vector<LayerSpec>& layers, const std::vector<CurrentSource>& sources);

struct FeedbackResult {
    std::vector<Complex> amplitudes;
    std::vector<Complex> field;
    Real relativeResidual{};
    Real suppliedPower{};
    Real condition{};
};

[[nodiscard]] FeedbackResult solveSourceFeedback(const Matrix &response, const Matrix &susceptibility,
                                                 const std::vector<Complex> &drive);

[[nodiscard]] Matrix
sourceResponseMatrix(const std::vector<CurrentSource> &sources, Real planeOffset, int quadrature,
                     const std::function<Matrix(std::size_t, const std::vector<Vec3> &)> &evaluate);

[[nodiscard]] Matrix makeIncidentAmplitudes(std::size_t totalHarmonics,
                                              int centerIdx,
                                              Polarization pol);

} // namespace rcwa
