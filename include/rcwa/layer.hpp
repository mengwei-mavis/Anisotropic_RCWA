#pragma once

#include <array>
#include <vector>

#include "rcwa/fourier.hpp"
#include "rcwa/matrix.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

enum class LayerComputationKind {
    UniformTransfer,
    PatternedRcwa,
};

struct UniformModeBlock {
    // Row-major local modal matrix. Rows are Ex/Ey/Hx/Hy and columns are
    // down-1/down-2/up-1/up-2 for one retained Fourier harmonic.
    std::array<Complex, 16> values{};
    std::array<Complex, 16> inverse{};
    bool inverseReliable{false};
};

// Modes for one z-stacked layer in the S4-style modal formulation.
//
// The state vector is [Ex, Ey, Hx, Hy]^T for every retained Fourier order.
// Columns 0..2N-1 are downward/forward modes; columns 2N..4N-1 are
// upward/backward modes. Propagation phases are applied by the stack
// scattering code between adjacent interfaces.
struct LayerModes {
    // Patterned layers retain the dense 4N x 4N matrix. Uniform layers leave
    // W empty and store one compact 4 x 4 modal block per harmonic below.
    Matrix W;
    std::vector<Complex> phase;  // Diagonal propagation factors, preferred storage
    std::vector<Complex> gamma;  // normalized kz/k0 for each modal column
    LayerComputationKind kind{LayerComputationKind::UniformTransfer};
    bool isIsotropicUniform{false};
    // True when a periodic 2N eigenproblem was rigorously separated into the
    // two invariant y-mirror parity sectors. This is diagnostic only.
    bool usedYMirrorSymmetrySplit{false};
    std::vector<UniformModeBlock> uniformBlocks;
};

[[nodiscard]] bool hasCompactUniformModes(const LayerModes& modes) noexcept;
[[nodiscard]] std::size_t layerHarmonicCount(const LayerModes& modes);
[[nodiscard]] std::size_t layerStateSize(const LayerModes& modes);
[[nodiscard]] Complex modeStateValue(const LayerModes& modes,
                                      std::size_t row,
                                      std::size_t column);
[[nodiscard]] Matrix materializeModeMatrix(const LayerModes& modes);
[[nodiscard]] const std::vector<Complex>& propagationPhase(const LayerModes& modes);
[[nodiscard]] Matrix propagationMatrixBlock(const LayerModes& modes,
                                              std::size_t offset,
                                              std::size_t count);
[[nodiscard]] Real stateFluxZ(const Matrix& state, std::size_t column);
[[nodiscard]] Real propagatingFluxWeight(const LayerModes& modes, std::size_t column);

LayerModes computeUniformModes(
    const Tensor3& eps,
    const Tensor3& mu,
    const Matrix& Kx,
    const Matrix& Ky,
    Real thicknessUm,
    Real wavelengthUm
);

LayerModes computePeriodicModes(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Real thicknessUm,
    Real wavelengthUm,
    bool allowYMirrorSymmetrySplit = true
);

void annotateTensorFourierMetadata(TensorFourierMatrices& tensors,
                                      std::size_t harmonicCount);

} // namespace rcwa
