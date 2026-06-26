#pragma once

#include <vector>

#include "rcwa/fourier.hpp"
#include "rcwa/matrix.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

enum class LayerComputationKind {
    UniformTransfer,
    PatternedRcwa,
};

// Modes for one z-stacked layer in the S4-style modal formulation.
//
// The state vector is [Ex, Ey, Hx, Hy]^T for every retained Fourier order.
// Columns 0..2N-1 are downward/forward modes; columns 2N..4N-1 are
// upward/backward modes. Propagation phases are applied by the stack
// scattering code between adjacent interfaces.
struct LayerModes {
    Matrix W;                    // 4N x 4N tangential-field modal state matrix
    std::vector<Complex> phase;  // Diagonal propagation factors, preferred storage
    std::vector<Complex> gamma;  // normalized kz/k0 for each modal column
    LayerComputationKind kind{LayerComputationKind::UniformTransfer};
    bool is_isotropic_uniform{false};
};

[[nodiscard]] const std::vector<Complex>& propagation_phase(const LayerModes& modes);
[[nodiscard]] Matrix propagation_matrix_block(const LayerModes& modes,
                                              std::size_t offset,
                                              std::size_t count);
[[nodiscard]] Real state_flux_z(const Matrix& state, std::size_t column);
[[nodiscard]] Real propagating_flux_weight(const LayerModes& modes, std::size_t column);

LayerModes compute_uniform_modes(
    const Tensor3& eps,
    const Tensor3& mu,
    const Matrix& Kx,
    const Matrix& Ky,
    Real thickness_um,
    Real wavelength_um
);

LayerModes compute_periodic_modes(
    const TensorFourierMatrices& tensors,
    const Matrix& Kx,
    const Matrix& Ky,
    Real thickness_um,
    Real wavelength_um
);

void annotate_tensor_fourier_metadata(TensorFourierMatrices& tensors,
                                      std::size_t harmonic_count);

} // namespace rcwa
