#pragma once
#include "rcwa/layer.hpp"
#include <filesystem>

namespace rcwa {
// Versioned cache of ordinary dielectric modal bases. Keys contain exact
// evaluated operators, not material names, callbacks or approximate hashes.
// Only the thickness-independent basis is persisted; load reconstructs the
// propagation phases through the ordinary layer algorithm for this request.
class ModalCache {
public:
    ModalCache(const TensorFourierMatrices* tensors, const Tensor3* eps, const Tensor3* mu,
               const DiagonalOperator& kx, const DiagonalOperator& ky, Real wavelength,
               Real thickness);
    [[nodiscard]] std::optional<LayerModes> load() const;
    void save(const LayerModes& modes) const;

private:
    std::vector<char> key;
    std::filesystem::path path;
    std::size_t harmonics{};
    Real wavelengthUm{}, thicknessUm{};
};
} // namespace rcwa
