#pragma once
#include "rcwa/computation.hpp"
#include "rcwa/matrix.hpp"
#include "rcwa/smatrix.hpp"

namespace rcwa {
struct MirrorPortData {
    struct Sector {
        Matrix down, up;
        std::vector<std::size_t> downColumns, upColumns;
    };
    std::vector<Sector> sectors;
    // Columns convert parity amplitudes to the original external modal basis.
    Matrix toOriginalDown, toOriginalUp;
};

// Build parity ports once for an entire stack. Conductor aperture stacks retain
// their rank-aware complete continuity solver.
void prepareMirrorPorts(std::vector<LayerModes>& media, const DiagonalOperator& kx,
    const DiagonalOperator& ky, Real wavelength, const SymmetryOptions& options);

class MirrorScatteringPlan {
public:
    explicit MirrorScatteringPlan(const std::vector<LayerModes>& media);
    [[nodiscard]] TruncatedScattering evaluate(const std::vector<LayerModes>& propagation, Real cutoff=0) const;
private:
    struct Data;
    std::shared_ptr<const Data> mData;
};
struct Tensor3;
struct ConductorLayer;
void validateMirrorConductor(const ConductorLayer&, const DiagonalOperator&,
    const DiagonalOperator&, Real wavelength, const SymmetryOptions&);
struct TensorFourierMatrices;
void validateMirrorMaterial(const Tensor3& eps,const Tensor3& mu,const SymmetryOptions& options);
void validateMirrorTensors(const TensorFourierMatrices& tensors,const DiagonalOperator& kx,
    const DiagonalOperator& ky,Real wavelength,const SymmetryOptions& options);
// Complete eigensystem, all parity sectors retained. Throws if the requested
// reflection is not a symmetry of the actual Fourier Maxwell operator.
[[nodiscard]] Eigensystem mirrorEigensystem(const Matrix& op,
    const DiagonalOperator& kx,const DiagonalOperator& ky,Real wavelength,
    const SymmetryOptions& options);
} // namespace rcwa
