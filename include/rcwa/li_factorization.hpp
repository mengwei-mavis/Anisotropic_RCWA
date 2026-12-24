#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <string_view>
#include <vector>

#include "rcwa/fourier.hpp"

namespace rcwa::detail {

enum class LiInterfaceAxis : std::size_t {
    X = 0,
    Y = 1,
};

[[nodiscard]] Complex uniformZzInverse(const Tensor3& tensor, std::string_view tensorName);

[[nodiscard]] std::vector<std::vector<Complex>> piecewiseFourierWeights(
    const std::vector<Real>& boundaries, int coefficientCount);

using LiTensorBlocks = std::array<std::array<Matrix, 3>, 3>;
using LiTensorFunction = std::function<Complex(const Tensor3&)>;
using LiConvolutionBuilder = std::function<Matrix(const LiTensorFunction&)>;

struct LiFactorization {
    LiTensorBlocks q{};
    Matrix zzInverse{};
};

// Undo the outer Li transform at a fixed outer-coordinate strip. Inputs
// are (D_outer, E_inner, E_z), with components in physical x/y/z order;
// outputs are E_outer and D_inner, still Fourier-expanded along the inner axis.
struct LiFieldStrip {
    std::array<Matrix, 3> outerField, innerFlux;
};
[[nodiscard]] LiFieldStrip liFieldStrip(
    const std::vector<Tensor3>& cells, const std::vector<Real>& boundaries,
    int retainedCount, LiInterfaceAxis outerAxis, bool midpointQuadrature,
    Real originFraction, std::string_view tensorName);

// Auto follows V10's component continuity rules for diagonal materials only.
void validateLiOrderMaterial(const Tensor3& tensor, LiOrder order, bool componentOrdering = false);
using LiComponentOrders = std::array<LiOrder, 3>;
[[nodiscard]] std::optional<LiComponentOrders> materialLiOrders(
    const std::optional<LiOperatorOrders>& orders, bool magnetic);

[[nodiscard]] LiFactorization liFactorizeUniform(
    const Tensor3& tensor,
    std::size_t harmonicCount,
    std::string_view tensorName);

[[nodiscard]] LiFactorization liFactorizeDirect(
    const LiTensorBlocks& direct,
    std::string_view tensorName);

[[nodiscard]] LiFactorization liFactorizeScalarLamellar(
    const Matrix& direct,
    const Matrix& reciprocal,
    LiInterfaceAxis normalAxis,
    std::string_view tensorName);

[[nodiscard]] LiFactorization liFactorizeTensorLamellar(
    LiInterfaceAxis normalAxis,
    const LiConvolutionBuilder& convolution,
    std::string_view tensorName);

// RETICOLO res0 default (li=1): apply the local rule along y first,
// Fourier transform/assemble along x second, then project the rectangular
// harmonic envelope onto the requested basis. XThenY reverses this sequence
// without changing the returned harmonic ordering or physical tensor axes.
[[nodiscard]] LiFactorization liFactorizeTensor2dReticolo(
    const std::vector<Tensor3>& samples,
    int sampleCountX,
    int sampleCountY,
    const HarmonicBasis& basis,
    std::string_view tensorName,
    LiOrder order = LiOrder::YThenX,
    const std::optional<LiComponentOrders>& componentOrders = std::nullopt);

// Exact piecewise-constant counterpart of the sampled route. Boundaries are
// normalized cell coordinates, must span [-0.5, 0.5], and describe x-fast
// samples with (xBoundaryCount-1)*(yBoundaryCount-1) entries.
[[nodiscard]] LiFactorization liFactorizeTensor2dReticoloCells(
    const std::vector<Tensor3>& cells,
    const std::vector<Real>& xBoundaries,
    const std::vector<Real>& yBoundaries,
    const HarmonicBasis& basis,
    std::string_view tensorName,
    LiOrder order = LiOrder::YThenX,
    const std::optional<LiComponentOrders>& componentOrders = std::nullopt);

}
