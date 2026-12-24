#include "rcwa/computation.hpp"
#include "rcwa/field.hpp"
#include "rcwa/physics.hpp"
#include <limits>
#include <set>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <memory>
#include <iterator>
#include <type_traits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "rcwa/fourier.hpp"
#include "rcwa/li_factorization.hpp"
#include "rcwa/solver.hpp"

namespace rcwa {

namespace {

struct FieldLayerOperators {

    struct Longitudinal {
        Matrix x, y, inverse;
        Complex zx{}, zy{}, invZz{};

        Matrix recover(Matrix rhs, const Matrix& fx, const Matrix& fy) const {
            if (inverse.empty()) {
                // A uniform tensor is diagonal in harmonic space.
                for (std::size_t i = 0; i < rhs.size(); ++i)
                    rhs.data()[i] = invZz * (rhs.data()[i] - zx * fx.data()[i] - zy * fy.data()[i]);
                return rhs;
            }
            if (!x.empty()) multiplyAccumulate(rhs, x, fx, -1);
            if (!y.empty()) multiplyAccumulate(rhs, y, fy, -1);
            return inverse * rhs;
        }
    };
    Longitudinal electric, magnetic;
    // For continuous reconstruction the normal Fourier component is D/B
    // until spatial synthesis and inversion of the local constitutive row.
    int normal{-1};
    std::array<Matrix,3> normalEps{}, normalMu{};
    const LayerSpec* geometry{};
    std::map<const Material*, std::pair<Tensor3, Tensor3>> normalMaterials{};
    std::shared_ptr<const PiecewiseMaterialGrid> grid{};
    Real periodX{1}, periodY{1};
    std::array<std::vector<Matrix>, 4> strips{}; // Ex(y), Ey(x), Hx(y), Hy(x)
    std::array<std::vector<std::size_t>, 4> stripIndices{};
    std::array<std::vector<std::vector<std::size_t>>, 2> groups{};
    std::vector<HarmonicIndex> orders{};
    std::array<int,2> stripFirstOrder{};
    int tensorOuter{-1};
    std::array<std::vector<detail::LiFieldStrip>, 2> tensorStrips{};
    std::vector<std::size_t> retainedToEnvelope{};
    HarmonicIndex phaseSeed{};
    std::size_t envelopeWidth{};
};

const Material* materialAt(const LayerSpec& spec, Real x, Real y);

Complex intervalFourier(Real a, Real b, int order) {
    if (order == 0) return b - a;
    return (std::exp(-iu * twoPi * Real(order) * b) -
            std::exp(-iu * twoPi * Real(order) * a)) / (-iu * twoPi * Real(order));
}

std::size_t gridInterval(const std::vector<Real>& boundaries, Real coordinate) {
    coordinate -= std::floor(coordinate + Real{.5});
    return std::min(boundaries.size() - 2, static_cast<std::size_t>(
        std::upper_bound(boundaries.begin(), boundaries.end(), coordinate) - boundaries.begin() - 1));
}

void prepareStripGroups(FieldLayerOperators& ops, const HarmonicBasis& basis) {
    ops.orders = basis.orders;
    const auto ranges = harmonicRanges(basis);
    ops.stripFirstOrder = {ranges.minX, ranges.minY};
    for (int axis = 0; axis < 2; ++axis) {
        std::map<int, std::vector<std::size_t>> grouped;
        for (std::size_t h = 0; h < basis.size(); ++h)
            grouped[axis == 0 ? basis.orders[h].n : basis.orders[h].m].push_back(h);
        for (auto& [key, group] : grouped) ops.groups[axis].push_back(std::move(group));
    }
}

void prepareTensorPiecewiseField(FieldLayerOperators& ops, const HarmonicBasis& basis,
                                const TensorFourierMatrices& tensors) {
    if (tensors.metadata.liOrder != LiOrder::YThenX && tensors.metadata.liOrder != LiOrder::XThenY)
        throw std::invalid_argument("Coupled Continuous fields require a fixed overall Li order");
    const auto ranges = harmonicRanges(basis);
    const auto envelope = makeHarmonicBasisRanges(ranges);
    const bool expanded = basis.size() != envelope.size();
    const auto& grid = *ops.grid;
    const auto nx = grid.x.size()-1, ny = grid.y.size()-1;
    ops.tensorOuter = tensors.metadata.liOrder == LiOrder::YThenX ? 0 : 1;
    const int inner = 1-ops.tensorOuter;
    prepareStripGroups(ops, expanded ? envelope : basis);
    const int count = inner == 0 ? ranges.maxX-ranges.minX+1 : ranges.maxY-ranges.minY+1;
    const auto& boundaries = inner == 0 ? grid.x : grid.y;
    for (int magnetic = 0; magnetic < 2; ++magnetic) {
        const auto& material = magnetic ? grid.mu : grid.epsilon;
        auto& operators = ops.tensorStrips[magnetic];
        auto& indices = ops.stripIndices[2*magnetic];
        std::map<std::vector<std::pair<Real,Real>>,std::size_t> unique;
        for (std::size_t strip = 0; strip < (inner == 0 ? ny : nx); ++strip) {
            std::vector<Tensor3> cells;
            std::vector<std::pair<Real,Real>> key;
            cells.reserve(inner == 0 ? nx : ny);
            key.reserve(9*cells.capacity());
            for (std::size_t cell = 0; cell < (inner == 0 ? nx : ny); ++cell) {
                const auto& value = material[inner == 0 ? strip*nx+cell : cell*nx+strip];
                cells.push_back(value);
                for (const auto v : value.v) key.emplace_back(v.real(),v.imag());
                if (value(inner,inner) == Complex{})
                    throw std::invalid_argument("Continuous fields require nonzero inner epsilon and mu");
            }
            const auto [it, inserted] = unique.emplace(std::move(key), operators.size());
            indices.push_back(it->second);
            if (inserted) operators.push_back(detail::liFieldStrip(cells, boundaries, count,
                static_cast<detail::LiInterfaceAxis>(ops.tensorOuter), grid.midpointQuadrature,
                inner == 0 ? grid.originFraction.x : grid.originFraction.y, magnetic ? "mu" : "epsilon"));
        }
    }
    if (!expanded) {
        ops.normalEps = tensors.liEpsQ[ops.tensorOuter];
        ops.normalMu = tensors.liMuQ[ops.tensorOuter];
        return;
    }
    // Modal projection follows the full rectangular inversion. Lift its inputs
    // with zeros, but retain every generated D_outer/B_outer coefficient.
    ops.envelopeWidth = static_cast<std::size_t>(ranges.maxX-ranges.minX+1);
    ops.phaseSeed = basis.orders.front();
    for (const auto& h : basis.orders)
        ops.retainedToEnvelope.push_back(static_cast<std::size_t>(h.n-ranges.minY)*ops.envelopeWidth+
                                         static_cast<std::size_t>(h.m-ranges.minX));
    std::vector<Complex> phases;
    phases.reserve(envelope.size());
    for (const auto& h : envelope.orders)
        phases.push_back(std::exp(-iu*twoPi*(h.m*grid.originFraction.x+h.n*grid.originFraction.y)));
    for (int magnetic = 0; magnetic < 2; ++magnetic) {
        const auto& material = magnetic ? grid.mu : grid.epsilon;
        const auto full = grid.midpointQuadrature
            ? detail::liFactorizeTensor2dReticolo(material,static_cast<int>(nx),static_cast<int>(ny),
                envelope,magnetic ? "mu" : "epsilon",tensors.metadata.liOrder)
            : detail::liFactorizeTensor2dReticoloCells(material,grid.x,grid.y,envelope,
                magnetic ? "mu" : "epsilon",tensors.metadata.liOrder);
        auto& row = magnetic ? ops.normalMu : ops.normalEps;
        for (int c = 0; c < 3; ++c) {
            if (detail::isZeroMatrix(full.q[ops.tensorOuter][c])) continue;
            row[c] = Matrix(envelope.size(),basis.size());
            for (std::size_t r = 0; r < envelope.size(); ++r) for (std::size_t h = 0; h < basis.size(); ++h) {
                const auto index = ops.retainedToEnvelope[h];
                row[c](r,h) = phases[r]*full.q[ops.tensorOuter][c](r,index)*std::conj(phases[index]);
            }
        }
    }
}

void preparePiecewiseField(FieldLayerOperators& ops, const HarmonicBasis& basis,
                           const TensorFourierMatrices& tensors) {
    const auto& grid = *ops.grid;
    const auto nx = grid.x.size() - 1, ny = grid.y.size() - 1;
    bool diagonal=true, xOnly=true, yOnly=true;
    for (const auto* material : {&grid.epsilon, &grid.mu}) {
        for (std::size_t y=0; y<ny; ++y) for (std::size_t x=0; x<nx; ++x) {
            xOnly=xOnly && (*material)[y*nx+x].v==(*material)[x].v;
            yOnly=yOnly && (*material)[y*nx+x].v==(*material)[y*nx].v;
        }
        for (const auto& tensor : *material) {
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
                if (i != j && tensor(i,j) != Complex{}) diagonal=false;
            }
        }
    }
    if (xOnly || yOnly) {
        ops.normal=xOnly ? 0 : 1;
        for (const auto* material : {&grid.epsilon,&grid.mu})
            for (const auto& tensor : *material)
                if (tensor(ops.normal,ops.normal)==Complex{})
                    throw std::invalid_argument("Continuous fields require nonzero normal epsilon and mu");
        return;
    }
    if (!diagonal) {
        prepareTensorPiecewiseField(ops, basis, tensors);
        return;
    }
    for (const auto* material : {&grid.epsilon,&grid.mu})
        for (const auto& tensor : *material)
            for (int i=0; i<3; ++i)
                if (tensor(i,i)==Complex{})
                    throw std::invalid_argument("Piecewise Continuous fields require nonzero diagonal materials");
    prepareStripGroups(ops, basis);
    // Match the modal Li envelope, including asymmetric ranges. For circular
    // truncation this remains the full enclosing rectangle, not each group's
    // shorter span: inversion and projection do not commute.
    const auto ranges = harmonicRanges(basis);
    for (int axis = 0; axis < 2; ++axis) {
        const int low = axis == 0 ? ranges.minX : ranges.minY;
        const int high = axis == 0 ? ranges.maxX : ranges.maxY;
        ops.stripFirstOrder[axis]=low;
        const auto count = static_cast<std::size_t>(high - low + 1);
        const auto& bounds = axis == 0 ? grid.x : grid.y;
        const auto cells = bounds.size() - 1;
        // Toeplitz entries depend only on r-c. Integrate each Fourier weight
        // once per axis, shared by all material strips and both E/H operators.
        Matrix weights(2 * count - 1, cells);
        const Real origin = axis == 0 ? grid.originFraction.x : grid.originFraction.y;
        for (std::size_t d = 0; d < weights.rows(); ++d) {
            const int difference = static_cast<int>(d) - static_cast<int>(count - 1);
            const Complex translation = std::exp(-iu * twoPi * Real(difference) * origin);
            for (std::size_t cell = 0; cell < cells; ++cell) {
                weights(d, cell) = grid.midpointQuadrature
                    ? (bounds[cell + 1] - bounds[cell]) * std::exp(
                        -iu * pi * Real(difference) * (bounds[cell] + bounds[cell + 1]))
                    : intervalFourier(bounds[cell], bounds[cell + 1], difference);
                weights(d,cell) *= translation;
            }
        }
        for (int magnetic = 0; magnetic < 2; ++magnetic) {
            const auto& material = magnetic ? grid.mu : grid.epsilon;
            const auto component = axis + 2 * magnetic;
            auto& strips = ops.strips[component];
            auto& indices = ops.stripIndices[component];
            // Exact material-profile keys: no tolerance or hash-only reuse.
            // Repeated strips share both their inverse and depth coefficients.
            std::map<std::vector<std::pair<Real, Real>>, std::size_t> unique;
            for (std::size_t strip = 0; strip < (axis == 0 ? ny : nx); ++strip) {
                std::vector<std::pair<Real, Real>> key;
                key.reserve(cells);
                for (std::size_t cell = 0; cell < cells; ++cell) {
                    const auto index = axis == 0 ? strip * nx + cell : cell * nx + strip;
                    const auto value = material[index](axis, axis);
                    key.emplace_back(value.real(), value.imag());
                }
                const auto [entry, inserted] = unique.emplace(std::move(key), strips.size());
                indices.push_back(entry->second);
                if (!inserted) continue;
                std::vector<Complex> coefficients(weights.rows());
                for (std::size_t d = 0; d < weights.rows(); ++d) {
                    for (std::size_t cell = 0; cell < cells; ++cell) {
                        const auto [real, imag] = entry->first[cell];
                        coefficients[d] += weights(d, cell) / Complex{real, imag};
                    }
                }
                Matrix reciprocal(count, count);
                for (std::size_t r = 0; r < count; ++r)
                    for (std::size_t c = 0; c < count; ++c)
                        reciprocal(r, c) = coefficients[r + count - 1 - c];
                // retcouche fex/fey/fhx/fhy: invert the local reciprocal
                // Toeplitz matrix, then restrict to retained harmonics.
                // V10 li(9:12) all reduce to this same inverse: each strip
                // is constant along its other coordinate, for every order.
                const auto full = inverse(reciprocal);
                Matrix selected(basis.size(), count);
                for (std::size_t h = 0; h < basis.size(); ++h) {
                    const int index = (axis == 0 ? basis.orders[h].m : basis.orders[h].n) - low;
                    for (std::size_t c = 0; c < count; ++c) selected(h, c) = full(index, c);
                }
                strips.push_back(std::move(selected));
            }
        }
    }
    // ret2li(1/u, cx=0, cy=0) is inverse([u]), not [1/u].
    // Both sequences (V10 li(7:8)) give the same operator for diagonal media;
    // keep the longitudinal operators from the modal Li factorization.

}

void prepareContinuousField(FieldLayerOperators& ops, const LayerSpec& spec,
                            const TensorFourierMatrices& tensors, Real wavelength,
                            const HarmonicBasis& basis) {
    if (tensors.metadata.formulation != FourierFormulation::Default || tensors.metadata.lanczosSmoothingApplied)
        throw std::invalid_argument("Continuous fields require the default unsmoothed Li formulation");
    if (tensors.fieldGrid) {
        ops.grid = tensors.fieldGrid;
        std::visit([&](const auto& layer) {
            if constexpr (requires { layer.periodXUm; }) {
                ops.periodX = layer.periodXUm; ops.periodY = layer.periodYUm;
            } else if constexpr (std::is_same_v<std::decay_t<decltype(layer)>, PrecomputedPeriodicLayer2DPtr>) {
                ops.periodX = layer->periodXUm; ops.periodY = layer->periodYUm;
            }
        }, spec);
        preparePiecewiseField(ops, basis, tensors);
        if (ops.normal>=0) {
            ops.normalEps=tensors.liEpsQ[ops.normal];
            ops.normalMu=tensors.liMuQ[ops.normal];
        }
        return;
    }
    std::vector<const Material*> materials;
    std::visit([&](const auto& layer) {
        using T = std::decay_t<decltype(layer)>;
        if constexpr (requires { layer.fourierOptions; }) {
            if (effectiveFourierFormulation(layer.fourierOptions) != FourierFormulation::Default ||
                layer.fourierOptions.lanczosSmoothing)
                throw std::invalid_argument("Continuous fields require the default unsmoothed Li formulation");
        }
        if constexpr (std::is_same_v<T, GratingLayer>) {
            ops.normal = 0;
            materials = {&layer.materialRidge, &layer.materialGroove};
        } else if constexpr (std::is_same_v<T, PatternedLayer2D>) {
            if (layer.regions.empty()) return;
            bool x = true, y = true;
            materials.push_back(&layer.background);
            for (const auto& region : layer.regions) {
                const bool aligned = region.shape == PatternRegionShape::Rectangle &&
                    std::abs(std::remainder(region.angleDeg, Real{180})) < 1e-12;
                x = x && aligned && 2*region.halfwidthYUm >= layer.periodYUm;
                y = y && aligned && 2*region.halfwidthXUm >= layer.periodXUm;
                materials.push_back(&region.material);
            }
            if (!x && !y) throw std::invalid_argument(
                "Continuous fields require x/y lamellar rectangles; use Fourier for 2D or rotated boundaries");
            ops.normal = x ? 0 : 1;
        } else if constexpr (std::is_same_v<T, PeriodicLayer2D>) {
            if (layer.sampleCountY == 1) ops.normal = 0;
            else if (layer.sampleCountX == 1) ops.normal = 1;
            else throw std::invalid_argument("Continuous fields require a one-dimensional material grid");
            for (const auto& material : layer.cells) materials.push_back(&material);
        } else if constexpr (std::is_same_v<T, PrecomputedPeriodicLayer2DPtr>) {
            throw std::invalid_argument("Continuous fields require material geometry, not opaque Fourier blocks");
        }
    }, spec);
    if (ops.normal < 0) return;
    const int q = ops.normal;
    for (const auto* material : materials) {
        const auto [eps, mu] = material->tensors(wavelength);
        if (std::abs(eps(q,q)) == 0 || std::abs(mu(q,q)) == 0)
            throw std::invalid_argument("Continuous fields require nonzero normal epsilon and mu");
        ops.normalMaterials.emplace(material, std::pair{eps, mu});
    }
    // Li's inverse rule, not the direct convolution [epsilon][E].
    ops.normalEps = tensors.liEpsQ[q];
    ops.normalMu = tensors.liMuQ[q];
    if (ops.normalEps[q].empty() || ops.normalMu[q].empty())
        throw std::invalid_argument("Continuous fields require Li-factorized material operators");
    ops.geometry = &spec;
}

struct FieldHarmonicState {
    Matrix Ex, Ey, Ez, Hx, Hy, Hz;
    std::array<std::vector<Matrix>, 4> strips{};

    std::array<const Matrix*, 6> components() const {
        return {&Ex, &Ey, &Ez, &Hx, &Hy, &Hz};
    }
};

// The strip coefficients and the local constitutive row belong to the same cell.
struct LocalField {
    std::array<const Matrix*, 6> fields;
    const Tensor3* epsilon{};
    const Tensor3* mu{};
    int normal{-1};

    void recover(std::array<Complex, 6>& values) const {
        if (!epsilon) return;
        if (normal < 0) {
            values[0] /= (*epsilon)(0,0);
            values[1] /= (*epsilon)(1,1);
            values[3] /= (*mu)(0,0);
            values[4] /= (*mu)(1,1);
            return;
        }
        // D_n and B_n are continuous. Both tangential couplings enter E_n and H_n.
        const int tangent = 1 - normal;
        const auto invert = [&](Complex* field, const Tensor3& tensor) {
            field[normal] = (field[normal] - tensor(normal,tangent)*field[tangent]
                             - tensor(normal,2)*field[2]) / tensor(normal,normal);
        };
        invert(values.data(), *epsilon);
        invert(values.data()+3, *mu);
    }
};

LocalField localFieldAt(const FieldHarmonicState& state, const FieldLayerOperators& ops, Real x, Real y) {
    LocalField local{state.components()};
    if (!ops.grid) {
        if (ops.normal < 0) return local;
        const auto& tensors = ops.normalMaterials.at(materialAt(*ops.geometry, x, y));
        return {local.fields, &tensors.first, &tensors.second, ops.normal};
    }
    const auto& grid = *ops.grid;
    const auto ix = gridInterval(grid.x, x / ops.periodX - grid.originFraction.x);
    const auto iy = gridInterval(grid.y, y / ops.periodY - grid.originFraction.y);
    const auto cell = iy * (grid.x.size() - 1) + ix;
    local.epsilon = &grid.epsilon[cell];
    local.mu = &grid.mu[cell];
    local.normal = ops.normal;
    if (ops.normal >= 0) return local;

    if (ops.tensorOuter >= 0) {
        const int outer = ops.tensorOuter;
        local.normal = 1 - outer;
        const auto strip = outer == 0 ? ix : iy;
        for (int magnetic = 0; magnetic < 2; ++magnetic) {
            const auto index = ops.stripIndices[2*magnetic][strip];
            local.fields[3*magnetic+outer] = &state.strips[2*magnetic][index];
            local.fields[3*magnetic+local.normal] = &state.strips[2*magnetic+1][index];
        }
        return local;
    }
    local.fields[0] = &state.strips[0][ops.stripIndices[0][iy]];
    local.fields[1] = &state.strips[1][ops.stripIndices[1][ix]];
    local.fields[3] = &state.strips[2][ops.stripIndices[2][iy]];
    local.fields[4] = &state.strips[3][ops.stripIndices[3][ix]];
    return local;
}

struct FieldComponentMask {
    bool ex{};
    bool ey{};
    bool ez{};
    bool hx{};
    bool hy{};
    bool hz{};

    struct Selection {
        std::array<std::size_t, 6> indices{};
        std::size_t count{};
    };

    Selection selected() const {
        const std::array active{ex, ey, ez, hx, hy, hz};
        Selection out;
        for (std::size_t i = 0; i < active.size(); ++i)
            if (active[i]) out.indices[out.count++] = i;
        return out;
    }
};

constexpr FieldComponentMask::Selection allFields{{0,1,2,3,4,5},6};

enum class LocatedRegion {
    Superstrate,
    Layer,
    Substrate,
};

struct LocatedGlobalDepth {
    LocatedRegion region{LocatedRegion::Layer};
    int layerIndex{};
    Real zLocalUm{};
};

struct LocalFieldPoint {
    int layerIndex{};
    Real zUm{};
};

struct ComputedDepthState {
    LocatedGlobalDepth depth;
    FieldHarmonicState fields;
};

struct SpatialPhaseCache {
    std::size_t harmonicCount{};
    std::vector<std::size_t> uGroup;
    Matrix fourierBasis;
    std::vector<Complex> uPhase;
    std::vector<Complex> vPhase;
    bool vVaries{};

    [[nodiscard]] Complex phase(std::size_t iu, std::size_t iv, std::size_t h) const {
        const std::size_t vIndex = vVaries ? iv : std::size_t{0};
        return uPhase[iu * harmonicCount + h] *
               vPhase[vIndex * harmonicCount + h];
    }
};

bool inverseMatchesBlock(const Matrix& inverseBlock, const Matrix& block) {
    return !inverseBlock.empty() &&
           inverseBlock.rows() == block.rows() &&
           inverseBlock.cols() == block.cols();
}

Matrix longitudinalInverse(const Matrix& block, const Matrix& factorizedBlock,
                           const Matrix& cachedInverse) {
    // Scalar recovery uses the direct zz block. Reuse the Li inverse only
    // when that block is identical, not merely when its dimensions match.
    if (inverseMatchesBlock(cachedInverse, block) &&
        (&block == &factorizedBlock ||
         (block.rows() == factorizedBlock.rows() &&
          block.cols() == factorizedBlock.cols() &&
          block.data() == factorizedBlock.data()))) {
        return cachedInverse;
    }
    return inverse(block);
}

FieldLayerOperators fieldLayerOperatorsFromTensors(const TensorFourierMatrices& tensors) {
    const bool directIsotropic = tensors.metadata.scalarEpsilonBlocks &&
        tensors.metadata.commonScalarMuIdentity &&
        tensors.metadata.factorizationComplete;
    const auto longitudinal = [&](const auto& direct, const auto& li, const Matrix& inverse) {
        const auto block = [&](int c) -> const Matrix& {
            return directIsotropic || li[2][c].empty() ? direct[2][c] : li[2][c];
        };
        const auto nonzero = [](const Matrix& m) { return detail::isZeroMatrix(m) ? Matrix{} : m; };
        return FieldLayerOperators::Longitudinal{nonzero(block(0)), nonzero(block(1)),
            longitudinalInverse(block(2), li[2][2], inverse)};
    };
    return {longitudinal(tensors.eps, tensors.liEpsQ, tensors.liEpsQZzInverse),
            longitudinal(tensors.mu, tensors.liMuQ, tensors.liMuQZzInverse)};
}

FieldLayerOperators buildFieldLayerOperators(const LayerSpec& spec,
                                                const HarmonicBasis& basis,
                                                Real wavelengthUm,
                                                const TensorFourierMatrices* cachedTensors,
                                                FieldReconstruction reconstruction = FieldReconstruction::Fourier) {
    const auto* uniform = std::get_if<UniformLayer>(&spec);
    if (uniform && !cachedTensors && reconstruction == FieldReconstruction::Fourier) {
        if (basis.orders.empty()) throw std::invalid_argument("uniform field requires at least one harmonic");
        const auto [eps, mu] = uniform->material.tensors(wavelengthUm);
        const auto row = [](const Tensor3& t, std::string_view name) {
            FieldLayerOperators::Longitudinal result;
            result.zx = t(2,0);
            result.zy = t(2,1);
            result.invZz = detail::uniformZzInverse(t, name);
            return result;
        };
        return {row(eps, "epsilon"), row(mu, "mu")};
    }
    if (const auto* conductor = std::get_if<ConductorLayer>(&spec)) {
        const auto& layer = *conductor;
        if (layer.apertures.size() == 1 && layer.apertures[0].widthsUm.x > layer.periodXUm &&
            layer.apertures[0].widthsUm.y > layer.periodYUm) {
            return buildFieldLayerOperators(UniformLayer{layer.apertures[0].material, layer.thicknessUm},
                                            basis, wavelengthUm, nullptr);
        }
        return {};
    }
    const auto computed = cachedTensors ? TensorFourierMatrices{} : tensorMatricesForLayer(spec, basis, wavelengthUm);
    const auto& tensors = cachedTensors ? *cachedTensors : computed;
    auto ops = fieldLayerOperatorsFromTensors(tensors);
    if (reconstruction == FieldReconstruction::Continuous)
        prepareContinuousField(ops, spec, tensors, wavelengthUm, basis);
    return ops;
}

FieldComponentMask requestedFieldComponents(
    const std::vector<FieldComponent>& components) {
    FieldComponentMask mask;
    for (const FieldComponent component : components) {
        mask.ex = mask.ex || component == FieldComponent::Ex || component == FieldComponent::E;
        mask.ey = mask.ey || component == FieldComponent::Ey || component == FieldComponent::E;
        mask.ez = mask.ez || component == FieldComponent::Ez || component == FieldComponent::E;
        mask.hx = mask.hx || component == FieldComponent::Hx || component == FieldComponent::H;
        mask.hy = mask.hy || component == FieldComponent::Hy || component == FieldComponent::H;
        mask.hz = mask.hz || component == FieldComponent::Hz || component == FieldComponent::H;
    }
    return mask;
}

void prepareHarmonicRecovery(FieldHarmonicState& out, const FieldLayerOperators& ops,
                             std::size_t harmonicCount) {
    const auto columns=out.Ex.cols();
    if (ops.tensorOuter>=0) {
        // Undo the outer transform in inner-axis Fourier space first. The
        // final pointwise inversion of D_inner/B_inner happens after synthesis.
        const int outer = ops.tensorOuter, inner = 1-outer, low = ops.stripFirstOrder[inner];
        const std::array<std::array<Matrix*,3>,2> fields{{
            {&out.Ex,&out.Ey,&out.Ez}, {&out.Hx,&out.Hy,&out.Hz}}};
        for (int magnetic = 0; magnetic < 2; ++magnetic) {
            const auto& row = magnetic ? ops.normalMu : ops.normalEps;
            const auto count = ops.orders.size();
            Matrix flux(count,columns);
            for (int c = 0; c < 3; ++c)
                if (!detail::isZeroMatrix(row[c])) multiplyAccumulate(flux,row[c],*fields[magnetic][c]);
            if (!ops.retainedToEnvelope.empty()) for (auto* field : fields[magnetic]) {
                Matrix lifted(count,columns);
                for (std::size_t h = 0; h < harmonicCount; ++h)
                    for (std::size_t col=0;col<columns;++col)
                        lifted(ops.retainedToEnvelope[h],col) = (*field)(h,col);
                *field = std::move(lifted);
            }
            auto input = fields[magnetic];
            input[outer] = &flux;
            for (const auto& strip : ops.tensorStrips[magnetic]) {
                std::array<Matrix,2> result{Matrix(count,columns),Matrix(count,columns)};
                const std::array<const std::array<Matrix,3>*,2> rows{&strip.outerField,&strip.innerFlux};
                for (int output = 0; output < 2; ++output) for (int component = 0; component < 3; ++component) {
                    const auto& block = (*rows[output])[component];
                    if (block.empty()) continue;
                    for (const auto& group : ops.groups[inner]) {
                        for (const auto r : group) for (const auto c : group) {
                            const auto i = (inner == 0 ? ops.orders[r].m : ops.orders[r].n)-low;
                            const auto j = (inner == 0 ? ops.orders[c].m : ops.orders[c].n)-low;
                            for (std::size_t col=0;col<columns;++col)
                                result[output](r,col) += block(i,j)*(*input[component])(c,col);
                        }
                    }
                }
                out.strips[2*magnetic].push_back(std::move(result[0]));
                out.strips[2*magnetic+1].push_back(std::move(result[1]));
            }
        }
    } else if (ops.grid && ops.normal<0) {
        const std::array<const Matrix*, 4> input{&out.Ex, &out.Ey, &out.Hx, &out.Hy};
        for (int component = 0; component < 4; ++component) {
            const int axis = component % 2;
            const int low = ops.stripFirstOrder[axis];
            for (const auto& op : ops.strips[component]) {
                Matrix coefficients(harmonicCount, columns);
                for (const auto& group : ops.groups[axis]) {
                    for (const auto r : group) for (const auto c : group) {
                        const auto j = (axis == 0 ? ops.orders[c].m : ops.orders[c].n) - low;
                        for (std::size_t col=0;col<columns;++col)
                            coefficients(r, col) += op(r, j) * (*input[component])(c, col);
                    }
                }
                out.strips[component].push_back(std::move(coefficients));
            }
        }
    } else if (ops.normal>=0) {
        const std::array<Matrix*,3> electric{&out.Ex,&out.Ey,&out.Ez};
        const std::array<Matrix*,3> magnetic{&out.Hx,&out.Hy,&out.Hz};
        Matrix d(harmonicCount,columns), b(harmonicCount,columns);
        for (int c=0; c<3; ++c) {
            if (!detail::isZeroMatrix(ops.normalEps[c])) multiplyAccumulate(d,ops.normalEps[c],*electric[c]);
            if (!detail::isZeroMatrix(ops.normalMu[c])) multiplyAccumulate(b,ops.normalMu[c],*magnetic[c]);
        }
        *electric[ops.normal]=std::move(d);
        *magnetic[ops.normal]=std::move(b);
    }
}

FieldHarmonicState harmonicFieldComponents(const Matrix& state,
                                             const FieldLayerOperators& ops,
                                             const std::vector<Complex>& kx,
                                             const std::vector<Complex>& ky,
                                             std::size_t harmonicCount,
                                             const FieldComponentMask& mask) {
    const auto columns=state.cols();
    FieldHarmonicState out{
        state.block(0, 0, harmonicCount, columns),
        state.block(harmonicCount, 0, harmonicCount, columns),
        Matrix{},
        state.block(2 * harmonicCount, 0, harmonicCount, columns),
        state.block(3 * harmonicCount, 0, harmonicCount, columns),
        Matrix{},
    };

    if (mask.ez || ops.normal>=0 || ops.tensorOuter>=0) {
        Matrix rhs(harmonicCount, columns);
        for (std::size_t h = 0; h < harmonicCount; ++h) for (std::size_t col=0;col<columns;++col) {
            rhs(h, col) = ky[h] * out.Hx(h, col) - kx[h] * out.Hy(h, col);
        }
        out.Ez = ops.electric.recover(std::move(rhs), out.Ex, out.Ey);
    }
    if (mask.hz || ops.normal>=0 || ops.tensorOuter>=0) {
        Matrix rhs(harmonicCount, columns);
        for (std::size_t h = 0; h < harmonicCount; ++h) for (std::size_t col=0;col<columns;++col) {
            rhs(h, col) = kx[h] * out.Ey(h, col) - ky[h] * out.Ex(h, col);
        }
        out.Hz = ops.magnetic.recover(std::move(rhs), out.Hx, out.Hy);
    }
    prepareHarmonicRecovery(out, ops, harmonicCount);
    return out;
}

Complex isotropicScalar(const Tensor3& tensor, const char* name, Real tol = 1e-12) {
    const Complex value = tensor(0, 0);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            const Complex expected = (r == c) ? value : Complex{};
            if (std::abs(tensor(r, c) - expected) > tol) {
                throw std::runtime_error(
                    std::string("physical incident field normalization requires isotropic ") +
                    name);
            }
        }
    }
    return value;
}

std::size_t incidentHarmonic(const PreparedStack& stack, HarmonicIndex order) {
    const auto found = std::find_if(stack.basis.orders.begin(), stack.basis.orders.end(),
        [&](HarmonicIndex h) { return h.m == order.m && h.n == order.n; });
    if (found == stack.basis.orders.end())
        throw std::invalid_argument("incident order is not in the retained harmonic basis");
    return static_cast<std::size_t>(found - stack.basis.orders.begin());
}

Matrix physicalIncidentAmplitudes(const PreparedStack& stack,
                                 const Material& material, Real wavelengthUm,
                                 const PlaneWaveExcitation& excitation) {
    requireFinite(excitation.sAmplitude, "incident s amplitude");
    requireFinite(excitation.pAmplitude, "incident p amplitude");
    const auto h = incidentHarmonic(stack, excitation.order), n = stack.basis.size();
    const auto [e, m] = material.tensors(wavelengthUm);
    const Complex eps = isotropicScalar(e, "incident epsilon");
    const Complex mu = isotropicScalar(m, "incident permeability");
    if (eps.imag() != 0 || mu.imag() != 0 || eps.real() <= 0 || mu.real() <= 0)
        throw std::invalid_argument("plane-wave incidence requires a positive lossless isotropic port");
    const auto& modes = excitation.fromBottom ? stack.media.back() : stack.media.front();
    const auto offset = excitation.fromBottom ? 2*n : 0;
    const Complex kz = modes.gamma[offset+h];
    if (std::abs(kz.imag()) > 1e-12 || std::abs(kz.real()) <= 1e-12)
        throw std::invalid_argument("incident order must be propagating");
    Matrix incident(2*n, 1);
    const std::array<Complex,2> amplitudes{excitation.sAmplitude, excitation.pAmplitude};
    for (int p=0; p<2; ++p) {
        const auto target = physicalPlaneWaveTangentialState(stack.Kx[h], stack.Ky[h], kz, eps, mu, p==0);
        incident(p*n+h,0) = amplitudes[p]*physicalChannelScale(modes,n,h,offset+p*n+h,target);
    }
    return incident;
}

struct IncidentPorts {
    Matrix top, bottom;
};

IncidentPorts physicalIncidentPorts(const PreparedStack& stack, const SolverState& state,
                                   const PlaneWaveExcitation& excitation) {
    auto incident = physicalIncidentAmplitudes(stack,
        excitation.fromBottom ? state.substrate : state.superstrate, state.wavelengthUm, excitation);
    IncidentPorts ports{Matrix(2*stack.basis.size(),1),Matrix(2*stack.basis.size(),1)};
    (excitation.fromBottom ? ports.bottom : ports.top) = std::move(incident);
    return ports;
}

Real interpolateAxis(Real minValue, Real maxValue, int count, int index) {
    if (count <= 1) {
        return minValue;
    }
    const Real t = static_cast<Real>(index) / static_cast<Real>(count - 1);
    return minValue + (maxValue - minValue) * t;
}

Real totalStackThickness(const std::vector<Real>& thicknesses) {
    Real total = 0.0;
    for (Real thickness : thicknesses) {
        total += thickness;
    }
    return total;
}

FieldPlane automaticFieldPlane(const StackGeometry& geometry, Real phiDeg) {
    bool hasXOrder = false;
    bool hasYOrder = false;
    for (const HarmonicIndex order : geometry.basis.orders) {
        hasXOrder = hasXOrder || order.m != 0;
        hasYOrder = hasYOrder || order.n != 0;
    }
    if (!hasXOrder && hasYOrder) {
        return FieldPlane::YZ;
    }
    if (hasXOrder && hasYOrder) {
        const Real phiRad = phiDeg * pi / Real{180.0};
        return std::abs(std::sin(phiRad)) > std::abs(std::cos(phiRad))
            ? FieldPlane::YZ
            : FieldPlane::XZ;
    }
    return FieldPlane::XZ;
}

int automaticFieldPointCount(Real span,
                             Real maximumSpan,
                             int targetPoints,
                             int minimumVariablePoints) {
    if (span == 0.0 || maximumSpan == 0.0) {
        return 1;
    }
    const int scaled = static_cast<int>(std::lround(
        Real{1} + static_cast<Real>(targetPoints - 1) * span / maximumSpan));
    return std::max(minimumVariablePoints, scaled);
}

int maximumHarmonicOrder(const HarmonicBasis& basis, bool alongY) {
    int maximum = 0;
    for (const HarmonicIndex order : basis.orders) {
        maximum = std::max(maximum, std::abs(alongY ? order.n : order.m));
    }
    return maximum;
}

LocatedGlobalDepth locateGlobalDepth(const std::vector<Real>& thicknesses, Real zUm) {
    requireFinite(zUm, "field z coordinate");
    if (thicknesses.empty()) {
        return zUm <= 0.0
            ? LocatedGlobalDepth{LocatedRegion::Superstrate, -1, zUm}
            : LocatedGlobalDepth{LocatedRegion::Substrate, 0, zUm};
    }
    if (zUm < 0.0) {
        return {LocatedRegion::Superstrate, -1, zUm};
    }
    const Real total = totalStackThickness(thicknesses);
    if (zUm > total) {
        return {LocatedRegion::Substrate, static_cast<int>(thicknesses.size()), zUm - total};
    }
    const LocatedDepth depth = locateDepthInFiniteStack(thicknesses, zUm);
    return {LocatedRegion::Layer, depth.layerIndex, depth.zLocalUm};
}

Matrix modalStateCoefficients(const LayerModes& modes,
                              const Matrix& modalAmplitudes) {
    const std::size_t harmonicCount = layerHarmonicCount(modes);
    const std::size_t stateSize = 4 * harmonicCount;
    if (modalAmplitudes.rows() != stateSize || !modalAmplitudes.cols()) {
        throw std::invalid_argument(
            "modal field amplitudes must have one row per mode and nonempty columns");
    }
    if (!hasCompactUniformModes(modes)) {
        return modes.W * modalAmplitudes;
    }

    Matrix state(stateSize, modalAmplitudes.cols());
    for (std::size_t harmonic = 0; harmonic < harmonicCount; ++harmonic) {
        const auto& block = modes.uniformBlocks[harmonic].values;
        for (std::size_t component = 0; component < 4; ++component) {
            for (std::size_t col=0;col<modalAmplitudes.cols();++col) {
                Complex value{};
                for (std::size_t localColumn = 0; localColumn < 4; ++localColumn) {
                    value += block[component * 4 + localColumn] *
                             modalAmplitudes(localColumn * harmonicCount + harmonic, col);
                }
                state(component * harmonicCount + harmonic, col) = value;
            }
        }
    }
    return state;
}

Matrix fieldStateCoefficients(const PreparedStack& stack,
                                const StackAmplitudes& amplitudes,
                                const std::vector<Real>& thicknesses,
                                const LocalFieldPoint& point,
                                Real wavelengthUm) {
    if (point.layerIndex < 0 ||
        point.layerIndex >= static_cast<int>(stack.media.size()) - 2) {
        throw std::out_of_range("field sample layer_index is outside the finite layer stack");
    }
    const auto layerIndex = static_cast<std::size_t>(point.layerIndex);
    const Real thickness = thicknesses[layerIndex];
    if (point.zUm < -1e-12 || point.zUm > thickness + 1e-12) {
        throw std::out_of_range("field sample z_um is outside the requested finite layer");
    }

    const LayerModes& modes = stack.media[layerIndex + 1];
    const std::size_t harmonicCount = static_cast<std::size_t>(stack.totalHarmonics);
    const std::size_t modeCount = 2 * harmonicCount;
    Matrix modalAmplitudes(4 * harmonicCount, 1);
    const Real k0z = twoPi * point.zUm / wavelengthUm;
    const Real k0Up = twoPi * (thickness - point.zUm) / wavelengthUm;
    for (std::size_t mode = 0; mode < modeCount; ++mode) {
        const Complex downPhase = boundedExp(iu * modes.gamma[mode] * k0z);
        const Complex downAmp = amplitudes.layerDownTop[layerIndex](mode, 0) * downPhase;
        const std::size_t upCol = modeCount + mode;
        // Up-mode gamma is stored with the backward sign, so convert it to the
        // bottom-to-point propagation factor.
        const Complex upPhase = boundedExp(iu * (-modes.gamma[upCol]) * k0Up);
        const Complex upAmp = amplitudes.layerUpBottom[layerIndex](mode, 0) * upPhase;
        modalAmplitudes(mode, 0) = downAmp;
        modalAmplitudes(upCol, 0) = upAmp;
    }
    return modalStateCoefficients(modes, modalAmplitudes);
}

Matrix halfspaceStateCoefficients(const LayerModes& modes,
                                    const Matrix& downAmplitudes,
                                    const Matrix& upAmplitudes,
                                    Real zUm,
                                    Real wavelengthUm) {
    const std::size_t harmonicCount = layerHarmonicCount(modes);
    const std::size_t modeCount = 2 * harmonicCount;
    Matrix modalAmplitudes(4 * harmonicCount, 1);
    const Real k0z = twoPi * zUm / wavelengthUm;

    for (std::size_t mode = 0; mode < modeCount; ++mode) {
        const Complex downPhase = boundedExp(iu * modes.gamma[mode] * k0z);
        const Complex downAmp = downAmplitudes.empty()
            ? Complex{}
            : downAmplitudes(mode, 0) * downPhase;
        const std::size_t upCol = modeCount + mode;
        const Complex upPhase = boundedExp(iu * modes.gamma[upCol] * k0z);
        const Complex upAmp = upAmplitudes.empty()
            ? Complex{}
            : upAmplitudes(mode, 0) * upPhase;
        modalAmplitudes(mode, 0) = downAmp;
        modalAmplitudes(upCol, 0) = upAmp;
    }
    return modalStateCoefficients(modes, modalAmplitudes);
}

Matrix globalFieldStateCoefficients(const PreparedStack& stack,
                                       const StackAmplitudes& amplitudes,
                                       const std::vector<Real>& thicknesses,
                                       const Matrix& incident,
                                       const Matrix& bottomIncident,
                                       const LocatedGlobalDepth& depth,
                                       Real wavelengthUm) {
    if (depth.region == LocatedRegion::Superstrate) {
        return halfspaceStateCoefficients(
            stack.media.front(), incident, amplitudes.reflected, depth.zLocalUm, wavelengthUm);
    }
    if (depth.region == LocatedRegion::Substrate) {
        return halfspaceStateCoefficients(
            stack.media.back(),
            amplitudes.transmitted,
            bottomIncident,
            depth.zLocalUm,
            wavelengthUm);
    }
    const LocalFieldPoint point{depth.layerIndex, depth.zLocalUm};
    return fieldStateCoefficients(stack, amplitudes, thicknesses, point, wavelengthUm);
}

void fillSpatialPhaseRow(std::vector<Complex>& phases,
                            std::size_t row,
                            const std::vector<Complex>& wavevectors,
                            Real coordinateUm,
                            Real phaseScale) {
    Complex* dst = phases.data() + row * wavevectors.size();
    for (std::size_t h = 0; h < wavevectors.size(); ++h) {
        dst[h] = std::exp(iu * wavevectors[h] * coordinateUm * phaseScale);
    }
}

SpatialPhaseCache buildSpatialPhaseCache(const FieldPlaneRequest& request,
                                            const std::vector<Complex>& kx,
                                            const std::vector<Complex>& ky,
                                            Real wavelengthUm, bool fourier) {
    SpatialPhaseCache cache;
    cache.harmonicCount = kx.size();
    const Real phaseScale = twoPi / wavelengthUm;
    const auto uPoints = static_cast<std::size_t>(request.uPoints);
    const auto vPoints = static_cast<std::size_t>(request.vPoints);
    cache.vVaries = request.plane == FieldPlane::XY;
    const auto& uWavevectors = request.plane == FieldPlane::YZ ? ky : kx;
    const auto& vWavevectors = request.plane == FieldPlane::YZ ? kx : ky;
    if (fourier && uPoints > 1) {
        // Equal ku share a basis row, including for nonrectangular truncations.
        std::map<std::pair<Real,Real>,std::size_t> groups;
        cache.uGroup.reserve(uWavevectors.size());
        for (const auto k : uWavevectors)
            cache.uGroup.push_back(groups.try_emplace(std::pair{k.real(),k.imag()}, groups.size()).first->second);
        cache.fourierBasis = Matrix(groups.size(), uPoints);
        for (const auto& [frequency, group] : groups) {
            const Complex k{frequency.first, frequency.second};
            for (std::size_t u = 0; u < uPoints; ++u) {
                const Real coordinate = interpolateAxis(request.uMinUm,request.uMaxUm,request.uPoints,static_cast<int>(u));
                cache.fourierBasis(group,u) = std::exp(iu * k * coordinate * phaseScale);
            }
        }
    } else {
        cache.uPhase.resize(checkedProduct(uPoints, cache.harmonicCount, "field u phases"));
        for (std::size_t u = 0; u < uPoints; ++u) {
            const Real coordinate = interpolateAxis(request.uMinUm,request.uMaxUm,request.uPoints,static_cast<int>(u));
            fillSpatialPhaseRow(cache.uPhase, u, uWavevectors, coordinate, phaseScale);
        }
    }
    const std::size_t vCount = cache.vVaries ? vPoints : 1;
    cache.vPhase.resize(checkedProduct(vCount, cache.harmonicCount, "field v phases"));
    for (std::size_t i = 0; i < vCount; ++i) {
        const Real coordinate = cache.vVaries
            ? interpolateAxis(request.vMinUm, request.vMaxUm, request.vPoints, static_cast<int>(i))
            : request.fixedUm;
        fillSpatialPhaseRow(cache.vPhase, i, vWavevectors, coordinate, phaseScale);
    }
    return cache;
}

template<class Phase,class Consume>
void visitFieldPhases(std::size_t count,Phase&& phaseAt,const FieldLayerOperators& ops,
    Real x,Real y,Consume&& add) {
    if (!ops.retainedToEnvelope.empty()) {
        // Generate envelope phases from one retained Bloch phase. Integer-order
        // increments have unit magnitude, including for complex Bloch waves.
        const Real u = std::remainder(x/ops.periodX,Real{1}), v = std::remainder(y/ops.periodY,Real{1});
        const Complex dx = std::exp(iu*twoPi*u), dy = std::exp(iu*twoPi*v);
        Complex row = phaseAt(0)*std::exp(iu*twoPi*((ops.stripFirstOrder[0]-ops.phaseSeed.m)*u+
                                                  (ops.stripFirstOrder[1]-ops.phaseSeed.n)*v));
        for (std::size_t h = 0; h < ops.orders.size();) {
            Complex phase = row;
            for (std::size_t c = 0; c < ops.envelopeWidth; ++c,++h) {
                add(h,phase); phase *= dx;
            }
            row *= dy;
        }
    } else {
        for (std::size_t h = 0; h < count; ++h) add(h,phaseAt(h));
    }
}

template<class Phase>
FieldValue synthesizeFieldValue(const FieldHarmonicState& state, std::size_t count, Phase&& phaseAt,
    const FieldComponentMask::Selection& selected, const FieldLayerOperators& ops, Real x, Real y) {
    const auto local = localFieldAt(state, ops, x, y);
    const auto& fields = local.fields;
    std::array<Complex,6> values{};
    visitFieldPhases(count,phaseAt,ops,x,y,[&](std::size_t h, Complex phase) {
        for (std::size_t j = 0; j < selected.count; ++j) {
            const auto i = selected.indices[j];
            values[i] += fields[i]->data()[h] * phase;
        }
    });
    local.recover(values);
    return {values[0],values[1],values[2],values[3],values[4],values[5]};
}

template<class Phase>
Matrix synthesizeFieldResponse(const FieldHarmonicState& state,std::size_t count,Phase&& phaseAt,
    const FieldLayerOperators& ops,Real x,Real y) {
    const auto local = localFieldAt(state, ops, x, y);
    const auto& fields = local.fields;
    Matrix phases(1,fields[0]->rows());
    visitFieldPhases(count,phaseAt,ops,x,y,[&](std::size_t h,Complex phase) {phases(0,h)=phase;});
    Matrix response(6,fields[0]->cols());
    for (std::size_t component=0;component<fields.size();++component)
        response.setBlock(component,0,phases*(*fields[component]));
    for (std::size_t col=0;col<response.cols();++col) {
        std::array<Complex,6> components{response(0,col),response(1,col),response(2,col),
                                         response(3,col),response(4,col),response(5,col)};
        local.recover(components);
        for (std::size_t component=0;component<components.size();++component) response(component,col)=components[component];
    }
    return response;
}

FieldValue accumulateFieldValueAt(const FieldHarmonicState& state, const SpatialPhaseCache& phases,
    std::size_t xIndex, std::size_t yIndex, const FieldComponentMask::Selection& selected,
    const FieldLayerOperators& ops, Real x, Real y) {
    return synthesizeFieldValue(state,phases.harmonicCount,
        [&](std::size_t h) { return phases.phase(xIndex,yIndex,h); },selected,ops,x,y);
}

// Reuse separable phases in arbitrary point lists when coordinates repeat.
// Unstructured clouds retain direct synthesis; cap tables at 8 MiB per call.
struct PointPhaseCache {
    SpatialPhaseCache phases;
    std::vector<std::size_t> xIndex,yIndex;

    PointPhaseCache(const std::vector<Vec3>& points,const PreparedStack& stack,Real wavelength) {
        if (points.size()<16) return;
        std::map<Real,std::size_t> xs,ys;
        for (const auto& point:points) {
            requireFinite(point.x,"field x");requireFinite(point.y,"field y");
            xs.try_emplace(point.x,xs.size());ys.try_emplace(point.y,ys.size());
        }
        const auto count=xs.size()+ys.size(),n=stack.basis.size();
        if (count>=points.size() || n==0 || count>(8*1024*1024/sizeof(Complex))/n) return;
        phases.harmonicCount=n;phases.vVaries=true;
        phases.uPhase.resize(xs.size()*n);phases.vPhase.resize(ys.size()*n);
        for (const auto& [x,index]:xs) fillSpatialPhaseRow(phases.uPhase,index,stack.Kx.values(),x,twoPi/wavelength);
        for (const auto& [y,index]:ys) fillSpatialPhaseRow(phases.vPhase,index,stack.Ky.values(),y,twoPi/wavelength);
        const auto unsafe=[](Complex value) {return !isFinite(value) || value==Complex{};};
        if (std::any_of(phases.uPhase.begin(),phases.uPhase.end(),unsafe) ||
            std::any_of(phases.vPhase.begin(),phases.vPhase.end(),unsafe)) {
            phases={};return; // Complex-Bloch growth may cancel between x and y.
        }
        xIndex.reserve(points.size());yIndex.reserve(points.size());
        for (const auto& point:points) {
            xIndex.push_back(xs.at(point.x));yIndex.push_back(ys.at(point.y));
        }
    }
    bool active() const { return phases.harmonicCount!=0; }
};

void validateFieldPlaneRequest(const FieldPlaneRequest& request) {
    if (!request.samplePoints.empty()) {
        if (request.uPoints!=1 || request.vPoints!=static_cast<int>(request.samplePoints.size()) || request.plane!=FieldPlane::XZ)
            throw std::invalid_argument("arbitrary field points require the internal one-point-per-row layout");
        for (const auto& p : request.samplePoints) {
            requireFinite(p.x,"sample x"); requireFinite(p.y,"sample y"); requireFinite(p.z,"sample z");
        }
    }
    if (request.uPoints <= 0 || request.vPoints <= 0) {
        throw std::invalid_argument("field plane point counts must be positive");
    }
    requireFinite(request.uMinUm, "field plane u_min_um");
    requireFinite(request.uMaxUm, "field plane u_max_um");
    requireFinite(request.vMinUm, "field plane v_min_um");
    requireFinite(request.vMaxUm, "field plane v_max_um");
    requireFinite(request.fixedUm, "field plane fixed_um");
    if (request.components.empty()) {
        throw std::invalid_argument("field plane component list must not be empty");
    }
    if (request.workers < 0) {
        throw std::invalid_argument("field plane workers must be non-negative");
    }
}

std::vector<FieldLayerOperators> buildFieldLayerOperators(
    const std::vector<LayerSpec>& layers,
    const HarmonicBasis& basis,
    Real wavelengthUm,
    const PeriodicTensorCache* periodicCache,
    FieldReconstruction reconstruction) {
    std::vector<FieldLayerOperators> fieldLayers;
    fieldLayers.reserve(layers.size());
    if (periodicCache != nullptr && periodicCache->size() != layers.size()) {
        throw std::invalid_argument("field periodic tensor cache must match layer count");
    }
    for (std::size_t layerIndex = 0; layerIndex < layers.size(); ++layerIndex) {
        const TensorFourierMatrices* cachedTensors = periodicCache == nullptr
            ? nullptr
            : periodicCache->at(layerIndex).get();
        fieldLayers.push_back(buildFieldLayerOperators(
            layers[layerIndex],
            basis,
            wavelengthUm,
            cachedTensors, reconstruction));
    }
    return fieldLayers;
}

const FieldLayerOperators& operatorsForDepth(
    const std::vector<FieldLayerOperators>& fieldLayers,
    const LocatedGlobalDepth& depth,
    const FieldLayerOperators& superstrateOps,
    const FieldLayerOperators& substrateOps) {
    if (depth.region == LocatedRegion::Superstrate) {
        return superstrateOps;
    }
    if (depth.region == LocatedRegion::Substrate) {
        return substrateOps;
    }
    return fieldLayers[static_cast<std::size_t>(depth.layerIndex)];
}

Vec3 fieldPlanePoint(const FieldPlaneRequest& request, int iu, int iv) {
    if (!request.samplePoints.empty()) return request.samplePoints.at(iv);
    const Real u = interpolateAxis(request.uMinUm, request.uMaxUm, request.uPoints, iu);
    const Real v = interpolateAxis(request.vMinUm, request.vMaxUm, request.vPoints, iv);
    switch (request.plane) {
    case FieldPlane::XY:
        return {u, v, request.fixedUm};
    case FieldPlane::XZ:
        return {u, request.fixedUm, v};
    case FieldPlane::YZ:
        return {request.fixedUm, u, v};
    }
    throw std::invalid_argument("unsupported field plane");
}

void rejectExactRayleighCutoff(const PreparedStack& stack) {
    const auto hasCutoff = [](const LayerModes& modes) {
        return std::any_of(
            modes.gamma.begin(),
            modes.gamma.end(),
            [](Complex gamma) { return std::abs(gamma) <= Real{1e-12}; });
    };
    if (hasCutoff(stack.media.front()) || hasCutoff(stack.media.back())) {
        throw std::invalid_argument(
            "field reconstruction is undefined at an exact exterior Rayleigh cutoff; "
            "shift the wavelength or incidence angle slightly");
    }
}

}

struct FourierFieldRecoveryData {
    FieldLayerOperators ops;
    std::vector<HarmonicIndex> orders;
    Vec2 period;
};

FourierFieldRecovery::FourierFieldRecovery(const TensorFourierMatrices& tensors,
    const HarmonicBasis& basis, Vec2 period) {
    if (!tensors.fieldGrid)
        throw std::invalid_argument("Continuous recovery requires a material grid");
    validateMaterialGrid(*tensors.fieldGrid);
    if (tensors.metadata.formulation != FourierFormulation::Default || tensors.metadata.lanczosSmoothingApplied)
        throw std::invalid_argument("Continuous recovery requires unsmoothed Li operators");
    auto data=std::make_shared<FourierFieldRecoveryData>();
    data->orders=basis.orders;
    data->period=period;
    data->ops.grid=tensors.fieldGrid;
    data->ops.periodX=period.x; data->ops.periodY=period.y;
    preparePiecewiseField(data->ops,basis,tensors);
    if (data->ops.normal>=0) {
        data->ops.normalEps=tensors.liEpsQ[data->ops.normal];
        data->ops.normalMu=tensors.liMuQ[data->ops.normal];
    }
    mData=std::move(data);
}

Matrix FourierFieldRecovery::sample(const Matrix& coefficients, const std::vector<Vec2>& points,
                                    std::array<Complex,2> bloch) const {
    const auto n=mData->orders.size();
    if (coefficients.rows()!=n || coefficients.cols()!=6)
        throw std::invalid_argument("field coefficients must have shape (N,6)");
    FieldHarmonicState state{coefficients.block(0,0,n,1),coefficients.block(0,1,n,1),
        coefficients.block(0,2,n,1),coefficients.block(0,3,n,1),coefficients.block(0,4,n,1),
        coefficients.block(0,5,n,1)};
    prepareHarmonicRecovery(state,mData->ops,n);
    Matrix out(points.size(),6);
    for (std::size_t i=0;i<points.size();++i) {
        const auto p=points[i];
        requireFinite(p.x,"field x"); requireFinite(p.y,"field y");
        auto value=synthesizeFieldValue(state,n,[&](std::size_t h) {
            const auto order=mData->orders[h];
            return std::exp(iu*twoPi*((Real(order.m)+bloch[0])*p.x/mData->period.x+
                                     (Real(order.n)+bloch[1])*p.y/mData->period.y));
        },allFields,mData->ops,p.x,p.y);
        const std::array<Complex,6> components{value.Ex,value.Ey,value.Ez,value.Hx,value.Hy,value.Hz};
        for (std::size_t c=0;c<6;++c) { requireFinite(components[c],"recovered field"); out(i,c)=components[c]; }
    }
    return out;
}

const char* fieldComponentName(FieldComponent component) {
    switch (component) {
    case FieldComponent::Ex:
        return "Ex";
    case FieldComponent::Ey:
        return "Ey";
    case FieldComponent::Ez:
        return "Ez";
    case FieldComponent::E:
        return "E";
    case FieldComponent::Hx:
        return "Hx";
    case FieldComponent::Hy:
        return "Hy";
    case FieldComponent::Hz:
        return "Hz";
    case FieldComponent::H:
        return "H";
    }
    return "Unknown";
}

const char* fieldPlaneName(FieldPlane plane) {
    switch (plane) {
    case FieldPlane::XY:
        return "xy";
    case FieldPlane::XZ:
        return "xz";
    case FieldPlane::YZ:
        return "yz";
    }
    return "unknown";
}

Complex fieldComponentValue(const FieldValue& value, FieldComponent component) {
    switch (component) {
    case FieldComponent::Ex:
        return value.Ex;
    case FieldComponent::Ey:
        return value.Ey;
    case FieldComponent::Ez:
        return value.Ez;
    case FieldComponent::E:
        return {std::sqrt(std::norm(value.Ex) + std::norm(value.Ey) + std::norm(value.Ez)), 0.0};
    case FieldComponent::Hx:
        return value.Hx;
    case FieldComponent::Hy:
        return value.Hy;
    case FieldComponent::Hz:
        return value.Hz;
    case FieldComponent::H:
        return {std::sqrt(std::norm(value.Hx) + std::norm(value.Hy) + std::norm(value.Hz)), 0.0};
    }
    throw std::invalid_argument("unsupported field component");
}

FieldPlaneRequest RcwaSolver::makeFieldPlaneRequest(
    const FieldSamplingOptions& options) const {
    if (options.components.empty()) {
        throw std::invalid_argument("field component list must not be empty");
    }
    if (options.uPoints < 0 || options.vPoints < 0) {
        throw std::invalid_argument("field point counts must be non-negative");
    }
    if (options.targetPoints <= 0 || options.minimumVariablePoints <= 0) {
        throw std::invalid_argument("automatic field point-count controls must be positive");
    }
    requireFinite(options.paddingBeforeUm, "field padding before");
    requireFinite(options.paddingAfterUm, "field padding after");
    if (options.paddingBeforeUm < 0.0 || options.paddingAfterUm < 0.0) {
        throw std::invalid_argument("field padding must be non-negative");
    }
    if (options.bounds.has_value() &&
        (options.paddingBeforeUm != 0.0 || options.paddingAfterUm != 0.0)) {
        throw std::invalid_argument("field bounds and padding cannot be specified together");
    }
    const StackBuilder builder = makeStackBuilder(mState);
    const StackGeometry& geometry = builder.geometry();
    const Real periodXUm = options.periodXUm.value_or(geometry.lattice.periodXUm);
    const Real periodYUm = options.periodYUm.value_or(geometry.lattice.periodYUm);
    requirePositive(periodXUm, "field period_x");
    requirePositive(periodYUm, "field period_y");
    FieldPlaneRequest request;
    request.plane = options.plane.value_or(automaticFieldPlane(geometry, mState.phiDeg));
    request.components = options.components;
    request.workers = options.workers;
    const Real stackThicknessUm = totalStackThickness(finiteLayerThicknesses(mState.layers));
    const bool automaticBounds = !options.bounds.has_value();
    if (options.bounds.has_value()) {
        request.uMinUm = options.bounds->uMinUm;
        request.uMaxUm = options.bounds->uMaxUm;
        request.vMinUm = options.bounds->vMinUm;
        request.vMaxUm = options.bounds->vMaxUm;
    } else if (request.plane == FieldPlane::XY) {
        if (options.paddingBeforeUm != 0.0 || options.paddingAfterUm != 0.0) {
            throw std::invalid_argument("field padding applies only to XZ/YZ cross sections");
        }
        request.uMinUm = -Real{0.5} * periodXUm;
        request.uMaxUm = +Real{0.5} * periodXUm;
        request.vMinUm = -Real{0.5} * periodYUm;
        request.vMaxUm = +Real{0.5} * periodYUm;
    } else {
        const Real periodUm = request.plane == FieldPlane::XZ ? periodXUm : periodYUm;
        request.uMinUm = -Real{0.5} * periodUm;
        request.uMaxUm = +Real{0.5} * periodUm;
        if (stackThicknessUm > 0.0) {
            request.vMinUm = -options.paddingBeforeUm;
            request.vMaxUm = stackThicknessUm + options.paddingAfterUm;
        } else {
            const Real halfSpan = Real{0.5} * mState.wavelengthUm;
            request.vMinUm = -halfSpan - options.paddingBeforeUm;
            request.vMaxUm = +halfSpan + options.paddingAfterUm;
        }
    }
    request.fixedUm = options.fixedUm.value_or(
        request.plane == FieldPlane::XY ? Real{0.5} * stackThicknessUm : Real{0.0});
    const Real uSpan = std::abs(request.uMaxUm - request.uMinUm);
    const Real vSpan = std::abs(request.vMaxUm - request.vMinUm);
    const Real maxSpan = std::max(uSpan, vSpan);
    request.uPoints = options.uPoints > 0
        ? options.uPoints
        : automaticFieldPointCount(uSpan, maxSpan, options.targetPoints, options.minimumVariablePoints);
    request.vPoints = options.vPoints > 0
        ? options.vPoints
        : automaticFieldPointCount(vSpan, maxSpan, options.targetPoints, options.minimumVariablePoints);
    if (options.uPoints == 0 && uSpan == 0.0) request.uPoints = 1;
    if (options.vPoints == 0 && vSpan == 0.0) request.vPoints = 1;
    if (options.uPoints == 0 && uSpan > 0.0) {
        request.uPoints = std::max(request.uPoints,
            2 * maximumHarmonicOrder(geometry.basis, request.plane == FieldPlane::YZ) + 1);
    }
    if (options.vPoints == 0 && request.plane == FieldPlane::XY && vSpan > 0.0) {
        request.vPoints = std::max(request.vPoints,
            2 * maximumHarmonicOrder(geometry.basis, true) + 1);
    }
    if (automaticBounds && request.uPoints == 1) {
        request.uMinUm = request.uMaxUm = Real{0.5} * (request.uMinUm + request.uMaxUm);
    }
    if (automaticBounds && request.vPoints == 1) {
        request.vMinUm = request.vMaxUm = Real{0.5} * (request.vMinUm + request.vMaxUm);
    }
    validateFieldPlaneRequest(request);
    return request;
}

namespace {
Matrix synthesizeFourierRow(const FieldHarmonicState& state, const SpatialPhaseCache& phases,
                            const FieldComponentMask::Selection& selected, std::size_t row) {
    const auto fields = state.components();
    const auto* v = phases.vPhase.data() + (phases.vVaries ? row*phases.harmonicCount : 0);
    Matrix coefficients(selected.count, phases.fourierBasis.rows());
    for (std::size_t i = 0; i < selected.count; ++i) {
        const auto& data = fields[selected.indices[i]]->data();
        auto* sums = coefficients.data().data() + i*coefficients.cols();
        for (std::size_t h = 0; h < phases.harmonicCount; ++h)
            sums[phases.uGroup[h]] += data[h]*v[h];
    }
    return coefficients * phases.fourierBasis;
}

FieldGridResult sampleExcitedStack(const SolverState& s, const FieldPlaneRequest& request,
    const PreparedStack& stack, const StackAmplitudes& amplitudes,
    const Matrix& incident, const Matrix& bottomIncident, const PeriodicTensorCache* periodicCachePtr) {
    std::vector<Matrix> apertureAmplitudes(s.layers.size());
    for (std::size_t i = 0; i < s.layers.size(); ++i) {
        if (stack.media[i + 1].conductor) {
            const auto source = i - stack.media[i + 1].conductorGroupOffset;
            apertureAmplitudes[i] = amplitudes.aperture.empty()
                ? conductorAmplitudes(*stack.media[i + 1].conductor,
                    amplitudes.layerDownTop[source], amplitudes.layerUpBottom[source])
                : amplitudes.aperture[i];
        }
    }
    const std::vector<Real> thicknesses = finiteLayerThicknesses(s.layers);

    std::vector<FieldLayerOperators> fieldLayers =
        buildFieldLayerOperators(s.layers, stack.basis, s.wavelengthUm, periodicCachePtr, s.fieldReconstruction);
    const FieldLayerOperators superstrateOps = buildFieldLayerOperators(
        UniformLayer{s.superstrate, 0.0}, stack.basis, s.wavelengthUm, nullptr);
    const FieldLayerOperators substrateOps = buildFieldLayerOperators(
        UniformLayer{s.substrate, 0.0}, stack.basis, s.wavelengthUm, nullptr);

    const auto& kx = stack.Kx.values();
    const auto& ky = stack.Ky.values();
    const auto harmonicCount = static_cast<std::size_t>(stack.totalHarmonics);
    const SpatialPhaseCache phaseCache = request.samplePoints.empty()
        ? buildSpatialPhaseCache(request, kx, ky, s.wavelengthUm,
            s.fieldReconstruction == FieldReconstruction::Fourier) : SpatialPhaseCache{};
    const FieldComponentMask componentMask =
        requestedFieldComponents(request.components);
    const auto selected = componentMask.selected();

    FieldGridResult out;
    out.plane = request.plane;
    out.fixedUm = request.fixedUm;
    out.wavelengthUm = s.wavelengthUm;
    out.thetaDeg = s.thetaDeg;
    out.phiDeg = s.phiDeg;
    out.N = stack.totalHarmonics;
    out.uPoints = request.uPoints;
    out.vPoints = request.vPoints;
    out.components = request.components;
    out.uUm.resize(static_cast<std::size_t>(request.uPoints));
    out.vUm.resize(static_cast<std::size_t>(request.vPoints));
    for (int uIndex = 0; uIndex < request.uPoints; ++uIndex) {
        out.uUm[static_cast<std::size_t>(uIndex)] = interpolateAxis(
            request.uMinUm,
            request.uMaxUm,
            request.uPoints,
            uIndex);
    }
    for (int vIndex = 0; vIndex < request.vPoints; ++vIndex) {
        out.vUm[static_cast<std::size_t>(vIndex)] = interpolateAxis(
            request.vMinUm,
            request.vMaxUm,
            request.vPoints,
            vIndex);
    }

    const auto pointCount = static_cast<std::size_t>(request.uPoints) *
        static_cast<std::size_t>(request.vPoints);
    const auto componentCount = request.components.size();
    out.values.resize(checkedProduct(pointCount, componentCount, "field grid output value"));
    const auto makeDepthState = [&](int iv) {
        const Vec3 point = fieldPlanePoint(request, 0, iv);
        const LocatedGlobalDepth depth = locateGlobalDepth(thicknesses, point.z);
        if (depth.region == LocatedRegion::Layer && stack.media[depth.layerIndex + 1].conductor) {
            return ComputedDepthState{depth, {}};
        }
        const Matrix state =
            globalFieldStateCoefficients(
                stack, amplitudes, thicknesses, incident, bottomIncident, depth, s.wavelengthUm);
        const FieldLayerOperators& ops = operatorsForDepth(fieldLayers, depth, superstrateOps, substrateOps);
        ComputedDepthState rowState;
        rowState.depth = depth;
        rowState.fields = harmonicFieldComponents(
            state,
            ops,
            kx,
            ky,
            harmonicCount,
            componentMask);
        return rowState;
    };

    const auto writePoint = [&](std::size_t linear, const FieldValue& value) {
        for (std::size_t c = 0; c < componentCount; ++c)
            out.values[c*pointCount+linear] = fieldComponentValue(value, request.components[c]);
    };

    std::map<Real,std::size_t> depthLookup;
    std::vector<int> depthRows;
    std::vector<std::size_t> rowDepth(request.vPoints);
    for (int row=0;row<request.vPoints;++row) {
        const auto [entry,inserted]=depthLookup.emplace(fieldPlanePoint(request,0,row).z,depthRows.size());
        if (inserted) depthRows.push_back(row);
        rowDepth[row]=entry->second;
    }
    std::vector<ComputedDepthState> depthStates(depthRows.size());
    runIndexedJobs(depthRows.size(), request.workers, [&](std::size_t depthIndex) {
        depthStates[depthIndex] = makeDepthState(depthRows[depthIndex]);
    });
    out.layerIndexByV.resize(static_cast<std::size_t>(request.vPoints));
    out.zLocalUmByV.resize(static_cast<std::size_t>(request.vPoints));
    for (int vIndex = 0; vIndex < request.vPoints; ++vIndex) {
        const std::size_t depthIndex = rowDepth[vIndex];
        out.layerIndexByV[static_cast<std::size_t>(vIndex)] =
            depthStates[depthIndex].depth.layerIndex;
        out.zLocalUmByV[static_cast<std::size_t>(vIndex)] =
            depthStates[depthIndex].depth.zLocalUm;
    }
    const auto width = out.uUm.size();
    runIndexedJobs(rowDepth.size(), request.workers, [&](std::size_t row) {
        const auto& state = depthStates[rowDepth[row]];
        const auto& depth = state.depth;
        const auto offset = row*width;
        const auto* conductor = depth.region == LocatedRegion::Layer
            ? stack.media[depth.layerIndex+1].conductor.get() : nullptr;
        if (conductor) {
            for (int u = 0; u < request.uPoints; ++u) {
                const auto p = fieldPlanePoint(request,u,static_cast<int>(row));
                const auto f = conductorFieldAt(*conductor, apertureAmplitudes[depth.layerIndex],
                                                p.x, p.y, depth.zLocalUm);
                writePoint(offset+u, {f[0],f[1],f[2],f[3],f[4],f[5]});
            }
            return;
        }
        if (!phaseCache.fourierBasis.empty()) {
            const auto values = synthesizeFourierRow(state.fields, phaseCache, selected, row);
            std::array<Complex,6> f{};
            for (std::size_t u = 0; u < width; ++u) {
                for (std::size_t i = 0; i < selected.count; ++i)
                    f[selected.indices[i]] = values.data()[i*width+u];
                writePoint(offset+u, {f[0],f[1],f[2],f[3],f[4],f[5]});
            }
            return;
        }
        const auto& ops = operatorsForDepth(fieldLayers, depth, superstrateOps, substrateOps);
        const auto& needed = ops.normal >= 0 || ops.tensorOuter >= 0 ? allFields : selected;
        if (!request.samplePoints.empty()) {
            const auto& p = request.samplePoints[row];
            writePoint(offset, synthesizeFieldValue(state.fields,harmonicCount,[&](std::size_t h) {
                return std::exp(iu*twoPi/s.wavelengthUm*(kx[h]*p.x+ky[h]*p.y));
            },needed,ops,p.x,p.y));
            return;
        }
        for (int u = 0; u < request.uPoints; ++u) {
            const auto p = fieldPlanePoint(request,u,static_cast<int>(row));
            writePoint(offset+u, accumulateFieldValueAt(state.fields,phaseCache,u,row,needed,ops,p.x,p.y));
        }
    });
    return out;
}

}

FieldGridResult RcwaSolver::solveFieldGrid(const FieldPlaneRequest& request) const {
    return solveFieldGrid(request, planeWavePolarization(mState.pol));
}

FieldGridResult RcwaSolver::solveFieldGrid(const FieldPlaneRequest& request,
                                         const PlaneWaveExcitation& excitation) const {
    const ComputationScope scope(mState.computation);
    validateFieldPlaneRequest(request);
    const SolverState& s = mState;

    const StackBuilder builder = makeStackBuilder(s);
    PeriodicTensorCache periodicCache = builder.hasPeriodicLayers()
        ? builder.makePeriodicTensorCache(s.wavelengthUm)
        : PeriodicTensorCache{};
    const PeriodicTensorCache* periodicCachePtr = periodicCache.empty()
        ? nullptr
        : &periodicCache;

    PreparedStack stack = builder.prepare(
        s.wavelengthUm,
        s.thetaDeg,
        s.phiDeg,
        s.superstrate,
        s.substrate,
        periodicCachePtr);
    return samplePreparedFieldGrid(s, stack, periodicCache, request, excitation);
}

FieldGridResult samplePreparedFieldGrid(const SolverState& s, const PreparedStack& stack,
    const PeriodicTensorCache& cache, const FieldPlaneRequest& request,
    const PlaneWaveExcitation& excitation) {
    const ComputationScope scope(s.computation);
    validateFieldPlaneRequest(request);
    rejectExactRayleighCutoff(stack);
    const auto incident = physicalIncidentPorts(stack, s, excitation);
    const auto amplitudes = solveStackAmplitudes(stack, incident.top, incident.bottom, {});
    return sampleExcitedStack(s, request, stack, amplitudes, incident.top, incident.bottom,
                              cache.empty() ? nullptr : &cache);
}

namespace {

template<class Consume>
void visitExcitedStacks(const SolverState& initial, const FieldExcitation& excitation, Consume&& consume) {
    const ComputationScope scope(initial.computation);
    SolverState state = initial;
    state.layers=splitLayersAtSources(initial.layers,excitation.sources);
    const StackBuilder builder = makeStackBuilder(state, excitation.periodUm);
    PeriodicTensorCache cache=builder.hasPeriodicLayers()
        ? builder.makePeriodicTensorCache(state.wavelengthUm) : PeriodicTensorCache{};
    const auto* cachePtr=cache.empty() ? nullptr : &cache;
    const auto thickness=finiteLayerThicknesses(state.layers);
    std::vector<Real> boundaries{0};
    for (Real d : thickness) { boundaries.push_back(boundaries.back()+d); }
    const auto originalThickness=finiteLayerThicknesses(initial.layers);
    const Real k0=twoPi/state.wavelengthUm;
    bool evaluated = false;
    const auto accumulate = [&](const PreparedStack& stack, const Matrix& top, const Matrix& bottom,
                                const std::vector<Matrix>& jumps, Real weight) {
        rejectExactRayleighCutoff(stack);
        consume(state, stack, cache, top, bottom, solveStackAmplitudes(stack, top, bottom, jumps), weight);
        evaluated = true;
    };
    const auto prepare=[&](Complex kx, Complex ky) {
        return builder.prepare(state.wavelengthUm,0,0,state.superstrate,state.substrate,cachePtr,true,nullptr,
            kx*builder.geometry().lattice.periodXUm/state.wavelengthUm,
            ky*builder.geometry().lattice.periodYUm/state.wavelengthUm);
    };
    const auto waveSolve=[&](const IncidentWave& wave) {
        if (!isFinite(wave.kx) || !isFinite(wave.ky) || !std::isfinite(wave.referenceZUm) ||
            !isFinite(wave.ex) || !isFinite(wave.ey)) { throw std::invalid_argument("incident wave parameters must be finite"); }
        auto stack=prepare(wave.kx,wave.ky);
        const auto n=stack.basis.size(), p=2*n, h=static_cast<std::size_t>(stack.centerIdx);
        const auto& modes=wave.fromBottom ? stack.media.back() : stack.media.front();
        const auto offset=wave.fromBottom ? p : 0;
        Matrix electric(2,2), target(2,1);
        for (std::size_t r=0; r<2; ++r) {
            electric(r,0)=modeStateValue(modes,r*n+h,offset+h);
            electric(r,1)=modeStateValue(modes,r*n+h,offset+n+h);
        }
        target(0,0)=wave.ex; target(1,0)=wave.ey;
        Matrix modal=solveLinear(electric,target), top(p,1), bottom(p,1);
        const Real dz=(wave.fromBottom ? boundaries.back() : 0)-wave.referenceZUm;
        for (std::size_t pol=0; pol<2; ++pol) {
            const auto c=pol*n+h;
            const Complex value=modal(pol,0)*std::exp(iu*k0*modes.gamma[offset+c]*dz);
            if (!isFinite(value)) { throw std::overflow_error("incident angular spectrum overflows between reference plane and stack"); }
            (wave.fromBottom ? bottom : top)(c,0)=value;
        }
        accumulate(stack,top,bottom,{},1);
    };
    for (const auto& wave : excitation.waves) { waveSolve(wave); }
    for (const auto& input : excitation.fourierFields) {
        if (input.orders.size()!=input.electric.size() || input.orders.empty())
            throw std::invalid_argument("Fourier incident field requires matching nonempty orders and electric coefficients");
        requireFinite(input.referenceZUm,"Fourier reference z");
        requireFinite(input.blochReduced[0],"Fourier Bloch x"); requireFinite(input.blochReduced[1],"Fourier Bloch y");
        const auto& lattice=builder.geometry().lattice;
        auto stack=prepare(input.blochReduced[0]*state.wavelengthUm/lattice.periodXUm,
                           input.blochReduced[1]*state.wavelengthUm/lattice.periodYUm);
        const auto n=stack.basis.size(), p=2*n;
        Matrix top(p,1),bottom(p,1);
        const auto& modes=input.fromBottom ? stack.media.back() : stack.media.front();
        const auto offset=input.fromBottom ? p : 0;
        std::vector<bool> used(n);
        for (std::size_t j=0;j<input.orders.size();++j) {
            const auto order=input.orders[j];
            const auto found=std::find_if(stack.basis.orders.begin(),stack.basis.orders.end(),
                [&](const auto& h) {return h.m==order.m && h.n==order.n;});
            if (found==stack.basis.orders.end()) throw std::invalid_argument("incident Fourier order is outside the retained basis");
            const auto h=static_cast<std::size_t>(found-stack.basis.orders.begin());
            if (used[h]) throw std::invalid_argument("duplicate incident Fourier order");
            used[h]=true;
            Matrix electric(2,2),target(2,1);
            for (std::size_t r=0;r<2;++r) {
                electric(r,0)=modeStateValue(modes,r*n+h,offset+h);
                electric(r,1)=modeStateValue(modes,r*n+h,offset+n+h);
                requireFinite(input.electric[j][r],"Fourier incident electric coefficient");
                target(r,0)=input.electric[j][r];
            }
            const auto modal=solveLinear(electric,target);
            const Real dz=(input.fromBottom ? boundaries.back() : 0)-input.referenceZUm;
            for (std::size_t pol=0;pol<2;++pol) {
                const auto c=pol*n+h;
                const auto value=modal(pol,0)*std::exp(iu*k0*modes.gamma[offset+c]*dz);
                requireFinite(value,"propagated Fourier incident amplitude");
                (input.fromBottom ? bottom : top)(c,0)=value;
            }
        }
        accumulate(stack,top,bottom,{},1);
    }
    for (const auto& beam : excitation.beams) {
        const auto [eps,mu]=(beam.fromBottom ? state.substrate : state.superstrate).tensors(state.wavelengthUm);
        const Complex e=isotropicScalar(eps,"beam exterior epsilon"), m=isotropicScalar(mu,"beam exterior mu");
        if (e.imag()!=0 || m.imag()!=0 || e.real()<=0 || m.real()<=0 ||
            !(beam.numericalAperture<=std::sqrt(e.real()*m.real()))) {
            throw std::invalid_argument("propagating beam needs positive lossless scalar exterior and NA <= refractive index");
        }
        for (const auto& wave : beamAngularSpectrum(beam,state.wavelengthUm)) { waveSolve(wave); }
    }
    if (!excitation.sources.empty()) {
        const int nx=excitation.sourceBlochPointsX, ny=excitation.sourceBlochPointsY;
        if (nx<0 || ny<0 || nx>512 || ny>512 || (nx==0)!=(ny==0) ||
            !isFinite(excitation.sourceBlochReduced[0]) || !isFinite(excitation.sourceBlochReduced[1])) {
            throw std::invalid_argument("source Bloch grid must be (0,0) or two positive counts <=512");
        }
        const auto& lattice=builder.geometry().lattice;
        for (int ix=0; ix<std::max(1,nx); ++ix) {
            for (int iy=0; iy<std::max(1,ny); ++iy) {
                const Complex bx=nx ? (ix+0.5)/nx-0.5 : excitation.sourceBlochReduced[0];
                const Complex by=ny ? (iy+0.5)/ny-0.5 : excitation.sourceBlochReduced[1];
                auto stack=prepare(bx*state.wavelengthUm/lattice.periodXUm,by*state.wavelengthUm/lattice.periodYUm);
                std::vector<Matrix> jumps(boundaries.size());
                for (const auto& source : excitation.sources) {
                    const auto found=std::lower_bound(boundaries.begin(),boundaries.end(),source.positionUm.z);
                    if (found==boundaries.end() || std::abs(*found-source.positionUm.z)>1e-12) {
                        throw std::logic_error("source split did not create an interface");
                    }
                    const auto boundary=static_cast<std::size_t>(found-boundaries.begin());
                    const Material* host=nullptr;
                    Real z=0;
                    for (std::size_t i=0; i<initial.layers.size(); ++i) {
                        if (source.positionUm.z>z && source.positionUm.z<z+originalThickness[i]) {
                            if (const auto* layer=std::get_if<UniformLayer>(&initial.layers[i])) { host=&layer->material; }
                            break;
                        }
                        z+=originalThickness[i];
                    }
                    Matrix jump=sourceFieldJump(source,stack,state.wavelengthUm,host);
                    jumps[boundary]=jumps[boundary].empty() ? std::move(jump) : jumps[boundary]+jump;
                }
                const Matrix zero(2*stack.basis.size(),1);
                accumulate(stack,zero,zero,jumps,Real{1}/(std::max(1,nx)*std::max(1,ny)));
            }
        }
    }
    if (!evaluated) throw std::invalid_argument("excitation must contain at least one wave, beam or current source");
}

}

FieldGridResult RcwaSolver::solveExcitedFieldGrid(const FieldPlaneRequest& request,
                                                const FieldExcitation& excitation) const {
    const ComputationScope scope(mState.computation);
    validateFieldPlaneRequest(request);
    for (const auto& source : excitation.sources) {
        for (int v=0; v<(request.plane==FieldPlane::XY ? 1 : request.vPoints); ++v) {
            const Real z=fieldPlanePoint(request,0,v).z;
            if (std::abs(z-source.positionUm.z)<=1e-13*std::max(Real{1},std::abs(z))) {
                throw std::invalid_argument("field sampling on a current-source plane is undefined; sample a specified distance above or below it");
            }
        }
    }
    const auto originalThickness = finiteLayerThicknesses(mState.layers);
    FieldPlaneRequest components = request;
    components.components = {FieldComponent::Ex, FieldComponent::Ey, FieldComponent::Ez,
                             FieldComponent::Hx, FieldComponent::Hy, FieldComponent::Hz};
    FieldGridResult sum;
    visitExcitedStacks(mState, excitation, [&](const SolverState& state, const PreparedStack& stack,
        const PeriodicTensorCache& cache, const Matrix& top, const Matrix& bottom,
        const StackAmplitudes& amplitudes, Real weight) {
        auto grid = sampleExcitedStack(state, components, stack, amplitudes, top, bottom,
                                      cache.empty() ? nullptr : &cache);
        if (sum.values.empty()) {
            sum = std::move(grid);
            for (auto& value : sum.values) value *= weight;
        } else {
            for (std::size_t i = 0; i < grid.values.size(); ++i) sum.values[i] += weight * grid.values[i];
        }
    });
    const std::size_t points=static_cast<std::size_t>(sum.uPoints)*sum.vPoints;
    auto six=std::move(sum.values);
    sum.components=request.components;
    sum.values.resize(points*request.components.size());
    for (std::size_t i=0; i<points; ++i) {
        const FieldValue value{six[i],six[points+i],six[2*points+i],six[3*points+i],six[4*points+i],six[5*points+i]};
        for (std::size_t c=0; c<request.components.size(); ++c) {
            sum.values[c*points+i]=fieldComponentValue(value,request.components[c]);
        }
    }

    for (int v=0; v<request.vPoints; ++v) {
        const auto depth=locateGlobalDepth(originalThickness,fieldPlanePoint(request,0,v).z);
        sum.layerIndexByV[v]=depth.layerIndex; sum.zLocalUmByV[v]=depth.zLocalUm;
    }
    return sum;
}

namespace {

using Vector3 = std::array<Complex, 3>;
Vector3 cross(const Vector3& a, const Vector3& b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}
Complex dot(const Vector3& a, const Vector3& b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
PowerDensity density(const FieldValue& f, const std::pair<Tensor3,Tensor3>* tensors, Real wavelength) {
    const Vector3 e{f.Ex,f.Ey,f.Ez}, h{f.Hx,f.Hy,f.Hz};
    const auto p = cross(e, {std::conj(h[0]),std::conj(h[1]),std::conj(h[2])});
    PowerDensity out;
    for (int i=0;i<3;++i) out.poynting[i]=Real{.5}*p[i].real();
    if (tensors) {
        const auto& [eps,mu]=*tensors;
        Complex electric{},magnetic{};
        for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
            electric+=std::conj(e[i])*eps(i,j)*e[j];
            magnetic+=std::conj(h[i])*mu(i,j)*h[j];
        }
        out.electricLoss=pi/wavelength*electric.imag();
        out.magneticLoss=pi/wavelength*magnetic.imag();
    }
    return out;
}

std::vector<std::pair<Real,Real>> gauss(std::vector<Real> cuts, int order, int subdivisions=1) {
    if (order<1 || order>256) throw std::invalid_argument("Gauss orders must be between 1 and 256");
    if (subdivisions<1 || subdivisions>4096) throw std::invalid_argument("Gauss subdivisions must be between 1 and 4096");
    std::sort(cuts.begin(),cuts.end());
    cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
    const auto [nodes, weights] = detail::gaussLegendre(order);
    std::vector<std::pair<Real,Real>> result;
    if (cuts.size()<2) return result;
    result.reserve(checkedProduct(cuts.size()-1, std::size_t(order)*subdivisions, "Gauss samples"));
    for (std::size_t i=1; i<cuts.size(); ++i) {
        Real left=cuts[i-1];
        for (int j=1; j<=subdivisions; ++j) {
            const Real right=j==subdivisions ? cuts[i] :
                cuts[i-1]+(cuts[i]-cuts[i-1])*Real(j)/subdivisions;
            const Real half=(right-left)/2, mid=(right+left)/2;
            for (int k=0; k<order; ++k)
                result.emplace_back(mid+half*nodes[k], half*weights[k]);
            left=right;
        }
    }
    return result;
}

const Material* materialAt(const LayerSpec& spec, Real x, Real y) {
    return std::visit([&](const auto& layer)->const Material* {
        using T=std::decay_t<decltype(layer)>;
        if constexpr (std::is_same_v<T,UniformLayer>) return &layer.material;
        else if constexpr (std::is_same_v<T,PatternedLayer2D>) return &patternedMaterialAt(layer,x,y);
        else if constexpr (std::is_same_v<T,GratingLayer>) {
            const Real u=std::remainder(x-layer.ridgeOffsetUm,layer.periodUm);
            return std::abs(u)<layer.fillFactor*layer.periodUm/2 ? &layer.materialRidge : &layer.materialGroove;
        } else if constexpr (std::is_same_v<T,PeriodicLayer2D>) {
            if (layer.cells.size()!=checkedGridSize(layer.sampleCountX,layer.sampleCountY,"material grid"))
                throw std::invalid_argument("material grid dimensions must match cell count");
            const auto index=[](Real coordinate,Real period,int count) {
                const Real u=coordinate/period+Real{.5};
                return std::min(count-1,static_cast<int>((u-std::floor(u))*count));
            };
            return &layer.cells[index(y-layer.originUm.y,layer.periodYUm,layer.sampleCountY)*layer.sampleCountX+
                                index(x-layer.originUm.x,layer.periodXUm,layer.sampleCountX)];
        } else if constexpr (std::is_same_v<T,ConductorLayer>) {
            for (const auto& a:layer.apertures) {
                if ((a.widthsUm.x>layer.periodXUm || std::abs(std::remainder(x-a.center.x,layer.periodXUm))<=a.widthsUm.x/2) &&
                    (a.widthsUm.y>layer.periodYUm || std::abs(std::remainder(y-a.center.y,layer.periodYUm))<=a.widthsUm.y/2)) return &a.material;
            }
            return nullptr;
        } else {
            throw std::invalid_argument("spatial sampling requires material geometry; opaque precomputed Fourier blocks are insufficient");
        }
    },spec);
}

struct PowerAnalysis {
    const SolverState& s;
    PeriodicTensorCache cache;
    PreparedStack ownedStack;
    const PreparedStack& stack;
    IncidentPorts incident;
    StackAmplitudes amplitudes;
    std::vector<Real> thickness;
    std::vector<FieldLayerOperators> operators;
    FieldLayerOperators topOps,bottomOps;
    std::vector<Matrix> aperture;
    mutable std::map<const Material*,std::pair<Tensor3,Tensor3>> materialTensors;
    Real incidentFlux{};

    PowerAnalysis(const SolverState& state, const PlaneWaveExcitation& excitation,
        std::optional<Vec2> periodUm = std::nullopt, bool fields = true,
        const std::vector<ConductiveSheet>* sheets=nullptr,SMatrix* scattering=nullptr)
        : s(state), stack(ownedStack) {
        const StackBuilder builder = makeStackBuilder(s, periodUm);
        cache=builder.hasPeriodicLayers()?builder.makePeriodicTensorCache(s.wavelengthUm):PeriodicTensorCache{};
        ownedStack=builder.prepare(s.wavelengthUm,s.thetaDeg,s.phiDeg,s.superstrate,s.substrate,cache.empty()?nullptr:&cache);
        initialize(excitation, cache, fields,sheets,scattering);
    }

    PowerAnalysis(const SolverState& state, const PreparedStack& prepared,
        const PeriodicTensorCache& tensors, const PlaneWaveExcitation& excitation,
        bool fields = true) : s(state), stack(prepared) {
        initialize(excitation, tensors, fields);
    }

    PowerAnalysis(const SolverState& state, const PreparedStack& prepared,
        const PeriodicTensorCache& tensors, StackAmplitudes solution)
        : s(state), stack(prepared),
          incident{Matrix(2*stack.basis.size(),1),Matrix(2*stack.basis.size(),1)},
          amplitudes(std::move(solution)) {
        initializeFields(tensors,true);
    }

    PowerAnalysis(const SolverState& state, const PreparedStack& prepared,
        const PeriodicTensorCache& tensors, const Matrix& top, const Matrix& bottom,
        StackAmplitudes solution) : s(state), stack(prepared), incident{top, bottom},
                                   amplitudes(std::move(solution)) {
        initializeFields(tensors, true);
    }

    void initialize(const PlaneWaveExcitation& excitation,
        const PeriodicTensorCache& tensors, bool fields,
        const std::vector<ConductiveSheet>* sheets=nullptr,SMatrix* scattering=nullptr) {
        rejectExactRayleighCutoff(stack);
        incident=physicalIncidentPorts(stack,s,excitation);
        amplitudes=sheets?solveSheetAmplitudes(stack,incident.top,incident.bottom,*sheets,scattering)
                         :solveStackAmplitudes(stack,incident.top,incident.bottom,{});
        initializeFields(tensors,fields);
        const auto& inputModes = excitation.fromBottom ? stack.media.back() : stack.media.front();
        const Matrix f=halfspaceStateCoefficients(inputModes,incident.top,incident.bottom,0,s.wavelengthUm);
        const auto n=stack.basis.size();
        for (std::size_t h=0;h<n;++h) incidentFlux+=Real{.5}*std::real(f(h,0)*std::conj(f(3*n+h,0))-f(n+h,0)*std::conj(f(2*n+h,0)));
        if (excitation.fromBottom) incidentFlux=-incidentFlux;
    }

    void initializeFields(const PeriodicTensorCache& tensors, bool fields) {
        rejectExactRayleighCutoff(stack);
        thickness=finiteLayerThicknesses(s.layers);
        // Flux uses tangential modal states directly. It must not allocate
        // local field recovery operators or inherit their material limits.
        if (fields) {
            operators=buildFieldLayerOperators(s.layers,stack.basis,s.wavelengthUm,tensors.empty()?nullptr:&tensors,s.fieldReconstruction);
            topOps=buildFieldLayerOperators(UniformLayer{s.superstrate,0},stack.basis,s.wavelengthUm,nullptr);
            bottomOps=buildFieldLayerOperators(UniformLayer{s.substrate,0},stack.basis,s.wavelengthUm,nullptr);
        }
        aperture.resize(s.layers.size());
        for (std::size_t i=0;i<s.layers.size();++i) if (stack.media[i+1].conductor) {
            const auto group=i-stack.media[i+1].conductorGroupOffset;
            aperture[i]=amplitudes.aperture.empty()
                ? conductorAmplitudes(*stack.media[i+1].conductor,
                    amplitudes.layerDownTop[group],amplitudes.layerUpBottom[group])
                : amplitudes.aperture[i];
        }
    }

    Matrix state(int layer,Real z,bool down,bool up) const {
        const int count=static_cast<int>(s.layers.size());
        requireFinite(z,"zOffset");
        if (layer< -1||layer>count) throw std::out_of_range("invalid layer index");
        if (layer==-1) return halfspaceStateCoefficients(stack.media.front(),down?incident.top:Matrix{},up?amplitudes.reflected:Matrix{},z,s.wavelengthUm);
        if (layer==count) return halfspaceStateCoefficients(stack.media.back(),down?amplitudes.transmitted:Matrix{},up?incident.bottom:Matrix{},z,s.wavelengthUm);
        if (z<0||z>thickness[layer]) throw std::out_of_range("zOffset must lie inside the requested layer");
        if (stack.media[layer+1].conductor) throw std::invalid_argument("Fourier forward/backward flux decomposition is unavailable inside ideal conductor apertures");
        const auto& modes=stack.media[layer+1];
        const auto n=stack.basis.size(),p=2*n;
        Matrix modal(4*n,1);
        for (std::size_t j=0;j<p;++j) {
            if(down) modal(j,0)=amplitudes.layerDownTop[layer](j,0)*boundedExp(iu*modes.gamma[j]*twoPi*z/s.wavelengthUm);
            if(up) modal(p+j,0)=amplitudes.layerUpBottom[layer](j,0)*boundedExp(-iu*modes.gamma[p+j]*twoPi*(thickness[layer]-z)/s.wavelengthUm);
        }
        return modalStateCoefficients(modes,modal);
    }
    FieldHarmonicState harmonics(int layer,Real z) const {
        const auto& ops=layer<0?topOps:layer==static_cast<int>(s.layers.size())?bottomOps:operators[layer];
        return harmonicFieldComponents(state(layer,z,true,true),ops,stack.Kx.values(),stack.Ky.values(),stack.basis.size(),{true,true,true,true,true,true});
    }
    FieldValue field(int layer,Real z,Real x,Real y,const FieldHarmonicState& f,
        const SpatialPhaseCache* phases=nullptr,std::size_t ix=0,std::size_t iy=0) const {
        if (layer>=0 && layer<static_cast<int>(s.layers.size()) && stack.media[layer+1].conductor) {
            const auto v=conductorFieldAt(*stack.media[layer+1].conductor,aperture[layer],x,y,z);
            return {v[0],v[1],v[2],v[3],v[4],v[5]};
        }
        const auto& ops=layer<0?topOps:layer==static_cast<int>(s.layers.size())?bottomOps:operators[layer];
        if (phases) return accumulateFieldValueAt(f,*phases,ix,iy,allFields,ops,x,y);
        return synthesizeFieldValue(f,stack.basis.size(),[&](std::size_t h) {
            return std::exp(iu*twoPi/s.wavelengthUm*(stack.Kx[h]*x+stack.Ky[h]*y));
        },allFields,ops,x,y);
    }

    PowerFluxResult flux(int layer,Real z) const {
        if(layer>=0 && layer<static_cast<int>(s.layers.size()) && stack.media[layer+1].conductor) {
            const auto f=conductorPowerFlux(*stack.media[layer+1].conductor,aperture[layer],z);
            PowerFluxResult out;out.forward=f[0];out.backward=f[1];out.net=f[2];out.incident=incidentFlux;
            return out;
        }
        const Matrix f=state(layer,z,true,false),b=state(layer,z,false,true),total=f+b;
        const auto n=stack.basis.size();
        PowerFluxResult out;out.incident=incidentFlux;
        // Symmetric allocation of interference. Their sum is exactly the
        // physical total flux, including absorbing media and evanescent waves.
        for (std::size_t h=0;h<n;++h) {
            auto term=[&](const Matrix& v) {return Real{.25}*std::real(
                v(h,0)*std::conj(total(3*n+h,0))-v(n+h,0)*std::conj(total(2*n+h,0))+
                total(h,0)*std::conj(v(3*n+h,0))-total(n+h,0)*std::conj(v(2*n+h,0)));};
            out.forwardOrders.push_back(term(f));out.backwardOrders.push_back(term(b));
            out.forward+=out.forwardOrders.back();out.backward+=out.backwardOrders.back();
        }
        out.net=out.forward+out.backward;return out;
    }
    const std::pair<Tensor3,Tensor3>* tensors(const Material* material) const {
        if (!material) return nullptr;
        auto it=materialTensors.find(material);
        if(it==materialTensors.end()) it=materialTensors.emplace(material,material->tensors(s.wavelengthUm)).first;
        return &it->second;
    }
    PowerDensity power(const FieldValue& f,const Material* material) const {
        return density(f,tensors(material),s.wavelengthUm);
    }
};

std::vector<Real> integrationCuts(const LayerSpec& spec, Real period, bool yAxis) {
    std::vector<Real> cuts{-period/2,period/2};
    const auto add=[&](Real x) {cuts.push_back(std::remainder(x,period));};
    std::visit([&](const auto& layer) {
        using T=std::decay_t<decltype(layer)>;
        if constexpr(std::is_same_v<T,PatternedLayer2D>) {
            for (const auto& r:layer.regions) {
                if (r.shape==PatternRegionShape::Rectangle && r.angleDeg==0) {
                    const Real center=yAxis?r.center.y:r.center.x,half=yAxis?r.halfwidthYUm:r.halfwidthXUm;
                    add(center-half);add(center+half);
                } else if (r.shape==PatternRegionShape::Rectangle && r.angleDeg!=0) {
                    // Projected extrema locate the support, but oblique material
                    // boundaries still require independent quadrature refinement.
                    const Real hx=r.halfwidthXUm, hy=r.halfwidthYUm;
                    const Real c=std::cos(r.angleDeg*pi/180), s=std::sin(r.angleDeg*pi/180);
                    const Real half=yAxis?std::abs(hx*s)+std::abs(hy*c):std::abs(hx*c)+std::abs(hy*s);
                    add((yAxis?r.center.y:r.center.x)-half);
                    add((yAxis?r.center.y:r.center.x)+half);
                } else if (r.shape==PatternRegionShape::Ellipse ||
                           r.shape==PatternRegionShape::Circle) {
                    const Real rx=r.shape==PatternRegionShape::Circle?r.radiusUm:r.radiusXUm;
                    const Real ry=r.shape==PatternRegionShape::Circle?r.radiusUm:r.radiusYUm;
                    const Real c=std::cos(r.angleDeg*pi/180), s=std::sin(r.angleDeg*pi/180);
                    const Real half=yAxis?std::hypot(ry*c,rx*s):std::hypot(rx*c,ry*s);
                    add((yAxis?r.center.y:r.center.x)-half);
                    add((yAxis?r.center.y:r.center.x)+half);
                } else if (r.shape==PatternRegionShape::Polygon ||
                           r.shape==PatternRegionShape::Trapezoid) {
                    const Real c=std::cos(r.angleDeg*pi/180), s=std::sin(r.angleDeg*pi/180);
                    for (const auto& vertex : r.vertices) {
                        const Real x=r.center.x+c*vertex.x-s*vertex.y;
                        const Real y=r.center.y+s*vertex.x+c*vertex.y;
                        add(yAxis?y:x);
                    }
                }
            }
        } else if constexpr(std::is_same_v<T,ConductorLayer>) {
            for(const auto& a:layer.apertures) {
                const Real width=yAxis?a.widthsUm.y:a.widthsUm.x,center=yAxis?a.center.y:a.center.x;
                if(width<=period) {add(center-width/2);add(center+width/2);}
            }
        } else if constexpr(std::is_same_v<T,GratingLayer>) {
            if(!yAxis) {add(layer.ridgeOffsetUm-layer.fillFactor*period/2);add(layer.ridgeOffsetUm+layer.fillFactor*period/2);}
        } else if constexpr(std::is_same_v<T,PeriodicLayer2D>) {
            const int count=yAxis?layer.sampleCountY:layer.sampleCountX;
            const Real origin=yAxis?layer.originUm.y:layer.originUm.x;
            for(int i=0;i<count;++i) add(origin+period*(Real(i)/count-Real{.5}));
        }
    },spec);
    return cuts;
}
}

std::vector<DiffractionAmplitude> RcwaSolver::solveDiffractionAmplitudes(Complex a,Complex b) const {
    return solveDiffractionAmplitudes(PlaneWaveExcitation{a,b});
}

std::vector<MaterialSample> RcwaSolver::sampleMaterials(const std::vector<Vec3>& points) const {

    const auto builder=makeStackBuilder(mState);
    const auto thickness=finiteLayerThicknesses(mState.layers);
    for (const auto h:thickness) {
        requireFinite(h,"layer thickness");
        if (h<0) throw std::invalid_argument("layer thickness must be nonnegative");
    }
    std::map<const Material*,std::pair<Tensor3,Tensor3>> tensors;
    std::vector<MaterialSample> result;
    result.reserve(points.size());
    for (const auto& point:points) {
        requireFinite(point.x,"material x");requireFinite(point.y,"material y");
        const auto depth=locateGlobalDepth(thickness,point.z);
        const Material* material=depth.region==LocatedRegion::Superstrate?&mState.superstrate:
            depth.region==LocatedRegion::Substrate?&mState.substrate:
            materialAt(mState.layers[depth.layerIndex],point.x,point.y);
        MaterialSample sample;
        sample.layerIndex=depth.layerIndex;sample.zLocalUm=depth.zLocalUm;
        if (material) {
            auto found=tensors.find(material);
            if (found==tensors.end()) found=tensors.emplace(material,material->tensors(mState.wavelengthUm)).first;
            sample.epsilon=found->second.first;sample.mu=found->second.second;
            sample.material=material->name();
        } else {
            sample.perfectBoundary=std::get<ConductorLayer>(mState.layers[depth.layerIndex]).boundary;
            const Real nan=std::numeric_limits<Real>::quiet_NaN();
            sample.epsilon.v.fill({nan,nan});sample.mu.v.fill({nan,nan});
        }
        result.push_back(std::move(sample));
    }
    return result;
}

std::vector<DiffractionAmplitude> samplePreparedDiffraction(const SolverState& source,
    const PreparedStack& stack, const SMatrix& scattering, const PlaneWaveExcitation& excitation) {
    rejectExactRayleighCutoff(stack);
    const auto incident = physicalIncidentPorts(stack,source,excitation);
    const auto& input = excitation.fromBottom ? incident.bottom : incident.top;
    const Matrix topOutgoing = (excitation.fromBottom ? scattering.S12 : scattering.S11)*input;
    const Matrix bottomOutgoing = (excitation.fromBottom ? scattering.S22 : scattering.S21)*input;
    const auto& inputModes = excitation.fromBottom ? stack.media.back() : stack.media.front();
    const auto incidentState = halfspaceStateCoefficients(inputModes,incident.top,incident.bottom,0,source.wavelengthUm);
    const Real incidentFlux = (excitation.fromBottom ? Real{-.5} : Real{.5})*stateFluxZ(incidentState,0);
    std::vector<DiffractionAmplitude> out;
    const auto n=stack.basis.size();
    for(bool reflected:{true,false}) {
        const bool bottom = reflected == excitation.fromBottom;
        const auto& material=bottom?source.substrate:source.superstrate;
        const auto [epsTensor,muTensor]=material.tensors(source.wavelengthUm);
        const Complex eps=isotropicScalar(epsTensor,"diffraction exterior epsilon"),mu=isotropicScalar(muTensor,"diffraction exterior mu");
        const Complex index=outgoingSqrt(eps*mu);
        const auto& modes=bottom?stack.media.back():stack.media.front();
        const auto state=halfspaceStateCoefficients(modes,bottom?bottomOutgoing:Matrix{},
            bottom?Matrix{}:topOutgoing,0,source.wavelengthUm);
        const auto ops=buildFieldLayerOperators(UniformLayer{material,0},stack.basis,source.wavelengthUm,nullptr);
        const auto f=harmonicFieldComponents(state,ops,stack.Kx.values(),stack.Ky.values(),n,{true,true,true,true,true,true});
        for(std::size_t h=0;h<n;++h) {
            DiffractionAmplitude r;r.m=stack.basis.orders[h].m;r.n=stack.basis.orders[h].n;r.reflected=reflected;
            r.kNormalized={stack.Kx[h],stack.Ky[h],modes.gamma[(bottom?0:2*n)+h]};
            r.electric={f.Ex(h,0),f.Ey(h,0),f.Ez(h,0)};r.magnetic={f.Hx(h,0),f.Hy(h,0),f.Hz(h,0)};
            const Real kt=std::hypot(r.kNormalized[0].real(),r.kNormalized[1].real());
            const Vector3 s=kt>1e-14?Vector3{-r.kNormalized[1]/kt,r.kNormalized[0]/kt,0}:Vector3{0,1,0};
            auto p=cross(s,r.kNormalized);for(auto& v:p) v/=index;
            r.jones={dot(s,r.electric),dot(p,r.electric)};
            r.propagating=std::abs(r.kNormalized[2].imag())<1e-12 && std::abs(r.kNormalized[2].real())>1e-12;
            r.thetaDeg=r.propagating?std::atan2(kt,std::abs(r.kNormalized[2].real()))*180/pi:std::numeric_limits<Real>::quiet_NaN();
            r.phiDeg=kt>1e-14?std::atan2(r.kNormalized[1].real(),r.kNormalized[0].real())*180/pi:0;
            const Real flux=Real{.5}*std::real(r.electric[0]*std::conj(r.magnetic[1])-r.electric[1]*std::conj(r.magnetic[0]));
            r.efficiency=incidentFlux>0?(bottom?flux:-flux)/incidentFlux:std::numeric_limits<Real>::quiet_NaN();
            out.push_back(r);
        }
    }
    return out;
}

SpectrumResult incidentSpectrumFromDiffraction(const SolverState& source,
    const std::vector<DiffractionAmplitude>& rows) {
    SpectrumResult result;
    result.wavelengthUm=source.wavelengthUm;
    result.thetaDeg=source.thetaDeg; result.phiDeg=source.phiDeg;
    result.N=static_cast<int>(rows.size()/2);
    for (const auto& row : rows) {
        if (!std::isfinite(row.efficiency))
            throw std::invalid_argument("incident spectrum requires nonzero incident power");
        auto& orders = row.reflected ? result.rOrders : result.tOrders;
        if (row.m==0 && row.n==0) {
            result.centerIdx=static_cast<int>(orders.size());
            (row.reflected ? result.R0 : result.T0)=row.efficiency;
        }
        orders.push_back(row.efficiency);
        (row.reflected ? result.rTotal : result.tTotal)+=row.efficiency;
    }
    result.conservation=result.rTotal+result.tTotal;
    return result;
}

std::vector<DiffractionAmplitude> RcwaSolver::solveDiffractionAmplitudes(const PlaneWaveExcitation& excitation) const {
    const ComputationScope scope(mState.computation);
    const auto stack = prepareStackFromState(mState);
    const auto scattering = computeStackSmatrix(stack.media);
    return samplePreparedDiffraction(mState, stack, scattering, excitation);
}

SpectrumResult RcwaSolver::solveIncidentSpectrum(const PlaneWaveExcitation& excitation) const {
    return incidentSpectrumFromDiffraction(mState, solveDiffractionAmplitudes(excitation));
}

OpticalForce RcwaSolver::solveOpticalForce(int upper,int lower,
    const PlaneWaveExcitation& excitation,Real upperZ,Real lowerZ) const {
    const ComputationScope scope(mState.computation);
    const auto count=static_cast<int>(mState.layers.size());
    if(upper< -1 || lower>count || upper>=lower)
        throw std::invalid_argument("force planes must be in distinct ordered media");
    PowerAnalysis solve(mState,excitation,std::nullopt,false);
    const auto stress=[&](int index,Real z) {
        const Material* material=nullptr;
        if(index==-1) material=&mState.superstrate;
        else if(index==count) material=&mState.substrate;
        else if(const auto* layer=std::get_if<UniformLayer>(&mState.layers[index]))
            material=&layer->material;
        if(!material || (index==-1 && z>0) || (index==count && z<0))
            throw std::invalid_argument("stress plane must lie inside a uniform vacuum region");
        const auto [eps,mu]=material->tensors(mState.wavelengthUm);
        if(isotropicScalar(eps,"stress epsilon",0)!=Complex{1} ||
           isotropicScalar(mu,"stress mu",0)!=Complex{1})
            throw std::invalid_argument("Maxwell stress requires vacuum planes");
        const auto f=solve.state(index,z,true,true);
        const auto n=solve.stack.basis.size();
        std::array<Real,9> tensor{};
        for(std::size_t h=0;h<n;++h) {
            const auto kx=solve.stack.Kx[h],ky=solve.stack.Ky[h];
            const std::array<Complex,3> e{f(h,0),f(n+h,0),ky*f(2*n+h,0)-kx*f(3*n+h,0)};
            const std::array<Complex,3> m{f(2*n+h,0),f(3*n+h,0),kx*e[1]-ky*e[0]};
            Real trace{};
            for(int i=0;i<3;++i) trace+=std::norm(e[i])+std::norm(m[i]);
            for(int i=0;i<3;++i) for(int j=0;j<3;++j)
                tensor[3*i+j]+=std::real(e[i]*std::conj(e[j])+m[i]*std::conj(m[j]))
                              -(i==j?trace/2:0);
        }
        for(auto& value:tensor) {
            value*=Real{.5}*Real{8.8541878128e-12};
            requireFinite(value,"Maxwell stress");
        }
        return tensor;
    };
    OpticalForce out;
    out.upper=stress(upper,upperZ);out.lower=stress(lower,lowerZ);
    out.areaUm2=solve.stack.lattice.periodXUm*solve.stack.lattice.periodYUm;
    requirePositive(out.areaUm2,"force unit-cell area");
    for(int i=0;i<3;++i) {
        out.pressurePa[i]=out.lower[3*i+2]-out.upper[3*i+2];
        out.forceN[i]=out.pressurePa[i]*out.areaUm2*Real{1e-12};
    }
    return out;
}

SheetResponse RcwaSolver::solveSheetResponse(const std::vector<ConductiveSheet>& sheets,
    const PlaneWaveExcitation& excitation,bool returnS) const {
    SheetResponse result;
    PowerAnalysis solve(mState,excitation,std::nullopt,false,&sheets,
        returnS?&result.scattering.emplace():nullptr);
    const Real input=solve.incidentFlux;
    requirePositive(input,"sheet incident flux");
    const auto count=static_cast<int>(solve.thickness.size());
    const auto top=solve.flux(-1,0),bottom=solve.flux(count,0);
    result.R=(excitation.fromBottom?bottom.forward:-top.backward)/input;
    result.T=(excitation.fromBottom?-top.net:bottom.net)/input;
    std::vector<Real> above(count+1),below(count+1);
    above.front()=top.net;below.back()=bottom.net;
    for(int i=0;i<count;++i) {
        below[i]=solve.flux(i,0).net;
        above[i+1]=solve.flux(i,solve.thickness[i]).net;
        result.layerFractions.push_back((below[i]-above[i+1])/input);
        result.A+=result.layerFractions.back();
    }
    // Parseval: integrate E_t^H sigma E_t over the cell without sampling.
    const auto n=solve.stack.basis.size();
    for(const auto& sheet:sheets) {
        const auto b=sheet.interfaceIndex;
        const auto u=solve.state(static_cast<int>(b)-1,b?solve.thickness[b-1]:0,true,true);
        const auto v=solve.state(static_cast<int>(b),0,true,true);
        SheetAbsorption loss;
        loss.interfaceIndex=b;
        loss.fluxDifference=(above[b]-below[b])/input;
        const auto& s=sheet.sigma;
        for(std::size_t h=0;h<n;++h) {
            const auto x=u(h,0),y=u(n+h,0);
            const auto jx=sheetImpedanceScale*(s[0]*x+s[1]*y);
            const auto jy=sheetImpedanceScale*(s[2]*x+s[3]*y);
            loss.fraction+=Real{.5}*std::real(std::conj(x)*jx+std::conj(y)*jy)/input;
            loss.electricResidual=std::max({loss.electricResidual,std::abs(v(h,0)-x),
                                           std::abs(v(n+h,0)-y)});
            loss.magneticResidual=std::max({loss.magneticResidual,
                std::abs(v(2*n+h,0)-u(2*n+h,0)-jy),std::abs(v(3*n+h,0)-u(3*n+h,0)+jx)});
        }
        result.A+=loss.fraction;
        result.sheets.push_back(loss);
    }
    result.balanceResidual=1-result.R-result.T-result.A;
    requireFinite(result.balanceResidual,"sheet energy balance");
    return result;
}

PowerFluxResult RcwaSolver::solvePowerFlux(int layer,Real z,Complex a,Complex b) const {
    return solvePowerFlux(layer,z,PlaneWaveExcitation{a,b});
}

PowerFluxResult RcwaSolver::solvePowerFlux(int layer,Real z,const PlaneWaveExcitation& excitation) const {
    const ComputationScope scope(mState.computation);
    return PowerAnalysis(mState,excitation,std::nullopt,false).flux(layer,z);
}

std::vector<PowerDensity> RcwaSolver::solvePowerDensity(const std::vector<Vec3>& points,Complex a,Complex b) const {
    return solvePowerDensity(points,PlaneWaveExcitation{a,b});
}

namespace {
std::vector<PowerDensity> samplePowerDensity(PowerAnalysis& solve, const std::vector<Vec3>& points) {
    std::vector<PowerDensity> out;out.reserve(points.size());
    const PointPhaseCache phases(points,solve.stack,solve.s.wavelengthUm);
    std::map<std::pair<int,Real>,FieldHarmonicState> depths;
    for(std::size_t i=0;i<points.size();++i) {
        const auto& p=points[i];
        requireFinite(p.x,"x");requireFinite(p.y,"y");
        const auto depth=locateGlobalDepth(solve.thickness,p.z);
        const int layer=depth.layerIndex;
        const bool metal=depth.region==LocatedRegion::Layer && solve.stack.media[layer+1].conductor;
        auto [it,inserted]=depths.try_emplace({layer,depth.zLocalUm});
        if(inserted&&!metal) it->second=solve.harmonics(layer,depth.zLocalUm);
        const Material* material=depth.region==LocatedRegion::Superstrate?&solve.s.superstrate:
            depth.region==LocatedRegion::Substrate?&solve.s.substrate:materialAt(solve.s.layers[layer],p.x,p.y);
        const auto field=phases.active()
            ? solve.field(layer,depth.zLocalUm,p.x,p.y,it->second,&phases.phases,phases.xIndex[i],phases.yIndex[i])
            : solve.field(layer,depth.zLocalUm,p.x,p.y,it->second);
        out.push_back(solve.power(field,material));
    }
    return out;
}

}

std::vector<PowerDensity> RcwaSolver::solvePowerDensity(const std::vector<Vec3>& points,
    const PlaneWaveExcitation& excitation) const {
    const ComputationScope scope(mState.computation);
    PowerAnalysis solve(mState,excitation);
    return samplePowerDensity(solve, points);
}

PowerFluxResult samplePreparedPowerFlux(const SolverState& state, const PreparedStack& stack,
    const PeriodicTensorCache& cache, int layer, Real z, const PlaneWaveExcitation& excitation) {
    return PowerAnalysis(state, stack, cache, excitation, false).flux(layer,z);
}

std::vector<PowerDensity> samplePreparedPowerDensity(const SolverState& state,
    const PreparedStack& stack, const PeriodicTensorCache& cache,
    const std::vector<Vec3>& points, const PlaneWaveExcitation& excitation) {
    PowerAnalysis solve(state, stack, cache, excitation);
    return samplePowerDensity(solve, points);
}

std::vector<LayerAbsorption> RcwaSolver::solveLayerAbsorption(int gx,int gy,int gz,Complex a,Complex b,
    std::optional<Vec2> periodUm) const {
    return solveLayerAbsorption(gx,gy,gz,PlaneWaveExcitation{a,b},periodUm);
}

namespace {
void validateAbsorptionOptions(const AbsorptionOptions& options, std::size_t layers) {
    if (options.maxRefinements < 0 || options.maxRefinements > 10)
        throw std::invalid_argument("MaxRefinements must be between 0 and 10");
    if (!std::isfinite(options.absoluteTolerance) || options.absoluteTolerance < 0 ||
        !std::isfinite(options.relativeTolerance) || options.relativeTolerance < 0)
        throw std::invalid_argument("quadrature tolerances must be finite and nonnegative");
    if (!options.layers.empty() && options.layers.size()!=layers)
        throw std::invalid_argument("layer quadrature count must match finite layers");
    const auto check=[](const LayerQuadrature& q) {
        for (int c=0;c<3;++c) {
            if (q.orders[c]<1 || q.orders[c]>256 || q.subdivisions[c]<1 || q.subdivisions[c]>4096)
                throw std::invalid_argument("quadrature orders must be 1..256 and subdivisions 1..4096");
        }
    };
    check(options.quadrature);
    for (const auto& q:options.layers) check(q);
}

std::vector<std::size_t> sourceSplitLayerMap(const std::vector<Real>& thickness,
                                           const std::vector<CurrentSource>& sources) {
    std::vector<std::size_t> result;
    Real top = 0;
    for (std::size_t i = 0; i < thickness.size(); ++i) {
        std::vector<Real> cuts{top, top + thickness[i]};
        for (const auto& source : sources)
            if (source.positionUm.z > top && source.positionUm.z < top + thickness[i])
                cuts.push_back(source.positionUm.z);
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        result.insert(result.end(), std::max(std::size_t{1}, cuts.size() - 1), i);
        top += thickness[i];
    }
    return result;
}

std::vector<LayerAbsorption> mergeAbsorptionPieces(std::vector<LayerAbsorption> pieces,
    const std::vector<std::size_t>& original, std::size_t count) {
    if (pieces.size() != original.size()) throw std::logic_error("source layer split count changed");
    std::vector<LayerAbsorption> result(count);
    std::vector<bool> initialized(count);
    const auto append = [](auto& a, const auto& b) { a.insert(a.end(), b.begin(), b.end()); };
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        auto& r = result[original[i]];
        auto& p = pieces[i];
        if (!initialized[original[i]]) {
            r = std::move(p);
            initialized[original[i]] = true;
            continue;
        }
        r.bottomFlux = p.bottomFlux;
        r.absorbed += p.absorbed;
        r.lateralOutgoing += p.lateralOutgoing;
        r.volumeIntegral += p.volumeIntegral;
        r.integrationResidual += p.integrationResidual;
        append(r.zUm, p.zUm); append(r.zWeightsUm, p.zWeightsUm); append(r.lossByZ, p.lossByZ);
        append(r.lossByZX, p.lossByZX); append(r.lossByZY, p.lossByZY); append(r.lossDensity, p.lossDensity);
        for (const auto& loss : p.byMaterial) {
            auto found = std::find_if(r.byMaterial.begin(), r.byMaterial.end(),
                [&](const auto& m) { return m.material == loss.material; });
            if (found == r.byMaterial.end()) r.byMaterial.push_back(loss);
            else {
                found->electric += loss.electric;
                found->magnetic += loss.magnetic;
                found->volumeIntegral += loss.volumeIntegral;
            }
        }
    }
    for (auto& r : result) r.sourceWork = r.absorbed - r.topFlux + r.bottomFlux + r.lateralOutgoing;
    return result;
}

std::vector<LayerAbsorption> integrateLayerAbsorptionFixed(PowerAnalysis& solve,
    const AbsorptionOptions& options, const std::vector<bool>& active) {
    validateAbsorptionOptions(options,solve.s.layers.size());
    std::vector<LayerAbsorption> out;
    const Real px=solve.stack.lattice.periodXUm,py=solve.stack.lattice.periodYUm,area=px*py;
    Real zStart=0;
    for(std::size_t layer=0;layer<solve.s.layers.size();++layer) {
        if (!active[layer]) {
            out.emplace_back();
            zStart += solve.thickness[layer];
            continue;
        }
        LayerAbsorption r;
        r.densityStored=options.storeDensity;
        const auto& q=options.layers.empty()?options.quadrature:options.layers[layer];
        const auto xs=gauss(integrationCuts(solve.s.layers[layer],px,false),q.orders[0],q.subdivisions[0]);
        const auto ys=gauss(integrationCuts(solve.s.layers[layer],py,true),q.orders[1],q.subdivisions[1]);
        const auto zs=gauss({0,solve.thickness[layer]},q.orders[2],q.subdivisions[2]);
        const auto planeSize=checkedProduct(xs.size(),ys.size(),"loss plane");
        if (options.storeDensity) r.lossDensity.reserve(checkedProduct(planeSize,zs.size(),"loss volume"));
        for(const auto& [x,w]:xs) {r.xUm.push_back(x);r.xWeightsUm.push_back(w);}
        for(const auto& [y,w]:ys) {r.yUm.push_back(y);r.yWeightsUm.push_back(w);}
        const bool metal=bool(solve.stack.media[layer+1].conductor);
        // Reuse the field-grid synthesizer; separable tables cost (nx+ny)*N,
        // not nx*ny*nz*N exponentials or a full 3D phase allocation.
        SpatialPhaseCache phases;
        if (!metal) {
            phases.harmonicCount=solve.stack.basis.size();phases.vVaries=true;
            phases.uPhase.resize(xs.size()*phases.harmonicCount);
            phases.vPhase.resize(ys.size()*phases.harmonicCount);
            for (std::size_t i=0;i<xs.size();++i)
                fillSpatialPhaseRow(phases.uPhase,i,solve.stack.Kx.values(),xs[i].first,twoPi/solve.s.wavelengthUm);
            for (std::size_t i=0;i<ys.size();++i)
                fillSpatialPhaseRow(phases.vPhase,i,solve.stack.Ky.values(),ys[i].first,twoPi/solve.s.wavelengthUm);
        }
        std::map<std::string,LayerAbsorption::MaterialLoss> materials;
        struct Sample {
            Real x,y,weight;
            const std::pair<Tensor3,Tensor3>* tensors;
            LayerAbsorption::MaterialLoss* loss;
        };
        std::vector<Sample> samples;
        samples.reserve(planeSize);
        for(const auto& [x,wx]:xs) for(const auto& [y,wy]:ys) {
            const auto* material=materialAt(solve.s.layers[layer],x,y);
            samples.push_back({x,y,wx*wy/area,solve.tensors(material),material?&materials[material->name()]:nullptr});
        }
        const auto integrate=[&](Real z,Real zWeight) {
            const auto f=metal?FieldHarmonicState{}:solve.harmonics(static_cast<int>(layer),z);
            Real value=0;
            const auto xOffset=r.lossByZX.size(),yOffset=r.lossByZY.size();
            const auto densityOffset=r.lossDensity.size();
            if (options.storeDensity) r.lossDensity.resize(densityOffset+planeSize);
            r.lossByZX.resize(xOffset+xs.size());r.lossByZY.resize(yOffset+ys.size());
            for(std::size_t i=0;i<samples.size();++i) {
                const auto& point=samples[i];
                const auto ix=i/ys.size(),iy=i%ys.size();
                const auto field=solve.field(static_cast<int>(layer),z,point.x,point.y,f,&phases,ix,iy);
                const auto d=density(field,point.tensors,solve.s.wavelengthUm);
                const Real loss=d.electricLoss+d.magneticLoss;
                if (options.storeDensity) r.lossDensity[densityOffset+iy*xs.size()+ix]=loss;
                if (point.loss) {
                    point.loss->electric+=zWeight*point.weight*d.electricLoss;
                    point.loss->magnetic+=zWeight*point.weight*d.magneticLoss;
                }
                r.lossByZX[xOffset+ix]+=ys[iy].second*loss/py;
                r.lossByZY[yOffset+iy]+=xs[ix].second*loss/px;
                value+=point.weight*loss;
            }
            return value;
        };
        r.topFlux=solve.flux(static_cast<int>(layer),0).net;
        r.bottomFlux=solve.flux(static_cast<int>(layer),solve.thickness[layer]).net;
        for(const auto& [z,w]:zs) {
            r.zUm.push_back(zStart+z);r.zWeightsUm.push_back(w);r.lossByZ.push_back(integrate(z,w));
            r.volumeIntegral+=w*r.lossByZ.back();
        }
        r.absorbed=r.topFlux-r.bottomFlux;
        r.fraction=solve.incidentFlux>0?r.absorbed/solve.incidentFlux:std::numeric_limits<Real>::quiet_NaN();
        r.integrationResidual=r.volumeIntegral-r.absorbed;
        for (auto& [name,material]:materials) {
            material.material=name;
            material.volumeIntegral=material.electric+material.magnetic;
            material.fraction=solve.incidentFlux>0?material.volumeIntegral/solve.incidentFlux:
                std::numeric_limits<Real>::quiet_NaN();
            r.byMaterial.push_back(std::move(material));
        }
        out.push_back(std::move(r));zStart+=solve.thickness[layer];
    }
    return out;
}

// Shared controller for periodic, coherent and source-only observables. A
// complete original layer is the refinement unit, including all source slices.
void compareAbsorptionQuadrature(const LayerAbsorption& previous, LayerAbsorption& current,
    const AbsorptionOptions& options, int refinement) {
    Real error = 0;
    bool accepted = true;
    const auto compare = [&](Real first, Real second) {
        const Real delta = std::abs(first - second);
        error = std::isfinite(delta) ? std::max(error, delta) :
            std::numeric_limits<Real>::infinity();
        accepted = accepted && std::isfinite(delta) && delta <=
            options.absoluteTolerance + options.relativeTolerance *
            std::max(std::abs(first), std::abs(second));
    };
    compare(previous.volumeIntegral, current.volumeIntegral);
    // Coherent finite-window fluxes are quadratures too. Lossless media must
    // not converge solely because their volume loss is identically zero.
    compare(previous.topFlux, current.topFlux);
    compare(previous.bottomFlux, current.bottomFlux);
    compare(previous.lateralOutgoing, current.lateralOutgoing);
    compare(previous.sourceWork, current.sourceWork);
    compare(previous.absorbed, current.absorbed);
    std::map<std::string, std::pair<Real, Real>> losses;
    for (const auto& material : previous.byMaterial)
        losses[material.material] = {material.electric, material.magnetic};
    for (const auto& material : current.byMaterial) {
        const auto old = losses.extract(material.material);
        const auto values = old.empty() ? std::pair<Real,Real>{} : old.mapped();
        compare(values.first, material.electric);
        compare(values.second, material.magnetic);
    }
    for (const auto& [name, values] : losses) {
        compare(values.first, 0);
        compare(values.second, 0);
    }
    current.quadratureError = error;
    current.quadratureRefinements = refinement;
    current.quadratureConverged = accepted;
}

template<class Evaluate, class Axes>
std::vector<LayerAbsorption> refineAbsorption(const AbsorptionOptions& options,
    std::size_t count, Evaluate evaluate, Axes axes) {
    auto refined = options;
    refined.maxRefinements = 0;
    if (refined.layers.empty()) refined.layers.assign(count, options.quadrature);
    std::vector<bool> active(count, true);
    auto result = evaluate(refined, active);
    for (int refinement = 1; refinement <= options.maxRefinements; ++refinement) {
        bool changed = false;
        for (std::size_t layer = 0; layer < count; ++layer) {
            if (!active[layer]) continue;
            const auto enabled = axes(layer);
            bool layerChanged = false;
            for (int axis = 0; axis < 3; ++axis) {
                auto& subdivisions = refined.layers[layer].subdivisions[axis];
                if (!enabled[axis] || subdivisions == 4096) continue;
                subdivisions = std::min(4096, 2*subdivisions);
                layerChanged = true;
            }
            active[layer] = layerChanged;
            changed = changed || layerChanged;
        }
        if (!changed) break;
        auto current = evaluate(refined, active);
        for (std::size_t layer = 0; layer < count; ++layer) {
            if (!active[layer]) continue;
            compareAbsorptionQuadrature(result[layer], current[layer], options, refinement);
            result[layer] = std::move(current[layer]);
            active[layer] = !result[layer].quadratureConverged;
        }
    }
    return result;
}

std::array<bool,3> absorptionRefinementAxes(const LayerSpec& layer,
    Real thickness, const PreparedStack& stack) {
    std::array<bool,3> axes{true, true, thickness != 0};
    // Uniform material can contain diffracted waves from neighboring patterns.
    if (std::holds_alternative<UniformLayer>(layer)) {
        for (int axis = 0; axis < 2; ++axis) {
            const auto& k = axis == 0 ? stack.Kx.values() : stack.Ky.values();
            axes[axis] = !std::all_of(k.begin(), k.end(), [&](Complex v) {
                return v.imag() == 0 && v == k.front();
            });
        }
    }
    return axes;
}

std::vector<LayerAbsorption> integrateLayerAbsorption(PowerAnalysis& solve,
    const AbsorptionOptions& options) {
    return refineAbsorption(options, solve.s.layers.size(),
        [&](const AbsorptionOptions& q, const std::vector<bool>& active) {
            return integrateLayerAbsorptionFixed(solve, q, active);
        }, [&](std::size_t layer) {
            return absorptionRefinementAxes(solve.s.layers[layer], solve.thickness[layer], solve.stack);
        });
}

}

std::vector<LayerAbsorption> RcwaSolver::solveLayerAbsorption(int gx,int gy,int gz,
    const PlaneWaveExcitation& excitation,std::optional<Vec2> periodUm) const {
    return solveLayerAbsorption(AbsorptionOptions{{{gx,gy,gz}}},excitation,periodUm);
}

std::vector<LayerAbsorption> RcwaSolver::solveLayerAbsorption(const AbsorptionOptions& options,
    const PlaneWaveExcitation& excitation,std::optional<Vec2> periodUm) const {
    const ComputationScope scope(mState.computation);
    validateAbsorptionOptions(options,mState.layers.size());
    PowerAnalysis solve(mState,excitation,periodUm);
    return integrateLayerAbsorption(solve, options);
}

std::vector<LayerAbsorption> samplePreparedLayerAbsorption(const SolverState& state,
    const PreparedStack& stack, const PeriodicTensorCache& cache,
    int gx, int gy, int gz, const PlaneWaveExcitation& excitation) {
    return samplePreparedLayerAbsorption(state,stack,cache,AbsorptionOptions{{{gx,gy,gz}}},excitation);
}

std::vector<LayerAbsorption> samplePreparedLayerAbsorption(const SolverState& state,
    const PreparedStack& stack, const PeriodicTensorCache& cache,
    const AbsorptionOptions& options, const PlaneWaveExcitation& excitation) {
    validateAbsorptionOptions(options,state.layers.size());
    PowerAnalysis solve(state, stack, cache, excitation);
    return integrateLayerAbsorption(solve, options);
}

std::vector<PowerDensity> RcwaSolver::solveExcitedPowerDensity(
    const std::vector<Vec3>& points, const FieldExcitation& excitation) const {
    if (points.empty()) throw std::invalid_argument("excited power density requires sampling points");
    if (points.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error("too many power-density sampling points");
    FieldPlaneRequest request;
    request.plane = FieldPlane::XZ;
    request.vPoints = static_cast<int>(points.size());
    request.samplePoints = points;
    request.components = {FieldComponent::Ex, FieldComponent::Ey, FieldComponent::Ez,
                          FieldComponent::Hx, FieldComponent::Hy, FieldComponent::Hz};
    const auto field = solveExcitedFieldGrid(request, excitation);
    auto materialSolver = *this;
    if (excitation.periodUm) materialSolver.setPeriod(*excitation.periodUm);
    const auto materials = materialSolver.sampleMaterials(points);
    std::vector<PowerDensity> result;
    result.reserve(points.size());
    for (std::size_t i = 0, n = points.size(); i < n; ++i) {
        const auto& v = field.values;
        const FieldValue f{v[i], v[n+i], v[2*n+i], v[3*n+i], v[4*n+i], v[5*n+i]};
        const std::pair tensors{materials[i].epsilon, materials[i].mu};
        result.push_back(density(f, materials[i].perfectBoundary ? nullptr : &tensors, mState.wavelengthUm));
    }
    return result;
}

namespace {
std::vector<LayerAbsorption> integrateExcitedAbsorptionFixed(const SolverState& solverState,
    const FieldExcitation& excitation, const AbsorptionOptions& options,
    const std::vector<bool>& active) {
    auto split = solverState;
    split.layers = splitLayersAtSources(solverState.layers, excitation.sources);
    const auto original = sourceSplitLayerMap(finiteLayerThicknesses(solverState.layers), excitation.sources);
    const auto geometry = makeStackBuilder(split, excitation.periodUm).geometry();
    const Real px = geometry.lattice.periodXUm, py = geometry.lattice.periodYUm, area = px * py;
    using Nodes = std::vector<std::pair<Real, Real>>;
    struct Samples {
        Nodes xs, ys, zs;
        std::vector<Real> x, y, z;

        std::size_t planeSize{}, xySize{};
        std::vector<FieldValue> fields;
    };
    std::vector<Samples> samples(split.layers.size());
    const auto thickness = finiteLayerThicknesses(split.layers);
    for (std::size_t layer = 0; layer < samples.size(); ++layer) {
        if (!active[original[layer]]) continue;
        auto& a = samples[layer];
        const auto& q = options.layers.empty() ? options.quadrature : options.layers[original[layer]];
        a.xs = gauss(integrationCuts(split.layers[layer], px, false), q.orders[0], q.subdivisions[0]);
        a.ys = gauss(integrationCuts(split.layers[layer], py, true), q.orders[1], q.subdivisions[1]);
        a.zs = gauss({0, thickness[layer]}, q.orders[2], q.subdivisions[2]);
        for (const auto& [x, w] : a.xs) a.x.push_back(x);
        for (const auto& [y, w] : a.ys) a.y.push_back(y);
        a.x.insert(a.x.end(), {-px/2, px/2});
        a.y.insert(a.y.end(), {-py/2, py/2});
        a.z = {0, thickness[layer]};
        for (const auto& [z, w] : a.zs) a.z.push_back(z);
        a.xySize = checkedProduct(a.xs.size(), a.ys.size(), "coherent loss plane");
        a.planeSize = a.xySize + 2 * a.ys.size() + 2 * a.xs.size();
        a.fields.resize(checkedProduct(a.planeSize, a.z.size(), "coherent loss volume"));
    }
    const auto add = [](FieldValue& a, const FieldValue& b, Real weight) {
        a.Ex += weight*b.Ex; a.Ey += weight*b.Ey; a.Ez += weight*b.Ez;
        a.Hx += weight*b.Hx; a.Hy += weight*b.Hy; a.Hz += weight*b.Hz;
    };
    // Sum complex E/H before any quadratic observable. Streaming keeps modal
    // storage independent of the number of angular/Bloch quadrature points.
    visitExcitedStacks(solverState, excitation, [&](const SolverState& state, const PreparedStack& stack,
        const PeriodicTensorCache& cache, const Matrix& top, const Matrix& bottom,
        StackAmplitudes solution, Real weight) {
        PowerAnalysis analysis(state, stack, cache, top, bottom, std::move(solution));
        for (std::size_t layer = 0; layer < samples.size(); ++layer) {
            if (!active[original[layer]]) continue;
            auto& a = samples[layer];
            const auto nx = a.xs.size(), ny = a.ys.size(), n = stack.basis.size();
            SpatialPhaseCache phases;
            phases.harmonicCount = n;
            phases.vVaries = true;
            phases.uPhase.resize(checkedProduct(a.x.size(), n, "coherent x phases"));
            phases.vPhase.resize(checkedProduct(a.y.size(), n, "coherent y phases"));
            for (std::size_t x = 0; x < a.x.size(); ++x)
                fillSpatialPhaseRow(phases.uPhase, x, stack.Kx.values(), a.x[x], twoPi/state.wavelengthUm);
            for (std::size_t y = 0; y < a.y.size(); ++y)
                fillSpatialPhaseRow(phases.vPhase, y, stack.Ky.values(), a.y[y], twoPi/state.wavelengthUm);
            for (std::size_t z = 0; z < a.z.size(); ++z) {
                const auto f = stack.media[layer+1].conductor ? FieldHarmonicState{} :
                    analysis.harmonics(static_cast<int>(layer), a.z[z]);
                auto* plane = a.fields.data() + z*a.planeSize;
                const auto sample = [&](std::size_t index, std::size_t x, std::size_t y) {
                    add(plane[index], analysis.field(static_cast<int>(layer), a.z[z], a.x[x], a.y[y],
                                                    f, &phases, x, y), weight);
                };
                for (std::size_t y = 0; y < ny; ++y)
                    for (std::size_t x = 0; x < nx; ++x) sample(y*nx+x, x, y);
                for (std::size_t y = 0; y < ny; ++y) {
                    sample(a.xySize+y, nx, y);
                    sample(a.xySize+ny+y, nx+1, y);
                }
                for (std::size_t x = 0; x < nx; ++x) {
                    sample(a.xySize+2*ny+x, x, ny);
                    sample(a.xySize+2*ny+nx+x, x, ny+1);
                }
            }
        }
    });
    std::vector<LayerAbsorption> pieces;
    std::map<const Material*, std::pair<Tensor3, Tensor3>> materialTensors;
    Real zStart = 0;
    for (std::size_t layer = 0; layer < samples.size(); ++layer) {
        if (!active[original[layer]]) {
            pieces.emplace_back();
            zStart += thickness[layer];
            continue;
        }
        const auto& a = samples[layer];
        const auto nx = a.xs.size(), ny = a.ys.size();
        LayerAbsorption r;
        r.densityStored = options.storeDensity;
        r.fraction = std::numeric_limits<Real>::quiet_NaN();
        for (const auto& [x, w] : a.xs) { r.xUm.push_back(x); r.xWeightsUm.push_back(w); }
        for (const auto& [y, w] : a.ys) { r.yUm.push_back(y); r.yWeightsUm.push_back(w); }
        std::map<std::string, LayerAbsorption::MaterialLoss> materials;
        struct LossSample {
            const std::pair<Tensor3, Tensor3>* tensors{};
            LayerAbsorption::MaterialLoss* material{};
        };
        std::vector<LossSample> lossSamples(a.xySize);
        for (std::size_t y = 0; y < ny; ++y) for (std::size_t x = 0; x < nx; ++x) {
            const auto i = y*nx+x;

            if (const auto* material = materialAt(split.layers[layer], a.x[x], a.y[y])) {
                auto [it, inserted] = materialTensors.try_emplace(material);
                if (inserted) it->second = material->tensors(solverState.wavelengthUm);
                lossSamples[i] = {&it->second, &materials[material->name()]};
            }
            const Real weight = a.xs[x].second * a.ys[y].second / area;
            r.topFlux += weight*density(a.fields[i], nullptr, solverState.wavelengthUm).poynting[2];
            r.bottomFlux += weight*density(a.fields[a.planeSize+i], nullptr, solverState.wavelengthUm).poynting[2];
        }
        for (std::size_t z = 0; z < a.zs.size(); ++z) {
            const auto* plane = a.fields.data() + (z+2)*a.planeSize;
            const auto [coordinate, zw] = a.zs[z];
            r.zUm.push_back(zStart+coordinate); r.zWeightsUm.push_back(zw);
            r.lossByZ.push_back(0);
            r.lossByZX.resize((z+1)*nx); r.lossByZY.resize((z+1)*ny);
            if (options.storeDensity) r.lossDensity.resize((z+1)*a.xySize);
            for (std::size_t y = 0; y < ny; ++y) for (std::size_t x = 0; x < nx; ++x) {
                const auto& sample = lossSamples[y*nx+x];
                const auto d = density(plane[y*nx+x], sample.tensors, solverState.wavelengthUm);
                const Real loss = d.electricLoss + d.magneticLoss;
                const Real wx = a.xs[x].second, wy = a.ys[y].second;
                r.lossByZ.back() += wx*wy*loss/area;
                r.lossByZX[z*nx+x] += wy*loss/py;
                r.lossByZY[z*ny+y] += wx*loss/px;
                if (options.storeDensity) r.lossDensity[z*a.xySize+y*nx+x] = loss;
                if (sample.material) {
                    sample.material->electric += zw*wx*wy*d.electricLoss/area;
                    sample.material->magnetic += zw*wx*wy*d.magneticLoss/area;
                }
            }
            r.volumeIntegral += zw*r.lossByZ.back();
            for (std::size_t y = 0; y < ny; ++y)
                r.lateralOutgoing += zw*a.ys[y].second/area *
                    (density(plane[a.xySize+ny+y], nullptr, solverState.wavelengthUm).poynting[0] -
                     density(plane[a.xySize+y], nullptr, solverState.wavelengthUm).poynting[0]);
            for (std::size_t x = 0; x < nx; ++x)
                r.lateralOutgoing += zw*a.xs[x].second/area *
                    (density(plane[a.xySize+2*ny+nx+x], nullptr, solverState.wavelengthUm).poynting[1] -
                     density(plane[a.xySize+2*ny+x], nullptr, solverState.wavelengthUm).poynting[1]);
        }
        r.absorbed = r.topFlux - r.bottomFlux - r.lateralOutgoing;
        r.integrationResidual = r.volumeIntegral - r.absorbed;
        for (auto& [name, m] : materials) {
            m.material = name; m.volumeIntegral = m.electric + m.magnetic;
            m.fraction = std::numeric_limits<Real>::quiet_NaN();
            r.byMaterial.push_back(std::move(m));
        }
        pieces.push_back(std::move(r));
        zStart += thickness[layer];
    }
    return mergeAbsorptionPieces(std::move(pieces), original, solverState.layers.size());
}

}

std::vector<LayerAbsorption> RcwaSolver::solveExcitedLayerAbsorption(
    const FieldExcitation& excitation, const AbsorptionOptions& options) const {
    const ComputationScope scope(mState.computation);
    validateAbsorptionOptions(options, mState.layers.size());
    const auto thickness = finiteLayerThicknesses(mState.layers);
    return refineAbsorption(options, mState.layers.size(),
        [&](const AbsorptionOptions& q, const std::vector<bool>& active) {
            return integrateExcitedAbsorptionFixed(mState, excitation, q, active);
        }, [&](std::size_t layer) {
            // Different incident momenta interfere even in uniform layers.
            return std::array<bool,3>{true, true, thickness[layer] != 0};
        });
}

SourceObservables RcwaSolver::solveSourceObservables(const std::vector<CurrentSource>& sources,
    std::array<Real,2> bloch, const AbsorptionOptions& options, bool referenceSelf,
    std::array<int,2> blochPoints) const {
    if (sources.empty()) throw std::invalid_argument("source observables require at least one source");
    for (Real b:bloch) requireFinite(b,"source Bloch coordinate");
    validateAbsorptionOptions(options,mState.layers.size());
    const auto [nx,ny]=blochPoints;
    if (nx<0 || ny<0 || nx>512 || ny>512 || (nx==0)!=(ny==0))
        throw std::invalid_argument("source Bloch grid must be (0,0) or two positive counts <=512");
    if (nx && options.maxRefinements) {
        SourceObservables out;
        const auto thickness = finiteLayerThicknesses(mState.layers);
        auto layers = refineAbsorption(options, mState.layers.size(),
            [&](const AbsorptionOptions& q, const std::vector<bool>&) {
                out = solveSourceObservables(sources, bloch, q, referenceSelf, blochPoints);
                return std::move(out.layers);
            }, [&](std::size_t layer) {

                return std::array<bool,3>{true, true, thickness[layer] != 0};
            });
        out.layers = std::move(layers);
        return out;
    }
    if (nx) {
        SourceObservables out;
        const Real weight=Real{1}/(nx*ny);
        // Parseval over the Bloch transform: integrated powers and the
        // lattice-summed isolated-source density are diagonal in Bloch k.
        const auto addVector=[&](auto& target,const auto& values) {
            if (target.empty()) target.resize(values.size());
            if (target.size()!=values.size()) throw std::logic_error("Bloch quadrature result shape changed");
            for (std::size_t i=0;i<values.size();++i) target[i]+=weight*values[i];
        };
        for (int x=0;x<nx;++x) for (int y=0;y<ny;++y) {
            auto sample=solveSourceObservables(sources,
                {static_cast<Real>((x+.5)/nx-.5),static_cast<Real>((y+.5)/ny-.5)},options,referenceSelf);
            if (out.response.empty()) out.response=Matrix(sources.size(),sources.size());
            out.response=out.response+weight*sample.response;
            addVector(out.sourcePower,sample.sourcePower);
            addVector(out.referenceSelfResponse,sample.referenceSelfResponse);
            addVector(out.scatteredSelfResponse,sample.scatteredSelfResponse);
            out.suppliedPower+=weight*sample.suppliedPower;
            out.topOutgoing+=weight*sample.topOutgoing;out.bottomOutgoing+=weight*sample.bottomOutgoing;
            out.absorbed+=weight*sample.absorbed;out.balanceResidual+=weight*sample.balanceResidual;
            if (out.layers.empty()) {
                out.layers=sample.layers;
                for (auto& layer:out.layers) {
                    layer.topFlux=layer.bottomFlux=layer.absorbed=layer.volumeIntegral=layer.integrationResidual=layer.sourceWork=0;
                    layer.lossByZ.clear();layer.lossByZX.clear();layer.lossByZY.clear();layer.lossDensity.clear();
                    for (auto& material:layer.byMaterial) material.electric=material.magnetic=material.volumeIntegral=0;
                }
            }
            for (std::size_t i=0;i<sample.layers.size();++i) {
                auto& a=out.layers[i];const auto& b=sample.layers[i];
                a.topFlux+=weight*b.topFlux;a.bottomFlux+=weight*b.bottomFlux;a.absorbed+=weight*b.absorbed;
                a.sourceWork+=weight*b.sourceWork;a.volumeIntegral+=weight*b.volumeIntegral;
                a.integrationResidual+=weight*b.integrationResidual;
                addVector(a.lossByZ,b.lossByZ);addVector(a.lossByZX,b.lossByZX);
                addVector(a.lossByZY,b.lossByZY);addVector(a.lossDensity,b.lossDensity);
                for (std::size_t m=0;m<a.byMaterial.size();++m) {
                    a.byMaterial[m].electric+=weight*b.byMaterial[m].electric;
                    a.byMaterial[m].magnetic+=weight*b.byMaterial[m].magnetic;
                    a.byMaterial[m].volumeIntegral+=weight*b.byMaterial[m].volumeIntegral;
                }
            }
        }
        const auto geometry=makeStackBuilder(mState).geometry();
        const Real area=geometry.lattice.periodXUm*geometry.lattice.periodYUm;
        const Real normalization=out.suppliedPower>0?1/out.suppliedPower:std::numeric_limits<Real>::quiet_NaN();
        out.radiativeEfficiency=(out.topOutgoing+out.bottomOutgoing)*normalization;
        out.absorbedFraction=out.absorbed*normalization;
        for (auto& layer:out.layers) {
            layer.fraction=area*layer.absorbed*normalization;
            for (auto& material:layer.byMaterial) material.fraction=area*material.volumeIntegral*normalization;
        }
        if (referenceSelf) for (std::size_t i=0;i<sources.size();++i) {
            const Real reference=out.referenceSelfResponse[i].real();
            out.emissionEnhancement.push_back(reference<0?out.response(i,i).real()/reference:std::numeric_limits<Real>::quiet_NaN());
        }
        return out;
    }
    return sourceAtBloch(sources,bloch,options,referenceSelf,nullptr,1);
}

DipoleRadiation RcwaSolver::solveDipoleRadiation(const CurrentSource& source,
    std::array<int,2> points,bool collectBottom,Real numericalAperture) const {
    const auto [nx,ny]=points;
    if(nx<2 || ny<2 || nx>512 || ny>512)
        throw std::invalid_argument("dipole radiation needs 2..512 Bloch points on each axis");
    if(source.profile!=SourceProfile::Point || source.fourierTransform ||
       !source.orders.empty() || !source.coefficients.empty())
        throw std::invalid_argument("dipole radiation requires a point current");
    const auto index=[&](const Material& m) {
        const auto [e,u]=m.tensors(mState.wavelengthUm);
        const auto eps=isotropicScalar(e,"dipole epsilon"),mu=isotropicScalar(u,"dipole mu");
        if(eps.imag()!=0 || mu.imag()!=0 || eps.real()<=0 || mu.real()<=0)
            throw std::invalid_argument("dipole ports and reference host must be positive and lossless");
        return std::sqrt(eps.real()*mu.real());
    };
    const auto nt=index(mState.superstrate),nb=index(mState.substrate);
    requireFinite(numericalAperture,"numerical aperture");
    if(numericalAperture<0 || numericalAperture>(collectBottom?nb:nt))
        throw std::invalid_argument("numerical aperture must lie in [0, collection index]");
    const Material* host=source.host?&*source.host:nullptr;
    const auto thickness=finiteLayerThicknesses(mState.layers);
    Real z=0;
    for(std::size_t i=0;i<thickness.size();++i) {
        if(source.positionUm.z>z && source.positionUm.z<z+thickness[i]) {
            if(const auto* layer=std::get_if<UniformLayer>(&mState.layers[i])) {
                index(layer->material);
                if(host) {
                    const auto a=host->tensors(mState.wavelengthUm);
                    const auto b=layer->material.tensors(mState.wavelengthUm);
                    if(a.first.v!=b.first.v || a.second.v!=b.second.v)
                        throw std::invalid_argument("explicit dipole host disagrees with uniform source layer");
                }
                host=&layer->material;
            }
        }
        z+=thickness[i];
    }
    if(!host) throw std::invalid_argument("a dipole outside a uniform layer interior needs Host");
    const auto nh=index(*host);
    const auto geometry=makeStackBuilder(mState).geometry();
    const double dx=mState.wavelengthUm/geometry.lattice.periodXUm;
    const double dy=mState.wavelengthUm/geometry.lattice.periodYUm;
    struct Circle {double x,y,r;};
    std::vector<Circle> circles;
    std::vector<double> xcuts{-.5,.5};
    const auto cut=[](auto& cuts,double v) {if(v>-.5 && v<.5) cuts.push_back(v);};
    // Fold each retained light cone into the first Brillouin zone. Include
    // the pupil rim so that no quadrature panel straddles the aperture.
    for(auto h:geometry.basis.orders) {
        for(double r:std::set<Real>{nt,nb,nh,numericalAperture}) {
            if(r<=0) continue;
            const double x=-double(h.m),y=-double(h.n);
            const double a=std::max(0.,std::abs(y)-.5)*dy;
            if(a>=r || std::hypot(std::max(0.,std::abs(x)-.5)*dx,a)>=r) continue;
            circles.push_back({x,y,r});
            for(double d:{a,(std::abs(y)+.5)*dy}) if(d<r) {
                const auto extent=std::sqrt((r-d)*(r+d))/dx;
                cut(xcuts,x-extent);cut(xcuts,x+extent);
            }
        }
    }
    // Midpoints in the transformed coordinate resolve inverse-square-root
    // light-line singularities without ever placing a node at a panel end.
    const auto panels=[](std::vector<double> cuts,int resolution,const auto& visit) {
        std::sort(cuts.begin(),cuts.end());
        for(std::size_t j=1;j<cuts.size();++j) {
            const double width=cuts[j]-cuts[j-1];
            if(width<=8*std::numeric_limits<Real>::epsilon()) continue;
            const int count=std::max(4,static_cast<int>(std::ceil(width*resolution)));
            const double dt=std::acos(-1.)/count;
            for(int i=0;i<count;++i) {
                const double t=(i+.5)*dt;
                visit(cuts[j-1]+width*.5*(1-std::cos(t)),width*.5*dt*std::sin(t));
            }
        }
    };
    DipoleRadiation out;
    AbsorptionOptions options;
    options.quadrature.orders={1,1,1};
    const std::vector<CurrentSource> sources{source};
    panels(xcuts,nx,[&](double x,double wx) {
        std::vector<double> ycuts{-.5,.5};
        for(const auto& c:circles) {
            const auto d=std::abs(x-c.x)*dx;
            if(d>=c.r) continue;
            const auto extent=std::sqrt((c.r-d)*(c.r+d))/dy;
            cut(ycuts,c.y-extent);cut(ycuts,c.y+extent);
        }
        panels(std::move(ycuts),ny,[&](double y,double wy) {
            const Real w=static_cast<Real>(wx*wy);
            const auto sample=sourceAtBloch(sources,
                {static_cast<Real>(x),static_cast<Real>(y)},options,true,&out,w);
            out.supplied+=w*sample.suppliedPower;
            out.reference-=Real{.5}*w*sample.referenceSelfResponse.front().real();
            out.top+=w*sample.topOutgoing;out.bottom+=w*sample.bottomOutgoing;
            out.absorbed+=w*sample.absorbed;
        });
    });
    requirePositive(out.reference,"sampled homogeneous dipole reference power");
    requirePositive(out.supplied,"dipole supplied power");
    out.angularResidual=out.top+out.bottom;
    for(const auto& ray:out.rays) {
        out.angularResidual-=ray.power;
        if(ray.bottom==collectBottom && numericalAperture>0 &&
           std::hypot(ray.kx,ray.ky)<=numericalAperture) out.collected+=ray.power;
    }
    return out;
}

SourceObservables RcwaSolver::sourceAtBloch(const std::vector<CurrentSource>& sources,
    std::array<Real,2> bloch,const AbsorptionOptions& options,bool referenceSelf,
    DipoleRadiation* radiation,Real weight) const {
    const ComputationScope scope(mState.computation);
    auto state=mState;
    state.layers=splitLayersAtSources(mState.layers,sources);
    const StackBuilder builder = makeStackBuilder(state);
    const auto cache=builder.makePeriodicTensorCache(state.wavelengthUm);
    const auto stack=builder.prepare(state.wavelengthUm,0,0,state.superstrate,state.substrate,
        &cache,true,nullptr,bloch[0],bloch[1]);
    const auto thickness=finiteLayerThicknesses(state.layers);
    const auto originalThickness=finiteLayerThicknesses(mState.layers);
    std::vector<Real> boundaries{0};
    for (Real d:thickness) boundaries.push_back(boundaries.back()+d);
    const auto n=stack.basis.size(), count=sources.size();
    const Real area=stack.lattice.periodXUm*stack.lattice.periodYUm;
    std::vector<Matrix> jumps(boundaries.size()), individual;
    std::vector<std::size_t> at;
    std::vector<const Material*> hosts;
    for (std::size_t j=0;j<count;++j) {
        const auto& source=sources[j];
        const auto boundary=static_cast<std::size_t>(std::lower_bound(boundaries.begin(),boundaries.end(),source.positionUm.z)-boundaries.begin());
        if (boundary>=boundaries.size() || std::abs(boundaries[boundary]-source.positionUm.z)>1e-12)
            throw std::logic_error("source split did not create an interface");
        const Material* host=source.host?&*source.host:nullptr;
        Real z=0;
        for (std::size_t i=0;!host && i<mState.layers.size();++i) {
            if (source.positionUm.z>z && source.positionUm.z<z+originalThickness[i])
                if (const auto* layer=std::get_if<UniformLayer>(&mState.layers[i])) host=&layer->material;
            z+=originalThickness[i];
        }
        if (referenceSelf && !host) throw std::invalid_argument("reference self response requires an explicit Host at interfaces or in patterned layers");
        individual.push_back(sourceFieldJump(source,stack,state.wavelengthUm,host));
        if (jumps[boundary].empty()) jumps[boundary]=Matrix(4*n,count);
        jumps[boundary].setBlock(0,j,individual.back());
        at.push_back(boundary); hosts.push_back(host);
    }
    const Matrix zero(2*n,count);
    const auto solutions=solveStackAmplitudes(stack,zero,zero,jumps);
    const auto select=[&](std::optional<std::size_t> column) {
        const auto reduce=[&](const Matrix& m) {
            if (column) return m.block(0,*column,m.rows(),1);
            Matrix result(m.rows(),1);
            for (std::size_t r=0;r<m.rows();++r)
                for (std::size_t c=0;c<m.cols();++c) result(r,0)+=m(r,c);
            return result;
        };
        StackAmplitudes result;
        result.reflected=reduce(solutions.reflected);result.transmitted=reduce(solutions.transmitted);
        for (const auto& m:solutions.layerDownTop) result.layerDownTop.push_back(reduce(m));
        for (const auto& m:solutions.layerUpBottom) result.layerUpBottom.push_back(reduce(m));
        for (const auto& m:solutions.aperture) result.aperture.push_back(m.empty()?Matrix{}:reduce(m));
        for (const auto& m:solutions.interfaceAbove) result.interfaceAbove.push_back(reduce(m));
        for (const auto& m:solutions.interfaceBelow) result.interfaceBelow.push_back(reduce(m));
        return result;
    };
    PowerAnalysis analysis(state,stack,cache,select(std::nullopt));
    SourceObservables out;
    const auto upperFlux=analysis.flux(-1,0);
    const auto lowerFlux=analysis.flux(static_cast<int>(state.layers.size()),0);
    out.topOutgoing=-area*upperFlux.net;
    out.bottomOutgoing=area*lowerFlux.net;
    if(radiation) {
        // d(kx/k0) d(ky/k0) = n |kz/k0| dOmega for a lossless port.
        const auto emit=[&](bool bottom,const std::vector<Real>& power,const LayerModes& modes) {
            for(std::size_t h=0;h<n;++h) {
                const auto kz=modes.gamma[(bottom?0:2*n)+h];
                if(kz.imag()!=0 || kz.real()==0) continue;
                const Real x=stack.Kx[h].real(),y=stack.Ky[h].real(),z=std::abs(kz.real());
                const Real kt=std::hypot(x,y);
                const Real solid=weight*state.wavelengthUm*state.wavelengthUm/(area*z*std::hypot(kt,z));
                const Real p=(bottom?1:-1)*area*weight*power[h];
                requirePositive(solid,"radiation quadrature solid angle");
                requireFinite(p,"radiation angular power");
                radiation->rays.push_back({bottom,stack.basis.orders[h],x,y,
                    std::atan2(kt,z)*180/pi,std::atan2(y,x)*180/pi,solid,p});
            }
        };
        emit(false,upperFlux.backwardOrders,stack.media.front());
        emit(true,lowerFlux.forwardOrders,stack.media.back());
    }
    const auto original = sourceSplitLayerMap(originalThickness, sources);
    out.layers = refineAbsorption(options, mState.layers.size(),
        [&](const AbsorptionOptions& q, const std::vector<bool>& active) {
            auto splitOptions = q;
            splitOptions.layers.clear();
            std::vector<bool> selected;
            for (const auto i : original) {
                splitOptions.layers.push_back(q.layers[i]);
                selected.push_back(active[i]);
            }
            return mergeAbsorptionPieces(integrateLayerAbsorptionFixed(analysis, splitOptions, selected),
                                         original, mState.layers.size());
        }, [&](std::size_t layer) {
            return absorptionRefinementAxes(mState.layers[layer], originalThickness[layer], stack);
        });
    for (const auto& layer:out.layers) out.absorbed+=area*layer.absorbed;
    out.response=Matrix(count,count);
    for (std::size_t column=0;column<count;++column) {
        analysis.amplitudes=select(column);
        for (std::size_t row=0;row<count;++row) {
            const auto b=at[row];
            Matrix above,below;
            const bool upperConductor=b>0 && bool(stack.media[b].conductor);
            const bool lowerConductor=b<state.layers.size() && bool(stack.media[b+1].conductor);
            if (!analysis.amplitudes.interfaceAbove.empty()) {
                above=analysis.amplitudes.interfaceAbove[b];
                below=analysis.amplitudes.interfaceBelow[b];
            } else {
                if (!upperConductor) above=analysis.state(static_cast<int>(b)-1,b?thickness[b-1]:0,true,true);
                if (!lowerConductor) below=analysis.state(static_cast<int>(b),0,true,true);
                const auto injected=jumps[b].block(0,column,4*n,1);
                if (upperConductor) above=below-injected;
                if (lowerConductor) below=above+injected;
            }
            const auto& jump=individual[row];
            for (std::size_t h=0;h<n;++h) {
                const auto average=[&](std::size_t c) {return Real{.5}*(above(c*n+h,0)+below(c*n+h,0));};
                out.response(row,column)+=area*(-std::conj(jump(3*n+h,0))*average(0)+
                    std::conj(jump(2*n+h,0))*average(1)+std::conj(jump(n+h,0))*average(2)-
                    std::conj(jump(h,0))*average(3));
            }
        }
    }
    for (std::size_t i=0;i<count;++i) {
        Complex work{};
        for (std::size_t j=0;j<count;++j) work+=out.response(i,j);
        out.sourcePower.push_back(-Real{.5}*work.real());out.suppliedPower+=out.sourcePower.back();
    }
    out.balanceResidual=out.suppliedPower-out.topOutgoing-out.bottomOutgoing-out.absorbed;
    const Real nan=std::numeric_limits<Real>::quiet_NaN();
    out.radiativeEfficiency=out.suppliedPower>0?(out.topOutgoing+out.bottomOutgoing)/out.suppliedPower:nan;
    out.absorbedFraction=out.suppliedPower>0?out.absorbed/out.suppliedPower:nan;
    for (auto& layer:out.layers) {
        layer.sourceWork=layer.absorbed-layer.topFlux+layer.bottomFlux;
        layer.fraction=out.suppliedPower>0?area*layer.absorbed/out.suppliedPower:nan;
        for (auto& material:layer.byMaterial)
            material.fraction=out.suppliedPower>0?area*material.volumeIntegral/out.suppliedPower:nan;
    }
    if (referenceSelf) for (std::size_t i=0;i<count;++i) {
        auto reference=*this;
        reference.mState.superstrate=*hosts[i];reference.mState.substrate=*hosts[i];
        reference.mState.layers.clear();
        reference.mState.periodUm=Vec2{stack.lattice.periodXUm,stack.lattice.periodYUm};
        auto referenceOptions=options;referenceOptions.layers.clear();referenceOptions.storeDensity=false;
        auto referenceSource=sources[i];referenceSource.positionUm.z=0;referenceSource.host=*hosts[i];
        const auto result=reference.solveSourceObservables({referenceSource},bloch,referenceOptions,false);
        const auto value=result.response(0,0);
        out.referenceSelfResponse.push_back(value);
        out.scatteredSelfResponse.push_back(out.response(i,i)-value);
        out.emissionEnhancement.push_back(value.real()<0?out.response(i,i).real()/value.real():std::numeric_limits<Real>::quiet_NaN());
    }
    return out;
}

Matrix ModeSolution::fields(std::size_t mode,const std::vector<Vec3>& points,bool periodicPart) const {
    if(mode>=effectiveIndices.size()) throw std::out_of_range("mode index out of range");
    if(!finite[mode]) throw std::invalid_argument("mode has no finite resolved Bloch exponent");
    const auto n=basis.size(),p=2*n;
    const auto thickness=finiteLayerThicknesses(layers);
    StackAmplitudes amplitudes;
    if(repeatedCell) {
        if(!isFinite(multipliers[mode])||std::abs(multipliers[mode])==0)
            throw std::runtime_error("Bloch multiplier cannot be represented for field reconstruction");
        const Matrix top=portModes.block(0,mode,p,1);
        const Matrix bottom=multipliers[mode]*portModes.block(p,mode,p,1);
        amplitudes=solveStackAmplitudes(stack,top,bottom,{});
    }
    std::vector<FieldLayerOperators> ops;
    for(std::size_t i=0;i<layers.size();++i)
        ops.push_back(buildFieldLayerOperators(layers[i],basis,wavelengthUm,&tensors[i],fieldReconstruction));
    std::vector<Matrix> aperture(layers.size());
    if(repeatedCell) for(std::size_t i=0;i<layers.size();++i) if(stack.media[i+1].conductor) {
        const auto group=i-stack.media[i+1].conductorGroupOffset;
        aperture[i]=conductorAmplitudes(*stack.media[i+1].conductor,amplitudes.layerDownTop[group],amplitudes.layerUpBottom[group]);
    }
    Matrix out(points.size(),6);
    const PointPhaseCache phases(points,stack,wavelengthUm);

    std::map<Real,FieldHarmonicState> depthFields;
    for(std::size_t index=0;index<points.size();++index) {
        const auto point=points[index];
        requireFinite(point.x,"mode field x");requireFinite(point.y,"mode field y");requireFinite(point.z,"mode field z");
        Real z=point.z,cell=0;
        if(repeatedCell) {cell=std::floor(z/periodZUm);z-=cell*periodZUm;}
        std::size_t layer=0;Real local=z;
        if(repeatedCell) {
            while(layer+1<layers.size() && local>=thickness[layer]) {local-=thickness[layer];++layer;}
        }
        Complex factor=1;
        if(periodicPart) factor=std::exp(-iu*twoPi/wavelengthUm*((repeatedCell?effectiveIndices[mode]*z:Complex{})+
            stack.Kx[stack.centerIdx]*point.x+stack.Ky[stack.centerIdx]*point.y));
        else if(repeatedCell) factor=std::exp(iu*twoPi/wavelengthUm*effectiveIndices[mode]*(cell*periodZUm));
        if(!isFinite(factor)) throw std::overflow_error("Bloch field growth exceeds numeric range");
        if(repeatedCell && stack.media[layer+1].conductor) {
            const auto value=conductorFieldAt(*stack.media[layer+1].conductor,aperture[layer],point.x,point.y,local);
            for(std::size_t c=0;c<6;++c) out(index,c)=factor*value[c];
            continue;
        }
        auto found=depthFields.find(z);
        if(found==depthFields.end()) {
            const Matrix state=repeatedCell?fieldStateCoefficients(stack,amplitudes,thickness,{static_cast<int>(layer),local},wavelengthUm):
                std::exp(iu*twoPi/wavelengthUm*effectiveIndices[mode]*(periodicPart?Real{0}:z))*tangentialModes.block(0,mode,4*n,1);
            auto fields=harmonicFieldComponents(state,ops[layer],stack.Kx.values(),stack.Ky.values(),n,{true,true,true,true,true,true});
            found=depthFields.emplace(z,std::move(fields)).first;
        }
        const auto& f=found->second;
        const auto value=synthesizeFieldValue(f,n,[&](std::size_t h) {
            return factor*(phases.active()
                ? phases.phases.phase(phases.xIndex[index],phases.yIndex[index],h)
                : std::exp(iu*twoPi/wavelengthUm*(stack.Kx[h]*point.x+stack.Ky[h]*point.y)));
        },allFields,ops[layer],point.x,point.y);
        const std::array<Complex,6> physical{value.Ex,value.Ey,value.Ez,value.Hx,value.Hy,value.Hz};
        for(std::size_t c=0;c<6;++c) out(index,c)=physical[c];
        for(std::size_t c=0;c<6;++c) if(!isFinite(out(index,c))) throw std::overflow_error("mode field exceeds numeric range");
    }
    return out;
}

std::vector<DiffractionJonesResult> samplePreparedDiffractionJones(
    const SolverState& state, const PreparedStack& stack, const SMatrix& scattering,
    std::optional<bool> incidentSide, HarmonicIndex incidentOrder) {
    if (!incidentSide.has_value()) {
        auto top = samplePreparedDiffractionJones(state, stack, scattering, false, incidentOrder);
        auto bottom = samplePreparedDiffractionJones(state, stack, scattering, true, incidentOrder);
        top.reserve(top.size() + bottom.size());
        top.insert(top.end(), std::make_move_iterator(bottom.begin()),
                   std::make_move_iterator(bottom.end()));
        return top;
    }
    const bool fromBottom = *incidentSide;
    rejectExactRayleighCutoff(stack);
    const auto n = stack.basis.size();
    const auto input = incidentHarmonic(stack,incidentOrder);
    const auto exterior = [&](bool bottom) {
        const auto [e, m] = (bottom ? state.substrate : state.superstrate).tensors(state.wavelengthUm);
        return std::pair{isotropicScalar(e, "Jones exterior epsilon"),
                         isotropicScalar(m, "Jones exterior mu")};
    };
    const auto [inputEps, inputMu] = exterior(fromBottom);
    if (inputEps.imag() != 0 || inputMu.imag() != 0 || inputEps.real() <= 0 || inputMu.real() <= 0)
        throw std::invalid_argument("Jones incidence requires a positive lossless isotropic port");
    const auto& inputModes = fromBottom ? stack.media.back() : stack.media.front();
    const auto inputOffset = fromBottom ? 2*n : 0;
    const Complex inputKz = inputModes.gamma[inputOffset + input];
    if (std::abs(inputKz.imag()) > 1e-12 || std::abs(inputKz.real()) <= 1e-12)
        throw std::invalid_argument("Jones incident order must be propagating");
    const auto channelScale = [&](const LayerModes& modes, std::size_t offset,
                                   std::size_t h, int pol, Complex eps, Complex mu) {
        const auto column = offset + pol*n + h;
        return physicalChannelScale(modes, n, h, column, physicalPlaneWaveTangentialState(
            stack.Kx[h], stack.Ky[h], modes.gamma[column], eps, mu, pol == 0));
    };
    std::array<Complex, 2> inputScale;
    for (int p=0; p<2; ++p)
        inputScale[p] = channelScale(inputModes, inputOffset, input, p, inputEps, inputMu);
    const Real inputFlux = std::abs(inputKz.real()/inputMu.real());
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    std::vector<DiffractionJonesResult> result;
    result.reserve(2*n);
    for (bool reflected : {true, false}) {
        const bool bottom = reflected == fromBottom;
        const auto& modes = bottom ? stack.media.back() : stack.media.front();
        const auto offset = bottom ? 0 : 2*n;
        const auto [eps, mu] = exterior(bottom);
        const Matrix& block = fromBottom ? (reflected ? scattering.S22 : scattering.S12)
                                        : (reflected ? scattering.S11 : scattering.S21);
        for (std::size_t h=0; h<n; ++h) {
            DiffractionJonesResult row;
            row.order = stack.basis.orders[h]; row.fromBottom = fromBottom; row.reflected = reflected;
            row.kNormalized = {stack.Kx[h], stack.Ky[h], modes.gamma[offset+h]};
            const auto kz = row.kNormalized[2];
            const Real kt = std::hypot(stack.Kx[h].real(), stack.Ky[h].real());
            row.propagating = std::abs(kz.imag()) < 1e-12 && std::abs(kz.real()) > 1e-12;
            row.thetaDeg = row.propagating ? std::atan2(kt, std::abs(kz.real()))*180/pi : nan;
            row.phiDeg = kt > 1e-14 ? std::atan2(stack.Ky[h].real(), stack.Kx[h].real())*180/pi : 0;
            const bool radiative = row.propagating && eps.imag() == 0 && mu.imag() == 0 &&
                                   eps.real() > 0 && mu.real() > 0;
            const bool lossless = eps.imag() == 0 && mu.imag() == 0 &&
                                  eps.real() > 0 && mu.real() > 0;
            if (!lossless) {
                row.efficiency.fill(nan);
                row.polarizationEfficiency.fill(nan);
            }
            const Real powerScale = radiative ? std::sqrt(std::abs(kz.real()/mu.real())/inputFlux) : nan;
            for (int p=0; p<2; ++p) {
                const auto outputScale = channelScale(modes, offset, h, p, eps, mu);
                for (int q=0; q<2; ++q) {
                    row.jones[2*p+q] = block(p*n+h, q*n+input)*inputScale[q]/outputScale;
                    row.powerJones[2*p+q] = radiative ? row.jones[2*p+q]*powerScale : Complex{nan,nan};
                    if (radiative) {
                        row.polarizationEfficiency[2*p+q] = std::norm(row.powerJones[2*p+q]);
                        row.efficiency[q] += row.polarizationEfficiency[2*p+q];
                    }
                }
            }
            const Vector3 s = kt > 1e-14
                ? Vector3{-stack.Ky[h]/kt, stack.Kx[h]/kt, 0} : Vector3{0, 1, 0};
            auto p = cross(s, row.kNormalized);
            for (auto& v : p) v /= outgoingSqrt(eps*mu);
            for (std::size_t q = 0; q < 2; ++q) {
                Vector3 e;
                for (std::size_t c = 0; c < 3; ++c) {
                    e[c] = row.jones[q]*s[c] + row.jones[2+q]*p[c];
                    row.electric[2*c+q] = e[c];
                }
                const auto magnetic = cross(row.kNormalized, e);
                for (std::size_t c = 0; c < 3; ++c) row.magnetic[2*c+q] = magnetic[c]/mu;
            }
            result.push_back(row);
        }
    }
    return result;
}

std::vector<DiffractionJonesResult> RcwaSolver::solveDiffractionJones(
    std::optional<bool> fromBottom, HarmonicIndex incidentOrder) const {
    const ComputationScope scope(mState.computation);
    const auto stack = prepareStackFromState(mState);
    const auto scattering = computeStackSmatrix(stack.media);
    return samplePreparedDiffractionJones(mState, stack, scattering, fromBottom, incidentOrder);
}

Complex fieldOverlap(const std::vector<Complex> &first, const std::vector<Complex> &second,
                     const std::vector<Real> &weights, Vec3 normal, bool reciprocity) {
    if (first.size() != second.size() ||
        first.size() != checkedProduct(weights.size(), 6, "field samples")) {
        throw std::invalid_argument("fields must contain six components per sample");
    }
    requireFinite(normal.x, "normal.x");
    requireFinite(normal.y, "normal.y");
    requireFinite(normal.z, "normal.z");
    for (auto value : first)
        requireFinite(value, "first field");
    for (auto value : second)
        requireFinite(value, "second field");
    Complex result{};
    for (std::size_t p = 0; p < weights.size(); ++p) {
        requireFinite(weights[p], "weight");
        const auto at = [&](const std::vector<Complex> &values, std::size_t component) {
            return values[6 * p + component];
        };
        const Complex ax = at(first, 0), ay = at(first, 1), az = at(first, 2);
        const Complex ahx = at(first, 3), ahy = at(first, 4), ahz = at(first, 5);
        const Complex bx = at(second, 0), by = at(second, 1), bz = at(second, 2);
        const Complex bhx = at(second, 3), bhy = at(second, 4), bhz = at(second, 5);
        Complex vx, vy, vz;
        if (reciprocity) {
            vx = ay * bhz - az * bhy - (by * ahz - bz * ahy);
            vy = az * bhx - ax * bhz - (bz * ahx - bx * ahz);
            vz = ax * bhy - ay * bhx - (bx * ahy - by * ahx);
        } else {
            vx =
                (ay * std::conj(bhz) - az * std::conj(bhy) + std::conj(by) * ahz - std::conj(bz) * ahy) /
                Real{4};
            vy =
                (az * std::conj(bhx) - ax * std::conj(bhz) + std::conj(bz) * ahx - std::conj(bx) * ahz) /
                Real{4};
            vz =
                (ax * std::conj(bhy) - ay * std::conj(bhx) + std::conj(bx) * ahy - std::conj(by) * ahx) /
                Real{4};
        }
        result += weights[p] * (normal.x * vx + normal.y * vy + normal.z * vz);
    }
    return result;
}

LeastSquaresResult projectModes(const Matrix &samples, const Matrix &basis, std::size_t components,
                                const std::vector<Real> &weights, Real rcond) {
    if (!components || samples.cols() != components || basis.rows() != samples.size() ||
        (!weights.empty() && weights.size() != samples.rows()))
        throw std::invalid_argument("sample and basis dimensions differ");
    if (weights.empty())
        return leastSquares(basis, Matrix(samples.size(), 1, samples.data()), rcond);
    Matrix a = basis, b(samples.size(), 1, samples.data());
    for (std::size_t p = 0; p < samples.rows(); ++p) {
        const Real w = weights[p];
        requirePositive(w, "projection weight");
        const Real scale = std::sqrt(w);
        for (std::size_t c = 0; c < components; ++c) {
            const auto r = p * components + c;
            b(r, 0) *= scale;
            for (std::size_t j = 0; j < a.cols(); ++j)
                a(r, j) *= scale;
        }
    }
    return leastSquares(a, b, rcond);
}
LeastSquaresResult projectFieldSamples(const std::vector<Vec2> &points, const Matrix &electric,
                                       const std::vector<HarmonicIndex> &orders, Vec2 period,
                                       std::array<Complex, 2> bloch, const std::vector<Real> &weights,
                                       bool quadrature) {
    requirePositive(period.x, "period x");
    requirePositive(period.y, "period y");
    requireFinite(bloch[0], "Bloch x");
    requireFinite(bloch[1], "Bloch y");
    std::set<std::pair<int, int>> unique;
    for (auto h : orders)
        unique.emplace(h.m, h.n);
    if (points.empty() || orders.empty() || unique.size() != orders.size() ||
        electric.rows() != points.size() || electric.cols() == 0 ||
        (!weights.empty() && weights.size() != points.size()))
        throw std::invalid_argument("field projection dimensions or orders invalid");
    Matrix a(points.size(), orders.size()), b = electric;
    Real sum = 0;
    for (std::size_t p = 0; p < points.size(); ++p) {
        requireFinite(points[p].x, "point x");
        requireFinite(points[p].y, "point y");
        const Real w = weights.empty() ? 1 : weights[p];
        requirePositive(w, "projection weight");
        sum += w;
        for (std::size_t c = 0; c < electric.cols(); ++c) {
            requireFinite(b(p, c), "electric sample");
            b(p, c) *= std::sqrt(w);
        }
        for (std::size_t j = 0; j < orders.size(); ++j)
            a(p, j) = std::sqrt(w) *
                      boundedExp(iu * twoPi *
                                 (points[p].x * (Complex{Real(orders[j].m)} + bloch[0]) / period.x +
                                  points[p].y * (Complex{Real(orders[j].n)} + bloch[1]) / period.y));
    }
    auto out = leastSquares(a, b);
    if (!quadrature) {
        if (out.rank < orders.size())
            throw std::invalid_argument("samples do not resolve requested orders");
        return out;
    }
    const Real area = period.x * period.y;
    if (weights.empty() || std::abs(sum - area) > Real{1e-8} + Real{1e-10} * area)
        throw std::invalid_argument("quadrature weights must integrate one cell");
    out.coefficients = Matrix(orders.size(), electric.cols());
    for (std::size_t j = 0; j < orders.size(); ++j)
        for (std::size_t p = 0; p < points.size(); ++p) {
            const auto dual =
                boundedExp(-iu * twoPi *
                           (points[p].x * (Complex{Real(orders[j].m)} + bloch[0]) / period.x +
                            points[p].y * (Complex{Real(orders[j].n)} + bloch[1]) / period.y)) *
                weights[p] / area;
            for (std::size_t c = 0; c < electric.cols(); ++c)
                out.coefficients(j, c) += dual * electric(p, c);
        }
    const auto residual = a * out.coefficients - b;
    Real nr = 0, nb = 0;
    for (auto v : residual.data())
        nr = std::hypot(nr, std::abs(v));
    for (auto v : b.data())
        nb = std::hypot(nb, std::abs(v));
    out.relativeResidual = nr / std::max(nb, std::numeric_limits<Real>::min());
    out.condition = out.singularValues.back() == 0
                        ? std::numeric_limits<Real>::infinity()
                        : out.singularValues.front() / out.singularValues.back();
    return out;
}

PowerDensity fieldPowerDensity(const FieldValue& field,
    const std::pair<Tensor3,Tensor3>& tensors, Real wavelength) {
    requirePositive(wavelength,"wavelength");
    return density(field,&tensors,wavelength);
}

PreparedFieldResponse samplePreparedFieldResponse(const SolverState& s, const PreparedStack& stack,
    const PeriodicTensorCache& cache, const std::vector<Vec3>& points,
    const Matrix& top, const Matrix& bottom) {
    const ComputationScope scope(s.computation);
    const auto n = stack.basis.size(), channels = 2*n;
    if (top.rows() != channels || bottom.rows() != channels || top.cols() != bottom.cols() || !top.cols())
        throw std::invalid_argument("field response ports must have matching columns and 2N rows");
    for (const auto& modes : stack.media)
        if (modes.conductor) throw std::invalid_argument("field response does not support ideal conductor apertures");
    PreparedFieldResponse result;
    if (points.empty()) return result;
    // Group exact depths, retaining caller order in the output. Only one
    // depth's harmonic response is resident, including for unstructured clouds.
    std::map<Real,std::vector<std::size_t>> depthPoints;
    for (std::size_t i=0;i<points.size();++i) {
        requireFinite(points[i].x,"point_x");requireFinite(points[i].y,"point_y");requireFinite(points[i].z,"point_z");
        depthPoints[points[i].z].push_back(i);
    }
    result.fields.resize(points.size());result.materials.resize(points.size());
    const auto amplitudes = solveStackAmplitudes(stack,top,bottom,{});
    const auto thickness = finiteLayerThicknesses(s.layers);
    const auto layers = buildFieldLayerOperators(s.layers,stack.basis,s.wavelengthUm,
        cache.empty() ? nullptr : &cache,s.fieldReconstruction);
    const auto upper = buildFieldLayerOperators(UniformLayer{s.superstrate,0},stack.basis,s.wavelengthUm,nullptr);
    const auto lower = buildFieldLayerOperators(UniformLayer{s.substrate,0},stack.basis,s.wavelengthUm,nullptr);
    const FieldComponentMask mask{true,true,true,true,true,true};
    const PointPhaseCache phaseCache(points,stack,s.wavelengthUm);
    for (const auto& [z,indices] : depthPoints) {
        const auto depth = locateGlobalDepth(thickness,z);
        const auto& ops = operatorsForDepth(layers,depth,upper,lower);
        const LayerModes* modes;
        const Matrix *down, *up;
        Real upperZ = depth.zLocalUm, lowerZ = depth.zLocalUm;
        if (depth.region == LocatedRegion::Superstrate) {
            modes = &stack.media.front(); down = &top; up = &amplitudes.reflected;
        } else if (depth.region == LocatedRegion::Substrate) {
            modes = &stack.media.back(); down = &amplitudes.transmitted; up = &bottom;
        } else {
            const auto layer = depth.layerIndex;
            modes = &stack.media[layer+1]; down = &amplitudes.layerDownTop[layer]; up = &amplitudes.layerUpBottom[layer];
            lowerZ -= thickness[layer];
        }
        Matrix modal(2*channels,top.cols());
        for (std::size_t mode = 0; mode < channels; ++mode) {
            const auto forward = boundedExp(iu*twoPi/s.wavelengthUm*modes->gamma[mode]*upperZ);
            const auto backward = boundedExp(iu*twoPi/s.wavelengthUm*modes->gamma[channels+mode]*lowerZ);
            for (std::size_t col = 0; col < top.cols(); ++col) {
                modal(mode,col) = (*down)(mode,col)*forward;
                modal(channels+mode,col) = (*up)(mode,col)*backward;
            }
        }
        const auto state = modalStateCoefficients(*modes,modal);
        const auto harmonics = harmonicFieldComponents(state,ops,
            stack.Kx.values(),stack.Ky.values(),n,mask);
        std::vector<Complex> phases(n);
        for (const auto index:indices) {
            const auto point=points[index];
            const auto* material=depth.region==LocatedRegion::Superstrate?&s.superstrate:
                depth.region==LocatedRegion::Substrate?&s.substrate:materialAt(s.layers[depth.layerIndex],point.x,point.y);
            if (!material) throw std::invalid_argument("field response requires local material geometry");
            result.materials[index]=material->tensors(s.wavelengthUm);
            for (std::size_t h=0;h<n;++h)
                phases[h]=phaseCache.active()?phaseCache.phases.phase(phaseCache.xIndex[index],phaseCache.yIndex[index],h):
                    std::exp(iu*twoPi/s.wavelengthUm*(stack.Kx[h]*point.x+stack.Ky[h]*point.y));
            result.fields[index]=synthesizeFieldResponse(harmonics,n,
                [&](std::size_t h) {return phases[h];},ops,point.x,point.y);
        }
    }
    return result;
}

}
