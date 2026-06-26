#include "rcwa/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "rcwa/fourier.hpp"
#include "rcwa/layer.hpp"
#include "rcwa/solver.hpp"

namespace rcwa {

// Geometry owns the allocation path from user layer specs to modal stack data.
namespace {
void validate_adaptive_grating_controls(Real fill_step_tolerance,
                                        int min_slices,
                                        int max_slices,
                                        const char* context) {
    if (!(fill_step_tolerance > Real{0.0}) || !std::isfinite(fill_step_tolerance)) {
        throw std::invalid_argument(std::string(context) +
            " fill_step_tolerance must be positive and finite");
    }
    if (min_slices < 1) {
        throw std::invalid_argument(std::string(context) +
            " min_slices must be at least 1");
    }
    if (max_slices < min_slices) {
        throw std::invalid_argument(std::string(context) +
            " max_slices must be >= min_slices");
    }
    if (max_slices > 4096) {
        throw std::invalid_argument(std::string(context) +
            " max_slices must not exceed 4096");
    }
}

void validate_fill_profile(const std::vector<FillFactorProfilePoint>& fill_profile) {
    if (fill_profile.size() < 2) {
        throw std::invalid_argument(
            "adaptive profiled grating fill profile must contain at least two points");
    }
    for (const auto& point : fill_profile) {
        if (!std::isfinite(point.z_fraction) || point.z_fraction < Real{0.0} ||
            point.z_fraction > Real{1.0}) {
            throw std::invalid_argument(
                "adaptive profiled grating z fractions must be finite and in [0, 1]");
        }
        if (!std::isfinite(point.fill_factor) || point.fill_factor < Real{0.0} ||
            point.fill_factor > Real{1.0}) {
            throw std::invalid_argument(
                "adaptive profiled grating fill factors must be finite and in [0, 1]");
        }
    }
    if (std::abs(fill_profile.front().z_fraction) > Real{1e-12} ||
        std::abs(fill_profile.back().z_fraction - Real{1.0}) > Real{1e-12}) {
        throw std::invalid_argument(
            "adaptive profiled grating fill profile must start at z_fraction 0 and end at 1");
    }
    for (std::size_t i = 1; i < fill_profile.size(); ++i) {
        if (!(fill_profile[i].z_fraction > fill_profile[i - 1].z_fraction)) {
            throw std::invalid_argument(
                "adaptive profiled grating z fractions must be strictly increasing");
        }
    }
}

Real fill_at_validated_profile(const std::vector<FillFactorProfilePoint>& fill_profile,
                               Real z_fraction) {
    if (z_fraction <= fill_profile.front().z_fraction) {
        return fill_profile.front().fill_factor;
    }
    if (z_fraction >= fill_profile.back().z_fraction) {
        return fill_profile.back().fill_factor;
    }
    for (std::size_t i = 1; i < fill_profile.size(); ++i) {
        const auto& upper = fill_profile[i];
        if (z_fraction <= upper.z_fraction) {
            const auto& lower = fill_profile[i - 1];
            const Real t = (z_fraction - lower.z_fraction) /
                (upper.z_fraction - lower.z_fraction);
            return lower.fill_factor + (upper.fill_factor - lower.fill_factor) * t;
        }
    }
    return fill_profile.back().fill_factor;
}

std::vector<int> profile_segment_slice_counts(
    const std::vector<FillFactorProfilePoint>& fill_profile,
    Real fill_step_tolerance,
    int min_slices,
    int max_slices) {
    validate_fill_profile(fill_profile);
    validate_adaptive_grating_controls(
        fill_step_tolerance,
        min_slices,
        max_slices,
        "adaptive profiled grating");

    const std::size_t segment_count = fill_profile.size() - 1;
    if (segment_count > static_cast<std::size_t>(max_slices)) {
        throw std::invalid_argument(
            "adaptive profiled grating max_slices must cover all profile segments");
    }

    std::vector<int> desired(segment_count, 1);
    int desired_total = 0;
    for (std::size_t i = 0; i < segment_count; ++i) {
        const Real fill_delta =
            std::abs(fill_profile[i + 1].fill_factor - fill_profile[i].fill_factor);
        const Real raw_slices = std::ceil(fill_delta / fill_step_tolerance);
        desired[i] = std::max(
            1,
            raw_slices > static_cast<Real>(max_slices)
                ? max_slices
                : static_cast<int>(raw_slices));
        desired_total += desired[i];
    }

    const int mandatory = static_cast<int>(segment_count);
    const int target_total = std::max(
        mandatory,
        std::min(std::max(desired_total, min_slices), max_slices));
    if (target_total == desired_total) {
        return desired;
    }

    if (target_total > desired_total) {
        std::vector<int> counts = desired;
        for (int extra = 0; extra < target_total - desired_total; ++extra) {
            counts[static_cast<std::size_t>(extra) % segment_count] += 1;
        }
        return counts;
    }

    std::vector<int> counts(segment_count, 1);
    const int extra_budget = target_total - mandatory;
    int weight_sum = 0;
    for (int count : desired) {
        weight_sum += count - 1;
    }
    if (extra_budget == 0 || weight_sum == 0) {
        return counts;
    }

    std::vector<Real> remainders(segment_count, Real{0.0});
    int assigned = 0;
    for (std::size_t i = 0; i < segment_count; ++i) {
        const Real exact_extra =
            static_cast<Real>(extra_budget) * static_cast<Real>(desired[i] - 1) /
            static_cast<Real>(weight_sum);
        const int whole_extra = static_cast<int>(std::floor(exact_extra));
        counts[i] += whole_extra;
        assigned += whole_extra;
        remainders[i] = exact_extra - static_cast<Real>(whole_extra);
    }
    for (int left = extra_budget - assigned; left > 0; --left) {
        std::size_t best = 0;
        for (std::size_t i = 1; i < segment_count; ++i) {
            if (remainders[i] > remainders[best]) {
                best = i;
            }
        }
        counts[best] += 1;
        remainders[best] = Real{-1.0};
    }
    return counts;
}

} // namespace

int adaptive_tapered_grating_slice_count(Real top_fill_factor,
                                         Real bottom_fill_factor,
                                         Real fill_step_tolerance,
                                         int min_slices,
                                         int max_slices) {
    if (top_fill_factor < Real{0.0} || top_fill_factor > Real{1.0} ||
        bottom_fill_factor < Real{0.0} || bottom_fill_factor > Real{1.0} ||
        !std::isfinite(top_fill_factor) || !std::isfinite(bottom_fill_factor)) {
        throw std::invalid_argument("adaptive tapered grating fill factors must be finite and in [0, 1]");
    }
    validate_adaptive_grating_controls(
        fill_step_tolerance,
        min_slices,
        max_slices,
        "adaptive tapered grating");

    const Real fill_span = std::abs(bottom_fill_factor - top_fill_factor);
    const Real raw_slices = std::ceil(fill_span / fill_step_tolerance);
    const int adaptive_slices =
        raw_slices > static_cast<Real>(max_slices)
            ? max_slices
            : static_cast<int>(raw_slices);
    const int requested = std::max(
        min_slices,
        adaptive_slices);
    return std::min(requested, max_slices);
}

Real adaptive_tapered_grating_midpoint_fill(Real top_fill_factor,
                                            Real bottom_fill_factor,
                                            int slice,
                                            int slices) {
    if (slices < 1 || slice < 0 || slice >= slices) {
        throw std::invalid_argument("adaptive tapered grating slice index is outside the slice count");
    }
    const Real z_fraction =
        (static_cast<Real>(slice) + Real{0.5}) / static_cast<Real>(slices);
    return top_fill_factor + (bottom_fill_factor - top_fill_factor) * z_fraction;
}

std::vector<GratingLayer> expand_adaptive_tapered_grating_layer(
    const AdaptiveTaperedGratingLayer& layer) {
    if (!(layer.thickness_um >= Real{0.0}) || !std::isfinite(layer.thickness_um)) {
        throw std::invalid_argument("adaptive tapered grating thickness must be finite and non-negative");
    }
    if (!(layer.period_um > Real{0.0}) || !(layer.period_y_um > Real{0.0}) ||
        !std::isfinite(layer.period_um) || !std::isfinite(layer.period_y_um)) {
        throw std::invalid_argument("adaptive tapered grating periods must be positive and finite");
    }
    if (!std::isfinite(layer.ridge_offset_um)) {
        throw std::invalid_argument(
            "adaptive tapered grating ridge_offset_um must be finite");
    }
    const int slices = adaptive_tapered_grating_slice_count(
        layer.top_fill_factor,
        layer.bottom_fill_factor,
        layer.fill_step_tolerance,
        layer.min_slices,
        layer.max_slices);
    const Real slice_thickness = layer.thickness_um / static_cast<Real>(slices);

    std::vector<GratingLayer> out;
    out.reserve(static_cast<std::size_t>(slices));
    for (int i = 0; i < slices; ++i) {
        GratingLayer slice;
        slice.material_ridge = layer.material_ridge;
        slice.material_groove = layer.material_groove;
        slice.fill_factor = adaptive_tapered_grating_midpoint_fill(
            layer.top_fill_factor,
            layer.bottom_fill_factor,
            i,
            slices);
        slice.period_um = layer.period_um;
        slice.period_y_um = layer.period_y_um;
        slice.ridge_offset_um = layer.ridge_offset_um;
        slice.thickness_um = slice_thickness;
        out.push_back(std::move(slice));
    }
    return out;
}

int adaptive_profiled_grating_slice_count(
    const std::vector<FillFactorProfilePoint>& fill_profile,
    Real fill_step_tolerance,
    int min_slices,
    int max_slices) {
    int total = 0;
    for (int count : profile_segment_slice_counts(
             fill_profile,
             fill_step_tolerance,
             min_slices,
             max_slices)) {
        total += count;
    }
    return total;
}

Real adaptive_profiled_grating_fill_at(
    const std::vector<FillFactorProfilePoint>& fill_profile,
    Real z_fraction) {
    validate_fill_profile(fill_profile);
    if (!std::isfinite(z_fraction) || z_fraction < Real{0.0} || z_fraction > Real{1.0}) {
        throw std::invalid_argument(
            "adaptive profiled grating query z_fraction must be finite and in [0, 1]");
    }
    return fill_at_validated_profile(fill_profile, z_fraction);
}

std::vector<GratingLayer> expand_adaptive_profiled_grating_layer(
    const AdaptiveProfiledGratingLayer& layer) {
    if (!(layer.thickness_um >= Real{0.0}) || !std::isfinite(layer.thickness_um)) {
        throw std::invalid_argument(
            "adaptive profiled grating thickness must be finite and non-negative");
    }
    if (!(layer.period_um > Real{0.0}) || !(layer.period_y_um > Real{0.0}) ||
        !std::isfinite(layer.period_um) || !std::isfinite(layer.period_y_um)) {
        throw std::invalid_argument(
            "adaptive profiled grating periods must be positive and finite");
    }
    if (!std::isfinite(layer.ridge_offset_um)) {
        throw std::invalid_argument(
            "adaptive profiled grating ridge_offset_um must be finite");
    }
    const auto segment_counts = profile_segment_slice_counts(
        layer.fill_profile,
        layer.fill_step_tolerance,
        layer.min_slices,
        layer.max_slices);

    int total_slices = 0;
    for (int count : segment_counts) {
        total_slices += count;
    }

    std::vector<GratingLayer> out;
    out.reserve(static_cast<std::size_t>(total_slices));
    for (std::size_t segment = 0; segment < segment_counts.size(); ++segment) {
        const auto& lower = layer.fill_profile[segment];
        const auto& upper = layer.fill_profile[segment + 1];
        const Real segment_z_span = upper.z_fraction - lower.z_fraction;
        const int count = segment_counts[segment];
        const Real slice_thickness =
            layer.thickness_um * segment_z_span / static_cast<Real>(count);
        for (int i = 0; i < count; ++i) {
            const Real z_fraction = lower.z_fraction +
                segment_z_span * (static_cast<Real>(i) + Real{0.5}) /
                    static_cast<Real>(count);
            GratingLayer slice;
            slice.material_ridge = layer.material_ridge;
            slice.material_groove = layer.material_groove;
            slice.fill_factor = fill_at_validated_profile(layer.fill_profile, z_fraction);
            slice.period_um = layer.period_um;
            slice.period_y_um = layer.period_y_um;
            slice.ridge_offset_um = layer.ridge_offset_um;
            slice.thickness_um = slice_thickness;
            out.push_back(std::move(slice));
        }
    }
    return out;
}

std::size_t checked_sample_size(int sample_count_x, int sample_count_y) {
    if (sample_count_x <= 0 || sample_count_y <= 0) {
        throw std::invalid_argument("2D periodic layer sample counts must be positive");
    }
    const auto sx = static_cast<std::size_t>(sample_count_x);
    const auto sy = static_cast<std::size_t>(sample_count_y);
    if (sx > std::numeric_limits<std::size_t>::max() / sy) {
        throw std::invalid_argument("2D periodic layer sample grid is too large");
    }
    return sx * sy;
}

void require_nearly_equal(Real a, Real b, const char* context) {
    const Real scale = std::max({Real{1.0}, std::abs(a), std::abs(b)});
    if (std::abs(a - b) > 1e-12 * scale) {
        throw std::invalid_argument(std::string(context) +
            " periodic layers must share one x/y lattice for a single RCWA solve");
    }
}

template <typename... Fn>
struct Overloaded : Fn... {
    using Fn::operator()...;
};

template <typename... Fn>
Overloaded(Fn...) -> Overloaded<Fn...>;

struct LayerLatticeView {
    Real period_x_um{};
    Real period_y_um{};
    const char* layer_label{};
};

LayerLatticeView lattice_view(const GratingLayer& layer) {
    require_positive(layer.period_um, "grating period_x");
    require_positive(layer.period_y_um, "grating period_y");
    return {layer.period_um, layer.period_y_um, "grating"};
}

LayerLatticeView lattice_view(const PeriodicLayer2D& layer) {
    require_positive(layer.period_x_um, "2D layer period_x");
    require_positive(layer.period_y_um, "2D layer period_y");
    return {layer.period_x_um, layer.period_y_um, "2D layer"};
}

LayerLatticeView lattice_view(const PatternedLayer2D& layer) {
    require_positive(layer.period_x_um, "patterned layer period_x");
    require_positive(layer.period_y_um, "patterned layer period_y");
    return {layer.period_x_um, layer.period_y_um, "patterned layer"};
}

LayerLatticeView lattice_view(const PrecomputedPeriodicLayer2DPtr& layer) {
    if (!layer) {
        throw std::invalid_argument("precomputed 2D periodic layer pointer must not be null");
    }
    require_positive(layer->period_x_um, "precomputed 2D layer period_x");
    require_positive(layer->period_y_um, "precomputed 2D layer period_y");
    return {layer->period_x_um, layer->period_y_um, "precomputed 2D layer"};
}

std::optional<LayerLatticeView> lattice_view(const LayerSpec& layer) {
    return std::visit(Overloaded{
        [](const UniformLayer&) -> std::optional<LayerLatticeView> {
            return std::nullopt;
        },
        [](const auto& periodic_layer) -> std::optional<LayerLatticeView> {
            return lattice_view(periodic_layer);
        },
    }, layer);
}

class StackAmplitudeSolver {
public:
    explicit StackAmplitudeSolver(const PreparedStack& stack);

    [[nodiscard]] StackAmplitudes solve(const Matrix& incident_amplitudes) const;
    [[nodiscard]] StackAmplitudes solve(Polarization pol) const;

private:
    [[nodiscard]] Matrix mode_block_product(const LayerModes& modes,
                                            bool down,
                                            const Matrix& rhs,
                                            Complex scale = {1.0, 0.0}) const;
    [[nodiscard]] std::size_t layer_down_offset(std::size_t layer_index) const;
    [[nodiscard]] std::size_t layer_up_offset(std::size_t layer_index) const;
    void set_mode_block(Matrix& target,
                        std::size_t row,
                        std::size_t col,
                        const LayerModes& modes,
                        bool down,
                        Complex scale = {1.0, 0.0}) const;
    void set_propagated_mode_block(Matrix& target,
                                   std::size_t row,
                                   std::size_t col,
                                   const LayerModes& modes,
                                   bool down,
                                   Complex scale = {1.0, 0.0}) const;

    const PreparedStack& stack_;
    std::size_t layer_count_{};
    std::size_t state_size_{};
    std::size_t mode_count_{};
};

void merge_lattice(StackLattice& lattice, const LayerLatticeView& view) {
    if (!lattice.has_periodic_layer) {
        lattice.period_x_um = view.period_x_um;
        lattice.period_y_um = view.period_y_um;
        lattice.has_periodic_layer = true;
        return;
    }
    require_nearly_equal(lattice.period_x_um, view.period_x_um, view.layer_label);
    require_nearly_equal(lattice.period_y_um, view.period_y_um, view.layer_label);
}

StackLattice infer_stack_lattice(const std::vector<LayerSpec>& layers) {
    StackLattice lattice;
    for (const auto& layer : layers) {
        if (const auto view = lattice_view(layer)) {
            merge_lattice(lattice, *view);
        }
    }
    return lattice;
}

void validate_thickness(Real thickness_um, const char* context) {
    if (thickness_um < 0.0 || !std::isfinite(thickness_um)) {
        throw std::invalid_argument(std::string(context) +
            " thickness must be a finite non-negative value");
    }
}

void validate_grating_layer(const GratingLayer& g) {
    validate_thickness(g.thickness_um, "grating layer");
    require_positive(g.period_um, "grating period_x");
    require_positive(g.period_y_um, "grating period_y");
    require_finite(g.ridge_offset_um, "grating ridge_offset_um");
    if (g.fill_factor < 0.0 || g.fill_factor > 1.0 || !std::isfinite(g.fill_factor)) {
        throw std::invalid_argument("grating fill_factor must be in [0, 1]");
    }
}

void validate_periodic_layer_2d(const PeriodicLayer2D& layer) {
    validate_thickness(layer.thickness_um, "2D periodic layer");
    const std::size_t expected = checked_sample_size(
        layer.sample_count_x, layer.sample_count_y);
    if (layer.cells.size() != expected) {
        throw std::invalid_argument(
            "2D periodic layer cells size must equal sample_count_x * sample_count_y");
    }
    require_positive(layer.period_x_um, "2D layer period_x");
    require_positive(layer.period_y_um, "2D layer period_y");
}

void validate_periodic_sampling(const PeriodicLayer2D& layer, const HarmonicBasis& basis) {
    const int required_x = 4 * basis.order_x + 1;
    const int required_y = 4 * basis.order_y + 1;
    if (layer.sample_count_x < required_x || layer.sample_count_y < required_y) {
        throw std::invalid_argument(
            "2D periodic layer sampling must cover the retained harmonic differences "
            "to build unaliased RCWA convolution matrices");
    }
}

TensorFourierMatrices tensor_periodic_matrices_2d(const PeriodicLayer2D& layer,
                                                  const HarmonicBasis& basis,
                                                  Real wavelength_um) {
    const std::size_t expected = checked_sample_size(
        layer.sample_count_x, layer.sample_count_y);
    if (layer.cells.size() != expected) {
        throw std::invalid_argument(
            "2D periodic layer cells size must equal sample_count_x * sample_count_y");
    }

    std::vector<Tensor3> eps_samples(layer.cells.size());
    std::vector<Tensor3> mu_samples(layer.cells.size());
    for (std::size_t i = 0; i < layer.cells.size(); ++i) {
        const auto [eps, mu] = layer.cells[i].tensors(wavelength_um);
        eps_samples[i] = eps;
        mu_samples[i] = mu;
    }
    return tensor_fourier_matrices_from_samples_2d(
        eps_samples,
        mu_samples,
        layer.sample_count_x,
        layer.sample_count_y,
        basis);
}

LayerModes modes_for_material(const Material& mat,
                              const Matrix& Kx,
                              const Matrix& Ky,
                              int total_harmonics,
                              Real thickness_um,
                              Real wavelength_um) {
    if (Kx.rows() == static_cast<std::size_t>(total_harmonics)) {
        const auto [eps, mu] = mat.tensors(wavelength_um);
        return compute_uniform_modes(
            eps,
            mu,
            Kx,
            Ky,
            thickness_um,
            wavelength_um);
    }

    throw std::invalid_argument("invalid harmonic matrix size");
}

LayerModes compute_uniform_layer_modes(const UniformLayer& layer,
                                       const Matrix& Kx,
                                       const Matrix& Ky,
                                       int total_harmonics,
                                       Real wavelength_um) {
    validate_thickness(layer.thickness_um, "uniform layer");
    return modes_for_material(
        layer.material, Kx, Ky, total_harmonics, layer.thickness_um, wavelength_um);
}

LayerModes compute_grating_layer_modes(const GratingLayer& layer,
                                       const Matrix& Kx,
                                       const Matrix& Ky,
                                       const HarmonicBasis& basis,
                                       Real wavelength_um) {
    validate_grating_layer(layer);
    const auto [eps_ridge, mu_ridge] = layer.material_ridge.tensors(wavelength_um);
    const auto [eps_groove, mu_groove] = layer.material_groove.tensors(wavelength_um);
    TensorFourierMatrices tensors = tensor_fourier_matrices_binary_grating(
        layer.fill_factor,
        eps_ridge,
        eps_groove,
        mu_ridge,
        mu_groove,
        basis,
        layer.ridge_offset_um / layer.period_um);
    annotate_tensor_fourier_metadata(tensors, basis.size());
    return compute_periodic_modes(tensors, Kx, Ky, layer.thickness_um, wavelength_um);
}

LayerModes compute_periodic_layer_modes(const PeriodicLayer2D& layer,
                                        const Matrix& Kx,
                                        const Matrix& Ky,
                                        const HarmonicBasis& basis,
                                        Real wavelength_um) {
    validate_periodic_layer_2d(layer);
    validate_periodic_sampling(layer, basis);
    auto tensors = tensor_periodic_matrices_2d(layer, basis, wavelength_um);
    annotate_tensor_fourier_metadata(tensors, basis.size());
    return compute_periodic_modes(tensors, Kx, Ky, layer.thickness_um, wavelength_um);
}

LayerModes compute_patterned_layer_modes(const PatternedLayer2D& layer,
                                         const Matrix& Kx,
                                         const Matrix& Ky,
                                         const HarmonicBasis& basis,
                                         Real wavelength_um) {
    auto tensors =
        tensor_fourier_matrices_patterned_layer_2d(layer, basis, wavelength_um);
    annotate_tensor_fourier_metadata(tensors, basis.size());
    return compute_periodic_modes(tensors, Kx, Ky, layer.thickness_um, wavelength_um);
}

void validate_precomputed_periodic_layer_2d(const PrecomputedPeriodicLayer2D& layer) {
    validate_thickness(layer.thickness_um, "precomputed 2D periodic layer");
    require_positive(layer.period_x_um, "precomputed 2D layer period_x");
    require_positive(layer.period_y_um, "precomputed 2D layer period_y");
}

std::shared_ptr<const TensorFourierMatrices> make_cached_tensor_matrices(
    TensorFourierMatrices tensors,
    const HarmonicBasis& basis) {
    annotate_tensor_fourier_metadata(tensors, basis.size());
    return std::make_shared<const TensorFourierMatrices>(std::move(tensors));
}

const PrecomputedPeriodicLayer2D& require_precomputed_layer(
    const PrecomputedPeriodicLayer2DPtr& layer) {
    if (!layer) {
        throw std::invalid_argument("precomputed 2D periodic layer pointer must not be null");
    }
    return *layer;
}

TensorFourierMatrices tensor_matrices_for_layer(const UniformLayer& layer,
                                                const HarmonicBasis& basis,
                                                Real wavelength_um) {
    const auto [eps, mu] = layer.material.tensors(wavelength_um);
    return tensor_fourier_matrices_uniform(eps, mu, basis);
}

TensorFourierMatrices tensor_matrices_for_layer(const GratingLayer& layer,
                                                const HarmonicBasis& basis,
                                                Real wavelength_um) {
    const auto [eps_ridge, mu_ridge] = layer.material_ridge.tensors(wavelength_um);
    const auto [eps_groove, mu_groove] = layer.material_groove.tensors(wavelength_um);
    return tensor_fourier_matrices_binary_grating(
        layer.fill_factor,
        eps_ridge,
        eps_groove,
        mu_ridge,
        mu_groove,
        basis,
        layer.ridge_offset_um / layer.period_um);
}

TensorFourierMatrices tensor_matrices_for_layer(const PeriodicLayer2D& layer,
                                                const HarmonicBasis& basis,
                                                Real wavelength_um) {
    validate_periodic_sampling(layer, basis);
    return tensor_periodic_matrices_2d(layer, basis, wavelength_um);
}

TensorFourierMatrices tensor_matrices_for_layer(const PatternedLayer2D& layer,
                                                const HarmonicBasis& basis,
                                                Real wavelength_um) {
    return tensor_fourier_matrices_patterned_layer_2d(layer, basis, wavelength_um);
}

TensorFourierMatrices tensor_matrices_for_layer(const PrecomputedPeriodicLayer2DPtr& layer,
                                                const HarmonicBasis&,
                                                Real) {
    return require_precomputed_layer(layer).tensors;
}

TensorFourierMatrices tensor_matrices_for_layer(const LayerSpec& spec,
                                                const HarmonicBasis& basis,
                                                Real wavelength_um) {
    return std::visit(
        [&](const auto& layer) {
            return tensor_matrices_for_layer(layer, basis, wavelength_um);
        },
        spec);
}

Real layer_thickness_um(const UniformLayer& layer) {
    return layer.thickness_um;
}

Real layer_thickness_um(const GratingLayer& layer) {
    return layer.thickness_um;
}

Real layer_thickness_um(const PeriodicLayer2D& layer) {
    return layer.thickness_um;
}

Real layer_thickness_um(const PatternedLayer2D& layer) {
    return layer.thickness_um;
}

Real layer_thickness_um(const PrecomputedPeriodicLayer2DPtr& layer) {
    return require_precomputed_layer(layer).thickness_um;
}

Real layer_thickness_um(const LayerSpec& spec) {
    return std::visit([](const auto& layer) { return layer_thickness_um(layer); }, spec);
}

std::shared_ptr<const TensorFourierMatrices> periodic_tensor_cache_for_layer(
    const UniformLayer&,
    const HarmonicBasis&,
    Real) {
    return {};
}

std::shared_ptr<const TensorFourierMatrices> periodic_tensor_cache_for_layer(
    const GratingLayer& layer,
    const HarmonicBasis& basis,
    Real wavelength_um) {
    validate_grating_layer(layer);
    return make_cached_tensor_matrices(
        tensor_matrices_for_layer(layer, basis, wavelength_um),
        basis);
}

std::shared_ptr<const TensorFourierMatrices> periodic_tensor_cache_for_layer(
    const PeriodicLayer2D& layer,
    const HarmonicBasis& basis,
    Real wavelength_um) {
    return make_cached_tensor_matrices(
        tensor_periodic_matrices_2d(layer, basis, wavelength_um),
        basis);
}

std::shared_ptr<const TensorFourierMatrices> periodic_tensor_cache_for_layer(
    const PatternedLayer2D& layer,
    const HarmonicBasis& basis,
    Real wavelength_um) {
    return make_cached_tensor_matrices(
        tensor_fourier_matrices_patterned_layer_2d(layer, basis, wavelength_um),
        basis);
}

std::shared_ptr<const TensorFourierMatrices> periodic_tensor_cache_for_layer(
    const PrecomputedPeriodicLayer2DPtr& layer,
    const HarmonicBasis& basis,
    Real) {
    const auto& precomputed = require_precomputed_layer(layer);
    validate_precomputed_periodic_layer_2d(precomputed);
    if (!precomputed.tensors.metadata.valid ||
        precomputed.tensors.metadata.harmonic_count != basis.size()) {
        return make_cached_tensor_matrices(precomputed.tensors, basis);
    }
    return std::shared_ptr<const TensorFourierMatrices>(layer, &precomputed.tensors);
}

std::shared_ptr<const TensorFourierMatrices> periodic_tensor_cache_for_layer(
    const LayerSpec& spec,
    const HarmonicBasis& basis,
    Real wavelength_um) {
    return std::visit(
        [&](const auto& layer) {
            return periodic_tensor_cache_for_layer(layer, basis, wavelength_um);
        },
        spec);
}

LayerModes compute_precomputed_periodic_layer_modes(const PrecomputedPeriodicLayer2D& layer,
                                                    const Matrix& Kx,
                                                    const Matrix& Ky,
                                                    Real wavelength_um) {
    validate_precomputed_periodic_layer_2d(layer);
    return compute_periodic_modes(layer.tensors, Kx, Ky, layer.thickness_um, wavelength_um);
}

struct LayerModeContext {
    const Matrix& Kx;
    const Matrix& Ky;
    const HarmonicBasis& basis;
    Real wavelength_um{};
    const TensorFourierMatrices* cached_tensors{};
};

LayerModes compute_periodic_or_cached_modes(const auto& layer,
                                            const LayerModeContext& context,
                                            auto&& uncached_builder) {
    if (context.cached_tensors != nullptr) {
        return compute_periodic_modes(
            *context.cached_tensors,
            context.Kx,
            context.Ky,
            layer_thickness_um(layer),
            context.wavelength_um);
    }
    return uncached_builder();
}

LayerModes compute_layer_modes(const UniformLayer& layer, const LayerModeContext& context) {
    return compute_uniform_layer_modes(
        layer,
        context.Kx,
        context.Ky,
        static_cast<int>(context.basis.size()),
        context.wavelength_um);
}

LayerModes compute_layer_modes(const GratingLayer& layer, const LayerModeContext& context) {
    return compute_periodic_or_cached_modes(layer, context, [&] {
        return compute_grating_layer_modes(
            layer, context.Kx, context.Ky, context.basis, context.wavelength_um);
    });
}

LayerModes compute_layer_modes(const PeriodicLayer2D& layer, const LayerModeContext& context) {
    return compute_periodic_or_cached_modes(layer, context, [&] {
        return compute_periodic_layer_modes(
            layer, context.Kx, context.Ky, context.basis, context.wavelength_um);
    });
}

LayerModes compute_layer_modes(const PatternedLayer2D& layer, const LayerModeContext& context) {
    return compute_periodic_or_cached_modes(layer, context, [&] {
        return compute_patterned_layer_modes(
            layer, context.Kx, context.Ky, context.basis, context.wavelength_um);
    });
}

LayerModes compute_layer_modes(const PrecomputedPeriodicLayer2DPtr& layer,
                               const LayerModeContext& context) {
    return compute_periodic_or_cached_modes(layer, context, [&] {
        return compute_precomputed_periodic_layer_modes(
            require_precomputed_layer(layer),
            context.Kx,
            context.Ky,
            context.wavelength_um);
    });
}

LayerModes compute_layer_modes(const LayerSpec& spec,
                               const Matrix& Kx,
                               const Matrix& Ky,
                               const HarmonicBasis& basis,
                               Real wavelength_um,
                               const TensorFourierMatrices* cached_tensors) {
    const LayerModeContext context{Kx, Ky, basis, wavelength_um, cached_tensors};
    return std::visit(
        [&](const auto& layer) {
            return compute_layer_modes(layer, context);
        },
        spec);
}

std::vector<Real> finite_layer_thicknesses(const std::vector<LayerSpec>& layers) {
    std::vector<Real> thicknesses;
    thicknesses.reserve(layers.size());
    for (const auto& layer : layers) {
        thicknesses.push_back(layer_thickness_um(layer));
    }
    return thicknesses;
}

LocatedDepth locate_depth_in_finite_stack(const std::vector<Real>& thicknesses, Real z_um) {
    require_finite(z_um, "field z coordinate");
    Real top = 0.0;
    for (std::size_t layer = 0; layer < thicknesses.size(); ++layer) {
        const Real bottom = top + thicknesses[layer];
        const bool last_layer = layer + 1 == thicknesses.size();
        if ((z_um >= top - 1e-12 && z_um <= bottom + 1e-12) ||
            (last_layer && std::abs(z_um - bottom) <= 1e-12)) {
            return {
                static_cast<int>(layer),
                std::min(std::max(z_um - top, Real{0.0}), thicknesses[layer]),
            };
        }
        top = bottom;
    }
    throw std::out_of_range("field z coordinate is outside the finite layer stack");
}

namespace {

bool stack_has_periodic_layers(const std::vector<LayerSpec>& layers) {
    for (const auto& layer : layers) {
        if (lattice_view(layer).has_value()) {
            return true;
        }
    }
    return false;
}

template <typename Materials>
bool materials_are_static(const Materials& materials) {
    for (const auto& material : materials) {
        if (material.is_dispersive()) {
            return false;
        }
    }
    return true;
}

bool layer_tensors_static(const UniformLayer&) {
    return false;
}

bool layer_tensors_static(const GratingLayer& layer) {
    return !layer.material_ridge.is_dispersive() &&
           !layer.material_groove.is_dispersive();
}

bool layer_tensors_static(const PeriodicLayer2D& layer) {
    return materials_are_static(layer.cells);
}

bool layer_tensors_static(const PatternedLayer2D& layer) {
    if (layer.background.is_dispersive()) {
        return false;
    }
    for (const auto& region : layer.regions) {
        if (region.material.is_dispersive()) {
            return false;
        }
    }
    return true;
}

bool layer_tensors_static(const PrecomputedPeriodicLayer2DPtr&) {
    return true;
}

bool layer_tensors_static(const LayerSpec& layer) {
    return std::visit([](const auto& concrete_layer) {
        return layer_tensors_static(concrete_layer);
    }, layer);
}

bool has_cache_entries(const PeriodicTensorCache& cache) {
    for (const auto& entry : cache) {
        if (entry) {
            return true;
        }
    }
    return false;
}

StackGeometry make_stack_geometry(int harmonic_count,
                                  int order_x,
                                  int order_y,
                                  bool harmonic_count_mode,
                                  LatticeTruncation truncation,
                                  const std::vector<LayerSpec>& layers) {
    StackGeometry geometry;
    geometry.lattice = infer_stack_lattice(layers);
    geometry.basis = harmonic_count_mode
        ? make_harmonic_basis_count(harmonic_count, truncation)
        : make_harmonic_basis_orders(order_x, order_y, truncation);
    geometry.total_harmonics = static_cast<int>(geometry.basis.size());
    geometry.center_idx = geometry.basis.center_index();
    return geometry;
}

} // namespace

StackBuilder::StackBuilder(int harmonic_count,
                           int order_x,
                           int order_y,
                           bool harmonic_count_mode,
                           LatticeTruncation truncation,
                           const std::vector<LayerSpec>& layers)
    : layers_(layers),
      geometry_(make_stack_geometry(
          harmonic_count,
          order_x,
          order_y,
          harmonic_count_mode,
          truncation,
          layers)) {}

bool StackBuilder::has_periodic_layers() const {
    return stack_has_periodic_layers(layers_);
}

PeriodicTensorCache StackBuilder::make_periodic_tensor_cache(Real wavelength_um) const {
    return make_periodic_tensor_cache(wavelength_um, nullptr);
}

PeriodicTensorCache StackBuilder::make_periodic_tensor_cache(
    Real wavelength_um,
    const PeriodicTensorCache* static_cache) const {
    if (static_cache != nullptr && !static_cache->empty() &&
        static_cache->size() != layers_.size()) {
        throw std::invalid_argument("reusable periodic tensor cache must match layer count");
    }
    PeriodicTensorCache cache;
    cache.reserve(layers_.size());
    for (std::size_t layer_index = 0; layer_index < layers_.size(); ++layer_index) {
        if (static_cache != nullptr && !static_cache->empty() &&
            static_cache->at(layer_index)) {
            cache.push_back(static_cache->at(layer_index));
            continue;
        }
        cache.push_back(
            periodic_tensor_cache_for_layer(layers_[layer_index], geometry_.basis, wavelength_um));
    }
    return cache;
}

PeriodicTensorCache StackBuilder::make_static_periodic_cache(
    Real reference_wavelength_um) const {
    PeriodicTensorCache cache;
    cache.reserve(layers_.size());
    for (const auto& layer : layers_) {
        cache.push_back(layer_tensors_static(layer)
            ? periodic_tensor_cache_for_layer(layer, geometry_.basis, reference_wavelength_um)
            : std::shared_ptr<const TensorFourierMatrices>{});
    }
    return has_cache_entries(cache) ? cache : PeriodicTensorCache{};
}

PreparedStack StackBuilder::prepare(Real wavelength_um,
                                    Real theta_deg,
                                    Real phi_deg,
                                    const Material& superstrate,
                                    const Material& substrate,
                                    const PeriodicTensorCache* periodic_cache) const {
    require_positive(wavelength_um, "wavelength");
    require_finite(theta_deg, "theta_deg");
    require_finite(phi_deg, "phi_deg");
    if (periodic_cache != nullptr && periodic_cache->size() != layers_.size()) {
        throw std::invalid_argument("periodic tensor cache must match layer count");
    }

    const Real theta = deg_to_rad(theta_deg);
    const Real phi = deg_to_rad(phi_deg);
    const Complex n_inc = superstrate.refractive_index(wavelength_um);
    const Real kx0 = std::real(n_inc) * std::sin(theta) * std::cos(phi);
    const Real ky0 = std::real(n_inc) * std::sin(theta) * std::sin(phi);

    PreparedStack out;
    out.basis = geometry_.basis;
    out.total_harmonics = geometry_.total_harmonics;
    out.center_idx = geometry_.center_idx;
    out.lattice = geometry_.lattice;
    out.Kx = make_kx_matrix(kx0, wavelength_um / geometry_.lattice.period_x_um, geometry_.basis);
    out.Ky = make_ky_matrix(ky0, wavelength_um / geometry_.lattice.period_y_um, geometry_.basis);
    out.media.reserve(layers_.size() + 2);
    out.media.push_back(modes_for_material(
        superstrate, out.Kx, out.Ky, geometry_.total_harmonics, 0.0, wavelength_um));
    for (std::size_t layer_index = 0; layer_index < layers_.size(); ++layer_index) {
        const auto& spec = layers_[layer_index];
        const TensorFourierMatrices* cached_tensors = periodic_cache == nullptr
            ? nullptr
            : periodic_cache->at(layer_index).get();
        LayerModes modes = compute_layer_modes(
            spec, out.Kx, out.Ky, geometry_.basis, wavelength_um, cached_tensors);
        out.media.push_back(std::move(modes));
    }
    out.media.push_back(modes_for_material(
        substrate, out.Kx, out.Ky, geometry_.total_harmonics, 0.0, wavelength_um));
    return out;
}

PreparedStack prepare_stack(Real wavelength_um,
                            Real theta_deg,
                            Real phi_deg,
                            int harmonic_count,
                            int order_x,
                            int order_y,
                            bool harmonic_count_mode,
                            LatticeTruncation truncation,
                            const Material& superstrate,
                            const Material& substrate,
                            const std::vector<LayerSpec>& layers) {
    return StackBuilder{
        harmonic_count,
        order_x,
        order_y,
        harmonic_count_mode,
        truncation,
        layers}
        .prepare(
            wavelength_um,
            theta_deg,
            phi_deg,
            superstrate,
            substrate);
}

StackBuilder make_stack_builder(const SolverState& s) {
    return StackBuilder(
        s.harmonic_count,
        s.order_x,
        s.order_y,
        s.harmonic_count_mode,
        s.truncation,
        s.layers);
}

PreparedStack prepare_stack_from_state(const SolverState& s,
                                       const StackBuilder& builder,
                                       Real wavelength_um,
                                       Real theta_deg,
                                       Real phi_deg,
                                       const PeriodicTensorCache* periodic_cache) {
    return builder.prepare(
        wavelength_um,
        theta_deg,
        phi_deg,
        s.superstrate,
        s.substrate,
        periodic_cache);
}

PreparedStack prepare_stack_from_state(const SolverState& s) {
    const StackBuilder builder = make_stack_builder(s);
    return prepare_stack_from_state(
        s,
        builder,
        s.wavelength_um,
        s.theta_deg,
        s.phi_deg);
}

StackAmplitudeSolver::StackAmplitudeSolver(const PreparedStack& stack)
    : stack_(stack),
      layer_count_(stack.media.size() - 2),
      state_size_(stack.media.front().W.rows()),
      mode_count_(state_size_ / 2) {}

Matrix make_incident_amplitudes(std::size_t total_harmonics,
                                int center_idx,
                                Polarization pol) {
    Matrix inc(2 * total_harmonics, 1);
    const std::size_t te0 = static_cast<std::size_t>(center_idx);
    const std::size_t tm0 = total_harmonics + static_cast<std::size_t>(center_idx);
    if (pol == Polarization::TE) {
        inc(te0, 0) = {1.0, 0.0};
    } else if (pol == Polarization::TM) {
        inc(tm0, 0) = {1.0, 0.0};
    } else if (pol == Polarization::Both) {
        inc(te0, 0) = {1.0 / std::sqrt(2.0), 0.0};
        inc(tm0, 0) = {1.0 / std::sqrt(2.0), 0.0};
    } else {
        const Complex amplitude{1.0 / std::sqrt(2.0), 0.0};
        inc(te0, 0) = amplitude;
        inc(tm0, 0) =
            pol == Polarization::LCP ? Complex{0.0, 1.0} * amplitude
                                     : Complex{0.0, -1.0} * amplitude;
    }
    return inc;
}

Matrix StackAmplitudeSolver::mode_block_product(const LayerModes& modes,
                                                bool down,
                                                const Matrix& rhs,
                                                Complex scale) const {
    if (rhs.rows() != mode_count_) {
        throw std::invalid_argument("mode block product rhs row count must match mode count");
    }
    const std::size_t source_offset = down ? 0 : mode_count_;
    Matrix out(state_size_, rhs.cols());
    const auto& modes_data = modes.W.data();
    const auto& rhs_data = rhs.data();
    auto& out_data = out.data();
    const std::size_t modes_cols = modes.W.cols();
    const std::size_t rhs_cols = rhs.cols();
    for (std::size_t r = 0; r < state_size_; ++r) {
        const std::size_t modes_base = r * modes_cols + source_offset;
        const std::size_t out_base = r * rhs_cols;
        for (std::size_t c = 0; c < rhs_cols; ++c) {
            Complex sum{};
            for (std::size_t k = 0; k < mode_count_; ++k) {
                sum += modes_data[modes_base + k] * rhs_data[k * rhs_cols + c];
            }
            out_data[out_base + c] = scale * sum;
        }
    }
    return out;
}

std::size_t StackAmplitudeSolver::layer_down_offset(std::size_t layer_index) const {
    return mode_count_ + 2 * layer_index * mode_count_;
}

std::size_t StackAmplitudeSolver::layer_up_offset(std::size_t layer_index) const {
    return mode_count_ + (2 * layer_index + 1) * mode_count_;
}

void StackAmplitudeSolver::set_mode_block(Matrix& target,
                                          std::size_t row,
                                          std::size_t col,
                                          const LayerModes& modes,
                                          bool down,
                                          Complex scale) const {
    const std::size_t source_offset = down ? 0 : mode_count_;
    const std::size_t target_cols = target.cols();
    const std::size_t source_cols = modes.W.cols();
    const auto& source = modes.W.data();
    auto& dst = target.data();
    for (std::size_t r = 0; r < state_size_; ++r) {
        const std::size_t target_base = (row + r) * target_cols + col;
        const std::size_t source_base = r * source_cols + source_offset;
        for (std::size_t c = 0; c < mode_count_; ++c) {
            dst[target_base + c] = scale * source[source_base + c];
        }
    }
}

void StackAmplitudeSolver::set_propagated_mode_block(Matrix& target,
                                                     std::size_t row,
                                                     std::size_t col,
                                                     const LayerModes& modes,
                                                     bool down,
                                                     Complex scale) const {
    const auto& phase = propagation_phase(modes);
    const std::size_t source_offset = down ? 0 : mode_count_;
    if (source_offset + mode_count_ > phase.size()) {
        throw std::invalid_argument("propagation phase block is outside layer mode storage");
    }
    const std::size_t target_cols = target.cols();
    const std::size_t source_cols = modes.W.cols();
    const auto& source = modes.W.data();
    auto& dst = target.data();
    for (std::size_t r = 0; r < state_size_; ++r) {
        const std::size_t target_base = (row + r) * target_cols + col;
        const std::size_t source_base = r * source_cols + source_offset;
        for (std::size_t c = 0; c < mode_count_; ++c) {
            dst[target_base + c] =
                scale * source[source_base + c] * phase[source_offset + c];
        }
    }
}

StackAmplitudes StackAmplitudeSolver::solve(const Matrix& inc) const {
    if (inc.rows() != mode_count_ || inc.cols() != 1) {
        throw std::invalid_argument(
            "incident amplitude vector size must match modal channel count");
    }
    const std::size_t unknown_count = (2 * layer_count_ + 2) * mode_count_;
    const std::size_t equation_count = (layer_count_ + 1) * state_size_;

    Matrix A(equation_count, unknown_count);
    Matrix rhs(equation_count, 1);

    set_mode_block(A, 0, 0, stack_.media.front(), false);

    if (layer_count_ == 0) {
        set_mode_block(A, 0, mode_count_, stack_.media[1], true, {-1.0, 0.0});
    } else {
        set_mode_block(A, 0, layer_down_offset(0), stack_.media[1], true, {-1.0, 0.0});
        set_propagated_mode_block(
            A, 0, layer_up_offset(0), stack_.media[1], false, {-1.0, 0.0});
    }
    rhs.set_block(0, 0, mode_block_product(stack_.media.front(), true, inc, {-1.0, 0.0}));

    for (std::size_t layer = 0; layer + 1 < layer_count_; ++layer) {
        const std::size_t row = (layer + 1) * state_size_;
        const LayerModes& left = stack_.media[layer + 1];
        const LayerModes& right = stack_.media[layer + 2];
        set_propagated_mode_block(A, row, layer_down_offset(layer), left, true);
        set_mode_block(A, row, layer_up_offset(layer), left, false);
        set_mode_block(A, row, layer_down_offset(layer + 1), right, true, {-1.0, 0.0});
        set_propagated_mode_block(
            A, row, layer_up_offset(layer + 1), right, false, {-1.0, 0.0});
    }

    if (layer_count_ > 0) {
        const std::size_t row = layer_count_ * state_size_;
        const LayerModes& last_layer = stack_.media[layer_count_];
        const LayerModes& substrate = stack_.media.back();
        const std::size_t t_offset = mode_count_ + 2 * layer_count_ * mode_count_;
        set_propagated_mode_block(A, row, layer_down_offset(layer_count_ - 1), last_layer, true);
        set_mode_block(A, row, layer_up_offset(layer_count_ - 1), last_layer, false);
        set_mode_block(A, row, t_offset, substrate, true, {-1.0, 0.0});
    }

    const Matrix x = solve_linear(A, rhs);
    StackAmplitudes out;
    out.reflected = x.block(0, 0, mode_count_, 1);
    const std::size_t t_offset = mode_count_ + 2 * layer_count_ * mode_count_;
    out.transmitted = x.block(t_offset, 0, mode_count_, 1);
    out.layer_down_top.reserve(layer_count_);
    out.layer_up_bottom.reserve(layer_count_);
    for (std::size_t layer = 0; layer < layer_count_; ++layer) {
        out.layer_down_top.push_back(
            x.block(layer_down_offset(layer), 0, mode_count_, 1));
        out.layer_up_bottom.push_back(
            x.block(layer_up_offset(layer), 0, mode_count_, 1));
    }
    return out;
}

StackAmplitudes StackAmplitudeSolver::solve(Polarization pol) const {
    return solve(make_incident_amplitudes(
        static_cast<std::size_t>(stack_.total_harmonics),
        stack_.center_idx,
        pol));
}

StackAmplitudes solve_stack_amplitudes(const PreparedStack& stack,
                                       const Matrix& inc) {
    return StackAmplitudeSolver(stack).solve(inc);
}

StackAmplitudes solve_stack_amplitudes(const PreparedStack& stack, Polarization pol) {
    return StackAmplitudeSolver(stack).solve(pol);
}

std::vector<Complex> diagonal_entries(const Matrix& m) {
    const std::size_t n = std::min(m.rows(), m.cols());
    std::vector<Complex> out(n);
    const auto& data = m.data();
    const std::size_t cols = m.cols();
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = data[i * cols + i];
    }
    return out;
}

SpectrumResult make_spectrum_result(const PreparedStack& stack,
                                    DiffractionResult d,
                                    Real wavelength_um,
                                    Real theta_deg,
                                    Real phi_deg) {
    SpectrumResult result;
    result.R_orders = std::move(d.R);
    result.T_orders = std::move(d.T);
    result.center_idx = stack.center_idx;
    result.R0 = d.R0;
    result.T0 = d.T0;
    result.R_total = d.R_total;
    result.T_total = d.T_total;
    result.conservation = d.conservation;
    result.wavelength_um = wavelength_um;
    result.theta_deg = theta_deg;
    result.phi_deg = phi_deg;
    result.N = stack.total_harmonics;
    return result;
}

SpectrumTotalsResult make_spectrum_totals_result(const PreparedStack& stack,
                                                 DiffractionTotals d,
                                                 Real wavelength_um,
                                                 Real theta_deg,
                                                 Real phi_deg) {
    SpectrumTotalsResult result;
    result.center_idx = stack.center_idx;
    result.R0 = d.R0;
    result.T0 = d.T0;
    result.R_total = d.R_total;
    result.T_total = d.T_total;
    result.conservation = d.conservation;
    result.wavelength_um = wavelength_um;
    result.theta_deg = theta_deg;
    result.phi_deg = phi_deg;
    result.N = stack.total_harmonics;
    return result;
}

ZeroOrderAmplitudeResult make_zero_order_amplitude_result(const PreparedStack& stack,
                                                          ZeroOrderAmplitudes amplitudes,
                                                          Real wavelength_um,
                                                          Real theta_deg,
                                                          Real phi_deg) {
    ZeroOrderAmplitudeResult result;
    result.R = std::move(amplitudes.R);
    result.T = std::move(amplitudes.T);
    result.center_idx = stack.center_idx;
    result.wavelength_um = wavelength_um;
    result.theta_deg = theta_deg;
    result.phi_deg = phi_deg;
    result.N = stack.total_harmonics;
    return result;
}


} // namespace rcwa
