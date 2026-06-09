#include "rcwa/field.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "rcwa/fourier.hpp"
#include "rcwa/rcwa_solver.hpp"
#include "rcwa/solver_internal.hpp"

namespace rcwa {

namespace {

struct FieldLayerOperators {
    Matrix E31;
    Matrix E32;
    Matrix invE33;
    Matrix M31;
    Matrix M32;
    Matrix invM33;
};

struct FieldHarmonicState {
    Matrix Ex;
    Matrix Ey;
    Matrix Ez;
    Matrix Hx;
    Matrix Hy;
    Matrix Hz;
};

enum class LocatedRegion {
    Superstrate,
    Layer,
    Substrate,
};

struct LocatedGlobalDepth {
    LocatedRegion region{LocatedRegion::Layer};
    int layer_index{};
    Real z_local_um{};
};

struct LocalFieldPoint {
    int layer_index{};
    Real z_um{};
};

struct ComputedDepthState {
    LocatedGlobalDepth depth;
    FieldHarmonicState fields;
};

struct SpatialPhaseCache {
    std::size_t harmonic_count{};
    std::vector<Complex> u_phase;
    std::vector<Complex> v_phase;
    bool v_varies{};

    [[nodiscard]] Complex phase(std::size_t iu, std::size_t iv, std::size_t h) const {
        const std::size_t v_index = v_varies ? iv : std::size_t{0};
        return u_phase[iu * harmonic_count + h] *
               v_phase[v_index * harmonic_count + h];
    }
};

bool inverse_matches_block(const Matrix& inverse_block, const Matrix& block) {
    return !inverse_block.empty() &&
           inverse_block.rows() == block.rows() &&
           inverse_block.cols() == block.cols();
}

FieldLayerOperators field_layer_operators_from_tensors(const TensorFourierMatrices& tensors) {
    const Matrix& E31 = tensors.li_eps_q[2][0].empty()
        ? tensors.eps[2][0]
        : tensors.li_eps_q[2][0];
    const Matrix& E32 = tensors.li_eps_q[2][1].empty()
        ? tensors.eps[2][1]
        : tensors.li_eps_q[2][1];
    const Matrix& E33 = tensors.li_eps_q[2][2].empty()
        ? tensors.eps[2][2]
        : tensors.li_eps_q[2][2];
    const Matrix& M31 = tensors.li_mu_q[2][0].empty()
        ? tensors.mu[2][0]
        : tensors.li_mu_q[2][0];
    const Matrix& M32 = tensors.li_mu_q[2][1].empty()
        ? tensors.mu[2][1]
        : tensors.li_mu_q[2][1];
    const Matrix& M33 = tensors.li_mu_q[2][2].empty()
        ? tensors.mu[2][2]
        : tensors.li_mu_q[2][2];
    Matrix invE33 = inverse_matches_block(tensors.li_eps_q_zz_inverse, E33)
        ? tensors.li_eps_q_zz_inverse
        : inverse(E33);
    Matrix invM33 = inverse_matches_block(tensors.li_mu_q_zz_inverse, M33)
        ? tensors.li_mu_q_zz_inverse
        : inverse(M33);
    return {
        E31,
        E32,
        std::move(invE33),
        M31,
        M32,
        std::move(invM33),
    };
}

FieldLayerOperators build_field_layer_operators(const LayerSpec& spec,
                                                const HarmonicBasis& basis,
                                                Real wavelength_um,
                                                const TensorFourierMatrices* cached_tensors) {
    if (cached_tensors != nullptr) {
        return field_layer_operators_from_tensors(*cached_tensors);
    }
    TensorFourierMatrices tensors = tensor_matrices_for_layer(spec, basis, wavelength_um);
    return field_layer_operators_from_tensors(tensors);
}

FieldHarmonicState harmonic_field_components(const Matrix& state,
                                             const FieldLayerOperators& ops,
                                             const std::vector<Complex>& kx,
                                             const std::vector<Complex>& ky,
                                             std::size_t harmonic_count) {
    FieldHarmonicState out{
        state.block(0, 0, harmonic_count, 1),
        state.block(harmonic_count, 0, harmonic_count, 1),
        Matrix(harmonic_count, 1),
        state.block(2 * harmonic_count, 0, harmonic_count, 1),
        state.block(3 * harmonic_count, 0, harmonic_count, 1),
        Matrix(harmonic_count, 1),
    };

    Matrix ez_rhs(harmonic_count, 1);
    Matrix hz_rhs(harmonic_count, 1);
    for (std::size_t h = 0; h < harmonic_count; ++h) {
        ez_rhs(h, 0) = ky[h] * out.Hx(h, 0) - kx[h] * out.Hy(h, 0);
        hz_rhs(h, 0) = kx[h] * out.Ey(h, 0) - ky[h] * out.Ex(h, 0);
    }
    ez_rhs = ez_rhs - ops.E31 * out.Ex - ops.E32 * out.Ey;
    hz_rhs = hz_rhs - ops.M31 * out.Hx - ops.M32 * out.Hy;
    out.Ez = ops.invE33 * ez_rhs;
    out.Hz = ops.invM33 * hz_rhs;
    return out;
}

Complex isotropic_scalar(const Tensor3& tensor, const char* name, Real tol = 1e-12) {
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

Complex forward_sqrt(Complex value) {
    Complex root = std::sqrt(value);
    if (std::imag(root) < -1e-14 ||
        (std::abs(std::imag(root)) <= 1e-14 && std::real(root) < 0.0)) {
        root = -root;
    }
    return root;
}

std::array<Complex, 4> physical_plane_wave_tangential_state(Complex kx,
                                                            Complex ky,
                                                            Complex kz,
                                                            Complex eps,
                                                            Complex mu,
                                                            bool te) {
    const Complex kp = std::sqrt(kx * kx + ky * ky);
    Complex sx{};
    Complex sy{1.0, 0.0};
    if (std::abs(kp) >= 1e-14) {
        sx = -ky / kp;
        sy = kx / kp;
    }

    if (te) {
        return {
            sx,
            sy,
            -kz * sy / mu,
            kz * sx / mu,
        };
    }

    const Complex n = forward_sqrt(eps * mu);
    const Complex px = sy * kz / n;
    const Complex py = -sx * kz / n;
    const Complex pz = (sx * ky - sy * kx) / n;
    return {
        px,
        py,
        (ky * pz - kz * py) / mu,
        (kz * px - kx * pz) / mu,
    };
}

Complex physical_channel_scale(const LayerModes& superstrate_modes,
                               std::size_t harmonic_count,
                               std::size_t harmonic,
                               std::size_t column,
                               const std::array<Complex, 4>& target) {
    std::size_t best = 0;
    Real best_abs = 0.0;
    for (std::size_t component = 0; component < target.size(); ++component) {
        const Real magnitude = std::abs(target[component]);
        if (magnitude > best_abs) {
            best_abs = magnitude;
            best = component;
        }
    }
    if (best_abs < 1e-300) {
        return {1.0, 0.0};
    }
    const std::size_t row = best * harmonic_count + harmonic;
    const Complex normalized = superstrate_modes.W(row, column);
    if (std::abs(normalized) < 1e-300) {
        throw std::runtime_error("could not normalize incident field amplitude from modal basis");
    }
    return target[best] / normalized;
}

Matrix physical_incident_amplitudes(const PreparedStack& stack,
                                    const Material& superstrate,
                                    Real wavelength_um,
                                    Polarization pol) {
    Matrix inc = make_incident_amplitudes(
        static_cast<std::size_t>(stack.total_harmonics), stack.center_idx, pol);
    const Tensor3 eps_tensor = superstrate.epsilon_tensor(wavelength_um);
    const Tensor3 mu_tensor = superstrate.mu_tensor(wavelength_um);
    const Complex eps = isotropic_scalar(eps_tensor, "superstrate epsilon");
    const Complex mu = isotropic_scalar(mu_tensor, "superstrate permeability");
    const auto kx = diagonal_entries(stack.Kx);
    const auto ky = diagonal_entries(stack.Ky);
    const std::size_t center = static_cast<std::size_t>(stack.center_idx);
    const std::size_t harmonic_count = static_cast<std::size_t>(stack.total_harmonics);
    const Complex kz = forward_sqrt(eps * mu - kx[center] * kx[center] -
                                    ky[center] * ky[center]);

    const Complex te_scale = physical_channel_scale(
        stack.media.front(),
        harmonic_count,
        center,
        center,
        physical_plane_wave_tangential_state(kx[center], ky[center], kz, eps, mu, true));
    const Complex tm_scale = physical_channel_scale(
        stack.media.front(),
        harmonic_count,
        center,
        harmonic_count + center,
        physical_plane_wave_tangential_state(kx[center], ky[center], kz, eps, mu, false));

    inc(center, 0) *= te_scale;
    inc(harmonic_count + center, 0) *= tm_scale;
    return inc;
}

Real interpolate_axis(Real min_value, Real max_value, int count, int index) {
    if (count <= 1) {
        return min_value;
    }
    const Real t = static_cast<Real>(index) / static_cast<Real>(count - 1);
    return min_value + (max_value - min_value) * t;
}

Real total_stack_thickness(const std::vector<Real>& thicknesses) {
    Real total = 0.0;
    for (Real thickness : thicknesses) {
        total += thickness;
    }
    return total;
}

LocatedGlobalDepth locate_global_depth(const std::vector<Real>& thicknesses, Real z_um) {
    require_finite(z_um, "field z coordinate");
    if (z_um < 0.0) {
        return {LocatedRegion::Superstrate, -1, z_um};
    }
    const Real total = total_stack_thickness(thicknesses);
    if (z_um > total) {
        return {LocatedRegion::Substrate, static_cast<int>(thicknesses.size()), z_um - total};
    }
    const LocatedDepth depth = locate_depth_in_finite_stack(thicknesses, z_um);
    return {LocatedRegion::Layer, depth.layer_index, depth.z_local_um};
}

Matrix field_state_coefficients(const PreparedStack& stack,
                                const StackAmplitudes& amplitudes,
                                const std::vector<Real>& thicknesses,
                                const LocalFieldPoint& point,
                                Real wavelength_um) {
    if (point.layer_index < 0 ||
        point.layer_index >= static_cast<int>(stack.media.size()) - 2) {
        throw std::out_of_range("field sample layer_index is outside the finite layer stack");
    }
    const auto layer_index = static_cast<std::size_t>(point.layer_index);
    const Real thickness = thicknesses[layer_index];
    if (point.z_um < -1e-12 || point.z_um > thickness + 1e-12) {
        throw std::out_of_range("field sample z_um is outside the requested finite layer");
    }

    const LayerModes& modes = stack.media[layer_index + 1];
    const std::size_t harmonic_count = static_cast<std::size_t>(stack.total_harmonics);
    const std::size_t mode_count = 2 * harmonic_count;
    Matrix state(4 * harmonic_count, 1);
    const Real k0z = two_pi * point.z_um / wavelength_um;
    const Real k0_up = two_pi * (thickness - point.z_um) / wavelength_um;
    for (std::size_t mode = 0; mode < mode_count; ++mode) {
        const Complex down_phase = bounded_exp(iu * modes.gamma[mode] * k0z);
        const Complex down_amp = amplitudes.layer_down_top[layer_index](mode, 0) * down_phase;
        const std::size_t up_col = mode_count + mode;
        // Up-mode gamma is stored with the backward sign, so convert it to the
        // bottom-to-point propagation factor.
        const Complex up_phase = bounded_exp(iu * (-modes.gamma[up_col]) * k0_up);
        const Complex up_amp = amplitudes.layer_up_bottom[layer_index](mode, 0) * up_phase;
        for (std::size_t row = 0; row < state.rows(); ++row) {
            state(row, 0) += modes.W(row, mode) * down_amp +
                             modes.W(row, up_col) * up_amp;
        }
    }
    return state;
}

Matrix halfspace_state_coefficients(const LayerModes& modes,
                                    const Matrix& down_amplitudes,
                                    const Matrix& up_amplitudes,
                                    Real z_um,
                                    Real wavelength_um) {
    const std::size_t harmonic_count = modes.W.rows() / 4;
    const std::size_t mode_count = 2 * harmonic_count;
    Matrix state(4 * harmonic_count, 1);
    const Real k0z = two_pi * z_um / wavelength_um;

    for (std::size_t mode = 0; mode < mode_count; ++mode) {
        const Complex down_phase = bounded_exp(iu * modes.gamma[mode] * k0z);
        const Complex down_amp = down_amplitudes.empty()
            ? Complex{}
            : down_amplitudes(mode, 0) * down_phase;
        const std::size_t up_col = mode_count + mode;
        const Complex up_phase = bounded_exp(iu * modes.gamma[up_col] * k0z);
        const Complex up_amp = up_amplitudes.empty()
            ? Complex{}
            : up_amplitudes(mode, 0) * up_phase;
        for (std::size_t row = 0; row < state.rows(); ++row) {
            state(row, 0) += modes.W(row, mode) * down_amp +
                             modes.W(row, up_col) * up_amp;
        }
    }
    return state;
}

Matrix global_field_state_coefficients(const PreparedStack& stack,
                                       const StackAmplitudes& amplitudes,
                                       const std::vector<Real>& thicknesses,
                                       const Matrix& incident,
                                       const LocatedGlobalDepth& depth,
                                       Real wavelength_um) {
    if (depth.region == LocatedRegion::Superstrate) {
        return halfspace_state_coefficients(
            stack.media.front(), incident, amplitudes.reflected, depth.z_local_um, wavelength_um);
    }
    if (depth.region == LocatedRegion::Substrate) {
        return halfspace_state_coefficients(
            stack.media.back(),
            amplitudes.transmitted,
            Matrix{},
            depth.z_local_um,
            wavelength_um);
    }
    const LocalFieldPoint point{depth.layer_index, depth.z_local_um};
    return field_state_coefficients(stack, amplitudes, thicknesses, point, wavelength_um);
}

void fill_spatial_phase_row(std::vector<Complex>& phases,
                            std::size_t row,
                            const std::vector<Complex>& wavevectors,
                            Real coordinate_um,
                            Real phase_scale) {
    Complex* dst = phases.data() + row * wavevectors.size();
    for (std::size_t h = 0; h < wavevectors.size(); ++h) {
        dst[h] = std::exp(iu * wavevectors[h] * coordinate_um * phase_scale);
    }
}

SpatialPhaseCache build_spatial_phase_cache(const FieldPlaneRequest& request,
                                            const std::vector<Complex>& kx,
                                            const std::vector<Complex>& ky,
                                            Real wavelength_um) {
    SpatialPhaseCache cache;
    cache.harmonic_count = kx.size();
    const Real phase_scale = two_pi / wavelength_um;
    const auto u_points = static_cast<std::size_t>(request.u_points);
    const auto v_points = static_cast<std::size_t>(request.v_points);
    cache.u_phase.resize(u_points * cache.harmonic_count);

    switch (request.plane) {
    case FieldPlane::XY:
        cache.v_varies = true;
        cache.v_phase.resize(v_points * cache.harmonic_count);
        for (std::size_t iu = 0; iu < u_points; ++iu) {
            const Real x = interpolate_axis(
                request.u_min_um, request.u_max_um, request.u_points, static_cast<int>(iu));
            fill_spatial_phase_row(cache.u_phase, iu, kx, x, phase_scale);
        }
        for (std::size_t iv = 0; iv < v_points; ++iv) {
            const Real y = interpolate_axis(
                request.v_min_um, request.v_max_um, request.v_points, static_cast<int>(iv));
            fill_spatial_phase_row(cache.v_phase, iv, ky, y, phase_scale);
        }
        break;
    case FieldPlane::XZ:
        cache.v_varies = false;
        cache.v_phase.resize(cache.harmonic_count);
        for (std::size_t iu = 0; iu < u_points; ++iu) {
            const Real x = interpolate_axis(
                request.u_min_um, request.u_max_um, request.u_points, static_cast<int>(iu));
            fill_spatial_phase_row(cache.u_phase, iu, kx, x, phase_scale);
        }
        fill_spatial_phase_row(cache.v_phase, 0, ky, request.fixed_um, phase_scale);
        break;
    case FieldPlane::YZ:
        cache.v_varies = false;
        cache.v_phase.resize(cache.harmonic_count);
        for (std::size_t iu = 0; iu < u_points; ++iu) {
            const Real y = interpolate_axis(
                request.u_min_um, request.u_max_um, request.u_points, static_cast<int>(iu));
            fill_spatial_phase_row(cache.u_phase, iu, ky, y, phase_scale);
        }
        fill_spatial_phase_row(cache.v_phase, 0, kx, request.fixed_um, phase_scale);
        break;
    }
    return cache;
}

FieldValue accumulate_field_value_at(const FieldHarmonicState& state,
                                     const SpatialPhaseCache& phases,
                                     std::size_t iu,
                                     std::size_t iv) {
    FieldValue out;
    for (std::size_t h = 0; h < phases.harmonic_count; ++h) {
        const Complex phase = phases.phase(iu, iv, h);
        out.Ex += state.Ex(h, 0) * phase;
        out.Ey += state.Ey(h, 0) * phase;
        out.Ez += state.Ez(h, 0) * phase;
        out.Hx += state.Hx(h, 0) * phase;
        out.Hy += state.Hy(h, 0) * phase;
        out.Hz += state.Hz(h, 0) * phase;
    }
    return out;
}

void validate_field_plane_request(const FieldPlaneRequest& request) {
    if (request.u_points <= 0 || request.v_points <= 0) {
        throw std::invalid_argument("field plane point counts must be positive");
    }
    require_finite(request.u_min_um, "field plane u_min_um");
    require_finite(request.u_max_um, "field plane u_max_um");
    require_finite(request.v_min_um, "field plane v_min_um");
    require_finite(request.v_max_um, "field plane v_max_um");
    require_finite(request.fixed_um, "field plane fixed_um");
    if (request.components.empty()) {
        throw std::invalid_argument("field plane component list must not be empty");
    }
    if (request.workers < 1) {
        throw std::invalid_argument("field plane workers must be positive");
    }
}

std::vector<FieldLayerOperators> build_field_layer_operators(
    const std::vector<LayerSpec>& layers,
    const HarmonicBasis& basis,
    Real wavelength_um,
    const PeriodicTensorCache* periodic_cache) {
    std::vector<FieldLayerOperators> field_layers;
    field_layers.reserve(layers.size());
    if (periodic_cache != nullptr && periodic_cache->size() != layers.size()) {
        throw std::invalid_argument("field periodic tensor cache must match layer count");
    }
    for (std::size_t layer_index = 0; layer_index < layers.size(); ++layer_index) {
        const TensorFourierMatrices* cached_tensors = periodic_cache == nullptr
            ? nullptr
            : periodic_cache->at(layer_index).get();
        field_layers.push_back(build_field_layer_operators(
            layers[layer_index],
            basis,
            wavelength_um,
            cached_tensors));
    }
    return field_layers;
}

const FieldLayerOperators& operators_for_depth(
    const std::vector<FieldLayerOperators>& field_layers,
    const LocatedGlobalDepth& depth,
    const FieldLayerOperators& superstrate_ops,
    const FieldLayerOperators& substrate_ops) {
    if (depth.region == LocatedRegion::Superstrate) {
        return superstrate_ops;
    }
    if (depth.region == LocatedRegion::Substrate) {
        return substrate_ops;
    }
    return field_layers[static_cast<std::size_t>(depth.layer_index)];
}

Vec3 field_plane_point(const FieldPlaneRequest& request, int iu, int iv) {
    const Real u = interpolate_axis(request.u_min_um, request.u_max_um, request.u_points, iu);
    const Real v = interpolate_axis(request.v_min_um, request.v_max_um, request.v_points, iv);
    switch (request.plane) {
    case FieldPlane::XY:
        return {u, v, request.fixed_um};
    case FieldPlane::XZ:
        return {u, request.fixed_um, v};
    case FieldPlane::YZ:
        return {request.fixed_um, u, v};
    }
    throw std::invalid_argument("unsupported field plane");
}

} // namespace

const char* field_component_name(FieldComponent component) {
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

const char* field_plane_name(FieldPlane plane) {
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

Complex field_component_value(const FieldValue& value, FieldComponent component) {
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

Real field_component_magnitude(const FieldValue& value, FieldComponent component) {
    return std::abs(field_component_value(value, component));
}

FieldPlaneResult RcwaSolver::solve_field_plane(const FieldPlaneRequest& request) const {
    validate_field_plane_request(request);
    const SolverState& s = state();

    const StackBuilder builder(
        s.harmonic_count,
        s.order_x,
        s.order_y,
        s.harmonic_count_mode,
        s.truncation,
        s.layers);
    PeriodicTensorCache periodic_cache = builder.has_cacheable_periodic_layers()
        ? builder.make_periodic_tensor_cache(s.wavelength_um)
        : PeriodicTensorCache{};
    const PeriodicTensorCache* periodic_cache_ptr = periodic_cache.empty()
        ? nullptr
        : &periodic_cache;

    PreparedStack stack = builder.prepare(
        s.wavelength_um,
        s.theta_deg,
        s.phi_deg,
        s.superstrate,
        s.substrate,
        periodic_cache_ptr);
    const Matrix incident = physical_incident_amplitudes(
        stack, s.superstrate, s.wavelength_um, s.pol);
    StackAmplitudes amplitudes = solve_stack_amplitudes(stack, incident);
    const std::vector<Real> thicknesses = finite_layer_thicknesses(s.layers);

    std::vector<FieldLayerOperators> field_layers =
        build_field_layer_operators(s.layers, stack.basis, s.wavelength_um, periodic_cache_ptr);
    const FieldLayerOperators superstrate_ops = build_field_layer_operators(
        UniformLayer{s.superstrate, 0.0}, stack.basis, s.wavelength_um, nullptr);
    const FieldLayerOperators substrate_ops = build_field_layer_operators(
        UniformLayer{s.substrate, 0.0}, stack.basis, s.wavelength_um, nullptr);

    const auto kx = diagonal_entries(stack.Kx);
    const auto ky = diagonal_entries(stack.Ky);
    const auto harmonic_count = static_cast<std::size_t>(stack.total_harmonics);
    const SpatialPhaseCache phase_cache =
        build_spatial_phase_cache(request, kx, ky, s.wavelength_um);

    FieldPlaneResult out;
    out.plane = request.plane;
    out.wavelength_um = s.wavelength_um;
    out.theta_deg = s.theta_deg;
    out.phi_deg = s.phi_deg;
    out.N = stack.total_harmonics;
    out.u_points = request.u_points;
    out.v_points = request.v_points;

    const auto point_count = static_cast<std::size_t>(request.u_points) *
        static_cast<std::size_t>(request.v_points);
    const auto component_count = request.components.size();
    out.samples.resize(checked_product(point_count, component_count, "field plane output sample"));
    const auto make_depth_state = [&](int iv) {
        const Vec3 point = field_plane_point(request, 0, iv);
        const LocatedGlobalDepth depth = locate_global_depth(thicknesses, point.z);
        const Matrix state =
            global_field_state_coefficients(
                stack, amplitudes, thicknesses, incident, depth, s.wavelength_um);
        const FieldLayerOperators& ops =
            operators_for_depth(field_layers, depth, superstrate_ops, substrate_ops);
        ComputedDepthState row_state;
        row_state.depth = depth;
        row_state.fields = harmonic_field_components(
            state,
            ops,
            kx,
            ky,
            harmonic_count);
        return std::make_shared<const ComputedDepthState>(std::move(row_state));
    };

    std::vector<std::shared_ptr<const ComputedDepthState>> row_states(
        static_cast<std::size_t>(request.v_points));
    if (request.plane == FieldPlane::XY) {
        const auto shared_state = make_depth_state(0);
        std::fill(row_states.begin(), row_states.end(), shared_state);
    } else {
        for (int iv = 0; iv < request.v_points; ++iv) {
            row_states[static_cast<std::size_t>(iv)] = make_depth_state(iv);
        }
    }

    run_indexed_jobs(point_count, request.workers, [&](std::size_t linear) {
        const int iu = static_cast<int>(linear % static_cast<std::size_t>(request.u_points));
        const int iv = static_cast<int>(linear / static_cast<std::size_t>(request.u_points));
        const Vec3 point = field_plane_point(request, iu, iv);
        const auto& row_state = *row_states[static_cast<std::size_t>(iv)];
        const FieldValue value = accumulate_field_value_at(
            row_state.fields,
            phase_cache,
            static_cast<std::size_t>(iu),
            static_cast<std::size_t>(iv));
        const std::size_t sample_base = linear * component_count;
        for (std::size_t component_index = 0; component_index < component_count;
             ++component_index) {
            const FieldComponent component = request.components[component_index];
            const Complex component_value = field_component_value(value, component);
            out.samples[sample_base + component_index] = FieldPlaneSample{
                iu,
                iv,
                row_state.depth.layer_index,
                point.x,
                point.y,
                point.z,
                row_state.depth.z_local_um,
                component,
                component_value,
                std::abs(component_value),
            };
        }
    });
    return out;
}

} // namespace rcwa
