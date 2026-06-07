#include "rcwa/rcwa_solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "rcwa/fourier.hpp"
#include "rcwa/layer.hpp"
#include "rcwa/solver_internal.hpp"

namespace rcwa {

namespace {

Real deg_to_rad(Real deg) {
    return deg * pi / 180.0;
}

template <typename RunBatch>
auto run_solver_spectrum_batch(
    int harmonic_count,
    int order_x,
    int order_y,
    bool harmonic_count_mode,
    LatticeTruncation truncation,
    const Material& superstrate,
    const Material& substrate,
    const std::vector<LayerSpec>& layers,
    Polarization default_polarization,
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations,
    int workers,
    RunBatch&& run_batch) {
    if (theta_degs.empty() || wavelengths_um.empty()) {
        using Result = decltype(run_batch(
            std::declval<const StackBuilder&>(),
            superstrate,
            substrate,
            theta_degs,
            phi_deg,
            wavelengths_um,
            std::vector<Polarization>{},
            workers));
        return Result{};
    }

    const std::vector<Polarization> pols =
        polarizations.empty() ? std::vector<Polarization>{default_polarization} : polarizations;
    const StackBuilder builder(
        harmonic_count,
        order_x,
        order_y,
        harmonic_count_mode,
        truncation,
        layers);
    return run_batch(
        builder,
        superstrate,
        substrate,
        theta_degs,
        phi_deg,
        wavelengths_um,
        pols,
        workers);
}

} // namespace

RcwaSolver::RcwaSolver()
    : state_(std::make_unique<SolverState>()) {}

RcwaSolver::RcwaSolver(const RcwaSolver& other)
    : state_(std::make_unique<SolverState>(
          other.state_ ? *other.state_ : SolverState{})) {}

RcwaSolver& RcwaSolver::operator=(const RcwaSolver& other) {
    if (this == &other) {
        return *this;
    }
    if (!state_) {
        state_ = std::make_unique<SolverState>(
            other.state_ ? *other.state_ : SolverState{});
    } else if (other.state_) {
        *state_ = *other.state_;
    } else {
        *state_ = SolverState{};
    }
    return *this;
}

RcwaSolver::RcwaSolver(RcwaSolver&& other) noexcept
    : state_(std::move(other.state_)) {
    if (!state_) {
        state_ = std::make_unique<SolverState>();
    }
    if (!other.state_) {
        other.state_ = std::make_unique<SolverState>();
    }
}

RcwaSolver& RcwaSolver::operator=(RcwaSolver&& other) noexcept {
    if (this != &other) {
        state_ = std::move(other.state_);
        if (!state_) {
            state_ = std::make_unique<SolverState>();
        }
        if (!other.state_) {
            other.state_ = std::make_unique<SolverState>();
        }
    }
    return *this;
}

RcwaSolver::~RcwaSolver() = default;

SolverState& RcwaSolver::state() {
    if (!state_) {
        state_ = std::make_unique<SolverState>();
    }
    return *state_;
}

const SolverState& RcwaSolver::state() const {
    return *state_;
}

void RcwaSolver::set_wavelength(Real lambda_um) {
    state().wavelength_um = lambda_um;
}

void RcwaSolver::set_incidence(Real theta_deg, Real phi_deg) {
    SolverState& s = state();
    s.theta_deg = theta_deg;
    s.phi_deg = phi_deg;
}

void RcwaSolver::set_harmonic_count(int harmonic_count, LatticeTruncation truncation) {
    SolverState& s = state();
    s.harmonic_count = harmonic_count;
    s.order_x = 0;
    s.order_y = 0;
    s.harmonic_count_mode = true;
    s.truncation = truncation;
}

void RcwaSolver::set_harmonic_orders(int order_x,
                                     int order_y,
                                     LatticeTruncation truncation) {
    SolverState& s = state();
    s.harmonic_count = 0;
    s.order_x = order_x;
    s.order_y = order_y;
    s.harmonic_count_mode = false;
    s.truncation = truncation;
}

void RcwaSolver::set_polarization(Polarization pol) {
    state().pol = pol;
}

void RcwaSolver::set_superstrate(Material m) {
    state().superstrate = std::move(m);
}

void RcwaSolver::set_substrate(Material m) {
    state().substrate = std::move(m);
}

void RcwaSolver::add_layer(LayerSpec layer) {
    state().layers.push_back(std::move(layer));
}

void RcwaSolver::add_uniform_layer(Material mat, Real thickness_um) {
    state().layers.push_back(UniformLayer{std::move(mat), thickness_um});
}

void RcwaSolver::add_grating_layer(GratingLayer g) {
    state().layers.push_back(std::move(g));
}

void RcwaSolver::add_periodic_layer_2d(PeriodicLayer2D layer) {
    state().layers.push_back(std::move(layer));
}

void RcwaSolver::add_patterned_layer_2d(PatternedLayer2D layer) {
    state().layers.push_back(std::move(layer));
}

void RcwaSolver::add_precomputed_periodic_layer_2d(PrecomputedPeriodicLayer2D layer) {
    state().layers.push_back(
        std::make_shared<const PrecomputedPeriodicLayer2D>(std::move(layer)));
}

void RcwaSolver::add_precomputed_periodic_layer_2d(PrecomputedPeriodicLayer2DPtr layer) {
    state().layers.push_back(std::move(layer));
}

void RcwaSolver::clear_layers() {
    state().layers.clear();
}

void require_positive(Real value, const char* name) {
    if (!(value > 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be a positive finite value");
    }
}

void require_finite(Real value, const char* name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be finite");
    }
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

StackLattice infer_stack_lattice(const std::vector<LayerSpec>& layers) {
    StackLattice lattice;
    for (const auto& layer : layers) {
        if (const auto* g = std::get_if<GratingLayer>(&layer)) {
            require_positive(g->period_um, "grating period_x");
            require_positive(g->period_y_um, "grating period_y");
            if (!lattice.has_periodic_layer) {
                lattice.period_x_um = g->period_um;
                lattice.period_y_um = g->period_y_um;
                lattice.has_periodic_layer = true;
            } else {
                require_nearly_equal(lattice.period_x_um, g->period_um, "grating x period");
                require_nearly_equal(lattice.period_y_um, g->period_y_um, "grating y period");
            }
        } else if (const auto* p = std::get_if<PeriodicLayer2D>(&layer)) {
            require_positive(p->period_x_um, "2D layer period_x");
            require_positive(p->period_y_um, "2D layer period_y");
            if (!lattice.has_periodic_layer) {
                lattice.period_x_um = p->period_x_um;
                lattice.period_y_um = p->period_y_um;
                lattice.has_periodic_layer = true;
            } else {
                require_nearly_equal(lattice.period_x_um, p->period_x_um, "2D layer x period");
                require_nearly_equal(lattice.period_y_um, p->period_y_um, "2D layer y period");
            }
        } else if (const auto* p = std::get_if<PatternedLayer2D>(&layer)) {
            require_positive(p->period_x_um, "patterned layer period_x");
            require_positive(p->period_y_um, "patterned layer period_y");
            if (!lattice.has_periodic_layer) {
                lattice.period_x_um = p->period_x_um;
                lattice.period_y_um = p->period_y_um;
                lattice.has_periodic_layer = true;
            } else {
                require_nearly_equal(
                    lattice.period_x_um, p->period_x_um, "patterned layer x period");
                require_nearly_equal(
                    lattice.period_y_um, p->period_y_um, "patterned layer y period");
            }
        } else if (const auto* p = std::get_if<PrecomputedPeriodicLayer2DPtr>(&layer)) {
            if (!*p) {
                throw std::invalid_argument("precomputed 2D periodic layer pointer must not be null");
            }
            require_positive((*p)->period_x_um, "precomputed 2D layer period_x");
            require_positive((*p)->period_y_um, "precomputed 2D layer period_y");
            if (!lattice.has_periodic_layer) {
                lattice.period_x_um = (*p)->period_x_um;
                lattice.period_y_um = (*p)->period_y_um;
                lattice.has_periodic_layer = true;
            } else {
                require_nearly_equal(
                    lattice.period_x_um, (*p)->period_x_um, "precomputed 2D layer x period");
                require_nearly_equal(
                    lattice.period_y_um, (*p)->period_y_um, "precomputed 2D layer y period");
            }
        }
    }
    return lattice;
}

void validate_common_scalar_mu(const Material& a,
                               const Material& b,
                               Real wavelength_um,
                               const char* context) {
    Complex ma{};
    Complex mb{};
    if (!tensor_is_scalar(a.mu_tensor(wavelength_um), &ma) ||
        !tensor_is_scalar(b.mu_tensor(wavelength_um), &mb)) {
        throw std::runtime_error(std::string(context) +
            " supports tensor epsilon with scalar permeability only");
    }
    if (std::abs(ma - mb) > 1e-12) {
        throw std::runtime_error(std::string(context) +
            " requires one common scalar permeability");
    }
}

void validate_thickness(Real thickness_um, const char* context) {
    if (thickness_um < 0.0 || !std::isfinite(thickness_um)) {
        throw std::invalid_argument(std::string(context) +
            " thickness must be a finite non-negative value");
    }
}

void validate_grating_layer(const GratingLayer& g, Real wavelength_um) {
    validate_thickness(g.thickness_um, "grating layer");
    require_positive(g.period_um, "grating period_x");
    require_positive(g.period_y_um, "grating period_y");
    if (g.fill_factor < 0.0 || g.fill_factor > 1.0 || !std::isfinite(g.fill_factor)) {
        throw std::invalid_argument("grating fill_factor must be in [0, 1]");
    }
    validate_common_scalar_mu(
        g.material_ridge, g.material_groove, wavelength_um, "1D grating layer");
}

void validate_sample_mu(const PeriodicLayer2D& layer, Real wavelength_um) {
    if (layer.cells.empty()) {
        throw std::invalid_argument("2D periodic layer cells must not be empty");
    }
    Complex mu0{};
    for (std::size_t i = 0; i < layer.cells.size(); ++i) {
        Complex mu{};
        if (!tensor_is_scalar(layer.cells[i].mu_tensor(wavelength_um), &mu)) {
            throw std::runtime_error(
                "2D periodic layer supports tensor epsilon with scalar permeability only");
        }
        if (i == 0) {
            mu0 = mu;
        } else if (std::abs(mu - mu0) > 1e-12) {
            throw std::runtime_error(
                "2D periodic layer requires one common scalar permeability");
        }
    }
}

void validate_periodic_layer_2d(const PeriodicLayer2D& layer, Real wavelength_um) {
    validate_thickness(layer.thickness_um, "2D periodic layer");
    const std::size_t expected = checked_sample_size(
        layer.sample_count_x, layer.sample_count_y);
    if (layer.cells.size() != expected) {
        throw std::invalid_argument(
            "2D periodic layer cells size must equal sample_count_x * sample_count_y");
    }
    require_positive(layer.period_x_um, "2D layer period_x");
    require_positive(layer.period_y_um, "2D layer period_y");
    validate_sample_mu(layer, wavelength_um);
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

TensorFourierMatrices tensor_matrices_for_layer(const LayerSpec& spec,
                                                const HarmonicBasis& basis,
                                                Real wavelength_um) {
    if (const auto* u = std::get_if<UniformLayer>(&spec)) {
        const auto [eps, mu] = u->material.tensors(wavelength_um);
        return tensor_fourier_matrices_uniform(
            eps,
            mu,
            basis);
    }
    if (const auto* g = std::get_if<GratingLayer>(&spec)) {
        const auto [eps_ridge, mu_ridge] = g->material_ridge.tensors(wavelength_um);
        const auto [eps_groove, mu_groove] = g->material_groove.tensors(wavelength_um);
        return tensor_fourier_matrices_binary_grating(
            g->fill_factor,
            eps_ridge,
            eps_groove,
            mu_ridge,
            mu_groove,
            basis);
    }
    if (const auto* p = std::get_if<PeriodicLayer2D>(&spec)) {
        validate_periodic_sampling(*p, basis);
        return tensor_periodic_matrices_2d(*p, basis, wavelength_um);
    }
    if (const auto* p = std::get_if<PatternedLayer2D>(&spec)) {
        return tensor_fourier_matrices_patterned_layer_2d(*p, basis, wavelength_um);
    }
    if (const auto* p = std::get_if<PrecomputedPeriodicLayer2DPtr>(&spec)) {
        if (!*p) {
            throw std::invalid_argument("precomputed 2D periodic layer pointer must not be null");
        }
        return (*p)->tensors;
    }
    throw std::invalid_argument("unsupported layer specification");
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
    validate_grating_layer(layer, wavelength_um);
    const auto [eps_ridge, mu_ridge] = layer.material_ridge.tensors(wavelength_um);
    const auto [eps_groove, mu_groove] = layer.material_groove.tensors(wavelength_um);
    TensorFourierMatrices tensors = tensor_fourier_matrices_binary_grating(
        layer.fill_factor,
        eps_ridge,
        eps_groove,
        mu_ridge,
        mu_groove,
        basis);
    return compute_periodic_modes(tensors, Kx, Ky, layer.thickness_um, wavelength_um);
}

LayerModes compute_periodic_layer_modes(const PeriodicLayer2D& layer,
                                        const Matrix& Kx,
                                        const Matrix& Ky,
                                        const HarmonicBasis& basis,
                                        Real wavelength_um) {
    validate_periodic_layer_2d(layer, wavelength_um);
    validate_periodic_sampling(layer, basis);
    const auto tensors = tensor_periodic_matrices_2d(layer, basis, wavelength_um);
    return compute_periodic_modes(tensors, Kx, Ky, layer.thickness_um, wavelength_um);
}

LayerModes compute_patterned_layer_modes(const PatternedLayer2D& layer,
                                         const Matrix& Kx,
                                         const Matrix& Ky,
                                         const HarmonicBasis& basis,
                                         Real wavelength_um) {
    const auto tensors =
        tensor_fourier_matrices_patterned_layer_2d(layer, basis, wavelength_um);
    return compute_periodic_modes(tensors, Kx, Ky, layer.thickness_um, wavelength_um);
}

void validate_precomputed_periodic_layer_2d(const PrecomputedPeriodicLayer2D& layer) {
    validate_thickness(layer.thickness_um, "precomputed 2D periodic layer");
    require_positive(layer.period_x_um, "precomputed 2D layer period_x");
    require_positive(layer.period_y_um, "precomputed 2D layer period_y");
}

LayerModes compute_precomputed_periodic_layer_modes(const PrecomputedPeriodicLayer2D& layer,
                                                   const Matrix& Kx,
                                                   const Matrix& Ky,
                                                   Real wavelength_um) {
    validate_precomputed_periodic_layer_2d(layer);
    return compute_periodic_modes(layer.tensors, Kx, Ky, layer.thickness_um, wavelength_um);
}

std::shared_ptr<const TensorFourierMatrices> periodic_tensor_cache_for_layer(
    const LayerSpec& spec,
    const HarmonicBasis& basis,
    Real wavelength_um) {
    if (const auto* g = std::get_if<GratingLayer>(&spec)) {
        validate_grating_layer(*g, wavelength_um);
        const auto [eps_ridge, mu_ridge] = g->material_ridge.tensors(wavelength_um);
        const auto [eps_groove, mu_groove] = g->material_groove.tensors(wavelength_um);
        return std::make_shared<const TensorFourierMatrices>(
            tensor_fourier_matrices_binary_grating(
                g->fill_factor,
                eps_ridge,
                eps_groove,
                mu_ridge,
                mu_groove,
                basis));
    }
    if (const auto* p = std::get_if<PeriodicLayer2D>(&spec)) {
        return std::make_shared<const TensorFourierMatrices>(
            tensor_periodic_matrices_2d(*p, basis, wavelength_um));
    }
    if (const auto* p = std::get_if<PatternedLayer2D>(&spec)) {
        return std::make_shared<const TensorFourierMatrices>(
            tensor_fourier_matrices_patterned_layer_2d(*p, basis, wavelength_um));
    }
    if (const auto* p = std::get_if<PrecomputedPeriodicLayer2DPtr>(&spec)) {
        if (!*p) {
            throw std::invalid_argument("precomputed 2D periodic layer pointer must not be null");
        }
        validate_precomputed_periodic_layer_2d(**p);
        return std::shared_ptr<const TensorFourierMatrices>(*p, &(*p)->tensors);
    }
    return {};
}

LayerModes compute_layer_modes(const LayerSpec& spec,
                               const Matrix& Kx,
                               const Matrix& Ky,
                               const HarmonicBasis& basis,
                               Real wavelength_um,
                               const TensorFourierMatrices* cached_tensors) {
    const int total_harmonics = static_cast<int>(basis.size());
    if (const auto* u = std::get_if<UniformLayer>(&spec)) {
        return compute_uniform_layer_modes(
            *u, Kx, Ky, total_harmonics, wavelength_um);
    }
    if (const auto* g = std::get_if<GratingLayer>(&spec)) {
        if (cached_tensors != nullptr) {
            return compute_periodic_modes(
                *cached_tensors, Kx, Ky, g->thickness_um, wavelength_um);
        }
        return compute_grating_layer_modes(*g, Kx, Ky, basis, wavelength_um);
    }
    if (const auto* p = std::get_if<PeriodicLayer2D>(&spec)) {
        if (cached_tensors != nullptr) {
            return compute_periodic_modes(
                *cached_tensors, Kx, Ky, p->thickness_um, wavelength_um);
        }
        return compute_periodic_layer_modes(*p, Kx, Ky, basis, wavelength_um);
    }
    if (const auto* p = std::get_if<PatternedLayer2D>(&spec)) {
        if (cached_tensors != nullptr) {
            return compute_periodic_modes(
                *cached_tensors, Kx, Ky, p->thickness_um, wavelength_um);
        }
        return compute_patterned_layer_modes(*p, Kx, Ky, basis, wavelength_um);
    }
    if (const auto* p = std::get_if<PrecomputedPeriodicLayer2DPtr>(&spec)) {
        if (!*p) {
            throw std::invalid_argument("precomputed 2D periodic layer pointer must not be null");
        }
        if (cached_tensors != nullptr) {
            return compute_periodic_modes(
                *cached_tensors, Kx, Ky, (*p)->thickness_um, wavelength_um);
        }
        return compute_precomputed_periodic_layer_modes(**p, Kx, Ky, wavelength_um);
    }
    throw std::invalid_argument("unsupported layer specification");
}

Real layer_thickness_um(const LayerSpec& spec) {
    if (const auto* u = std::get_if<UniformLayer>(&spec)) {
        return u->thickness_um;
    }
    if (const auto* g = std::get_if<GratingLayer>(&spec)) {
        return g->thickness_um;
    }
    if (const auto* p = std::get_if<PeriodicLayer2D>(&spec)) {
        return p->thickness_um;
    }
    if (const auto* p = std::get_if<PatternedLayer2D>(&spec)) {
        return p->thickness_um;
    }
    if (const auto* p = std::get_if<PrecomputedPeriodicLayer2DPtr>(&spec)) {
        if (!*p) {
            throw std::invalid_argument("precomputed 2D periodic layer pointer must not be null");
        }
        return (*p)->thickness_um;
    }
    throw std::invalid_argument("unsupported layer specification");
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

bool stack_has_cacheable_periodic_layers(const std::vector<LayerSpec>& layers) {
    for (const auto& layer : layers) {
        if (std::holds_alternative<GratingLayer>(layer) ||
            std::holds_alternative<PeriodicLayer2D>(layer) ||
            std::holds_alternative<PatternedLayer2D>(layer) ||
            std::holds_alternative<PrecomputedPeriodicLayer2DPtr>(layer)) {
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

bool StackBuilder::has_cacheable_periodic_layers() const {
    return stack_has_cacheable_periodic_layers(layers_);
}

PeriodicTensorCache StackBuilder::make_periodic_tensor_cache(Real wavelength_um) const {
    PeriodicTensorCache cache;
    cache.reserve(layers_.size());
    for (const auto& layer : layers_) {
        cache.push_back(periodic_tensor_cache_for_layer(layer, geometry_.basis, wavelength_um));
    }
    return cache;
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
    for (std::size_t r = 0; r < state_size_; ++r) {
        for (std::size_t c = 0; c < rhs.cols(); ++c) {
            Complex sum{};
            for (std::size_t k = 0; k < mode_count_; ++k) {
                sum += modes.W(r, source_offset + k) * rhs(k, c);
            }
            out(r, c) = scale * sum;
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
    for (std::size_t r = 0; r < state_size_; ++r) {
        for (std::size_t c = 0; c < mode_count_; ++c) {
            target(row + r, col + c) = scale * modes.W(r, source_offset + c);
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
    for (std::size_t r = 0; r < state_size_; ++r) {
        for (std::size_t c = 0; c < mode_count_; ++c) {
            target(row + r, col + c) =
                scale * modes.W(r, source_offset + c) * phase[source_offset + c];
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
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = m(i, i);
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

SpectrumResult RcwaSolver::solve() const {
    return solve_spectrum_only();
}

SpectrumResult RcwaSolver::solve_spectrum_only() const {
    const SolverState& s = state();
    PreparedStack stack = prepare_stack(
        s.wavelength_um,
        s.theta_deg,
        s.phi_deg,
        s.harmonic_count,
        s.order_x,
        s.order_y,
        s.harmonic_count_mode,
        s.truncation,
        s.superstrate,
        s.substrate,
        s.layers);
    auto results = compute_stack_efficiencies_for_polarizations(
        stack.media,
        stack.total_harmonics,
        stack.center_idx,
        {s.pol});
    return make_spectrum_result(
        stack,
        std::move(results.front()),
        s.wavelength_um,
        s.theta_deg,
        s.phi_deg);
}

std::vector<SpectrumResult> RcwaSolver::solve_spectrum_only_for_polarizations(
    const std::vector<Polarization>& polarizations) const {
    if (polarizations.empty()) {
        return {};
    }
    const SolverState& s = state();
    PreparedStack stack = prepare_stack(
        s.wavelength_um,
        s.theta_deg,
        s.phi_deg,
        s.harmonic_count,
        s.order_x,
        s.order_y,
        s.harmonic_count_mode,
        s.truncation,
        s.superstrate,
        s.substrate,
        s.layers);
    auto diffraction = compute_stack_efficiencies_for_polarizations(
        stack.media,
        stack.total_harmonics,
        stack.center_idx,
        polarizations);

    std::vector<SpectrumResult> results;
    results.reserve(polarizations.size());
    for (auto& d : diffraction) {
        results.push_back(
            make_spectrum_result(stack, std::move(d), s.wavelength_um, s.theta_deg, s.phi_deg));
    }
    return results;
}

template <typename Result, typename RunBatch>
std::vector<Result> RcwaSolver::solve_spectrum_batch_for_angles_with(
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations,
    int workers,
    RunBatch&& run_batch) const {
    const SolverState& s = state();
    return run_solver_spectrum_batch(
        s.harmonic_count,
        s.order_x,
        s.order_y,
        s.harmonic_count_mode,
        s.truncation,
        s.superstrate,
        s.substrate,
        s.layers,
        s.pol,
        theta_degs,
        phi_deg,
        wavelengths_um,
        polarizations,
        workers,
        std::forward<RunBatch>(run_batch));
}

std::vector<SpectrumResult> RcwaSolver::solve_spectrum_batch_only(
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations) const {
    return solve_spectrum_batch_only(wavelengths_um, polarizations, 1);
}

std::vector<SpectrumResult> RcwaSolver::solve_spectrum_batch_only(
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    const SolverState& s = state();
    return solve_spectrum_batch_for_angles(
        std::vector<Real>{s.theta_deg},
        s.phi_deg,
        wavelengths_um,
        polarizations,
        workers);
}

std::vector<SpectrumResult> RcwaSolver::solve_spectrum_batch_for_angles(
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations) const {
    return solve_spectrum_batch_for_angles(theta_degs, phi_deg, wavelengths_um, polarizations, 1);
}

std::vector<SpectrumResult> RcwaSolver::solve_spectrum_batch_for_angles(
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    return solve_spectrum_batch_for_angles_with<SpectrumResult>(
        theta_degs,
        phi_deg,
        wavelengths_um,
        polarizations,
        workers,
        run_spectrum_batch);
}

std::vector<SpectrumResult> RcwaSolver::solve_spectrum_batch_for_angle_polarizations(
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um) const {
    return solve_spectrum_batch_for_angle_polarizations(requests, phi_deg, wavelengths_um, 1);
}

std::vector<SpectrumResult> RcwaSolver::solve_spectrum_batch_for_angle_polarizations(
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    int workers) const {
    if (requests.empty() || wavelengths_um.empty()) {
        return {};
    }
    const SolverState& s = state();
    const StackBuilder builder(
        s.harmonic_count,
        s.order_x,
        s.order_y,
        s.harmonic_count_mode,
        s.truncation,
        s.layers);
    return run_spectrum_angle_polarization_batch(
        builder,
        s.superstrate,
        s.substrate,
        requests,
        phi_deg,
        wavelengths_um,
        workers);
}

std::vector<SpectrumTotalsResult> RcwaSolver::solve_spectrum_batch_totals_only(
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations) const {
    return solve_spectrum_batch_totals_only(wavelengths_um, polarizations, 1);
}

std::vector<SpectrumTotalsResult> RcwaSolver::solve_spectrum_batch_totals_only(
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    const SolverState& s = state();
    return solve_spectrum_batch_totals_for_angles(
        std::vector<Real>{s.theta_deg},
        s.phi_deg,
        wavelengths_um,
        polarizations,
        workers);
}

std::vector<SpectrumTotalsResult> RcwaSolver::solve_spectrum_batch_totals_for_angles(
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations) const {
    return solve_spectrum_batch_totals_for_angles(
        theta_degs,
        phi_deg,
        wavelengths_um,
        polarizations,
        1);
}

std::vector<SpectrumTotalsResult> RcwaSolver::solve_spectrum_batch_totals_for_angles(
    const std::vector<Real>& theta_degs,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    const std::vector<Polarization>& polarizations,
    int workers) const {
    return solve_spectrum_batch_for_angles_with<SpectrumTotalsResult>(
        theta_degs,
        phi_deg,
        wavelengths_um,
        polarizations,
        workers,
        run_spectrum_totals_batch);
}

std::vector<SpectrumTotalsResult>
RcwaSolver::solve_spectrum_batch_totals_for_angle_polarizations(
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um) const {
    return solve_spectrum_batch_totals_for_angle_polarizations(
        requests,
        phi_deg,
        wavelengths_um,
        1);
}

std::vector<SpectrumTotalsResult>
RcwaSolver::solve_spectrum_batch_totals_for_angle_polarizations(
    const std::vector<SpectrumAnglePolarization>& requests,
    Real phi_deg,
    const std::vector<Real>& wavelengths_um,
    int workers) const {
    if (requests.empty() || wavelengths_um.empty()) {
        return {};
    }
    const SolverState& s = state();
    const StackBuilder builder(
        s.harmonic_count,
        s.order_x,
        s.order_y,
        s.harmonic_count_mode,
        s.truncation,
        s.layers);
    return run_spectrum_totals_angle_polarization_batch(
        builder,
        s.superstrate,
        s.substrate,
        requests,
        phi_deg,
        wavelengths_um,
        workers);
}

SParameterResult RcwaSolver::solve_s_parameters() const {
    const SolverState& s = state();
    PreparedStack stack = prepare_stack(
        s.wavelength_um,
        s.theta_deg,
        s.phi_deg,
        s.harmonic_count,
        s.order_x,
        s.order_y,
        s.harmonic_count_mode,
        s.truncation,
        s.superstrate,
        s.substrate,
        s.layers);
    SMatrix smatrix = compute_stack_smatrix(stack.media);

    SParameterResult result;
    result.S11 = std::move(smatrix.S11);
    result.S12 = std::move(smatrix.S12);
    result.S21 = std::move(smatrix.S21);
    result.S22 = std::move(smatrix.S22);
    result.orders = stack.basis.orders;
    result.center_idx = stack.center_idx;
    result.wavelength_um = s.wavelength_um;
    result.theta_deg = s.theta_deg;
    result.phi_deg = s.phi_deg;
    result.N = stack.total_harmonics;
    return result;
}

ZeroOrderAmplitudeResult RcwaSolver::solve_zero_order_amplitudes() const {
    const SolverState& s = state();
    PreparedStack stack = prepare_stack(
        s.wavelength_um,
        s.theta_deg,
        s.phi_deg,
        s.harmonic_count,
        s.order_x,
        s.order_y,
        s.harmonic_count_mode,
        s.truncation,
        s.superstrate,
        s.substrate,
        s.layers);
    return make_zero_order_amplitude_result(
        stack,
        compute_zero_order_amplitudes(stack.media, stack.total_harmonics, stack.center_idx),
        s.wavelength_um,
        s.theta_deg,
        s.phi_deg);
}

std::vector<ZeroOrderAmplitudeResult> RcwaSolver::solve_zero_order_amplitudes_batch_only(
    const std::vector<Real>& wavelengths_um) const {
    return solve_zero_order_amplitudes_batch_only(wavelengths_um, 1);
}

std::vector<ZeroOrderAmplitudeResult> RcwaSolver::solve_zero_order_amplitudes_batch_only(
    const std::vector<Real>& wavelengths_um,
    int workers) const {
    if (wavelengths_um.empty()) {
        return {};
    }
    const SolverState& s = state();
    const StackBuilder builder(
        s.harmonic_count,
        s.order_x,
        s.order_y,
        s.harmonic_count_mode,
        s.truncation,
        s.layers);
    std::vector<ZeroOrderAmplitudeResult> out(wavelengths_um.size());
    run_indexed_jobs(wavelengths_um.size(), workers, [&](std::size_t index) {
        const Real wavelength_um = wavelengths_um[index];
        PreparedStack stack = builder.prepare(
            wavelength_um,
            s.theta_deg,
            s.phi_deg,
            s.superstrate,
            s.substrate);
        out[index] = make_zero_order_amplitude_result(
            stack,
            compute_zero_order_amplitudes(stack.media, stack.total_harmonics, stack.center_idx),
            wavelength_um,
            s.theta_deg,
            s.phi_deg);
    });
    return out;
}

} // namespace rcwa
