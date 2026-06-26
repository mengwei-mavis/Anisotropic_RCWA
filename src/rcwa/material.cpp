#include "rcwa/material.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace rcwa {

struct Material::TensorCache {
    mutable std::mutex mutex;
    mutable std::unordered_map<Real, std::pair<Tensor3, Tensor3>> values;
};

Material::Material(std::string n, Complex e, Complex m)
    : name_(std::move(n)), eps_(e), mu_(m) {}

Material::Material(std::string n, DispersionFn fn)
    : name_(std::move(n)),
      dispersion_(std::move(fn)),
      tensor_cache_(std::make_shared<TensorCache>()) {}

Material::Material(std::string n, Tensor3 e, Tensor3 m)
    : name_(std::move(n)), eps_tensor_(e), mu_tensor_(m), tensor_material_(true) {}

Material::Material(std::string n, TensorDispersionFn fn)
    : name_(std::move(n)),
      tensor_dispersion_(std::move(fn)),
      tensor_cache_(std::make_shared<TensorCache>()),
      tensor_material_(true) {}

Material Material::constant(std::string name, Complex epsilon, Complex mu) {
    return Material(std::move(name), epsilon, mu);
}

Material Material::from_index(std::string name, Complex n_complex) {
    return constant(std::move(name), n_complex * n_complex, {1.0, 0.0});
}

Material Material::dispersive(std::string name, DispersionFn fn) {
    return Material(std::move(name), std::move(fn));
}

Material Material::anisotropic(std::string name, Tensor3 epsilon, Tensor3 mu) {
    return Material(std::move(name), epsilon, mu);
}

Material Material::anisotropic_dispersive(std::string name, TensorDispersionFn fn) {
    return Material(std::move(name), std::move(fn));
}

Complex Material::epsilon(Real wavelength_um) const {
    if (tensor_material_) {
        const Tensor3 eps = epsilon_tensor(wavelength_um);
        return (eps(0, 0) + eps(1, 1) + eps(2, 2)) / Complex{3.0, 0.0};
    }
    if (dispersion_) {
        const Tensor3 eps = tensors(wavelength_um).first;
        return (eps(0, 0) + eps(1, 1) + eps(2, 2)) / Complex{3.0, 0.0};
    }
    return eps_;
}

Complex Material::mu(Real wavelength_um) const {
    if (tensor_material_) {
        const Tensor3 muv = mu_tensor(wavelength_um);
        return (muv(0, 0) + muv(1, 1) + muv(2, 2)) / Complex{3.0, 0.0};
    }
    if (dispersion_) {
        const Tensor3 muv = tensors(wavelength_um).second;
        return (muv(0, 0) + muv(1, 1) + muv(2, 2)) / Complex{3.0, 0.0};
    }
    return mu_;
}

std::pair<Tensor3, Tensor3> Material::tensors(Real wavelength_um) const {
    if (tensor_dispersion_) {
        {
            std::lock_guard<std::mutex> lock(tensor_cache_->mutex);
            const auto found = tensor_cache_->values.find(wavelength_um);
            if (found != tensor_cache_->values.end()) {
                return found->second;
            }
        }
        const auto tensors = tensor_dispersion_(wavelength_um);
        {
            std::lock_guard<std::mutex> lock(tensor_cache_->mutex);
            const auto [it, inserted] = tensor_cache_->values.emplace(wavelength_um, tensors);
            (void)inserted;
            return it->second;
        }
    }
    if (tensor_material_) {
        return {eps_tensor_, mu_tensor_};
    }
    if (dispersion_) {
        {
            std::lock_guard<std::mutex> lock(tensor_cache_->mutex);
            const auto found = tensor_cache_->values.find(wavelength_um);
            if (found != tensor_cache_->values.end()) {
                return found->second;
            }
        }
        const auto dispersion_values = dispersion_(wavelength_um);
        const auto tensors = std::make_pair(
            Tensor3::isotropic(dispersion_values.first),
            Tensor3::isotropic(dispersion_values.second));
        {
            std::lock_guard<std::mutex> lock(tensor_cache_->mutex);
            const auto [it, inserted] = tensor_cache_->values.emplace(wavelength_um, tensors);
            (void)inserted;
            return it->second;
        }
    }
    return {Tensor3::isotropic(eps_), Tensor3::isotropic(mu_)};
}

Tensor3 Material::epsilon_tensor(Real wavelength_um) const {
    if (tensor_dispersion_ || dispersion_) {
        return tensors(wavelength_um).first;
    }
    if (tensor_material_) {
        return eps_tensor_;
    }
    return Tensor3::isotropic(epsilon(wavelength_um));
}

Tensor3 Material::mu_tensor(Real wavelength_um) const {
    if (tensor_dispersion_ || dispersion_) {
        return tensors(wavelength_um).second;
    }
    if (tensor_material_) {
        return mu_tensor_;
    }
    return Tensor3::isotropic(mu(wavelength_um));
}

Complex Material::refractive_index(Real wavelength_um) const {
    const auto [eps, muv] = tensors(wavelength_um);
    const Complex eps_scalar = (eps(0, 0) + eps(1, 1) + eps(2, 2)) / Complex{3.0, 0.0};
    const Complex mu_scalar = (muv(0, 0) + muv(1, 1) + muv(2, 2)) / Complex{3.0, 0.0};
    return std::sqrt(eps_scalar * mu_scalar);
}

} // namespace rcwa

namespace rcwa {

// Built-in model formulas stay in material.cpp so Material has one
// implementation unit while bindings only translate user input.
namespace {

enum class MaterialModelKind {
    Air,
    Silicon,
    Germanium,
    GrapheneKubo,
    Drude,
    Wsm,
    InAsMagneto,
    CdTeLorentzDrude,
    InSbLorentzDrude,
    Unknown,
};

std::string lowercase(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

MaterialModelKind material_model_kind_from_key(const std::string& key) {
    if (key == "vacuum" || key == "air") {
        return MaterialModelKind::Air;
    }
    if (key == "si" || key == "silicon") {
        return MaterialModelKind::Silicon;
    }
    if (key == "ge" || key == "germanium") {
        return MaterialModelKind::Germanium;
    }
    if (key == "graphene_kubo" || key == "graphenekubo") {
        return MaterialModelKind::GrapheneKubo;
    }
    if (key == "drude" || key == "metal_drude" || key == "metaldrude") {
        return MaterialModelKind::Drude;
    }
    if (key == "wsm" || key == "weyl_semimetal" || key == "weyl-semimetal") {
        return MaterialModelKind::Wsm;
    }
    if (key == "inas_magneto" || key == "inasmagneto" || key == "inas") {
        return MaterialModelKind::InAsMagneto;
    }
    if (key == "cdte_lorentz_drude" || key == "cdtelorentzdrude" ||
        key == "cdte_magneto" || key == "cdtemagneto" || key == "cdte") {
        return MaterialModelKind::CdTeLorentzDrude;
    }
    if (key == "insb_lorentz_drude" || key == "insblorentzdrude" ||
        key == "insb_magneto" || key == "insbmagneto" || key == "insb") {
        return MaterialModelKind::InSbLorentzDrude;
    }
    return MaterialModelKind::Unknown;
}

MaterialModelKind material_model_kind(const std::string& model) {
    return material_model_kind_from_key(lowercase(model));
}

Real angular_frequency_from_wavelength_um(Real wavelength_um) {
    return Real{2.0} * rcwa::pi * Real{299792458.0} / (wavelength_um * Real{1e-6});
}

Complex fermi_dirac(Complex energy_joule, Real ef_joule, Real temperature_k) {
    const Real k_b = Real{1.380649e-23};
    return Complex{1.0, 0.0} /
        (std::exp((energy_joule - Complex{ef_joule, 0.0}) / (k_b * temperature_k)) +
         Complex{1.0, 0.0});
}

rcwa::Tensor3 wsm_epsilon_tensor(Real wavelength_um, WsmModelParameters parameters) {
    const Real eps0 = Real{8.8541878128e-12};
    const Real hbar = Real{1.054571817e-34};
    const Real electron_charge = Real{1.602176634e-19};
    const Real k_b = Real{1.380649e-23};
    const Real b = parameters.node_separation_m_inv;
    const Real v_f = parameters.fermi_velocity_m_s;
    const Real xi_c = parameters.cutoff_xi;
    const Real eps_b = parameters.background_epsilon;
    const Real temperature = parameters.temperature_k;
    const Real g = parameters.degeneracy;
    const Real tau = parameters.relaxation_time_s;
    const Real ef = parameters.fermi_energy_ev * electron_charge;
    const Real omega = angular_frequency_from_wavelength_um(wavelength_um);
    const Real rs =
        electron_charge * electron_charge / (Real{4.0} * rcwa::pi * eps0 * hbar * v_f);

    const Complex omega_bar =
        hbar * (Complex{omega, 0.0} + Complex{0.0, 1.0 / tau}) / ef;
    const Complex g1 =
        fermi_dirac(-ef * omega_bar / Real{2.0}, ef, temperature) -
        fermi_dirac(ef * omega_bar / Real{2.0}, ef, temperature);
    const Complex f1 =
        eps0 * rs * g * ef / (Real{6.0} * hbar) * omega_bar * g1;
    const Complex f2 =
        Complex{0.0, 1.0} * eps0 * rs * g * ef / (Real{6.0} * rcwa::pi * hbar);
    const Complex f3 =
        (Real{1.0} + (rcwa::pi * rcwa::pi / Real{3.0}) *
                        std::pow(k_b * temperature / ef, Real{2.0})) *
        Real{4.0} / omega_bar;

    constexpr int xi_count = 1500;
    const Real dx = xi_c / static_cast<Real>(xi_count - 1);
    Complex integral{};
    for (int i = 0; i < xi_count; ++i) {
        const Real xi = dx * static_cast<Real>(i);
        const Complex g2 =
            fermi_dirac(Complex{-ef * xi, 0.0}, ef, temperature) -
            fermi_dirac(Complex{ef * xi, 0.0}, ef, temperature);
        const Complex integrand =
            ((g2 - g1) / (omega_bar * omega_bar - Real{4.0} * xi * xi)) * xi;
        const Real weight = (i == 0 || i == xi_count - 1) ? Real{0.5} : Real{1.0};
        integral += weight * integrand;
    }
    const Complex f4 = Real{8.0} * omega_bar * dx * integral;
    const Complex sigma = f1 + f2 * (f3 + f4);
    const Complex eps_d = eps_b + Complex{0.0, 1.0} * sigma / (omega * eps0);
    const Real eps_a =
        b * electron_charge * electron_charge /
        (Real{2.0} * rcwa::pi * rcwa::pi * hbar * eps0 * omega);

    auto eps = rcwa::Tensor3::isotropic(eps_d);
    eps(0, 2) = Complex{0.0, eps_a};
    eps(2, 0) = Complex{0.0, -eps_a};
    return eps;
}

Complex drude_epsilon(Real wavelength_um, DrudeModelParameters parameters) {
    const Real omega = angular_frequency_from_wavelength_um(wavelength_um);
    return parameters.eps_inf -
        (parameters.plasma_frequency_rad_s * parameters.plasma_frequency_rad_s) /
            Complex{
                omega * omega,
                parameters.damping_rate_rad_s * omega,
            };
}

void validate_wsm_parameters(const WsmModelParameters& parameters) {
    if (!std::isfinite(parameters.node_separation_m_inv)) {
        throw std::invalid_argument("WSM node_separation_m_inv must be finite");
    }
    if (!(parameters.fermi_velocity_m_s > Real{0.0}) ||
        !std::isfinite(parameters.fermi_velocity_m_s)) {
        throw std::invalid_argument("WSM fermi_velocity_m_s must be positive and finite");
    }
    if (!(parameters.cutoff_xi > Real{0.0}) || !std::isfinite(parameters.cutoff_xi)) {
        throw std::invalid_argument("WSM cutoff_xi must be positive and finite");
    }
    if (!std::isfinite(parameters.background_epsilon)) {
        throw std::invalid_argument("WSM background_epsilon must be finite");
    }
    if (!(parameters.temperature_k > Real{0.0}) || !std::isfinite(parameters.temperature_k)) {
        throw std::invalid_argument("WSM temperature_k must be positive and finite");
    }
    if (!(parameters.degeneracy > Real{0.0}) || !std::isfinite(parameters.degeneracy)) {
        throw std::invalid_argument("WSM degeneracy must be positive and finite");
    }
    if (!(parameters.relaxation_time_s > Real{0.0}) ||
        !std::isfinite(parameters.relaxation_time_s)) {
        throw std::invalid_argument("WSM relaxation_time_s must be positive and finite");
    }
    if (!(parameters.fermi_energy_ev > Real{0.0}) ||
        !std::isfinite(parameters.fermi_energy_ev)) {
        throw std::invalid_argument("WSM fermi_energy_ev must be positive and finite");
    }
}

void require_finite_parameter(Real value, const char* model, const char* field) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(
            std::string(model) + " " + field + " must be finite");
    }
}

void require_positive_finite_parameter(Real value, const char* model, const char* field) {
    if (!(value > Real{0.0}) || !std::isfinite(value)) {
        throw std::invalid_argument(
            std::string(model) + " " + field + " must be positive and finite");
    }
}

template <typename Parameters>
void validate_carrier_magneto_parameters(const Parameters& parameters, const char* model) {
    require_finite_parameter(parameters.magnetic_field_t, model, "magnetic_field_t");
    require_finite_parameter(parameters.eps_inf, model, "eps_inf");
    require_positive_finite_parameter(
        parameters.carrier_density_cm3,
        model,
        "carrier_density_cm3");
    require_positive_finite_parameter(
        parameters.effective_mass_ratio,
        model,
        "effective_mass_ratio");
    require_positive_finite_parameter(
        parameters.damping_rate_rad_s,
        model,
        "damping_rate_rad_s");
}

void validate_inas_parameters(const InAsMagnetoModelParameters& parameters) {
    validate_carrier_magneto_parameters(parameters, "InAsMagneto");
}

template <typename Parameters>
void validate_lorentz_drude_parameters(const Parameters& parameters, const char* model) {
    validate_carrier_magneto_parameters(parameters, model);
    require_positive_finite_parameter(
        parameters.transverse_resonance_rad_s,
        model,
        "transverse_resonance_rad_s");
}

void validate_cdte_lorentz_drude_parameters(
    const CdTeLorentzDrudeModelParameters& parameters) {
    validate_lorentz_drude_parameters(parameters, "CdTeLorentzDrude");
}

void validate_insb_lorentz_drude_parameters(
    const InSbLorentzDrudeModelParameters& parameters) {
    validate_lorentz_drude_parameters(parameters, "InSbLorentzDrude");
}

void validate_graphene_parameters(const GrapheneModelParameters& parameters) {
    if (!(parameters.temperature_k > Real{0.0}) || !std::isfinite(parameters.temperature_k)) {
        throw std::invalid_argument("graphene temperature_k must be positive and finite");
    }
    if (!(parameters.relaxation_time_s > Real{0.0}) ||
        !std::isfinite(parameters.relaxation_time_s)) {
        throw std::invalid_argument("graphene relaxation_time_s must be positive and finite");
    }
    if (!(parameters.thickness_m > Real{0.0}) || !std::isfinite(parameters.thickness_m)) {
        throw std::invalid_argument("graphene thickness_m must be positive and finite");
    }
}

Complex graphene_kubo_epsilon(Real wavelength_um, GrapheneModelParameters parameters) {
    validate_graphene_parameters(parameters);
    const Real eps0 = Real{8.8541878128e-12};
    const Real hbar = Real{1.054571817e-34};
    const Real electron_charge = Real{1.602176634e-19};
    const Real k_b = Real{1.380649e-23};
    const Real omega = angular_frequency_from_wavelength_um(wavelength_um);
    const Real ef_ev = std::isfinite(parameters.fermi_energy_ev)
        ? parameters.fermi_energy_ev
        : Real{1.0};
    const Real mu_c = ef_ev * electron_charge;
    const Complex omega_tilde = Complex{omega, Real{1.0} / parameters.relaxation_time_s};

    const Complex photon_energy = hbar * omega_tilde;
    Complex interband_log =
        std::log((Real{2.0} * std::abs(mu_c) - photon_energy) /
                 (Real{2.0} * std::abs(mu_c) + photon_energy));
    // Select the branch continuous with Ef>0 at the logarithm branch cut.
    if (std::imag(interband_log) > Real{0.0}) {
        interband_log -= Complex{0.0, Real{2.0} * rcwa::pi};
    }
    Complex sigma =
        Complex{0.0, 1.0} * electron_charge * electron_charge /
        (Real{4.0} * rcwa::pi * hbar) * interband_log;

    const Real thermal_energy = k_b * parameters.temperature_k;
    const Real occupation_factor =
        mu_c / thermal_energy + Real{2.0} * std::log1p(std::exp(-mu_c / thermal_energy));
    sigma +=
        Complex{0.0, 1.0} * electron_charge * electron_charge * thermal_energy /
        (rcwa::pi * hbar * hbar * omega_tilde) * occupation_factor;

    return Complex{1.0, 0.0} +
        Complex{0.0, 1.0} * sigma / (eps0 * omega * parameters.thickness_m);
}

rcwa::Tensor3 inas_epsilon_tensor(Real wavelength_um,
                                  InAsMagnetoModelParameters parameters) {
    const Real electron_charge = Real{1.602176634e-19};
    const Real electron_mass = Real{9.1093837015e-31};
    const Real effective_mass = parameters.effective_mass_ratio * electron_mass;
    const Real eps0 = Real{8.8541878128e-12};
    const Real density_m3 = parameters.carrier_density_cm3 * Real{1.0e6};
    const Real omega = angular_frequency_from_wavelength_um(wavelength_um);
    const Real omega_p = std::sqrt(density_m3 * electron_charge * electron_charge /
                                   (eps0 * effective_mass));
    const Real omega_c = electron_charge * parameters.magnetic_field_t / effective_mass;
    const Complex omega_tilde = Complex{omega, parameters.damping_rate_rad_s};
    const Complex denominator =
        omega * (omega_tilde * omega_tilde - omega_c * omega_c);
    const Complex eps_xx =
        parameters.eps_inf - omega_p * omega_p * omega_tilde / denominator;
    const Complex eps_parallel =
        parameters.eps_inf - omega_p * omega_p / (omega * omega_tilde);
    const Complex offdiag =
        Complex{0.0, 1.0} * omega_p * omega_p * omega_c / denominator;

    auto eps = rcwa::Tensor3::isotropic(eps_xx);
    eps(1, 1) = eps_parallel;
    eps(0, 2) = -offdiag;
    eps(2, 0) = offdiag;
    return eps;
}

template <typename Parameters>
rcwa::Tensor3 lorentz_drude_epsilon_tensor(Real wavelength_um, Parameters parameters) {
    const Real electron_charge = Real{1.602176634e-19};
    const Real electron_mass = Real{9.1093837015e-31};
    const Real effective_mass = parameters.effective_mass_ratio * electron_mass;
    const Real eps0 = Real{8.8541878128e-12};
    const Real density_m3 = parameters.carrier_density_cm3 * Real{1.0e6};
    const Real omega = angular_frequency_from_wavelength_um(wavelength_um);
    const Real gamma = parameters.damping_rate_rad_s;
    const Real omega_t = parameters.transverse_resonance_rad_s;
    const Real omega_p = std::sqrt(density_m3 * electron_charge * electron_charge /
                                   (eps0 * effective_mass));
    const Real omega_c = electron_charge * parameters.magnetic_field_t / effective_mass;
    const Complex omega_tilde = Complex{omega, gamma};
    const Complex tensor_denominator =
        omega * (omega_tilde * omega_tilde - omega_c * omega_c) -
        omega_t * omega_t * omega_tilde;
    const Complex eps_xx =
        parameters.eps_inf *
        (Complex{1.0, 0.0} - omega_p * omega_p * omega_tilde / tensor_denominator);
    const Complex offdiag =
        Complex{0.0, 1.0} * omega_p * omega_p * omega_c / tensor_denominator;
    const Complex eps_zz =
        parameters.eps_inf *
        (Complex{1.0, 0.0} +
         omega_p * omega_p /
             Complex{omega_t * omega_t - omega * omega, -gamma * omega});

    auto eps = rcwa::Tensor3::isotropic(eps_xx);
    eps(1, 1) = eps_zz;
    eps(0, 2) = offdiag;
    eps(2, 0) = -offdiag;
    return eps;
}

rcwa::Tensor3 cdte_lorentz_drude_epsilon_tensor(
    Real wavelength_um,
    CdTeLorentzDrudeModelParameters parameters) {
    return lorentz_drude_epsilon_tensor(wavelength_um, parameters);
}

rcwa::Tensor3 insb_lorentz_drude_epsilon_tensor(
    Real wavelength_um,
    InSbLorentzDrudeModelParameters parameters) {
    return lorentz_drude_epsilon_tensor(wavelength_um, parameters);
}

} // namespace

bool is_graphene_material_model(const std::string& model) {
    return material_model_kind(model) == MaterialModelKind::GrapheneKubo;
}

bool is_drude_material_model(const std::string& model) {
    return material_model_kind(model) == MaterialModelKind::Drude;
}

bool is_wsm_material_model(const std::string& model) {
    return material_model_kind(model) == MaterialModelKind::Wsm;
}

bool is_inas_magneto_material_model(const std::string& model) {
    return material_model_kind(model) == MaterialModelKind::InAsMagneto;
}

bool is_cdte_lorentz_drude_material_model(const std::string& model) {
    return material_model_kind(model) == MaterialModelKind::CdTeLorentzDrude;
}

bool is_insb_lorentz_drude_material_model(const std::string& model) {
    return material_model_kind(model) == MaterialModelKind::InSbLorentzDrude;
}

GrapheneModelParameters default_graphene_model_parameters(const std::string& model) {
    (void)model;
    return {};
}

DrudeModelParameters default_drude_model_parameters(const std::string& model) {
    (void)model;
    return {};
}

WsmModelParameters default_wsm_model_parameters(const std::string&) {
    return {};
}

InAsMagnetoModelParameters default_inas_magneto_model_parameters(const std::string&) {
    return {};
}

CdTeLorentzDrudeModelParameters default_cdte_lorentz_drude_model_parameters(
    const std::string&) {
    return {};
}

InSbLorentzDrudeModelParameters default_insb_lorentz_drude_model_parameters(
    const std::string&) {
    return {};
}

rcwa::Material builtin_material_model(const std::string& name, const std::string& model) {
    switch (material_model_kind(model)) {
    case MaterialModelKind::Air:
        return rcwa::Material::constant(name, Complex{1.0, 0.0});
    case MaterialModelKind::Silicon:
        return rcwa::Material::from_index(name, Complex{3.48, 0.0});
    case MaterialModelKind::Germanium:
        return rcwa::Material::from_index(name, Complex{4.0, 0.0});
    case MaterialModelKind::GrapheneKubo:
        return builtin_material_model(name, model, default_graphene_model_parameters(model));
    case MaterialModelKind::Drude:
        return builtin_material_model(name, model, default_drude_model_parameters(model));
    case MaterialModelKind::Wsm:
        return builtin_material_model(name, model, default_wsm_model_parameters(model));
    case MaterialModelKind::InAsMagneto:
        return builtin_material_model(name, model, default_inas_magneto_model_parameters(model));
    case MaterialModelKind::CdTeLorentzDrude:
        return builtin_material_model(
            name,
            model,
            default_cdte_lorentz_drude_model_parameters(model));
    case MaterialModelKind::InSbLorentzDrude:
        return builtin_material_model(
            name,
            model,
            default_insb_lorentz_drude_model_parameters(model));
    case MaterialModelKind::Unknown:
        break;
    }
    throw std::invalid_argument(
        "built-in material model must be Air, Si, Ge, WSM, Drude, GrapheneKubo, "
        "InAsMagneto, CdTeLorentzDrude, or InSbLorentzDrude");
}

rcwa::Material builtin_material_model(const std::string& name,
                                      const std::string& model,
                                      const GrapheneModelParameters& parameters) {
    if (is_graphene_material_model(model)) {
        return rcwa::Material::dispersive(
            name,
            [parameters](Real wavelength_um) {
                return std::make_pair(
                    graphene_kubo_epsilon(wavelength_um, parameters),
                    Complex{1.0, 0.0});
            });
    }
    throw std::invalid_argument(
        "Graphene parameters can only be used with the GrapheneKubo material model");
}

rcwa::Material builtin_material_model(const std::string& name,
                                      const std::string& model,
                                      const DrudeModelParameters& parameters) {
    if (!is_drude_material_model(model)) {
        throw std::invalid_argument("Drude parameters can only be used with Drude models");
    }
    if (!(parameters.plasma_frequency_rad_s > Real{0.0}) ||
        !std::isfinite(parameters.plasma_frequency_rad_s)) {
        throw std::invalid_argument("Drude plasma_frequency_rad_s must be positive and finite");
    }
    if (!(parameters.damping_rate_rad_s > Real{0.0}) ||
        !std::isfinite(parameters.damping_rate_rad_s)) {
        throw std::invalid_argument("Drude damping_rate_rad_s must be positive and finite");
    }
    return rcwa::Material::dispersive(
        name,
        [parameters](Real wavelength_um) {
            return std::make_pair(
                drude_epsilon(wavelength_um, parameters),
                Complex{1.0, 0.0});
        });
}

rcwa::Material builtin_material_model(const std::string& name,
                                      const std::string& model,
                                      const WsmModelParameters& parameters) {
    if (!is_wsm_material_model(model)) {
        throw std::invalid_argument("WSM parameters can only be used with WSM models");
    }
    validate_wsm_parameters(parameters);
    return rcwa::Material::anisotropic_dispersive(
        name,
        [parameters](Real wavelength_um) {
            return std::make_pair(
                wsm_epsilon_tensor(wavelength_um, parameters),
                rcwa::Tensor3::isotropic(Complex{1.0, 0.0}));
        });
}

rcwa::Material builtin_material_model(const std::string& name,
                                      const std::string& model,
                                      const InAsMagnetoModelParameters& parameters) {
    if (!is_inas_magneto_material_model(model)) {
        throw std::invalid_argument(
            "InAsMagneto parameters can only be used with InAsMagneto models");
    }
    validate_inas_parameters(parameters);
    return rcwa::Material::anisotropic_dispersive(
        name,
        [parameters](Real wavelength_um) {
            return std::make_pair(
                inas_epsilon_tensor(wavelength_um, parameters),
                rcwa::Tensor3::isotropic(Complex{1.0, 0.0}));
        });
}

rcwa::Material builtin_material_model(
    const std::string& name,
    const std::string& model,
    const CdTeLorentzDrudeModelParameters& parameters) {
    if (!is_cdte_lorentz_drude_material_model(model)) {
        throw std::invalid_argument(
            "CdTeLorentzDrude parameters can only be used with CdTeLorentzDrude models");
    }
    validate_cdte_lorentz_drude_parameters(parameters);
    return rcwa::Material::anisotropic_dispersive(
        name,
        [parameters](Real wavelength_um) {
            return std::make_pair(
                cdte_lorentz_drude_epsilon_tensor(wavelength_um, parameters),
                rcwa::Tensor3::isotropic(Complex{1.0, 0.0}));
        });
}

rcwa::Material builtin_material_model(
    const std::string& name,
    const std::string& model,
    const InSbLorentzDrudeModelParameters& parameters) {
    if (!is_insb_lorentz_drude_material_model(model)) {
        throw std::invalid_argument(
            "InSbLorentzDrude parameters can only be used with InSbLorentzDrude models");
    }
    validate_insb_lorentz_drude_parameters(parameters);
    return rcwa::Material::anisotropic_dispersive(
        name,
        [parameters](Real wavelength_um) {
            return std::make_pair(
                insb_lorentz_drude_epsilon_tensor(wavelength_um, parameters),
                rcwa::Tensor3::isotropic(Complex{1.0, 0.0}));
        });
}

} // namespace rcwa
