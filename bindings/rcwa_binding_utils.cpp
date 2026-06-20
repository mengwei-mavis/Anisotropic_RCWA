#include "rcwa_binding_utils.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <vector>

#include <pybind11/complex.h>

#include "rcwa/solver_internal.hpp"

namespace py = pybind11;

namespace rcwa_py {

namespace {

using rcwa::Complex;
using rcwa::Real;
using rcwa::CdTeLorentzDrudeModelParameters;
using rcwa::DrudeModelParameters;
using rcwa::GrapheneModelParameters;
using rcwa::InAsMagnetoModelParameters;
using rcwa::InSbLorentzDrudeModelParameters;
using rcwa::WsmModelParameters;
using rcwa::builtin_material_model;
using rcwa::default_cdte_lorentz_drude_model_parameters;
using rcwa::default_drude_model_parameters;
using rcwa::default_graphene_model_parameters;
using rcwa::default_inas_magneto_model_parameters;
using rcwa::default_insb_lorentz_drude_model_parameters;
using rcwa::default_wsm_model_parameters;
using rcwa::is_cdte_lorentz_drude_material_model;
using rcwa::is_drude_material_model;
using rcwa::is_graphene_material_model;
using rcwa::is_inas_magneto_material_model;
using rcwa::is_insb_lorentz_drude_material_model;
using rcwa::is_wsm_material_model;

template <typename T>
T get_or(const py::dict& dict, const char* key, T default_value) {
    if (!dict.contains(key)) {
        return default_value;
    }
    return dict[py::str(key)].cast<T>();
}

bool tensors_identical(const rcwa::Tensor3& a, const rcwa::Tensor3& b) {
    for (std::size_t i = 0; i < a.v.size(); ++i) {
        if (!(std::abs(a.v[i] - b.v[i]) == Real{0.0})) {
            return false;
        }
    }
    return true;
}

Real get_real_any(const py::dict& dict,
                  std::initializer_list<const char*> keys,
                  Real default_value) {
    for (const char* key : keys) {
        if (dict.contains(py::str(key))) {
            return dict[py::str(key)].cast<Real>();
        }
    }
    return default_value;
}

GrapheneModelParameters graphene_parameters_from_dict(const std::string& model,
                                                      const py::dict& dict) {
    if (dict.contains("parameter")) {
        throw std::invalid_argument(
            "Graphene parameters use 'fermi_energy_ev'; the old 'parameter' key is not accepted");
    }
    if (dict.contains("include_intraband") || dict.contains("intraband") ||
        dict.contains("include_interband") || dict.contains("interband")) {
        throw std::invalid_argument(
            "GrapheneKubo is the only graphene material model; intraband/interband switches "
            "are not accepted");
    }
    GrapheneModelParameters parameters = default_graphene_model_parameters(model);
    parameters.fermi_energy_ev = get_real_any(
        dict,
        {"fermi_energy_ev", "fermi_ev", "ef_ev", "chemical_potential_ev", "mu_c_ev",
         "chemical_potential", "mu_c"},
        parameters.fermi_energy_ev);
    parameters.temperature_k = get_real_any(
        dict,
        {"temperature_k", "temperature"},
        parameters.temperature_k);

    parameters.relaxation_time_s = get_real_any(
        dict,
        {"relaxation_time_s", "tau_s", "tau"},
        parameters.relaxation_time_s);
    const Real relaxation_time_ps = get_real_any(
        dict,
        {"relaxation_time_ps", "tau_ps"},
        std::numeric_limits<Real>::quiet_NaN());
    if (std::isfinite(relaxation_time_ps)) {
        parameters.relaxation_time_s = relaxation_time_ps * Real{1e-12};
    }
    const Real relaxation_time_fs = get_real_any(
        dict,
        {"relaxation_time_fs", "tau_fs"},
        std::numeric_limits<Real>::quiet_NaN());
    if (std::isfinite(relaxation_time_fs)) {
        parameters.relaxation_time_s = relaxation_time_fs * Real{1e-15};
    }

    parameters.thickness_m = get_real_any(
        dict,
        {"thickness_m", "graphene_thickness_m"},
        parameters.thickness_m);
    const Real thickness_nm = get_real_any(
        dict,
        {"thickness_nm", "graphene_thickness_nm"},
        std::numeric_limits<Real>::quiet_NaN());
    if (std::isfinite(thickness_nm)) {
        parameters.thickness_m = thickness_nm * Real{1e-9};
    }
    const Real thickness_um = get_real_any(
        dict,
        {"thickness_um", "graphene_thickness_um"},
        std::numeric_limits<Real>::quiet_NaN());
    if (std::isfinite(thickness_um)) {
        parameters.thickness_m = thickness_um * Real{1e-6};
    }

    return parameters;
}

DrudeModelParameters drude_parameters_from_dict(const std::string& model,
                                                const py::dict& dict) {
    DrudeModelParameters parameters = default_drude_model_parameters(model);
    parameters.eps_inf = get_real_any(
        dict,
        {"eps_inf", "epsilon_inf", "eps_infinity"},
        parameters.eps_inf);
    parameters.plasma_frequency_rad_s = get_real_any(
        dict,
        {"plasma_frequency_rad_s", "omega_p_rad_s", "wp_rad_s", "wp"},
        parameters.plasma_frequency_rad_s);
    parameters.damping_rate_rad_s = get_real_any(
        dict,
        {"damping_rate_rad_s", "gamma_rad_s", "gamma", "relaxation_rate_rad_s"},
        parameters.damping_rate_rad_s);
    return parameters;
}

WsmModelParameters wsm_parameters_from_dict(const std::string& model,
                                            const py::dict& dict) {
    WsmModelParameters parameters = default_wsm_model_parameters(model);
    parameters.node_separation_m_inv = get_real_any(
        dict,
        {"node_separation_m_inv", "b_m_inv", "b"},
        parameters.node_separation_m_inv);
    parameters.fermi_velocity_m_s = get_real_any(
        dict,
        {"fermi_velocity_m_s", "v_f_m_s", "vf_m_s", "v_f"},
        parameters.fermi_velocity_m_s);
    parameters.cutoff_xi = get_real_any(
        dict,
        {"cutoff_xi", "xi_c", "xi"},
        parameters.cutoff_xi);
    parameters.background_epsilon = get_real_any(
        dict,
        {"background_epsilon", "eps_b", "epsilon_b"},
        parameters.background_epsilon);
    parameters.temperature_k = get_real_any(
        dict,
        {"temperature_k", "temperature"},
        parameters.temperature_k);
    parameters.degeneracy = get_real_any(
        dict,
        {"degeneracy", "g"},
        parameters.degeneracy);
    parameters.relaxation_time_s = get_real_any(
        dict,
        {"relaxation_time_s", "tau_s", "tau"},
        parameters.relaxation_time_s);
    const Real relaxation_time_fs = get_real_any(
        dict,
        {"relaxation_time_fs", "tau_fs"},
        std::numeric_limits<Real>::quiet_NaN());
    if (std::isfinite(relaxation_time_fs)) {
        parameters.relaxation_time_s = relaxation_time_fs * Real{1e-15};
    }
    parameters.fermi_energy_ev = get_real_any(
        dict,
        {"fermi_energy_ev", "fermi_ev", "ef_ev"},
        parameters.fermi_energy_ev);
    return parameters;
}

InAsMagnetoModelParameters inas_magneto_parameters_from_dict(
    const std::string& model,
    const py::dict& dict) {
    InAsMagnetoModelParameters parameters = default_inas_magneto_model_parameters(model);
    parameters.magnetic_field_t = get_real_any(
        dict,
        {"magnetic_field_t", "b_t", "B_t", "B"},
        parameters.magnetic_field_t);
    parameters.eps_inf = get_real_any(
        dict,
        {"eps_inf", "epsilon_inf", "eps_infinity"},
        parameters.eps_inf);
    parameters.carrier_density_cm3 = get_real_any(
        dict,
        {"carrier_density_cm3", "density_cm3", "n_cm3"},
        parameters.carrier_density_cm3);
    const Real density_m3 = get_real_any(
        dict,
        {"carrier_density_m3", "density_m3", "n_m3"},
        std::numeric_limits<Real>::quiet_NaN());
    if (std::isfinite(density_m3)) {
        parameters.carrier_density_cm3 = density_m3 / Real{1.0e6};
    }
    parameters.effective_mass_ratio = get_real_any(
        dict,
        {"effective_mass_ratio", "m_eff_over_me", "mstar"},
        parameters.effective_mass_ratio);
    parameters.damping_rate_rad_s = get_real_any(
        dict,
        {"damping_rate_rad_s", "gamma_rad_s", "gamma", "relaxation_rate_rad_s"},
        parameters.damping_rate_rad_s);
    return parameters;
}

CdTeLorentzDrudeModelParameters cdte_lorentz_drude_parameters_from_dict(
    const std::string& model,
    const py::dict& dict) {
    CdTeLorentzDrudeModelParameters parameters =
        default_cdte_lorentz_drude_model_parameters(model);
    parameters.magnetic_field_t = get_real_any(
        dict,
        {"magnetic_field_t", "b_t", "B_t", "B"},
        parameters.magnetic_field_t);
    parameters.eps_inf = get_real_any(
        dict,
        {"eps_inf", "epsilon_inf", "eps_infinity"},
        parameters.eps_inf);
    parameters.carrier_density_cm3 = get_real_any(
        dict,
        {"carrier_density_cm3", "density_cm3", "n_cm3"},
        parameters.carrier_density_cm3);
    const Real density_m3 = get_real_any(
        dict,
        {"carrier_density_m3", "density_m3", "n_m3"},
        std::numeric_limits<Real>::quiet_NaN());
    if (std::isfinite(density_m3)) {
        parameters.carrier_density_cm3 = density_m3 / Real{1.0e6};
    }
    parameters.effective_mass_ratio = get_real_any(
        dict,
        {"effective_mass_ratio", "m_eff_over_me", "mstar"},
        parameters.effective_mass_ratio);
    parameters.transverse_resonance_rad_s = get_real_any(
        dict,
        {"transverse_resonance_rad_s", "omega_t_rad_s", "omega_t"},
        parameters.transverse_resonance_rad_s);
    parameters.damping_rate_rad_s = get_real_any(
        dict,
        {"damping_rate_rad_s", "collision_frequency_rad_s", "gamma_rad_s",
         "gamma", "relaxation_rate_rad_s"},
        parameters.damping_rate_rad_s);
    return parameters;
}

InSbLorentzDrudeModelParameters insb_lorentz_drude_parameters_from_dict(
    const std::string& model,
    const py::dict& dict) {
    InSbLorentzDrudeModelParameters parameters =
        default_insb_lorentz_drude_model_parameters(model);
    parameters.magnetic_field_t = get_real_any(
        dict,
        {"magnetic_field_t", "b_t", "B_t", "B"},
        parameters.magnetic_field_t);
    parameters.eps_inf = get_real_any(
        dict,
        {"eps_inf", "epsilon_inf", "eps_infinity"},
        parameters.eps_inf);
    parameters.carrier_density_cm3 = get_real_any(
        dict,
        {"carrier_density_cm3", "density_cm3", "n_cm3"},
        parameters.carrier_density_cm3);
    const Real density_m3 = get_real_any(
        dict,
        {"carrier_density_m3", "density_m3", "n_m3"},
        std::numeric_limits<Real>::quiet_NaN());
    if (std::isfinite(density_m3)) {
        parameters.carrier_density_cm3 = density_m3 / Real{1.0e6};
    }
    parameters.effective_mass_ratio = get_real_any(
        dict,
        {"effective_mass_ratio", "m_eff_over_me", "mstar"},
        parameters.effective_mass_ratio);
    parameters.transverse_resonance_rad_s = get_real_any(
        dict,
        {"transverse_resonance_rad_s", "omega_t_rad_s", "omega_t"},
        parameters.transverse_resonance_rad_s);
    parameters.damping_rate_rad_s = get_real_any(
        dict,
        {"damping_rate_rad_s", "collision_frequency_rad_s", "gamma_rad_s",
         "gamma", "relaxation_rate_rad_s"},
        parameters.damping_rate_rad_s);
    return parameters;
}

} // namespace

std::string lowercase(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

int normalized_worker_count(int requested, std::size_t job_count) {
    return rcwa::bounded_worker_count(requested, job_count);
}

py::dtype make_dtype(std::initializer_list<std::pair<const char*, const char*>> fields) {
    py::list spec;
    for (const auto& field : fields) {
        spec.append(py::make_tuple(field.first, field.second));
    }
    py::object dtype = py::module_::import("numpy").attr("dtype")(spec);
    return py::reinterpret_borrow<py::dtype>(dtype);
}

py::array make_structured_array(const py::dtype& dtype, std::size_t rows) {
    return py::array(dtype, std::vector<py::ssize_t>{static_cast<py::ssize_t>(rows)});
}

rcwa::Tensor3 tensor_from_array(py::handle obj) {
    py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> arr(
        py::reinterpret_borrow<py::object>(obj));
    if (arr.ndim() != 2 || arr.shape(0) != 3 || arr.shape(1) != 3) {
        throw std::invalid_argument("tensor arrays must have shape (3, 3)");
    }
    const auto view = arr.unchecked<2>();
    rcwa::Tensor3 tensor;
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            const auto value =
                view(static_cast<py::ssize_t>(r), static_cast<py::ssize_t>(c));
            tensor(r, c) =
                Complex{static_cast<Real>(value.real()), static_cast<Real>(value.imag())};
        }
    }
    return tensor;
}

rcwa::Material material_from_object(py::handle obj, std::string default_name) {
    if (py::isinstance<py::dict>(obj)) {
        const py::dict dict = py::reinterpret_borrow<py::dict>(obj);
        const std::string kind = lowercase(get_or(dict, "kind", std::string{"constant"}));
        const std::string name = get_or(dict, "name", default_name);
        if (kind == "vacuum") {
            return rcwa::Material::vacuum();
        }
        if (kind == "constant") {
            return rcwa::Material::constant(
                name,
                dict[py::str("epsilon")].cast<Complex>(),
                get_or(dict, "mu", Complex{1.0, 0.0}));
        }
        if (kind == "index") {
            return rcwa::Material::from_index(name, dict[py::str("n")].cast<Complex>());
        }
        if (kind == "tensor") {
            const rcwa::Tensor3 eps = tensor_from_array(dict[py::str("epsilon")]);
            const rcwa::Tensor3 mu = dict.contains("mu")
                ? tensor_from_array(dict[py::str("mu")])
                : rcwa::Tensor3::isotropic({1.0, 0.0});
            return rcwa::Material::anisotropic(name, eps, mu);
        }
        if (kind == "builtin" || kind == "built-in" || kind == "model") {
            const std::string model = get_or(dict, "model", std::string{});
            if (dict.contains("parameters")) {
                return builtin_material_model_from_object(name, model, dict[py::str("parameters")]);
            }
            if (dict.contains("params")) {
                return builtin_material_model_from_object(name, model, dict[py::str("params")]);
            }
            if (dict.contains("parameter")) {
                throw std::invalid_argument(
                    "built-in material dictionaries use 'parameters', not the old scalar "
                    "'parameter' key");
            }
            if (is_graphene_material_model(model) || is_drude_material_model(model) ||
                is_wsm_material_model(model) || is_inas_magneto_material_model(model) ||
                is_cdte_lorentz_drude_material_model(model) ||
                is_insb_lorentz_drude_material_model(model)) {
                return builtin_material_model_from_object(name, model, dict);
            }
            return builtin_material_model(name, model);
        }
        throw std::invalid_argument(
            "material kind must be vacuum, constant, index, tensor, or builtin");
    }

    if (py::isinstance<py::array>(obj)) {
        return rcwa::Material::anisotropic(default_name, tensor_from_array(obj));
    }
    return rcwa::Material::constant(default_name, obj.cast<Complex>());
}

rcwa::Material builtin_material_model_from_object(const std::string& name,
                                                  const std::string& model,
                                                  py::handle parameters) {
    if (parameters.is_none()) {
        return builtin_material_model(name, model);
    }
    if (py::isinstance<py::dict>(parameters)) {
        const py::dict dict = py::reinterpret_borrow<py::dict>(parameters);
        if (is_graphene_material_model(model)) {
            return builtin_material_model(name, model, graphene_parameters_from_dict(model, dict));
        }
        if (is_drude_material_model(model)) {
            return builtin_material_model(name, model, drude_parameters_from_dict(model, dict));
        }
        if (is_wsm_material_model(model)) {
            return builtin_material_model(name, model, wsm_parameters_from_dict(model, dict));
        }
        if (is_inas_magneto_material_model(model)) {
            return builtin_material_model(
                name,
                model,
                inas_magneto_parameters_from_dict(model, dict));
        }
        if (is_cdte_lorentz_drude_material_model(model)) {
            return builtin_material_model(
                name,
                model,
                cdte_lorentz_drude_parameters_from_dict(model, dict));
        }
        if (is_insb_lorentz_drude_material_model(model)) {
            return builtin_material_model(
                name,
                model,
                insb_lorentz_drude_parameters_from_dict(model, dict));
        }
        throw std::invalid_argument(
            "this built-in material model does not accept parameter dictionaries");
    }
    throw std::invalid_argument(
        "built-in material model parameters must be a dictionary; scalar parameters were removed");
}

bool materials_identical_at_reference_wavelength(const rcwa::Material& a,
                                                 const rcwa::Material& b) {
    return tensors_identical(a.epsilon_tensor(Real{1.0}), b.epsilon_tensor(Real{1.0})) &&
           tensors_identical(a.mu_tensor(Real{1.0}), b.mu_tensor(Real{1.0}));
}

rcwa::Polarization parse_polarization(std::string_view text) {
    const std::string value = lowercase(std::string{text});
    if (value == "te" || value == "s") {
        return rcwa::Polarization::TE;
    }
    if (value == "tm" || value == "p") {
        return rcwa::Polarization::TM;
    }
    if (value == "both" || value == "linear45") {
        return rcwa::Polarization::Both;
    }
    if (value == "lcp" || value == "lhcp" || value == "left" ||
        value == "leftcircular" || value == "left-circular") {
        return rcwa::Polarization::LCP;
    }
    if (value == "rcp" || value == "rhcp" || value == "right" ||
        value == "rightcircular" || value == "right-circular") {
        return rcwa::Polarization::RCP;
    }
    throw std::invalid_argument("polarization must be TE, TM, Both, LCP, or RCP");
}

const char* polarization_name(rcwa::Polarization pol) {
    switch (pol) {
    case rcwa::Polarization::TE:
        return "TE";
    case rcwa::Polarization::TM:
        return "TM";
    case rcwa::Polarization::Both:
        return "Both";
    case rcwa::Polarization::LCP:
        return "LCP";
    case rcwa::Polarization::RCP:
        return "RCP";
    }
    return "Unknown";
}

rcwa::LatticeTruncation parse_truncation(std::string_view text) {
    const std::string value = lowercase(std::string{text});
    if (value == "circular" || value == "circle") {
        return rcwa::LatticeTruncation::Circular;
    }
    if (value == "parallelogramic" || value == "parallelogram" || value == "rectangular") {
        return rcwa::LatticeTruncation::Parallelogramic;
    }
    throw std::invalid_argument("LatticeTruncation must be Circular or Parallelogramic");
}

rcwa::FieldComponent parse_field_component(std::string_view text) {
    if (text == "Ex") return rcwa::FieldComponent::Ex;
    if (text == "Ey") return rcwa::FieldComponent::Ey;
    if (text == "Ez") return rcwa::FieldComponent::Ez;
    if (text == "E") return rcwa::FieldComponent::E;
    if (text == "Hx") return rcwa::FieldComponent::Hx;
    if (text == "Hy") return rcwa::FieldComponent::Hy;
    if (text == "Hz") return rcwa::FieldComponent::Hz;
    if (text == "H") return rcwa::FieldComponent::H;
    throw std::invalid_argument(
        "field component must be E, Ex, Ey, Ez, H, Hx, Hy, or Hz");
}

rcwa::FieldPlane parse_field_plane(std::string_view text) {
    if (text == "xy" || text == "XY") return rcwa::FieldPlane::XY;
    if (text == "xz" || text == "XZ") return rcwa::FieldPlane::XZ;
    if (text == "yz" || text == "YZ") return rcwa::FieldPlane::YZ;
    throw std::invalid_argument("field plane must be xy, xz, or yz");
}

} // namespace rcwa_py
