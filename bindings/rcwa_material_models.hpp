#pragma once

#include <limits>
#include <string>

#include "rcwa/material.hpp"
#include "rcwa/types.hpp"

namespace rcwa_py {

struct GrapheneModelParameters {
    rcwa::Real fermi_energy_ev = std::numeric_limits<rcwa::Real>::quiet_NaN();
    rcwa::Real temperature_k = 300.0;
    rcwa::Real relaxation_time_s = 0.5e-12;
    rcwa::Real thickness_m = 0.34e-9;
};

struct DrudeModelParameters {
    rcwa::Real eps_inf = 1.0;
    rcwa::Real plasma_frequency_rad_s = std::numeric_limits<rcwa::Real>::quiet_NaN();
    rcwa::Real damping_rate_rad_s = std::numeric_limits<rcwa::Real>::quiet_NaN();
};

struct WsmModelParameters {
    rcwa::Real node_separation_m_inv = 2.0e9;
    rcwa::Real fermi_velocity_m_s = 0.83e5;
    rcwa::Real cutoff_xi = 3.0;
    rcwa::Real background_epsilon = 6.2;
    rcwa::Real temperature_k = 300.0;
    rcwa::Real degeneracy = 2.0;
    rcwa::Real relaxation_time_s = 1000.0e-15;
    rcwa::Real fermi_energy_ev = 0.15;
};

struct InAsMagnetoModelParameters {
    rcwa::Real magnetic_field_t = 0.0;
    rcwa::Real eps_inf = 12.37;
    rcwa::Real carrier_density_cm3 = 7.8e17;
    rcwa::Real effective_mass_ratio = 0.033;
    rcwa::Real damping_rate_rad_s = 1.55e11;
};

struct CdTeLorentzDrudeModelParameters {
    rcwa::Real magnetic_field_t = 0.0;
    rcwa::Real eps_inf = 7.1;
    rcwa::Real carrier_density_cm3 = 3.0e17;
    rcwa::Real effective_mass_ratio = 0.09;
    rcwa::Real transverse_resonance_rad_s = 2.652e13;
    rcwa::Real damping_rate_rad_s = 1.24e12;
};

bool is_graphene_material_model(const std::string& model);
bool is_drude_material_model(const std::string& model);
bool is_wsm_material_model(const std::string& model);
bool is_inas_magneto_material_model(const std::string& model);
bool is_cdte_lorentz_drude_material_model(const std::string& model);

GrapheneModelParameters default_graphene_model_parameters(const std::string& model);
DrudeModelParameters default_drude_model_parameters(const std::string& model);
WsmModelParameters default_wsm_model_parameters(const std::string& model);
InAsMagnetoModelParameters default_inas_magneto_model_parameters(const std::string& model);
CdTeLorentzDrudeModelParameters default_cdte_lorentz_drude_model_parameters(
    const std::string& model);

rcwa::Material builtin_material_model(const std::string& name, const std::string& model);
rcwa::Material builtin_material_model(const std::string& name,
                                      const std::string& model,
                                      const GrapheneModelParameters& parameters);
rcwa::Material builtin_material_model(const std::string& name,
                                      const std::string& model,
                                      const DrudeModelParameters& parameters);
rcwa::Material builtin_material_model(const std::string& name,
                                      const std::string& model,
                                      const WsmModelParameters& parameters);
rcwa::Material builtin_material_model(const std::string& name,
                                      const std::string& model,
                                      const InAsMagnetoModelParameters& parameters);
rcwa::Material builtin_material_model(const std::string& name,
                                      const std::string& model,
                                      const CdTeLorentzDrudeModelParameters& parameters);

} // namespace rcwa_py
