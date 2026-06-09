#pragma once

#include "rcwa/material_models.hpp"

namespace rcwa_py {

using rcwa::CdTeLorentzDrudeModelParameters;
using rcwa::DrudeModelParameters;
using rcwa::GrapheneModelParameters;
using rcwa::InAsMagnetoModelParameters;
using rcwa::WsmModelParameters;
using rcwa::builtin_material_model;
using rcwa::default_cdte_lorentz_drude_model_parameters;
using rcwa::default_drude_model_parameters;
using rcwa::default_graphene_model_parameters;
using rcwa::default_inas_magneto_model_parameters;
using rcwa::default_wsm_model_parameters;
using rcwa::is_cdte_lorentz_drude_material_model;
using rcwa::is_drude_material_model;
using rcwa::is_graphene_material_model;
using rcwa::is_inas_magneto_material_model;
using rcwa::is_wsm_material_model;

} // namespace rcwa_py
