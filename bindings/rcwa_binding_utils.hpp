#pragma once

#include <cstddef>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "rcwa/field.hpp"
#include "rcwa/material.hpp"
#include "rcwa/types.hpp"

namespace rcwa_py {

std::string lowercase(std::string text);
int normalized_worker_count(int requested, std::size_t job_count);

pybind11::dtype make_dtype(std::initializer_list<std::pair<const char*, const char*>> fields);
pybind11::array make_structured_array(const pybind11::dtype& dtype, std::size_t rows);

rcwa::Tensor3 tensor_from_array(pybind11::handle obj);
rcwa::Material material_from_object(pybind11::handle obj, std::string default_name = "material");
rcwa::Material builtin_material_model_from_object(const std::string& name,
                                                  const std::string& model,
                                                  pybind11::handle parameters);

bool materials_identical_at_reference_wavelength(const rcwa::Material& a,
                                                 const rcwa::Material& b);

rcwa::Polarization parse_polarization(std::string_view text);
const char* polarization_name(rcwa::Polarization pol);
rcwa::LatticeTruncation parse_truncation(std::string_view text);
rcwa::FieldComponent parse_field_component(std::string_view text);
rcwa::FieldPlane parse_field_plane(std::string_view text);

} // namespace rcwa_py
