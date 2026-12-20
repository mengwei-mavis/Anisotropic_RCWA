#pragma once

#include <array>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "rcwa/field.hpp"
#include "rcwa/spectrum.hpp"
#include "rcwa/material.hpp"
#include "rcwa/types.hpp"

namespace rcwaPy {

rcwa::Complex grapheneConductivity(rcwa::Real wavelength,const pybind11::dict& parameters);

template<class T>
T parseChoice(std::string_view text,
              std::initializer_list<std::pair<std::string_view, T>> choices,
              const char* error) {
    for (const auto& [name, value] : choices)
        if (text == name) return value;
    throw std::invalid_argument(error);
}

rcwa::MaterialExtrapolation parseExtrapolation(std::string_view text);

// Native callback copies share ownership; only final destruction touches Python reference counts.
template<class T>
std::shared_ptr<T> sharePython(T value) {
    return std::shared_ptr<T>(new T(std::move(value)), [](T* pointer) {
        pybind11::gil_scoped_acquire acquire;
        delete pointer;
    });
}

int normalizedWorkerCount(int requested, std::size_t jobCount);

std::vector<rcwa::Real> realVectorFromObject(
    pybind11::handle values, const char* label, bool requirePositiveValues = false);
std::vector<rcwa::Polarization> polarizationsFromObject(
    pybind11::handle value, rcwa::Polarization defaultPolarization);
std::vector<rcwa::Polarization> thermalChannelPolarizations(pybind11::handle value);
rcwa::AbsorptionOptions absorptionOptions(std::array<int, 3> quadrature,
    pybind11::object layers, std::array<int, 3> subdivisions, bool density,
    int maxRefinements = 0, rcwa::Real absoluteTolerance = 1e-8,
    rcwa::Real relativeTolerance = 1e-4);

pybind11::dtype makeDtype(std::initializer_list<std::pair<const char*, const char*>> fields);
pybind11::array makeStructuredArray(const pybind11::dtype& dtype, std::size_t rows);

pybind11::array pairedSpectrumArray(const std::vector<rcwa::PairedSpectrumRow>& result);

rcwa::Tensor3 tensorFromArray(pybind11::handle obj);
rcwa::Material materialFromObject(pybind11::handle obj, std::string defaultName = "material");
rcwa::Material builtinMaterialModelFromObject(const std::string& name,
                                                  const std::string& model,
                                                  pybind11::handle parameters);

bool materialsIdenticalAtReferenceWavelength(const rcwa::Material& a,
                                                 const rcwa::Material& b);

rcwa::Polarization parsePolarization(std::string_view text);
const char* polarizationName(rcwa::Polarization pol);
rcwa::FieldComponent parseFieldComponent(std::string_view text);
rcwa::FieldPlane parseFieldPlane(std::string_view text);

}
