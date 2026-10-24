#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "rcwa/excitation.hpp"
#include "rcwa/field.hpp"
#include "rcwa/fourier.hpp"
#include "rcwa/layer.hpp"
#include "rcwa/results.hpp"

namespace rcwaPy {

pybind11::list diffractionMuellerList(
    const std::vector<rcwa::DiffractionMuellerResult>& values);

pybind11::list diffractionJonesList(
    const std::vector<rcwa::DiffractionJonesResult>& values);
pybind11::dict excitationDict(const rcwa::PlaneWaveExcitation& excitation);
pybind11::dict incidentSpectrumDict(
    const std::vector<rcwa::SpectrumResult>& results,
    const rcwa::PlaneWaveExcitation& excitation);
pybind11::list diffractionAmplitudeList(
    const std::vector<rcwa::DiffractionAmplitude>& values);
pybind11::list layerAbsorptionList(
    const std::vector<rcwa::LayerAbsorption>& values,
    const std::vector<std::string>& names);

pybind11::array_t<std::complex<double>> matrixToArray(const rcwa::Matrix& matrix);
pybind11::array_t<std::complex<double>> complexVectorToArray(
    const std::vector<rcwa::Complex>& values);
pybind11::array harmonicBasisArray(const rcwa::HarmonicBasis& basis);
pybind11::dict tensorMatrixBlocksToDict(
    const std::array<std::array<rcwa::Matrix, 3>, 3>& blocks);
pybind11::dict tensorMetadataDict(
    const rcwa::TensorFourierMatrices::Metadata& metadata);
const char* layerModeKindName(rcwa::LayerComputationKind kind);

pybind11::array spectrumArray(
    const std::vector<rcwa::SpectrumResult>& results,
    const std::vector<rcwa::Polarization>& polarizations);
pybind11::array spectrumArray(
    const std::vector<rcwa::SpectrumTotalsResult>& results,
    const std::vector<rcwa::Polarization>& polarizations);
pybind11::array spectrumTotalsArrayForAnglePolarizations(
    const std::vector<rcwa::SpectrumTotalsResult>& results,
    const std::vector<rcwa::Polarization>& requestPolarizations,
    std::size_t wavelengthCount);
pybind11::array diffractionOrdersArray(
    const std::vector<rcwa::SpectrumResult>& results,
    const std::vector<rcwa::Polarization>& polarizations,
    const std::vector<rcwa::HarmonicIndex>& orders);
pybind11::array diffractionOrdersArrayForAnglePolarizations(
    const std::vector<rcwa::SpectrumResult>& results,
    const std::vector<rcwa::Polarization>& requestPolarizations,
    std::size_t wavelengthCount,
    const std::vector<rcwa::HarmonicIndex>& orders);
pybind11::array zeroOrderAmplitudeArray(
    const std::vector<rcwa::ZeroOrderAmplitudeResult>& results);
pybind11::array directionalThermalChannelArray(
    const std::vector<rcwa::DirectionalThermalChannelResult>& results,
    const std::vector<rcwa::Polarization>& polarizations);
pybind11::array sparameterArray(const rcwa::SParameterResult& result);
pybind11::dict fieldGridDict(
    const std::string& polarization,
    rcwa::FieldGridResult result);

} // namespace rcwaPy
