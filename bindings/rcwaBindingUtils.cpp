#include "rcwa/computation.hpp"
#include "rcwaBindingUtils.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

#include <pybind11/complex.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace rcwaPy {

using rcwa::Polarization;

std::string lowercase(std::string text);

namespace {

using rcwa::Complex;
using rcwa::Real;
using rcwa::BlackPhosphorusModelParameters;
using rcwa::DrudeModelParameters;
using rcwa::GrapheneModelParameters;
using rcwa::MagnetoDrudeModelParameters;
using rcwa::PhononPolaritonModelParameters;
using rcwa::WsmModelParameters;
using rcwa::YigModelParameters;
using rcwa::LorentzDrudeModelParameters;
using rcwa::builtinMaterialModel;
using rcwa::defaultBlackPhosphorusModelParameters;
using rcwa::defaultDrudeModelParameters;
using rcwa::defaultGrapheneModelParameters;
using rcwa::defaultMagnetoDrudeModelParameters;
using rcwa::defaultPhononPolaritonModelParameters;
using rcwa::defaultWsmModelParameters;
using rcwa::defaultYigModelParameters;
using rcwa::isBlackPhosphorusMaterialModel;
using rcwa::isDrudeMaterialModel;
using rcwa::isGrapheneMaterialModel;
using rcwa::isMagnetoDrudeMaterialModel;
using rcwa::isLorentzDrudeMaterialModel;
using rcwa::isPhononPolaritonMaterialModel;
using rcwa::isWsmMaterialModel;
using rcwa::isYigMaterialModel;

template <typename T>
T getOr(const py::dict& dict, const char* key, T defaultValue) {
    if (!dict.contains(key)) {
        return defaultValue;
    }
    return dict[py::str(key)].cast<T>();
}

bool tensorsIdentical(const rcwa::Tensor3& a, const rcwa::Tensor3& b) {
    for (std::size_t i = 0; i < a.v.size(); ++i) {
        if (!(std::abs(a.v[i] - b.v[i]) == Real{0.0})) {
            return false;
        }
    }
    return true;
}

Real getReal(const py::dict& dict, const char* key, Real defaultValue) {
    if (!dict.contains(py::str(key))) {
        return defaultValue;
    }
    const Real value = dict[py::str(key)].cast<Real>();
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(key) + " must be finite");
    }
    return value;
}

Complex getComplex(const py::dict& dict, const char* key, Complex defaultValue) {
    if (!dict.contains(py::str(key))) {
        return defaultValue;
    }
    const Complex value = dict[py::str(key)].cast<Complex>();
    if (!std::isfinite(std::real(value)) || !std::isfinite(std::imag(value))) {
        throw std::invalid_argument(std::string(key) + " must be finite");
    }
    return value;
}

std::array<Real, 3> getVec(const py::dict& dict,
                           const char* key,
                           std::array<Real, 3> defaultValue) {
    if (!dict.contains(py::str(key))) {
        return defaultValue;
    }
    const py::sequence values = py::reinterpret_borrow<py::sequence>(dict[py::str(key)]);
    if (py::len(values) != 3) {
        throw std::invalid_argument(std::string(key) + " must contain three values");
    }
    const std::array<Real, 3> result{
        values[0].cast<Real>(), values[1].cast<Real>(), values[2].cast<Real>()};
    if (!std::all_of(result.begin(), result.end(), [](Real value) {
            return std::isfinite(value);
        })) {
        throw std::invalid_argument(std::string(key) + " must contain finite values");
    }
    return result;
}

void validateParameterKeys(const py::dict& dict,
                           const char* model,
                           std::initializer_list<const char*> allowedKeys) {
    for (const auto item : dict) {
        std::string key;
        try {
            key = py::cast<std::string>(item.first);
        } catch (const py::cast_error&) {
            throw std::invalid_argument(std::string(model) + " parameter keys must be strings");
        }
        const bool known = std::any_of(
            allowedKeys.begin(), allowedKeys.end(),
            [&](const char* allowed) { return key == allowed; });
        if (!known) {
            throw std::invalid_argument(
                std::string(model) + " has unknown parameter '" + key + "'");
        }
    }
}

GrapheneModelParameters grapheneParametersFromDict(const std::string& model,
                                                      const py::dict& dict) {
    validateParameterKeys(
        dict,
        "GrapheneKubo",
        {"ef_ev", "T_K", "tau_ps", "gamma_ev", "thickness_nm"});
    if (dict.contains(py::str("tau_ps")) && dict.contains(py::str("gamma_ev"))) {
        throw std::invalid_argument(
            "GrapheneKubo accepts either tau_ps or gamma_ev, not both");
    }
    GrapheneModelParameters parameters = defaultGrapheneModelParameters(model);
    parameters.fermiEnergyEv = getReal(dict, "ef_ev", parameters.fermiEnergyEv);
    parameters.temperatureK = getReal(dict, "T_K", parameters.temperatureK);
    parameters.relaxationTimeS = getReal(dict, "tau_ps", parameters.relaxationTimeS * Real{1e12}) * Real{1e-12};
    if (dict.contains(py::str("gamma_ev"))) {
        constexpr Real hbarEvPs = Real{0.6582119569};
        const Real gammaEv = getReal(dict, "gamma_ev", Real{0.0});
        if (!(gammaEv > Real{0.0})) {
            throw std::invalid_argument("gamma_ev must be positive");
        }
        parameters.relaxationTimeS = hbarEvPs / gammaEv * Real{1e-12};
    }
    parameters.thicknessM = getReal(dict, "thickness_nm", parameters.thicknessM * Real{1e9}) * Real{1e-9};
    return parameters;
}

DrudeModelParameters drudeParametersFromDict(const std::string& model,
                                                const py::dict& dict) {
    validateParameterKeys(dict, "Drude", {"eps_inf", "wp_rad_s", "gamma_rad_s"});
    DrudeModelParameters parameters = defaultDrudeModelParameters(model);
    parameters.epsInf = getReal(dict, "eps_inf", parameters.epsInf);
    parameters.plasmaFrequencyRadS = getReal(dict, "wp_rad_s", parameters.plasmaFrequencyRadS);
    parameters.dampingRateRadS = getReal(dict, "gamma_rad_s", parameters.dampingRateRadS);
    return parameters;
}

PhononPolaritonModelParameters phononPolaritonParametersFromDict(
    const std::string& model,
    const py::dict& dict) {
    validateParameterKeys(dict, "PhononPolariton", {"eps_inf", "wt_cm_inv", "wl_cm_inv", "gamma_cm_inv", "twist_deg"});
    PhononPolaritonModelParameters parameters =
        defaultPhononPolaritonModelParameters(model);
    parameters.epsilonInf = getVec(dict, "eps_inf", parameters.epsilonInf);
    parameters.transverseWavenumberCmInv = getVec(dict, "wt_cm_inv", parameters.transverseWavenumberCmInv);
    parameters.longitudinalWavenumberCmInv = getVec(dict, "wl_cm_inv", parameters.longitudinalWavenumberCmInv);
    parameters.dampingWavenumberCmInv = getVec(dict, "gamma_cm_inv", parameters.dampingWavenumberCmInv);
    parameters.twistDeg = getReal(dict, "twist_deg", parameters.twistDeg);
    return parameters;
}

YigModelParameters yigParametersFromDict(const std::string& model,
                                         const py::dict& dict) {
    validateParameterKeys(dict, "YIG", {"eps_inf", "g", "direction"});
    YigModelParameters parameters = defaultYigModelParameters(model);
    parameters.diagonalEpsilon = getComplex(dict, "eps_inf", parameters.diagonalEpsilon);
    parameters.offDiagonalGyration = getComplex(dict, "g", parameters.offDiagonalGyration);
    parameters.magnetizationDirection = getVec(dict, "direction", parameters.magnetizationDirection);
    return parameters;
}

WsmModelParameters wsmParametersFromDict(const std::string& model,
                                            const py::dict& dict) {
    validateParameterKeys(dict, "WSM", {"b_m_inv", "direction", "vf_m_s", "xi", "eps_b", "T_K", "g", "tau_fs", "ef_ev"});
    WsmModelParameters parameters = defaultWsmModelParameters(model);
    parameters.nodeSeparationMInv = getReal(dict, "b_m_inv", parameters.nodeSeparationMInv);
    parameters.nodeSeparationDirection = getVec(dict, "direction", parameters.nodeSeparationDirection);
    parameters.fermiVelocityMS = getReal(dict, "vf_m_s", parameters.fermiVelocityMS);
    parameters.cutoffXi = getReal(dict, "xi", parameters.cutoffXi);
    parameters.backgroundEpsilon = getReal(dict, "eps_b", parameters.backgroundEpsilon);
    parameters.temperatureK = getReal(dict, "T_K", parameters.temperatureK);
    parameters.degeneracy = getReal(dict, "g", parameters.degeneracy);
    parameters.relaxationTimeS = getReal(dict, "tau_fs", parameters.relaxationTimeS * Real{1e15}) * Real{1e-15};
    parameters.fermiEnergyEv = getReal(dict, "ef_ev", parameters.fermiEnergyEv);
    return parameters;
}

BlackPhosphorusModelParameters blackPhosphorusParametersFromDict(
    const std::string& model,
    const py::dict& dict) {
    validateParameterKeys(dict, "BlackPhosphorusDrude", {"n_cm2", "eta_ev", "thickness_nm", "gap_ev", "a_nm", "twist_deg"});
    BlackPhosphorusModelParameters parameters =
        defaultBlackPhosphorusModelParameters(model);
    parameters.carrierDensityCm2 = getReal(dict, "n_cm2", parameters.carrierDensityCm2);
    parameters.scatteringRateEv = getReal(dict, "eta_ev", parameters.scatteringRateEv);
    parameters.thicknessM = getReal(dict, "thickness_nm", parameters.thicknessM * Real{1e9}) * Real{1e-9};
    parameters.bandgapEv = getReal(dict, "gap_ev", parameters.bandgapEv);
    parameters.latticeConstantM = getReal(dict, "a_nm", parameters.latticeConstantM * Real{1e9}) * Real{1e-9};
    parameters.twistDeg = getReal(dict, "twist_deg", parameters.twistDeg);
    return parameters;
}

template <typename Parameters>
Parameters carrierMagnetoParametersFromDict(
    Parameters parameters,
    const py::dict& dict) {
    parameters.magneticFieldT = getReal(dict, "B_T", parameters.magneticFieldT);
    parameters.epsInf = getReal(dict, "eps_inf", parameters.epsInf);
    parameters.carrierDensityCm3 = getReal(dict, "n_cm3", parameters.carrierDensityCm3);
    parameters.effectiveMassRatio = getReal(dict, "m_eff", parameters.effectiveMassRatio);
    parameters.dampingRateRadS = getReal(dict, "gamma_rad_s", parameters.dampingRateRadS);
    return parameters;
}

MagnetoDrudeModelParameters magnetoDrudeParametersFromDict(
    const std::string& model,
    const py::dict& dict) {
    validateParameterKeys(dict, "MagnetoDrude", {"B_T", "eps_inf", "n_cm3", "m_eff", "gamma_rad_s"});
    return carrierMagnetoParametersFromDict(defaultMagnetoDrudeModelParameters(model), dict);
}

LorentzDrudeModelParameters lorentzDrudeParametersFromDict(
    const std::string& model,
    const py::dict& dict) {
    validateParameterKeys(dict, "LorentzDrude", {"B_T", "eps_inf", "n_cm3", "m_eff", "wt_rad_s", "gamma_rad_s"});
    LorentzDrudeModelParameters parameters = rcwa::defaultLorentzDrudeModelParameters(model);
    parameters.B_T = getReal(dict, "B_T", parameters.B_T);
    parameters.eps_inf = getReal(dict, "eps_inf", parameters.eps_inf);
    parameters.n_cm3 = getReal(dict, "n_cm3", parameters.n_cm3);
    parameters.m_eff = getReal(dict, "m_eff", parameters.m_eff);
    parameters.wt_rad_s = getReal(dict, "wt_rad_s", parameters.wt_rad_s);
    parameters.gamma_rad_s = getReal(dict, "gamma_rad_s", parameters.gamma_rad_s);
    return parameters;
}

rcwa::Material tabulatedIndexMaterialFromDict(const std::string& name,
                                              const py::dict& dict) {
    validateParameterKeys(dict, "tabulated_index",
                          {"kind", "wavelength_um", "n", "k", "extrapolation"});
    if (!dict.contains(py::str("wavelength_um")) ||
        !dict.contains(py::str("n")) ||
        !dict.contains(py::str("k"))) {
        throw std::invalid_argument(
            "tabulated_index material requires wavelength_um, n, and k arrays");
    }

    py::array_t<Real, py::array::c_style | py::array::forcecast> wavelengths(
        dict[py::str("wavelength_um")]);
    py::array_t<Real, py::array::c_style | py::array::forcecast> realIndex(
        dict[py::str("n")]);
    py::array_t<Real, py::array::c_style | py::array::forcecast> extinction(
        dict[py::str("k")]);
    if (wavelengths.ndim() != 1 || realIndex.ndim() != 1 || extinction.ndim() != 1 ||
        wavelengths.size() < 2 || wavelengths.size() != realIndex.size() ||
        wavelengths.size() != extinction.size()) {
        throw std::invalid_argument(
            "tabulated_index arrays must be one-dimensional, have equal lengths, "
            "and contain at least two samples");
    }

    std::vector<Real> lambdaValues(static_cast<std::size_t>(wavelengths.size()));
    std::vector<Complex> indexValues(static_cast<std::size_t>(wavelengths.size()));
    const auto lambdaView = wavelengths.unchecked<1>();
    const auto nView = realIndex.unchecked<1>();
    const auto kView = extinction.unchecked<1>();
    for (py::ssize_t i = 0; i < wavelengths.size(); ++i) {
        lambdaValues[static_cast<std::size_t>(i)] = lambdaView(i);
        indexValues[static_cast<std::size_t>(i)] = Complex{nView(i), kView(i)};
    }

    const std::string extrapolation = lowercase(
        getOr(dict, "extrapolation", std::string{"error"}));
    rcwa::MaterialExtrapolation extrapolationMode;
    if (extrapolation == "error") {
        extrapolationMode = rcwa::MaterialExtrapolation::Error;
    } else if (extrapolation == "clamp") {
        extrapolationMode = rcwa::MaterialExtrapolation::Clamp;
    } else {
        throw std::invalid_argument(
            "tabulated_index extrapolation must be 'error' or 'clamp'");
    }

    return rcwa::Material::tabulatedIndex(
        name,
        std::move(lambdaValues),
        std::move(indexValues),
        extrapolationMode);
}

} // namespace

std::string lowercase(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

int normalizedWorkerCount(int requested, std::size_t jobCount) {
    return rcwa::boundedWorkerCount(requested, jobCount);
}

py::dtype makeDtype(std::initializer_list<std::pair<const char*, const char*>> fields) {
    py::list spec;
    for (const auto& field : fields) {
        spec.append(py::make_tuple(field.first, field.second));
    }
    py::object dtype = py::module_::import("numpy").attr("dtype")(spec);
    return py::reinterpret_borrow<py::dtype>(dtype);
}

py::array makeStructuredArray(const py::dtype& dtype, std::size_t rows) {
    return py::array(dtype, std::vector<py::ssize_t>{static_cast<py::ssize_t>(rows)});
}

rcwa::Tensor3 tensorFromArray(py::handle obj) {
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

rcwa::Material materialFromObject(py::handle obj, std::string defaultName) {
    if (py::isinstance<py::dict>(obj)) {
        const py::dict dict = py::reinterpret_borrow<py::dict>(obj);
        const std::string kind = getOr(dict, "kind", std::string{});
        if (kind != "tabulated_index") {
            throw std::invalid_argument(
                "material dictionaries require kind='tabulated_index'; "
                "use scalar/tensor values for constants or setMaterialModel for built-in models");
        }
        return tabulatedIndexMaterialFromDict(defaultName, dict);
    }

    if (py::isinstance<py::array>(obj)) {
        return rcwa::Material::anisotropic(defaultName, tensorFromArray(obj));
    }
    return rcwa::Material::constant(defaultName, obj.cast<Complex>());
}

rcwa::Material builtinMaterialModelFromObject(const std::string& name,
                                                  const std::string& model,
                                                  py::handle parameters) {
    if (parameters.is_none()) {
        return builtinMaterialModel(name, model);
    }
    if (py::isinstance<py::dict>(parameters)) {
        const py::dict dict = py::reinterpret_borrow<py::dict>(parameters);
        if (isGrapheneMaterialModel(model)) {
            return builtinMaterialModel(
                name, model, grapheneParametersFromDict(model, dict));
        }
        if (isDrudeMaterialModel(model)) {
            return builtinMaterialModel(
                name, model, drudeParametersFromDict(model, dict));
        }
        if (isMagnetoDrudeMaterialModel(model)) {
            return builtinMaterialModel(
                name,
                model,
                magnetoDrudeParametersFromDict(model, dict));
        }
        if (isPhononPolaritonMaterialModel(model)) {
            return builtinMaterialModel(
                name,
                model,
                phononPolaritonParametersFromDict(model, dict));
        }
        if (isYigMaterialModel(model)) {
            return builtinMaterialModel(
                name, model, yigParametersFromDict(model, dict));
        }
        if (isWsmMaterialModel(model)) {
            return builtinMaterialModel(
                name, model, wsmParametersFromDict(model, dict));
        }
        if (isBlackPhosphorusMaterialModel(model)) {
            return builtinMaterialModel(
                name,
                model,
                blackPhosphorusParametersFromDict(model, dict));
        }
        if (isLorentzDrudeMaterialModel(model)) {
            return builtinMaterialModel(
                name,
                model,
                lorentzDrudeParametersFromDict(model, dict));
        }
        throw std::invalid_argument(
            "this built-in material model does not accept parameter dictionaries");
    }
    throw std::invalid_argument(
        "built-in material model parameters must be a dictionary; scalar parameters were removed");
}

bool materialsIdenticalAtReferenceWavelength(const rcwa::Material& a,
                                                 const rcwa::Material& b) {
    return tensorsIdentical(a.epsilonTensor(Real{1.0}), b.epsilonTensor(Real{1.0})) &&
           tensorsIdentical(a.muTensor(Real{1.0}), b.muTensor(Real{1.0}));
}

rcwa::Polarization parsePolarization(std::string_view text) {
    const std::string value = lowercase(std::string{text});
    if (value == "te") {
        return rcwa::Polarization::TE;
    }
    if (value == "tm") {
        return rcwa::Polarization::TM;
    }
    if (value == "both") {
        return rcwa::Polarization::Both;
    }
    if (value == "lcp") {
        return rcwa::Polarization::LCP;
    }
    if (value == "rcp") {
        return rcwa::Polarization::RCP;
    }
    throw std::invalid_argument("polarization must be TE, TM, Both, LCP, or RCP");
}

const char* polarizationName(rcwa::Polarization pol) {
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

rcwa::FieldComponent parseFieldComponent(std::string_view text) {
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

rcwa::FieldPlane parseFieldPlane(std::string_view text) {
    const std::string value = lowercase(std::string{text});
    if (value == "xy") return rcwa::FieldPlane::XY;
    if (value == "xz") return rcwa::FieldPlane::XZ;
    if (value == "yz") return rcwa::FieldPlane::YZ;
    throw std::invalid_argument("field plane must be xy, xz, or yz");
}

std::vector<Real> realVectorFromObject(
    py::handle values,
    const char* label,
    bool requirePositiveValues) {
    py::array_t<Real, py::array::c_style | py::array::forcecast> arr(
        py::reinterpret_borrow<py::object>(values));
    const py::buffer_info buffer = arr.request();
    if (buffer.ndim != 1) {
        throw std::invalid_argument(
            std::string(label) + " must be a one-dimensional real array");
    }
    std::vector<Real> out(static_cast<std::size_t>(buffer.shape[0]));
    const auto view = arr.unchecked<1>();
    for (py::ssize_t index = 0; index < arr.size(); ++index) {
        const Real value = view(index);
        if (!std::isfinite(value) ||
            (requirePositiveValues && !(value > Real{0.0}))) {
            throw std::invalid_argument(
                std::string(label) + " must contain only finite" +
                (requirePositiveValues ? " positive" : "") + " values");
        }
        out[static_cast<std::size_t>(index)] = value;
    }
    return out;
}

std::vector<Polarization> polarizationsFromObject(py::handle obj,
                                                          Polarization defaultPolarization) {
    if (obj.is_none()) {
        return {defaultPolarization};
    }
    if (py::isinstance<py::str>(obj)) {
        return {parsePolarization(obj.cast<std::string>())};
    }
    std::vector<Polarization> out;
    for (py::handle item : obj) {
        out.push_back(parsePolarization(item.cast<std::string>()));
    }
    return out;
}

std::vector<Polarization> thermalChannelPolarizations(py::handle obj) {
    const std::vector<Polarization> requested = obj.is_none()
        ? std::vector<Polarization>{Polarization::TE, Polarization::TM}
        : polarizationsFromObject(obj, Polarization::TE);
    std::vector<Polarization> channels;
    channels.reserve(requested.size() + 1);
    for (const Polarization polarization : requested) {
        if (polarization == Polarization::Both) {
            channels.push_back(Polarization::TE);
            channels.push_back(Polarization::TM);
        } else {
            channels.push_back(polarization);
        }
    }
    return channels;
}


rcwa::AbsorptionOptions absorptionOptions(std::array<int,3> quadrature,
    py::object layers, std::array<int,3> subdivisions, bool density,
    int maxRefinements, Real absoluteTolerance,
    Real relativeTolerance) {
    rcwa::AbsorptionOptions options;
    options.quadrature={quadrature,subdivisions};options.storeDensity=density;
    options.maxRefinements=maxRefinements;
    options.absoluteTolerance=absoluteTolerance;
    options.relativeTolerance=relativeTolerance;
    if (!layers.is_none()) for (py::handle item:layers) {
        auto q=options.quadrature;
        if (py::isinstance<py::dict>(item)) {
            const auto d=py::cast<py::dict>(item);
            for (const auto& entry:d) {
                const auto key=py::cast<std::string>(entry.first);
                if (key!="Orders" && key!="Subdivisions") throw std::invalid_argument("unknown layer quadrature key: "+key);
            }
            if (d.contains("Orders")) q.orders=d["Orders"].cast<std::array<int,3>>();
            if (d.contains("Subdivisions")) q.subdivisions=d["Subdivisions"].cast<std::array<int,3>>();
        } else q.orders=py::cast<std::array<int,3>>(item);
        options.layers.push_back(q);
    }
    return options;
}

} // namespace rcwaPy

pybind11::array rcwaPy::pairedSpectrumArray(const std::vector<rcwa::PairedSpectrumRow>& result) {
            auto dtype = rcwaPy::makeDtype({{"lambda_um", "f8"},
                                            {"pol", "U4"},
                                            {"theta_deg", "f8"},
                                            {"phi_deg", "f8"},
                                            {"harmonics", "i4"},
                                            {"R", "f8"},
                                            {"T", "f8"},
                                            {"A", "f8"},
                                            {"R_reverse", "f8"},
                                            {"T_reverse", "f8"},
                                            {"A_reverse", "f8"},
                                            {"emissivity_same_channel", "f8"},
                                            {"emissivity_reverse_channel", "f8"},
                                            {"eta", "f8"},
                                            {"conservation", "f8"},
                                            {"reverse_conservation", "f8"}});
            auto out = rcwaPy::makeStructuredArray(dtype, result.size());
            for (std::size_t j = 0; j < result.size(); ++j) {
                const auto &p = result[j];
                out.attr("__setitem__")(
                    j, py::make_tuple(p.forward.wavelength, p.forward.polarization, p.forward.theta,
                                      p.forward.phi, p.forward.harmonics, p.forward.reflection,
                                      p.forward.transmission, p.forward.absorption, p.reverse.reflection,
                                      p.reverse.transmission, p.reverse.absorption, p.emissivitySame,
                                      p.emissivityReverse, p.contrast, p.conservation,
                                      p.reverseConservation));
            }
            return out;
}
