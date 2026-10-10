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

namespace py = pybind11;

namespace rcwaPy {

std::string lowercase(std::string text);

namespace {

using rcwa::Complex;
using rcwa::Real;
using rcwa::BlackPhosphorusModelParameters;
using rcwa::CdTeLorentzDrudeModelParameters;
using rcwa::DrudeModelParameters;
using rcwa::GrapheneModelParameters;
using rcwa::InAsMagnetoModelParameters;
using rcwa::InSbLorentzDrudeModelParameters;
using rcwa::PhononPolaritonModelParameters;
using rcwa::WsmModelParameters;
using rcwa::YigModelParameters;
using rcwa::LorentzDrudeModelParameters;
using rcwa::builtinMaterialModel;
using rcwa::defaultBlackPhosphorusModelParameters;
using rcwa::defaultCdteLorentzDrudeModelParameters;
using rcwa::defaultDrudeModelParameters;
using rcwa::defaultGrapheneModelParameters;
using rcwa::defaultInasMagnetoModelParameters;
using rcwa::defaultInsbLorentzDrudeModelParameters;
using rcwa::defaultPhononPolaritonModelParameters;
using rcwa::defaultWsmModelParameters;
using rcwa::defaultYigModelParameters;
using rcwa::isBlackPhosphorusMaterialModel;
using rcwa::isCdteLorentzDrudeMaterialModel;
using rcwa::isDrudeMaterialModel;
using rcwa::isGrapheneMaterialModel;
using rcwa::isInasMagnetoMaterialModel;
using rcwa::isInsbLorentzDrudeMaterialModel;
using rcwa::isPhononPolaritonMaterialModel;
using rcwa::isWsmMaterialModel;
using rcwa::isYigMaterialModel;

std::string resolveBuiltinModel(const std::string& materialName,
                                const std::string& model) {
    const std::string modelKey = lowercase(model);
    const std::string nameKey = lowercase(materialName);
    if (modelKey == "drude" && nameKey.find("inas") != std::string::npos) {
        return "InAsMagneto";
    }
    if (modelKey == "lorentzdrude") {
        if (nameKey.find("insb") != std::string::npos) {
            return "InSbLorentzDrude";
        }
        if (nameKey.find("cdte") != std::string::npos) {
            return "CdTeLorentzDrude";
        }
        // The generic model is retained for standalone tensor queries. CdTe
        // is the historical default when no material name disambiguates it.
        return "CdTeLorentzDrude";
    }
    return model;
}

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

bool isCommonMaterialDefinitionKey(const std::string& key) {
    return key == "kind" || key == "name" || key == "model";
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
        if (isCommonMaterialDefinitionKey(key)) {
            continue;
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

InAsMagnetoModelParameters inasMagnetoParametersFromDict(
    const std::string& model,
    const py::dict& dict) {
    validateParameterKeys(dict, "InAsMagneto", {"B_T", "eps_inf", "n_cm3", "m_eff", "gamma_rad_s"});
    return carrierMagnetoParametersFromDict(defaultInasMagnetoModelParameters(model), dict);
}

template <typename Parameters>
Parameters lorentzDrudeParametersFromDict(Parameters parameters, const py::dict& dict) {
    parameters = carrierMagnetoParametersFromDict(std::move(parameters), dict);
    parameters.transverseResonanceRadS = getReal(dict, "wt_rad_s", parameters.transverseResonanceRadS);
    return parameters;
}

CdTeLorentzDrudeModelParameters cdteLorentzDrudeParametersFromDict(
    const std::string& model,
    const py::dict& dict) {
    validateParameterKeys(dict, "CdTeLorentzDrude", {"B_T", "eps_inf", "n_cm3", "m_eff", "wt_rad_s", "gamma_rad_s"});
    return lorentzDrudeParametersFromDict(defaultCdteLorentzDrudeModelParameters(model), dict);
}

InSbLorentzDrudeModelParameters insbLorentzDrudeParametersFromDict(
    const std::string& model,
    const py::dict& dict) {
    validateParameterKeys(dict, "InSbLorentzDrude", {"B_T", "eps_inf", "n_cm3", "m_eff", "wt_rad_s", "gamma_rad_s"});
    return lorentzDrudeParametersFromDict(defaultInsbLorentzDrudeModelParameters(model), dict);
}

rcwa::Material tabulatedIndexMaterialFromDict(const std::string& name,
                                              const py::dict& dict) {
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
        const std::string kind = lowercase(getOr(dict, "kind", std::string{"constant"}));
        const std::string name = getOr(dict, "name", defaultName);
        if (kind == "vacuum") {
            return rcwa::Material::vacuum();
        }
        if (kind == "constant") {
            return rcwa::Material::constant(
                name,
                dict[py::str("epsilon")].cast<Complex>(),
                getOr(dict, "mu", Complex{1.0, 0.0}));
        }
        if (kind == "index") {
            return rcwa::Material::fromIndex(name, dict[py::str("n")].cast<Complex>());
        }
        if (kind == "tabulated_index") {
            return tabulatedIndexMaterialFromDict(name, dict);
        }
        if (kind == "tensor") {
            const rcwa::Tensor3 eps = tensorFromArray(dict[py::str("epsilon")]);
            const rcwa::Tensor3 mu = dict.contains("mu")
                ? tensorFromArray(dict[py::str("mu")])
                : rcwa::Tensor3::isotropic({1.0, 0.0});
            return rcwa::Material::anisotropic(name, eps, mu);
        }
        if (kind == "builtin") {
            const std::string model = getOr(dict, "model", std::string{});
            const std::string resolvedModel = resolveBuiltinModel(name, model);
            if (dict.contains("parameters")) {
                return builtinMaterialModelFromObject(
                    name, resolvedModel, dict[py::str("parameters")]);
            }
            if (isGrapheneMaterialModel(model) || isDrudeMaterialModel(model) ||
                isPhononPolaritonMaterialModel(model) ||
                isYigMaterialModel(model) ||
                isWsmMaterialModel(model) || isBlackPhosphorusMaterialModel(model) ||
                isInasMagnetoMaterialModel(model) ||
                isCdteLorentzDrudeMaterialModel(model) ||
                isInsbLorentzDrudeMaterialModel(model) ||
                isGrapheneMaterialModel(resolvedModel) ||
                isDrudeMaterialModel(resolvedModel) ||
                isPhononPolaritonMaterialModel(resolvedModel) ||
                isYigMaterialModel(resolvedModel) ||
                isWsmMaterialModel(resolvedModel) ||
                isBlackPhosphorusMaterialModel(resolvedModel) ||
                isInasMagnetoMaterialModel(resolvedModel) ||
                isCdteLorentzDrudeMaterialModel(resolvedModel) ||
                isInsbLorentzDrudeMaterialModel(resolvedModel)) {
                return builtinMaterialModelFromObject(name, model, dict);
            }
            return builtinMaterialModel(name, resolvedModel);
        }
        throw std::invalid_argument(
            "material kind must be vacuum, constant, index, tabulated_index, "
            "tensor, or builtin");
    }

    if (py::isinstance<py::array>(obj)) {
        return rcwa::Material::anisotropic(defaultName, tensorFromArray(obj));
    }
    return rcwa::Material::constant(defaultName, obj.cast<Complex>());
}

rcwa::Material builtinMaterialModelFromObject(const std::string& name,
                                                  const std::string& model,
                                                  py::handle parameters) {
    const std::string resolvedModel = resolveBuiltinModel(name, model);
    if (parameters.is_none()) {
        return builtinMaterialModel(name, resolvedModel);
    }
    if (py::isinstance<py::dict>(parameters)) {
        const py::dict dict = py::reinterpret_borrow<py::dict>(parameters);
        if (isGrapheneMaterialModel(resolvedModel)) {
            return builtinMaterialModel(
                name, resolvedModel, grapheneParametersFromDict(resolvedModel, dict));
        }
        if (isDrudeMaterialModel(resolvedModel)) {
            if (isInasMagnetoMaterialModel(resolvedModel)) {
                return builtinMaterialModel(
                    name,
                    resolvedModel,
                    inasMagnetoParametersFromDict(resolvedModel, dict));
            }
            return builtinMaterialModel(
                name, resolvedModel, drudeParametersFromDict(resolvedModel, dict));
        }
        if (isInasMagnetoMaterialModel(resolvedModel)) {
            return builtinMaterialModel(
                name,
                resolvedModel,
                inasMagnetoParametersFromDict(resolvedModel, dict));
        }
        if (isPhononPolaritonMaterialModel(resolvedModel)) {
            return builtinMaterialModel(
                name,
                resolvedModel,
                phononPolaritonParametersFromDict(resolvedModel, dict));
        }
        if (isYigMaterialModel(resolvedModel)) {
            return builtinMaterialModel(
                name, resolvedModel, yigParametersFromDict(resolvedModel, dict));
        }
        if (isWsmMaterialModel(resolvedModel)) {
            return builtinMaterialModel(
                name, resolvedModel, wsmParametersFromDict(resolvedModel, dict));
        }
        if (isBlackPhosphorusMaterialModel(resolvedModel)) {
            return builtinMaterialModel(
                name,
                resolvedModel,
                blackPhosphorusParametersFromDict(resolvedModel, dict));
        }
        if (isCdteLorentzDrudeMaterialModel(resolvedModel)) {
            return builtinMaterialModel(
                name,
                resolvedModel,
                cdteLorentzDrudeParametersFromDict(resolvedModel, dict));
        }
        if (isInsbLorentzDrudeMaterialModel(resolvedModel)) {
            return builtinMaterialModel(
                name,
                resolvedModel,
                insbLorentzDrudeParametersFromDict(resolvedModel, dict));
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

} // namespace rcwa_py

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
