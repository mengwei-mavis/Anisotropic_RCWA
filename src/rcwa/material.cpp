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
    : mName(std::move(n)), mEps(e), mMu(m) {}

Material::Material(std::string n, DispersionFn fn)
    : mName(std::move(n)),
      mDispersion(std::move(fn)),
      mTensorCache(std::make_shared<TensorCache>()) {}

Material::Material(std::string n, Tensor3 e, Tensor3 m)
    : mName(std::move(n)), mEpsTensor(e), mMuTensor(m), mTensorMaterial(true) {}

Material::Material(std::string n, TensorDispersionFn fn)
    : mName(std::move(n)),
      mTensorDispersion(std::move(fn)),
      mTensorCache(std::make_shared<TensorCache>()),
      mTensorMaterial(true) {}

Material Material::constant(std::string name, Complex epsilon, Complex mu) {
    return Material(std::move(name), epsilon, mu);
}

Material Material::fromIndex(std::string name, Complex nComplex) {
    return constant(std::move(name), nComplex * nComplex, {1.0, 0.0});
}

Material Material::dispersive(std::string name, DispersionFn fn) {
    return Material(std::move(name), std::move(fn));
}

Material Material::anisotropic(std::string name, Tensor3 epsilon, Tensor3 mu) {
    return Material(std::move(name), epsilon, mu);
}

Material Material::anisotropicDispersive(std::string name, TensorDispersionFn fn) {
    return Material(std::move(name), std::move(fn));
}

Complex Material::epsilon(Real wavelengthUm) const {
    if (mTensorMaterial) {
        const Tensor3 eps = epsilonTensor(wavelengthUm);
        return (eps(0, 0) + eps(1, 1) + eps(2, 2)) / Complex{3.0, 0.0};
    }
    if (mDispersion) {
        const Tensor3 eps = tensors(wavelengthUm).first;
        return (eps(0, 0) + eps(1, 1) + eps(2, 2)) / Complex{3.0, 0.0};
    }
    return mEps;
}

Complex Material::mu(Real wavelengthUm) const {
    if (mTensorMaterial) {
        const Tensor3 muv = muTensor(wavelengthUm);
        return (muv(0, 0) + muv(1, 1) + muv(2, 2)) / Complex{3.0, 0.0};
    }
    if (mDispersion) {
        const Tensor3 muv = tensors(wavelengthUm).second;
        return (muv(0, 0) + muv(1, 1) + muv(2, 2)) / Complex{3.0, 0.0};
    }
    return mMu;
}

std::pair<Tensor3, Tensor3> Material::tensors(Real wavelengthUm) const {
    if (mTensorDispersion) {
        {
            std::lock_guard<std::mutex> lock(mTensorCache->mutex);
            const auto found = mTensorCache->values.find(wavelengthUm);
            if (found != mTensorCache->values.end()) {
                return found->second;
            }
        }
        const auto tensors = mTensorDispersion(wavelengthUm);
        {
            std::lock_guard<std::mutex> lock(mTensorCache->mutex);
            const auto [it, inserted] = mTensorCache->values.emplace(wavelengthUm, tensors);
            (void)inserted;
            return it->second;
        }
    }
    if (mTensorMaterial) {
        return {mEpsTensor, mMuTensor};
    }
    if (mDispersion) {
        {
            std::lock_guard<std::mutex> lock(mTensorCache->mutex);
            const auto found = mTensorCache->values.find(wavelengthUm);
            if (found != mTensorCache->values.end()) {
                return found->second;
            }
        }
        const auto dispersionValues = mDispersion(wavelengthUm);
        const auto tensors = std::make_pair(
            Tensor3::isotropic(dispersionValues.first),
            Tensor3::isotropic(dispersionValues.second));
        {
            std::lock_guard<std::mutex> lock(mTensorCache->mutex);
            const auto [it, inserted] = mTensorCache->values.emplace(wavelengthUm, tensors);
            (void)inserted;
            return it->second;
        }
    }
    return {Tensor3::isotropic(mEps), Tensor3::isotropic(mMu)};
}

Tensor3 Material::epsilonTensor(Real wavelengthUm) const {
    if (mTensorDispersion || mDispersion) {
        return tensors(wavelengthUm).first;
    }
    if (mTensorMaterial) {
        return mEpsTensor;
    }
    return Tensor3::isotropic(epsilon(wavelengthUm));
}

Tensor3 Material::muTensor(Real wavelengthUm) const {
    if (mTensorDispersion || mDispersion) {
        return tensors(wavelengthUm).second;
    }
    if (mTensorMaterial) {
        return mMuTensor;
    }
    return Tensor3::isotropic(mu(wavelengthUm));
}

Complex Material::refractiveIndex(Real wavelengthUm) const {
    const auto [eps, muv] = tensors(wavelengthUm);
    const Complex epsScalar = (eps(0, 0) + eps(1, 1) + eps(2, 2)) / Complex{3.0, 0.0};
    const Complex muScalar = (muv(0, 0) + muv(1, 1) + muv(2, 2)) / Complex{3.0, 0.0};
    return std::sqrt(epsScalar * muScalar);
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
    BlackPhosphorusDrude,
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

MaterialModelKind materialModelKindFromKey(const std::string& key) {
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
    if (key == "bp" || key == "black_phosphorus" || key == "black-phosphorus" ||
        key == "blackphosphorus" || key == "black_phosphorus_drude" ||
        key == "black-phosphorus-drude" || key == "blackphosphorusdrude" ||
        key == "phosphorene" || key == "phosphorene_drude") {
        return MaterialModelKind::BlackPhosphorusDrude;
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

MaterialModelKind materialModelKind(const std::string& model) {
    return materialModelKindFromKey(lowercase(model));
}

Real angularFrequencyFromWavelengthUm(Real wavelengthUm) {
    return Real{2.0} * rcwa::pi * Real{299792458.0} / (wavelengthUm * Real{1e-6});
}

Complex fermiDirac(Complex energyJoule, Real efJoule, Real temperatureK) {
    const Real kB = Real{1.380649e-23};
    return Complex{1.0, 0.0} /
        (std::exp((energyJoule - Complex{efJoule, 0.0}) / (kB * temperatureK)) +
         Complex{1.0, 0.0});
}

rcwa::Tensor3 wsmEpsilonTensor(Real wavelengthUm, WsmModelParameters parameters) {
    const Real eps0 = Real{8.8541878128e-12};
    const Real hbar = Real{1.054571817e-34};
    const Real electronCharge = Real{1.602176634e-19};
    const Real kB = Real{1.380649e-23};
    const Real b = parameters.nodeSeparationMInv;
    const Real vF = parameters.fermiVelocityMS;
    const Real xiC = parameters.cutoffXi;
    const Real epsB = parameters.backgroundEpsilon;
    const Real temperature = parameters.temperatureK;
    const Real g = parameters.degeneracy;
    const Real tau = parameters.relaxationTimeS;
    const Real ef = parameters.fermiEnergyEv * electronCharge;
    const Real omega = angularFrequencyFromWavelengthUm(wavelengthUm);
    const Real rs =
        electronCharge * electronCharge / (Real{4.0} * rcwa::pi * eps0 * hbar * vF);

    const Complex omegaBar =
        hbar * (Complex{omega, 0.0} + Complex{0.0, 1.0 / tau}) / ef;
    const Complex g1 =
        fermiDirac(-ef * omegaBar / Real{2.0}, ef, temperature) -
        fermiDirac(ef * omegaBar / Real{2.0}, ef, temperature);
    const Complex f1 =
        eps0 * rs * g * ef / (Real{6.0} * hbar) * omegaBar * g1;
    const Complex f2 =
        Complex{0.0, 1.0} * eps0 * rs * g * ef / (Real{6.0} * rcwa::pi * hbar);
    const Complex f3 =
        (Real{1.0} + (rcwa::pi * rcwa::pi / Real{3.0}) *
                        std::pow(kB * temperature / ef, Real{2.0})) *
        Real{4.0} / omegaBar;

    constexpr int xiCount = 1500;
    const Real dx = xiC / static_cast<Real>(xiCount - 1);
    Complex integral{};
    for (int i = 0; i < xiCount; ++i) {
        const Real xi = dx * static_cast<Real>(i);
        const Complex g2 =
            fermiDirac(Complex{-ef * xi, 0.0}, ef, temperature) -
            fermiDirac(Complex{ef * xi, 0.0}, ef, temperature);
        const Complex integrand =
            ((g2 - g1) / (omegaBar * omegaBar - Real{4.0} * xi * xi)) * xi;
        const Real weight = (i == 0 || i == xiCount - 1) ? Real{0.5} : Real{1.0};
        integral += weight * integrand;
    }
    const Complex f4 = Real{8.0} * omegaBar * dx * integral;
    const Complex sigma = f1 + f2 * (f3 + f4);
    const Complex epsD = epsB + Complex{0.0, 1.0} * sigma / (omega * eps0);
    const Real epsA =
        b * electronCharge * electronCharge /
        (Real{2.0} * rcwa::pi * rcwa::pi * hbar * eps0 * omega);

    auto eps = rcwa::Tensor3::isotropic(epsD);
    eps(0, 2) = Complex{0.0, epsA};
    eps(2, 0) = Complex{0.0, -epsA};
    return eps;
}

Complex drudeEpsilon(Real wavelengthUm, DrudeModelParameters parameters) {
    const Real omega = angularFrequencyFromWavelengthUm(wavelengthUm);
    return parameters.epsInf -
        (parameters.plasmaFrequencyRadS * parameters.plasmaFrequencyRadS) /
            Complex{
                omega * omega,
                parameters.dampingRateRadS * omega,
            };
}

Complex blackPhosphorusSurfaceConductivity(Real wavelengthUm,
                                              BlackPhosphorusModelParameters parameters,
                                              Real effectiveMassKg) {
    const Real hbar = Real{1.054571817e-34};
    const Real electronCharge = Real{1.602176634e-19};
    const Real carrierDensityM2 = parameters.carrierDensityCm2 * Real{1.0e4};
    const Real scatteringRateJoule = parameters.scatteringRateEv * electronCharge;
    const Real omega = angularFrequencyFromWavelengthUm(wavelengthUm);
    const Real drudeWeight =
        rcwa::pi * carrierDensityM2 * electronCharge * electronCharge /
        effectiveMassKg;
    return Complex{0.0, 1.0} * hbar * drudeWeight /
        (rcwa::pi * Complex{hbar * omega, scatteringRateJoule});
}

rcwa::Tensor3 blackPhosphorusEpsilonTensor(
    Real wavelengthUm,
    BlackPhosphorusModelParameters parameters) {
    const Real eps0 = Real{8.8541878128e-12};
    const Real hbar = Real{1.054571817e-34};
    const Real electronCharge = Real{1.602176634e-19};
    const Real electronMass = Real{9.1093837015e-31};
    const Real delta = parameters.bandgapEv * electronCharge;
    const Real gamma = Real{4.0} * parameters.latticeConstantM / rcwa::pi * electronCharge;
    const Real etaC = hbar * hbar / electronMass;
    const Real nuC = hbar * hbar / (Real{1.4} * electronMass);
    const Real massX = hbar * hbar /
        (Real{2.0} * gamma * gamma / delta + etaC);
    const Real massY = hbar * hbar / (Real{2.0} * nuC);
    const Real omega = angularFrequencyFromWavelengthUm(wavelengthUm);
    const Complex sigmaX =
        blackPhosphorusSurfaceConductivity(wavelengthUm, parameters, massX);
    const Complex sigmaY =
        blackPhosphorusSurfaceConductivity(wavelengthUm, parameters, massY);
    const Complex epsX =
        Complex{1.0, 0.0} +
        Complex{0.0, 1.0} * sigmaX / (eps0 * omega * parameters.thicknessM);
    const Complex epsY =
        Complex{1.0, 0.0} +
        Complex{0.0, 1.0} * sigmaY / (eps0 * omega * parameters.thicknessM);
    return rcwa::Tensor3::diagonal(epsX, epsY, Complex{1.0, 0.0});
}

void validateWsmParameters(const WsmModelParameters& parameters) {
    if (!std::isfinite(parameters.nodeSeparationMInv)) {
        throw std::invalid_argument("WSM node_separation_m_inv must be finite");
    }
    if (!(parameters.fermiVelocityMS > Real{0.0}) ||
        !std::isfinite(parameters.fermiVelocityMS)) {
        throw std::invalid_argument("WSM fermi_velocity_m_s must be positive and finite");
    }
    if (!(parameters.cutoffXi > Real{0.0}) || !std::isfinite(parameters.cutoffXi)) {
        throw std::invalid_argument("WSM cutoff_xi must be positive and finite");
    }
    if (!std::isfinite(parameters.backgroundEpsilon)) {
        throw std::invalid_argument("WSM background_epsilon must be finite");
    }
    if (!(parameters.temperatureK > Real{0.0}) || !std::isfinite(parameters.temperatureK)) {
        throw std::invalid_argument("WSM temperature_k must be positive and finite");
    }
    if (!(parameters.degeneracy > Real{0.0}) || !std::isfinite(parameters.degeneracy)) {
        throw std::invalid_argument("WSM degeneracy must be positive and finite");
    }
    if (!(parameters.relaxationTimeS > Real{0.0}) ||
        !std::isfinite(parameters.relaxationTimeS)) {
        throw std::invalid_argument("WSM relaxation_time_s must be positive and finite");
    }
    if (!(parameters.fermiEnergyEv > Real{0.0}) ||
        !std::isfinite(parameters.fermiEnergyEv)) {
        throw std::invalid_argument("WSM fermi_energy_ev must be positive and finite");
    }
}

void requireFiniteParameter(Real value, const char* model, const char* field) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(
            std::string(model) + " " + field + " must be finite");
    }
}

void requirePositiveFiniteParameter(Real value, const char* model, const char* field) {
    if (!(value > Real{0.0}) || !std::isfinite(value)) {
        throw std::invalid_argument(
            std::string(model) + " " + field + " must be positive and finite");
    }
}

void validateBlackPhosphorusParameters(
    const BlackPhosphorusModelParameters& parameters) {
    requirePositiveFiniteParameter(
        parameters.carrierDensityCm2,
        "BlackPhosphorusDrude",
        "carrier_density_cm2");
    requirePositiveFiniteParameter(
        parameters.scatteringRateEv,
        "BlackPhosphorusDrude",
        "scattering_rate_ev");
    requirePositiveFiniteParameter(
        parameters.thicknessM,
        "BlackPhosphorusDrude",
        "thickness_m");
    requirePositiveFiniteParameter(
        parameters.bandgapEv,
        "BlackPhosphorusDrude",
        "bandgap_ev");
    requirePositiveFiniteParameter(
        parameters.latticeConstantM,
        "BlackPhosphorusDrude",
        "lattice_constant_m");
}

template <typename Parameters>
void validateCarrierMagnetoParameters(const Parameters& parameters, const char* model) {
    requireFiniteParameter(parameters.magneticFieldT, model, "magnetic_field_t");
    requireFiniteParameter(parameters.epsInf, model, "eps_inf");
    requirePositiveFiniteParameter(
        parameters.carrierDensityCm3,
        model,
        "carrier_density_cm3");
    requirePositiveFiniteParameter(
        parameters.effectiveMassRatio,
        model,
        "effective_mass_ratio");
    requirePositiveFiniteParameter(
        parameters.dampingRateRadS,
        model,
        "damping_rate_rad_s");
}

void validateInasParameters(const InAsMagnetoModelParameters& parameters) {
    validateCarrierMagnetoParameters(parameters, "InAsMagneto");
}

template <typename Parameters>
void validateLorentzDrudeParameters(const Parameters& parameters, const char* model) {
    validateCarrierMagnetoParameters(parameters, model);
    requirePositiveFiniteParameter(
        parameters.transverseResonanceRadS,
        model,
        "transverse_resonance_rad_s");
}

void validateCdteLorentzDrudeParameters(
    const CdTeLorentzDrudeModelParameters& parameters) {
    validateLorentzDrudeParameters(parameters, "CdTeLorentzDrude");
}

void validateInsbLorentzDrudeParameters(
    const InSbLorentzDrudeModelParameters& parameters) {
    validateLorentzDrudeParameters(parameters, "InSbLorentzDrude");
}

void validateGrapheneParameters(const GrapheneModelParameters& parameters) {
    if (!(parameters.temperatureK > Real{0.0}) || !std::isfinite(parameters.temperatureK)) {
        throw std::invalid_argument("graphene temperature_k must be positive and finite");
    }
    if (!(parameters.relaxationTimeS > Real{0.0}) ||
        !std::isfinite(parameters.relaxationTimeS)) {
        throw std::invalid_argument("graphene relaxation_time_s must be positive and finite");
    }
    if (!(parameters.thicknessM > Real{0.0}) || !std::isfinite(parameters.thicknessM)) {
        throw std::invalid_argument("graphene thickness_m must be positive and finite");
    }
}

Complex grapheneKuboEpsilon(Real wavelengthUm, GrapheneModelParameters parameters) {
    validateGrapheneParameters(parameters);
    const Real eps0 = Real{8.8541878128e-12};
    const Real hbar = Real{1.054571817e-34};
    const Real electronCharge = Real{1.602176634e-19};
    const Real kB = Real{1.380649e-23};
    const Real omega = angularFrequencyFromWavelengthUm(wavelengthUm);
    const Real efEv = std::isfinite(parameters.fermiEnergyEv)
        ? parameters.fermiEnergyEv
        : Real{1.0};
    const Real muC = efEv * electronCharge;
    const Complex omegaTilde = Complex{omega, Real{1.0} / parameters.relaxationTimeS};

    const Complex photonEnergy = hbar * omegaTilde;
    Complex interbandLog =
        std::log((Real{2.0} * std::abs(muC) - photonEnergy) /
                 (Real{2.0} * std::abs(muC) + photonEnergy));
    // Select the branch continuous with Ef>0 at the logarithm branch cut.
    if (std::imag(interbandLog) > Real{0.0}) {
        interbandLog -= Complex{0.0, Real{2.0} * rcwa::pi};
    }
    Complex sigma =
        Complex{0.0, 1.0} * electronCharge * electronCharge /
        (Real{4.0} * rcwa::pi * hbar) * interbandLog;

    const Real thermalEnergy = kB * parameters.temperatureK;
    const Real occupationFactor =
        muC / thermalEnergy + Real{2.0} * std::log1p(std::exp(-muC / thermalEnergy));
    sigma +=
        Complex{0.0, 1.0} * electronCharge * electronCharge * thermalEnergy /
        (rcwa::pi * hbar * hbar * omegaTilde) * occupationFactor;

    return Complex{1.0, 0.0} +
        Complex{0.0, 1.0} * sigma / (eps0 * omega * parameters.thicknessM);
}

rcwa::Tensor3 inasEpsilonTensor(Real wavelengthUm,
                                  InAsMagnetoModelParameters parameters) {
    const Real electronCharge = Real{1.602176634e-19};
    const Real electronMass = Real{9.1093837015e-31};
    const Real effectiveMass = parameters.effectiveMassRatio * electronMass;
    const Real eps0 = Real{8.8541878128e-12};
    const Real densityM3 = parameters.carrierDensityCm3 * Real{1.0e6};
    const Real omega = angularFrequencyFromWavelengthUm(wavelengthUm);
    const Real omegaP = std::sqrt(densityM3 * electronCharge * electronCharge /
                                   (eps0 * effectiveMass));
    const Real omegaC = electronCharge * parameters.magneticFieldT / effectiveMass;
    const Complex omegaTilde = Complex{omega, parameters.dampingRateRadS};
    const Complex denominator =
        omega * (omegaTilde * omegaTilde - omegaC * omegaC);
    const Complex epsXx =
        parameters.epsInf - omegaP * omegaP * omegaTilde / denominator;
    const Complex epsParallel =
        parameters.epsInf - omegaP * omegaP / (omega * omegaTilde);
    const Complex offdiag =
        Complex{0.0, 1.0} * omegaP * omegaP * omegaC / denominator;

    auto eps = rcwa::Tensor3::isotropic(epsXx);
    eps(1, 1) = epsParallel;
    eps(0, 2) = -offdiag;
    eps(2, 0) = offdiag;
    return eps;
}

template <typename Parameters>
rcwa::Tensor3 lorentzDrudeEpsilonTensor(Real wavelengthUm, Parameters parameters) {
    const Real electronCharge = Real{1.602176634e-19};
    const Real electronMass = Real{9.1093837015e-31};
    const Real effectiveMass = parameters.effectiveMassRatio * electronMass;
    const Real eps0 = Real{8.8541878128e-12};
    const Real densityM3 = parameters.carrierDensityCm3 * Real{1.0e6};
    const Real omega = angularFrequencyFromWavelengthUm(wavelengthUm);
    const Real gamma = parameters.dampingRateRadS;
    const Real omegaT = parameters.transverseResonanceRadS;
    const Real omegaP = std::sqrt(densityM3 * electronCharge * electronCharge /
                                   (eps0 * effectiveMass));
    const Real omegaC = electronCharge * parameters.magneticFieldT / effectiveMass;
    const Complex omegaTilde = Complex{omega, gamma};
    const Complex tensorDenominator =
        omega * (omegaTilde * omegaTilde - omegaC * omegaC) -
        omegaT * omegaT * omegaTilde;
    const Complex epsXx =
        parameters.epsInf *
        (Complex{1.0, 0.0} - omegaP * omegaP * omegaTilde / tensorDenominator);
    const Complex offdiag =
        Complex{0.0, 1.0} * omegaP * omegaP * omegaC / tensorDenominator;
    const Complex epsZz =
        parameters.epsInf *
        (Complex{1.0, 0.0} +
         omegaP * omegaP /
             Complex{omegaT * omegaT - omega * omega, -gamma * omega});

    auto eps = rcwa::Tensor3::isotropic(epsXx);
    eps(1, 1) = epsZz;
    eps(0, 2) = offdiag;
    eps(2, 0) = -offdiag;
    return eps;
}

rcwa::Tensor3 cdteLorentzDrudeEpsilonTensor(
    Real wavelengthUm,
    CdTeLorentzDrudeModelParameters parameters) {
    return lorentzDrudeEpsilonTensor(wavelengthUm, parameters);
}

rcwa::Tensor3 insbLorentzDrudeEpsilonTensor(
    Real wavelengthUm,
    InSbLorentzDrudeModelParameters parameters) {
    return lorentzDrudeEpsilonTensor(wavelengthUm, parameters);
}

} // namespace

bool isGrapheneMaterialModel(const std::string& model) {
    return materialModelKind(model) == MaterialModelKind::GrapheneKubo;
}

bool isDrudeMaterialModel(const std::string& model) {
    return materialModelKind(model) == MaterialModelKind::Drude;
}

bool isWsmMaterialModel(const std::string& model) {
    return materialModelKind(model) == MaterialModelKind::Wsm;
}

bool isBlackPhosphorusMaterialModel(const std::string& model) {
    return materialModelKind(model) == MaterialModelKind::BlackPhosphorusDrude;
}

bool isInasMagnetoMaterialModel(const std::string& model) {
    return materialModelKind(model) == MaterialModelKind::InAsMagneto;
}

bool isCdteLorentzDrudeMaterialModel(const std::string& model) {
    return materialModelKind(model) == MaterialModelKind::CdTeLorentzDrude;
}

bool isInsbLorentzDrudeMaterialModel(const std::string& model) {
    return materialModelKind(model) == MaterialModelKind::InSbLorentzDrude;
}

GrapheneModelParameters defaultGrapheneModelParameters(const std::string& model) {
    (void)model;
    return {};
}

DrudeModelParameters defaultDrudeModelParameters(const std::string& model) {
    (void)model;
    return {};
}

WsmModelParameters defaultWsmModelParameters(const std::string&) {
    return {};
}

BlackPhosphorusModelParameters defaultBlackPhosphorusModelParameters(
    const std::string&) {
    return {};
}

InAsMagnetoModelParameters defaultInasMagnetoModelParameters(const std::string&) {
    return {};
}

CdTeLorentzDrudeModelParameters defaultCdteLorentzDrudeModelParameters(
    const std::string&) {
    return {};
}

InSbLorentzDrudeModelParameters defaultInsbLorentzDrudeModelParameters(
    const std::string&) {
    return {};
}

rcwa::Material builtinMaterialModel(const std::string& name, const std::string& model) {
    switch (materialModelKind(model)) {
    case MaterialModelKind::Air:
        return rcwa::Material::constant(name, Complex{1.0, 0.0});
    case MaterialModelKind::Silicon:
        return rcwa::Material::fromIndex(name, Complex{3.48, 0.0});
    case MaterialModelKind::Germanium:
        return rcwa::Material::fromIndex(name, Complex{4.0, 0.0});
    case MaterialModelKind::GrapheneKubo:
        return builtinMaterialModel(name, model, defaultGrapheneModelParameters(model));
    case MaterialModelKind::Drude:
        return builtinMaterialModel(name, model, defaultDrudeModelParameters(model));
    case MaterialModelKind::Wsm:
        return builtinMaterialModel(name, model, defaultWsmModelParameters(model));
    case MaterialModelKind::BlackPhosphorusDrude:
        return builtinMaterialModel(
            name,
            model,
            defaultBlackPhosphorusModelParameters(model));
    case MaterialModelKind::InAsMagneto:
        return builtinMaterialModel(name, model, defaultInasMagnetoModelParameters(model));
    case MaterialModelKind::CdTeLorentzDrude:
        return builtinMaterialModel(
            name,
            model,
            defaultCdteLorentzDrudeModelParameters(model));
    case MaterialModelKind::InSbLorentzDrude:
        return builtinMaterialModel(
            name,
            model,
            defaultInsbLorentzDrudeModelParameters(model));
    case MaterialModelKind::Unknown:
        break;
    }
    throw std::invalid_argument(
        "built-in material model must be Air, Si, Ge, WSM, BP, Drude, GrapheneKubo, "
        "InAsMagneto, CdTeLorentzDrude, or InSbLorentzDrude");
}

rcwa::Material builtinMaterialModel(const std::string& name,
                                      const std::string& model,
                                      const GrapheneModelParameters& parameters) {
    if (isGrapheneMaterialModel(model)) {
        return rcwa::Material::dispersive(
            name,
            [parameters](Real wavelengthUm) {
                return std::make_pair(
                    grapheneKuboEpsilon(wavelengthUm, parameters),
                    Complex{1.0, 0.0});
            });
    }
    throw std::invalid_argument(
        "Graphene parameters can only be used with the GrapheneKubo material model");
}

rcwa::Material builtinMaterialModel(const std::string& name,
                                      const std::string& model,
                                      const DrudeModelParameters& parameters) {
    if (!isDrudeMaterialModel(model)) {
        throw std::invalid_argument("Drude parameters can only be used with Drude models");
    }
    if (!(parameters.plasmaFrequencyRadS > Real{0.0}) ||
        !std::isfinite(parameters.plasmaFrequencyRadS)) {
        throw std::invalid_argument("Drude plasma_frequency_rad_s must be positive and finite");
    }
    if (!(parameters.dampingRateRadS > Real{0.0}) ||
        !std::isfinite(parameters.dampingRateRadS)) {
        throw std::invalid_argument("Drude damping_rate_rad_s must be positive and finite");
    }
    return rcwa::Material::dispersive(
        name,
        [parameters](Real wavelengthUm) {
            return std::make_pair(
                drudeEpsilon(wavelengthUm, parameters),
                Complex{1.0, 0.0});
        });
}

rcwa::Material builtinMaterialModel(const std::string& name,
                                      const std::string& model,
                                      const WsmModelParameters& parameters) {
    if (!isWsmMaterialModel(model)) {
        throw std::invalid_argument("WSM parameters can only be used with WSM models");
    }
    validateWsmParameters(parameters);
    return rcwa::Material::anisotropicDispersive(
        name,
        [parameters](Real wavelengthUm) {
            return std::make_pair(
                wsmEpsilonTensor(wavelengthUm, parameters),
                rcwa::Tensor3::isotropic(Complex{1.0, 0.0}));
        });
}

rcwa::Material builtinMaterialModel(
    const std::string& name,
    const std::string& model,
    const BlackPhosphorusModelParameters& parameters) {
    if (!isBlackPhosphorusMaterialModel(model)) {
        throw std::invalid_argument(
            "BlackPhosphorus parameters can only be used with BP models");
    }
    validateBlackPhosphorusParameters(parameters);
    return rcwa::Material::anisotropicDispersive(
        name,
        [parameters](Real wavelengthUm) {
            return std::make_pair(
                blackPhosphorusEpsilonTensor(wavelengthUm, parameters),
                rcwa::Tensor3::isotropic(Complex{1.0, 0.0}));
        });
}

rcwa::Material builtinMaterialModel(const std::string& name,
                                      const std::string& model,
                                      const InAsMagnetoModelParameters& parameters) {
    if (!isInasMagnetoMaterialModel(model)) {
        throw std::invalid_argument(
            "InAsMagneto parameters can only be used with InAsMagneto models");
    }
    validateInasParameters(parameters);
    return rcwa::Material::anisotropicDispersive(
        name,
        [parameters](Real wavelengthUm) {
            return std::make_pair(
                inasEpsilonTensor(wavelengthUm, parameters),
                rcwa::Tensor3::isotropic(Complex{1.0, 0.0}));
        });
}

rcwa::Material builtinMaterialModel(
    const std::string& name,
    const std::string& model,
    const CdTeLorentzDrudeModelParameters& parameters) {
    if (!isCdteLorentzDrudeMaterialModel(model)) {
        throw std::invalid_argument(
            "CdTeLorentzDrude parameters can only be used with CdTeLorentzDrude models");
    }
    validateCdteLorentzDrudeParameters(parameters);
    return rcwa::Material::anisotropicDispersive(
        name,
        [parameters](Real wavelengthUm) {
            return std::make_pair(
                cdteLorentzDrudeEpsilonTensor(wavelengthUm, parameters),
                rcwa::Tensor3::isotropic(Complex{1.0, 0.0}));
        });
}

rcwa::Material builtinMaterialModel(
    const std::string& name,
    const std::string& model,
    const InSbLorentzDrudeModelParameters& parameters) {
    if (!isInsbLorentzDrudeMaterialModel(model)) {
        throw std::invalid_argument(
            "InSbLorentzDrude parameters can only be used with InSbLorentzDrude models");
    }
    validateInsbLorentzDrudeParameters(parameters);
    return rcwa::Material::anisotropicDispersive(
        name,
        [parameters](Real wavelengthUm) {
            return std::make_pair(
                insbLorentzDrudeEpsilonTensor(wavelengthUm, parameters),
                rcwa::Tensor3::isotropic(Complex{1.0, 0.0}));
        });
}

} // namespace rcwa
