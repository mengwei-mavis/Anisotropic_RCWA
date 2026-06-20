#pragma once

#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#include "rcwa/types.hpp"

namespace rcwa {

struct Tensor3 {
    std::array<Complex, 9> v{
        Complex{1.0, 0.0}, Complex{0.0, 0.0}, Complex{0.0, 0.0},
        Complex{0.0, 0.0}, Complex{1.0, 0.0}, Complex{0.0, 0.0},
        Complex{0.0, 0.0}, Complex{0.0, 0.0}, Complex{1.0, 0.0}
    };

    Complex& operator()(std::size_t r, std::size_t c) {
        return v[r * 3 + c];
    }

    const Complex& operator()(std::size_t r, std::size_t c) const {
        return v[r * 3 + c];
    }

    static Tensor3 diagonal(Complex xx, Complex yy, Complex zz) {
        Tensor3 t;
        t(0, 0) = xx; t(0, 1) = {}; t(0, 2) = {};
        t(1, 0) = {}; t(1, 1) = yy; t(1, 2) = {};
        t(2, 0) = {}; t(2, 1) = {}; t(2, 2) = zz;
        return t;
    }

    static Tensor3 isotropic(Complex value) {
        return diagonal(value, value, value);
    }
};

inline bool tensor_is_scalar(const Tensor3& tensor,
                             Complex* value = nullptr,
                             Real tol =
#ifdef RCWA_SINGLE_PRECISION
                                 Real{1e-5}
#else
                                 Real{1e-12}
#endif
) {
    const Complex first = tensor(0, 0);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            const Complex expected = (r == c) ? first : Complex{};
            if (std::abs(tensor(r, c) - expected) > tol) {
                return false;
            }
        }
    }
    if (value != nullptr) {
        *value = first;
    }
    return true;
}

using DispersionFn = std::function<std::pair<Complex, Complex>(Real wavelength_um)>;
using TensorDispersionFn = std::function<std::pair<Tensor3, Tensor3>(Real wavelength_um)>;

class Material {
public:
    Material() = default;

    static Material constant(std::string name,
                             Complex epsilon,
                             Complex mu = {1.0, 0.0});

    static Material from_index(std::string name, Complex n_complex);

    static Material dispersive(std::string name, DispersionFn fn);

    static Material anisotropic(std::string name,
                                Tensor3 epsilon,
                                Tensor3 mu = Tensor3::isotropic({1.0, 0.0}));

    static Material anisotropic_dispersive(std::string name, TensorDispersionFn fn);

    static Material vacuum() { return constant("vacuum", {1.0, 0.0}); }

    static Material air() { return constant("Air", {1.0, 0.0}); }

    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    [[nodiscard]] Complex epsilon(Real wavelength_um = 1.0) const;
    [[nodiscard]] Complex mu(Real wavelength_um = 1.0) const;
    [[nodiscard]] std::pair<Tensor3, Tensor3> tensors(Real wavelength_um = 1.0) const;
    [[nodiscard]] Tensor3 epsilon_tensor(Real wavelength_um = 1.0) const;
    [[nodiscard]] Tensor3 mu_tensor(Real wavelength_um = 1.0) const;
    [[nodiscard]] Complex refractive_index(Real wavelength_um = 1.0) const;
    [[nodiscard]] bool is_dispersive() const noexcept {
        return static_cast<bool>(dispersion_) || static_cast<bool>(tensor_dispersion_);
    }

private:
    struct TensorCache;

    Material(std::string n, Complex e, Complex m);
    Material(std::string n, DispersionFn fn);
    Material(std::string n, Tensor3 e, Tensor3 m);
    Material(std::string n, TensorDispersionFn fn);

    std::string name_{"unnamed"};
    Complex eps_{1.0, 0.0};
    Complex mu_{1.0, 0.0};
    DispersionFn dispersion_{};
    Tensor3 eps_tensor_{Tensor3::isotropic({1.0, 0.0})};
    Tensor3 mu_tensor_{Tensor3::isotropic({1.0, 0.0})};
    TensorDispersionFn tensor_dispersion_{};
    std::shared_ptr<TensorCache> tensor_cache_{};
    bool tensor_material_{false};
};

struct GrapheneModelParameters {
    Real fermi_energy_ev = std::numeric_limits<Real>::quiet_NaN();
    Real temperature_k = 300.0;
    Real relaxation_time_s = 0.5e-12;
    Real thickness_m = 0.34e-9;
};

struct DrudeModelParameters {
    Real eps_inf = 1.0;
    Real plasma_frequency_rad_s = std::numeric_limits<Real>::quiet_NaN();
    Real damping_rate_rad_s = std::numeric_limits<Real>::quiet_NaN();
};

struct WsmModelParameters {
    Real node_separation_m_inv = 2.0e9;
    Real fermi_velocity_m_s = 0.83e5;
    Real cutoff_xi = 3.0;
    Real background_epsilon = 6.2;
    Real temperature_k = 300.0;
    Real degeneracy = 2.0;
    Real relaxation_time_s = 1000.0e-15;
    Real fermi_energy_ev = 0.15;
};

struct InAsMagnetoModelParameters {
    Real magnetic_field_t = 0.0;
    Real eps_inf = 12.37;
    Real carrier_density_cm3 = 7.8e17;
    Real effective_mass_ratio = 0.033;
    Real damping_rate_rad_s = 1.55e11;
};

struct CdTeLorentzDrudeModelParameters {
    Real magnetic_field_t = 0.0;
    Real eps_inf = 7.1;
    Real carrier_density_cm3 = 3.0e17;
    Real effective_mass_ratio = 0.09;
    Real transverse_resonance_rad_s = 2.652e13;
    Real damping_rate_rad_s = 1.24e12;
};

struct InSbLorentzDrudeModelParameters {
    Real magnetic_field_t = 0.0;
    Real eps_inf = 15.68;
    Real carrier_density_cm3 = 5.8e17;
    Real effective_mass_ratio = 0.014;
    Real transverse_resonance_rad_s = 3.376e13;
    Real damping_rate_rad_s = 2.017e12;
};

bool is_graphene_material_model(const std::string& model);
bool is_drude_material_model(const std::string& model);
bool is_wsm_material_model(const std::string& model);
bool is_inas_magneto_material_model(const std::string& model);
bool is_cdte_lorentz_drude_material_model(const std::string& model);
bool is_insb_lorentz_drude_material_model(const std::string& model);

GrapheneModelParameters default_graphene_model_parameters(const std::string& model);
DrudeModelParameters default_drude_model_parameters(const std::string& model);
WsmModelParameters default_wsm_model_parameters(const std::string& model);
InAsMagnetoModelParameters default_inas_magneto_model_parameters(const std::string& model);
CdTeLorentzDrudeModelParameters default_cdte_lorentz_drude_model_parameters(
    const std::string& model);
InSbLorentzDrudeModelParameters default_insb_lorentz_drude_model_parameters(
    const std::string& model);

Material builtin_material_model(const std::string& name, const std::string& model);
Material builtin_material_model(const std::string& name,
                                const std::string& model,
                                const GrapheneModelParameters& parameters);
Material builtin_material_model(const std::string& name,
                                const std::string& model,
                                const DrudeModelParameters& parameters);
Material builtin_material_model(const std::string& name,
                                const std::string& model,
                                const WsmModelParameters& parameters);
Material builtin_material_model(const std::string& name,
                                const std::string& model,
                                const InAsMagnetoModelParameters& parameters);
Material builtin_material_model(const std::string& name,
                                const std::string& model,
                                const CdTeLorentzDrudeModelParameters& parameters);
Material builtin_material_model(const std::string& name,
                                const std::string& model,
                                const InSbLorentzDrudeModelParameters& parameters);

} // namespace rcwa
