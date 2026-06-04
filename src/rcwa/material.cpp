#include "rcwa/material.hpp"

#include <cmath>
#include <mutex>
#include <unordered_map>

namespace rcwa {

struct Material::TensorCache {
    mutable std::mutex mutex;
    mutable std::unordered_map<Real, std::pair<Tensor3, Tensor3>> values;
};

Material::Material(std::string n, Complex e, Complex m)
    : name_(std::move(n)), eps_(e), mu_(m) {}

Material::Material(std::string n, DispersionFn fn)
    : name_(std::move(n)),
      dispersion_(std::move(fn)),
      tensor_cache_(std::make_shared<TensorCache>()) {}

Material::Material(std::string n, Tensor3 e, Tensor3 m)
    : name_(std::move(n)), eps_tensor_(e), mu_tensor_(m), tensor_material_(true) {}

Material::Material(std::string n, TensorDispersionFn fn)
    : name_(std::move(n)),
      tensor_dispersion_(std::move(fn)),
      tensor_cache_(std::make_shared<TensorCache>()),
      tensor_material_(true) {}

Material Material::constant(std::string name, Complex epsilon, Complex mu) {
    return Material(std::move(name), epsilon, mu);
}

Material Material::from_index(std::string name, Complex n_complex) {
    return constant(std::move(name), n_complex * n_complex, {1.0, 0.0});
}

Material Material::dispersive(std::string name, DispersionFn fn) {
    return Material(std::move(name), std::move(fn));
}

Material Material::anisotropic(std::string name, Tensor3 epsilon, Tensor3 mu) {
    return Material(std::move(name), epsilon, mu);
}

Material Material::anisotropic_dispersive(std::string name, TensorDispersionFn fn) {
    return Material(std::move(name), std::move(fn));
}

Complex Material::epsilon(Real wavelength_um) const {
    if (tensor_material_) {
        const Tensor3 eps = epsilon_tensor(wavelength_um);
        return (eps(0, 0) + eps(1, 1) + eps(2, 2)) / Complex{3.0, 0.0};
    }
    if (dispersion_) {
        const Tensor3 eps = tensors(wavelength_um).first;
        return (eps(0, 0) + eps(1, 1) + eps(2, 2)) / Complex{3.0, 0.0};
    }
    return eps_;
}

Complex Material::mu(Real wavelength_um) const {
    if (tensor_material_) {
        const Tensor3 muv = mu_tensor(wavelength_um);
        return (muv(0, 0) + muv(1, 1) + muv(2, 2)) / Complex{3.0, 0.0};
    }
    if (dispersion_) {
        const Tensor3 muv = tensors(wavelength_um).second;
        return (muv(0, 0) + muv(1, 1) + muv(2, 2)) / Complex{3.0, 0.0};
    }
    return mu_;
}

std::pair<Tensor3, Tensor3> Material::tensors(Real wavelength_um) const {
    if (tensor_dispersion_) {
        {
            std::lock_guard<std::mutex> lock(tensor_cache_->mutex);
            const auto found = tensor_cache_->values.find(wavelength_um);
            if (found != tensor_cache_->values.end()) {
                return found->second;
            }
        }
        const auto tensors = tensor_dispersion_(wavelength_um);
        {
            std::lock_guard<std::mutex> lock(tensor_cache_->mutex);
            const auto [it, inserted] = tensor_cache_->values.emplace(wavelength_um, tensors);
            (void)inserted;
            return it->second;
        }
    }
    if (tensor_material_) {
        return {eps_tensor_, mu_tensor_};
    }
    if (dispersion_) {
        {
            std::lock_guard<std::mutex> lock(tensor_cache_->mutex);
            const auto found = tensor_cache_->values.find(wavelength_um);
            if (found != tensor_cache_->values.end()) {
                return found->second;
            }
        }
        const auto dispersion_values = dispersion_(wavelength_um);
        const auto tensors = std::make_pair(
            Tensor3::isotropic(dispersion_values.first),
            Tensor3::isotropic(dispersion_values.second));
        {
            std::lock_guard<std::mutex> lock(tensor_cache_->mutex);
            const auto [it, inserted] = tensor_cache_->values.emplace(wavelength_um, tensors);
            (void)inserted;
            return it->second;
        }
    }
    return {Tensor3::isotropic(eps_), Tensor3::isotropic(mu_)};
}

Tensor3 Material::epsilon_tensor(Real wavelength_um) const {
    if (tensor_dispersion_ || dispersion_) {
        return tensors(wavelength_um).first;
    }
    if (tensor_material_) {
        return eps_tensor_;
    }
    return Tensor3::isotropic(epsilon(wavelength_um));
}

Tensor3 Material::mu_tensor(Real wavelength_um) const {
    if (tensor_dispersion_ || dispersion_) {
        return tensors(wavelength_um).second;
    }
    if (tensor_material_) {
        return mu_tensor_;
    }
    return Tensor3::isotropic(mu(wavelength_um));
}

Complex Material::refractive_index(Real wavelength_um) const {
    const auto [eps, muv] = tensors(wavelength_um);
    const Complex eps_scalar = (eps(0, 0) + eps(1, 1) + eps(2, 2)) / Complex{3.0, 0.0};
    const Complex mu_scalar = (muv(0, 0) + muv(1, 1) + muv(2, 2)) / Complex{3.0, 0.0};
    return std::sqrt(eps_scalar * mu_scalar);
}

bool Material::is_anisotropic(Real wavelength_um) const {
    const auto [eps, muv] = tensors(wavelength_um);
    return !tensor_is_scalar(eps) || !tensor_is_scalar(muv);
}

} // namespace rcwa
