#pragma once

#include <array>
#include <cmath>
#include <functional>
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

    static Material pec(std::string name = "PEC") {
        return constant(std::move(name), {-1e10, 0.0});
    }

    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    [[nodiscard]] Complex epsilon(Real wavelength_um = 1.0) const;
    [[nodiscard]] Complex mu(Real wavelength_um = 1.0) const;
    [[nodiscard]] std::pair<Tensor3, Tensor3> tensors(Real wavelength_um = 1.0) const;
    [[nodiscard]] Tensor3 epsilon_tensor(Real wavelength_um = 1.0) const;
    [[nodiscard]] Tensor3 mu_tensor(Real wavelength_um = 1.0) const;
    [[nodiscard]] Complex refractive_index(Real wavelength_um = 1.0) const;
    [[nodiscard]] bool is_anisotropic(Real wavelength_um = 1.0) const;
    [[nodiscard]] bool is_dispersive() const noexcept {
        return static_cast<bool>(dispersion_) || static_cast<bool>(tensor_dispersion_);
    }

    [[nodiscard]] bool is_lossy(Real wavelength_um = 1.0) const {
        const auto [eps, muv] = tensors(wavelength_um);
        for (const auto& x : eps.v) {
            if (std::imag(x) != 0.0) return true;
        }
        for (const auto& x : muv.v) {
            if (std::imag(x) != 0.0) return true;
        }
        return false;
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

} // namespace rcwa
