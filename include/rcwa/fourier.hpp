#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "rcwa/material.hpp"
#include "rcwa/matrix.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

struct HarmonicBasis {
    std::vector<HarmonicIndex> orders;
    int order_x{0};
    int order_y{0};
    LatticeTruncation truncation{LatticeTruncation::Circular};

    [[nodiscard]] std::size_t size() const noexcept { return orders.size(); }
    [[nodiscard]] bool is_1d_x() const noexcept;
    [[nodiscard]] int center_index() const;
};

bool fourier_uses_fftw();

std::vector<Complex> fourier_coeffs_uniform(Complex value, int harmonic_count);

std::vector<Complex> fourier_coeffs_binary_grating(
    Real fill_factor,
    Complex ridge_value,
    Complex groove_value,
    int harmonic_count,
    Real center_offset_fraction = 0.0
);

std::vector<Complex> fourier_coeffs_from_samples(
    const std::vector<Complex>& samples,
    int harmonic_count
);

std::vector<HarmonicIndex> harmonic_indices_2d(int Nx, int Ny);

HarmonicBasis make_harmonic_basis_count(
    int harmonic_count,
    LatticeTruncation truncation = LatticeTruncation::Circular
);
HarmonicBasis make_harmonic_basis_orders(
    int order_x,
    int order_y,
    LatticeTruncation truncation = LatticeTruncation::Circular
);

std::vector<Complex> fourier_coeffs_from_samples_2d(
    const std::vector<Complex>& samples,
    int sample_count_x,
    int sample_count_y,
    int Nx,
    int Ny
);

Matrix toeplitz_conv_matrix(const std::vector<Complex>& coeffs);
Matrix toeplitz_conv_matrix(const std::vector<Complex>& coeffs, int retained_harmonic_count);
Matrix conv_matrix_2d(const std::vector<Complex>& coeffs, int Nx, int Ny);
Matrix conv_matrix_2d(
    const std::vector<Complex>& coeffs,
    int coeff_count_x,
    int coeff_count_y,
    int retained_count_x,
    int retained_count_y
);
Matrix conv_matrix_2d(
    const std::vector<Complex>& coeffs,
    int coeff_count_x,
    int coeff_count_y,
    const HarmonicBasis& basis
);

struct TensorFourierMatrices {
    std::array<std::array<Matrix, 3>, 3> eps{};
    std::array<std::array<Matrix, 3>, 3> mu{};

    // Fourier-factorized material blocks used by the modal layer solver.
    // For lamellar 1D gratings this contains the Li inverse-rule Q tensor,
    // including when an x-only grating is lifted into a 2D harmonic grid.
    // Scalar and tensor layers use an adaptive factorization route: uniform
    // media use uniform blocks, x/y-lamellar gratings use the matching
    // normal-direction Li inverse-rule tensor, and sampled genuinely 2D
    // scalar patterns use a Pol/NVF tangent-vector Fourier factorization.
    // Genuinely 2D tensor patterns keep direct tensor convolution unless a
    // tensor-vector factorization is explicitly added and verified.
    std::array<std::array<Matrix, 3>, 3> li_eps_q{};
    Matrix li_eps_q_zz_inverse{};
    std::array<std::array<Matrix, 3>, 3> li_mu_q{};
    Matrix li_mu_q_zz_inverse{};

    struct Metadata {
        bool valid{false};
        std::size_t harmonic_count{};
        bool factorization_complete{false};
        bool scalar_epsilon_blocks{false};
        bool common_scalar_mu_identity{false};
        Complex common_scalar_mu{};
        bool diagonal_epsilon_blocks{false};
    };
    Metadata metadata{};
};

TensorFourierMatrices tensor_fourier_matrices_uniform(
    const Tensor3& eps,
    const Tensor3& mu,
    int harmonic_count
);

TensorFourierMatrices tensor_fourier_matrices_uniform(
    const Tensor3& eps,
    const Tensor3& mu,
    const HarmonicBasis& basis
);

TensorFourierMatrices tensor_fourier_matrices_binary_grating(
    Real fill_factor,
    const Tensor3& eps_ridge,
    const Tensor3& eps_groove,
    const Tensor3& mu_ridge,
    const Tensor3& mu_groove,
    int harmonic_count,
    Real center_offset_fraction = 0.0
);

TensorFourierMatrices tensor_fourier_matrices_binary_grating_2d(
    Real fill_factor,
    const Tensor3& eps_ridge,
    const Tensor3& eps_groove,
    const Tensor3& mu_ridge,
    const Tensor3& mu_groove,
    int retained_count_x,
    int retained_count_y,
    Real center_offset_fraction = 0.0
);

TensorFourierMatrices tensor_fourier_matrices_binary_grating(
    Real fill_factor,
    const Tensor3& eps_ridge,
    const Tensor3& eps_groove,
    const Tensor3& mu_ridge,
    const Tensor3& mu_groove,
    const HarmonicBasis& basis,
    Real center_offset_fraction = 0.0
);

TensorFourierMatrices tensor_fourier_matrices_from_samples_2d(
    const std::vector<Tensor3>& eps_samples,
    const std::vector<Tensor3>& mu_samples,
    int sample_count_x,
    int sample_count_y,
    int Nx,
    int Ny
);

TensorFourierMatrices tensor_fourier_matrices_from_samples_2d(
    const std::vector<Tensor3>& eps_samples,
    const std::vector<Tensor3>& mu_samples,
    int sample_count_x,
    int sample_count_y,
    const HarmonicBasis& basis
);

TensorFourierMatrices tensor_fourier_matrices_from_indexed_samples_2d(
    const std::vector<Tensor3>& eps_by_material,
    const std::vector<Tensor3>& mu_by_material,
    const std::vector<std::size_t>& sample_material_indices,
    const std::vector<std::vector<Complex>>& material_indicator_coeffs,
    int sample_count_x,
    int sample_count_y,
    int coeff_count_x,
    int coeff_count_y,
    const HarmonicBasis& basis
);

Matrix make_kx_matrix(Real kx0_normalized, Real Gx_normalized, int N);
Matrix make_ky_matrix(Real ky0_normalized, int N);

Matrix make_kx_matrix_2d(Real kx0_normalized, Real Gx_normalized, int Nx, int Ny);
Matrix make_ky_matrix_2d(Real ky0_normalized, Real Gy_normalized, int Nx, int Ny);
Matrix make_kx_matrix(Real kx0_normalized, Real Gx_normalized, const HarmonicBasis& basis);
Matrix make_ky_matrix(Real ky0_normalized, Real Gy_normalized, const HarmonicBasis& basis);

} // namespace rcwa
