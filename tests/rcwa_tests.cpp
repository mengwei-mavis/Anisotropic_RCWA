#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "rcwa/layer.hpp"
#include "rcwa/solver.hpp"

namespace {

double airy_reflectance(double n0,
                        double n1,
                        double n2,
                        double thickness_um,
                        double wavelength_um) {
    using C = std::complex<double>;
    const C r01 = (n0 - n1) / (n0 + n1);
    const C r12 = (n1 - n2) / (n1 + n2);
    const C phase = std::exp(C{0.0, 4.0 * rcwa::pi * n1 * thickness_um / wavelength_um});
    const C r = (r01 + r12 * phase) / (C{1.0, 0.0} + r01 * r12 * phase);
    return std::norm(r);
}

double airy_reflectance_oblique(double n0,
                                double n1,
                                double n2,
                                double thickness_um,
                                double wavelength_um,
                                double theta_deg,
                                rcwa::Polarization pol) {
    using C = std::complex<double>;
    const double theta = theta_deg * rcwa::pi / 180.0;
    const C sin0 = std::sin(theta);
    const auto cos_in = [&](double n) {
        const C ratio = C{n0 / n, 0.0} * sin0;
        return std::sqrt(C{1.0, 0.0} - ratio * ratio);
    };
    const C cos0 = std::cos(theta);
    const C cos1 = cos_in(n1);
    const C cos2 = cos_in(n2);
    const auto admittance = [&](double n, C c) {
        return pol == rcwa::Polarization::TE ? C{n, 0.0} * c : C{n, 0.0} / c;
    };
    const C y0 = admittance(n0, cos0);
    const C y1 = admittance(n1, cos1);
    const C y2 = admittance(n2, cos2);
    const C r01 = (y0 - y1) / (y0 + y1);
    const C r12 = (y1 - y2) / (y1 + y2);
    const C phase = std::exp(C{0.0, 4.0 * rcwa::pi * n1 *
                                      thickness_um / wavelength_um} * cos1);
    const C r = (r01 + r12 * phase) / (C{1.0, 0.0} + r01 * r12 * phase);
    return std::norm(r);
}

double fresnel_reflectance(double n0,
                           double n1,
                           double theta_deg,
                           rcwa::Polarization pol) {
    return airy_reflectance_oblique(n0, n1, n1, 0.0, 1.0, theta_deg, pol);
}

template <typename Fn>
bool throws_containing(Fn&& fn, const std::string& needle) {
    try {
        fn();
    } catch (const std::exception& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

void require_matrix_close(const rcwa::Matrix& a,
                          const rcwa::Matrix& b,
                          double margin) {
    REQUIRE(a.rows() == b.rows());
    REQUIRE(a.cols() == b.cols());
    for (std::size_t i = 0; i < a.size(); ++i) {
        REQUIRE(std::abs(a.data()[i] - b.data()[i]) <= margin);
    }
}

void require_scalar_identity_matrix(const rcwa::Matrix& m,
                                    rcwa::Complex value,
                                    double margin) {
    REQUIRE(m.rows() == m.cols());
    for (std::size_t r = 0; r < m.rows(); ++r) {
        for (std::size_t c = 0; c < m.cols(); ++c) {
            const rcwa::Complex expected = r == c ? value : rcwa::Complex{};
            REQUIRE(std::abs(m(r, c) - expected) <= margin);
        }
    }
}

void require_complex_multiset_close(std::vector<rcwa::Complex> a,
                                    std::vector<rcwa::Complex> b,
                                    double margin) {
    REQUIRE(a.size() == b.size());
    auto key_less = [](const rcwa::Complex& lhs, const rcwa::Complex& rhs) {
        if (std::real(lhs) != std::real(rhs)) {
            return std::real(lhs) < std::real(rhs);
        }
        return std::imag(lhs) < std::imag(rhs);
    };
    std::sort(a.begin(), a.end(), key_less);
    std::sort(b.begin(), b.end(), key_less);
    for (std::size_t i = 0; i < a.size(); ++i) {
        REQUIRE(std::abs(a[i] - b[i]) <= margin);
    }
}

std::pair<double, double> circular_zero_order_totals(const rcwa::SParameterResult& s,
                                                     bool left_handed) {
    using C = std::complex<double>;
    REQUIRE(s.N == 1);
    const C te = C{1.0 / std::sqrt(2.0), 0.0};
    const C tm = (left_handed ? C{0.0, 1.0} : C{0.0, -1.0}) * te;
    const C r_te = s.S11(0, 0) * te + s.S11(0, 1) * tm;
    const C r_tm = s.S11(1, 0) * te + s.S11(1, 1) * tm;
    const C t_te = s.S21(0, 0) * te + s.S21(0, 1) * tm;
    const C t_tm = s.S21(1, 0) * te + s.S21(1, 1) * tm;
    return {
        std::norm(r_te) + std::norm(r_tm),
        std::norm(t_te) + std::norm(t_tm),
    };
}

std::pair<double, double> circular_zero_order_totals(
    const rcwa::ZeroOrderAmplitudeResult& amplitudes,
    bool left_handed) {
    using C = std::complex<double>;
    const C te = C{1.0 / std::sqrt(2.0), 0.0};
    const C tm = (left_handed ? C{0.0, 1.0} : C{0.0, -1.0}) * te;
    const C r_te = amplitudes.R(0, 0) * te + amplitudes.R(0, 1) * tm;
    const C r_tm = amplitudes.R(1, 0) * te + amplitudes.R(1, 1) * tm;
    const C t_te = amplitudes.T(0, 0) * te + amplitudes.T(0, 1) * tm;
    const C t_tm = amplitudes.T(1, 0) * te + amplitudes.T(1, 1) * tm;
    return {
        std::norm(r_te) + std::norm(r_tm),
        std::norm(t_te) + std::norm(t_tm),
    };
}

} // namespace

TEST_CASE("third-party numerical backends are active") {
    using namespace rcwa;

    REQUIRE(fourier_uses_fftw());
    REQUIRE(std::string(linear_algebra_backend_detail()).find("LAPACKE") != std::string::npos);
    REQUIRE(std::string(matrix_multiply_backend_detail()).find("CBLAS") != std::string::npos);

    Matrix A(2, 2);
    A(0, 0) = {2.0, 0.0};
    A(0, 1) = {1.0, 1.0};
    A(1, 0) = {0.0, -1.0};
    A(1, 1) = {3.0, 0.0};
    Matrix B(2, 1);
    B(0, 0) = {1.0, 0.0};
    B(1, 0) = {2.0, -1.0};
    const Matrix X = solve_linear(A, B);
    const Matrix residual = A * X - B;
    REQUIRE(max_abs(residual) < 1e-11);

    Matrix D(2, 2);
    D(0, 0) = {1.0, 0.0};
    D(1, 1) = {2.0, 0.0};
    const auto eig_result = eig(D);
    REQUIRE(eig_result.values.size() == 2);
    REQUIRE(eig_result.vectors.rows() == 2);
    REQUIRE(eig_result.vectors.cols() == 2);

    Matrix C(2, 3);
    C(0, 0) = {1.0, 0.0};
    C(0, 1) = {2.0, -1.0};
    C(0, 2) = {0.5, 0.25};
    C(1, 0) = {-1.0, 0.5};
    C(1, 1) = {0.0, 2.0};
    C(1, 2) = {3.0, -0.5};
    Matrix Dm(3, 2);
    Dm(0, 0) = {0.25, 0.5};
    Dm(0, 1) = {2.0, 0.0};
    Dm(1, 0) = {-1.0, 0.0};
    Dm(1, 1) = {0.0, 1.0};
    Dm(2, 0) = {0.5, -0.25};
    Dm(2, 1) = {-0.5, 0.5};
    const Matrix CD = C * Dm;
    REQUIRE(CD.rows() == 2);
    REQUIRE(CD.cols() == 2);
    REQUIRE(std::abs(CD(0, 0) - Complex{-1.4375, 1.5}) == Catch::Approx(0.0).margin(1e-12));
    REQUIRE(std::abs(CD(0, 1) - Complex{2.625, 2.125}) == Catch::Approx(0.0).margin(1e-12));
    REQUIRE(std::abs(CD(1, 0) - Complex{0.875, -3.375}) == Catch::Approx(0.0).margin(1e-12));
    REQUIRE(std::abs(CD(1, 1) - Complex{-5.25, 2.75}) == Catch::Approx(0.0).margin(1e-12));
}

TEST_CASE("built-in material models are available from the core library") {
    using namespace rcwa;

    const Material air = builtin_material_model("incident", "Air");
    REQUIRE(air.name() == "incident");
    REQUIRE(std::abs(air.epsilon(1.0) - Complex{1.0, 0.0}) ==
            Catch::Approx(0.0).margin(1e-12));

    const Material silicon = builtin_material_model("Si", "silicon");
    REQUIRE(std::real(silicon.refractive_index(1.0)) == Catch::Approx(3.48).margin(1e-12));
    REQUIRE(std::imag(silicon.refractive_index(1.0)) == Catch::Approx(0.0).margin(1e-12));

    DrudeModelParameters drude;
    drude.plasma_frequency_rad_s = 1.37e16;
    drude.damping_rate_rad_s = 8.5e13;
    const Material metal = builtin_material_model("metal", "Drude", drude);
    REQUIRE(metal.is_dispersive());
    REQUIRE(std::isfinite(std::real(metal.epsilon(1.55))));
    REQUIRE(std::isfinite(std::imag(metal.epsilon(1.55))));

    InSbLorentzDrudeModelParameters insb;
    insb.magnetic_field_t = 3.0;
    const Material magnetized_insb = builtin_material_model("InSb", "InSbLorentzDrude", insb);
    REQUIRE(magnetized_insb.is_dispersive());
    const auto eps_insb = magnetized_insb.epsilon_tensor(5.153);
    REQUIRE(std::abs(eps_insb(0, 2)) > 0.0);
    REQUIRE(std::abs(eps_insb(0, 2) + eps_insb(2, 0)) ==
            Catch::Approx(0.0).margin(1e-12));
}

TEST_CASE("pattern polygon helpers are available from the core library") {
    using namespace rcwa;

    const auto ellipse = regular_ellipse_vertices(0.2, 0.1, 8);
    REQUIRE(ellipse.size() == 8);
    REQUIRE(ellipse.front().x == Catch::Approx(0.2).margin(1e-12));
    REQUIRE(ellipse.front().y == Catch::Approx(0.0).margin(1e-12));

    const auto square = regular_polygon_vertices(4, 1.0);
    REQUIRE(square.size() == 4);
    REQUIRE(square.front().x == Catch::Approx(1.0).margin(1e-12));
    REQUIRE(square.front().y == Catch::Approx(0.0).margin(1e-12));

    const auto sharp_rectangle = rounded_rectangle_vertices(0.5, 0.25, 0.0, 4);
    REQUIRE(sharp_rectangle.size() == 4);
    const auto rounded_rectangle = rounded_rectangle_vertices(0.5, 0.25, 0.1, 4);
    REQUIRE(rounded_rectangle.size() == 16);

    const auto capsule = capsule_vertices(1.0, 0.2, 8);
    REQUIRE(capsule.size() == 16);

    REQUIRE_THROWS_AS(regular_ellipse_vertices(0.0, 0.1, 8), std::invalid_argument);
    REQUIRE_THROWS_AS(regular_polygon_vertices(2, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(rounded_rectangle_vertices(0.5, 0.25, 0.3, 4), std::invalid_argument);
    REQUIRE_THROWS_AS(capsule_vertices(0.3, 0.2, 8), std::invalid_argument);
}

TEST_CASE("matrix shape errors throw in release builds") {
    using namespace rcwa;

    Matrix A(2, 3);
    Matrix B(2, 2);
    REQUIRE_THROWS_AS(A + B, std::invalid_argument);
    REQUIRE_THROWS_AS(A * B, std::invalid_argument);
    REQUIRE_THROWS_AS(A.block(1, 1, 2, 1), std::out_of_range);
    REQUIRE_THROWS_AS(A.set_block(1, 2, Matrix(2, 2)), std::out_of_range);
    REQUIRE_THROWS_AS(Matrix(2, 2, std::vector<Complex>(3)), std::invalid_argument);

    Matrix singular_input(2, 2);
    singular_input(0, 0) = {1.0, 0.0};
    singular_input(1, 1) = {std::numeric_limits<double>::quiet_NaN(), 0.0};
    Matrix rhs(2, 1);
    rhs(0, 0) = {1.0, 0.0};
    rhs(1, 0) = {1.0, 0.0};
    REQUIRE(throws_containing(
        [&] { (void)solve_linear(singular_input, rhs); },
        "non-finite"));
}

TEST_CASE("sampled Fourier coefficients use FFTW convention") {
    using namespace rcwa;

    std::vector<Complex> samples;
    samples.reserve(16);
    for (int s = 0; s < 16; ++s) {
        const double x = static_cast<double>(s) / 16.0;
        samples.push_back(Complex{2.0, 0.0} +
                          std::exp(Complex{0.0, two_pi * x}) * Complex{0.25, -0.1});
    }
    const auto coeffs = fourier_coeffs_from_samples(samples, 3);
    REQUIRE(std::real(coeffs[1]) == Catch::Approx(2.0).margin(1e-12));
    REQUIRE(std::imag(coeffs[1]) == Catch::Approx(0.0).margin(1e-12));
    REQUIRE(std::real(coeffs[2]) == Catch::Approx(0.25).margin(1e-12));
    REQUIRE(std::imag(coeffs[2]) == Catch::Approx(-0.1).margin(1e-12));

    std::vector<Complex> samples_2d;
    constexpr int sx_count = 8;
    constexpr int sy_count = 10;
    const Complex harmonic_amplitude{0.15, -0.07};
    samples_2d.reserve(static_cast<std::size_t>(sx_count * sy_count));
    for (int iy = 0; iy < sy_count; ++iy) {
        const double y = (static_cast<double>(iy) + 0.5) / sy_count - 0.5;
        for (int ix = 0; ix < sx_count; ++ix) {
            const double x = (static_cast<double>(ix) + 0.5) / sx_count - 0.5;
            samples_2d.push_back(
                Complex{2.0, 0.0} +
                harmonic_amplitude * std::exp(Complex{0.0, two_pi * (x + y)}));
        }
    }
    const auto coeffs_2d = fourier_coeffs_from_samples_2d(
        samples_2d,
        sx_count,
        sy_count,
        3,
        3);
    REQUIRE(std::abs(coeffs_2d[4] - Complex{2.0, 0.0}) ==
            Catch::Approx(0.0).margin(1e-12));
    REQUIRE(std::abs(coeffs_2d[8] - harmonic_amplitude) ==
            Catch::Approx(0.0).margin(1e-12));
}

TEST_CASE("vacuum and Fresnel stacks conserve power") {
    using namespace rcwa;

    RcwaSolver vacuum;
    vacuum.set_harmonic_orders(0, 0, LatticeTruncation::Parallelogramic);
    vacuum.set_superstrate(Material::vacuum());
    vacuum.set_substrate(Material::vacuum());
    vacuum.set_polarization(Polarization::TE);
    const auto rv = vacuum.solve();
    REQUIRE(rv.R_total == Catch::Approx(0.0).margin(1e-8));
    REQUIRE(rv.T_total == Catch::Approx(1.0).margin(1e-8));

    RcwaSolver vacuum2d;
    vacuum2d.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    vacuum2d.set_superstrate(Material::vacuum());
    vacuum2d.set_substrate(Material::vacuum());
    vacuum2d.set_polarization(Polarization::TE);
    const auto r2d = vacuum2d.solve();
    REQUIRE(r2d.N == 9);
    REQUIRE(r2d.center_idx == 4);
    REQUIRE(r2d.R_total == Catch::Approx(0.0).margin(1e-8));
    REQUIRE(r2d.T_total == Catch::Approx(1.0).margin(1e-8));

    RcwaSolver circular_vacuum;
    circular_vacuum.set_harmonic_count(9);
    circular_vacuum.set_superstrate(Material::vacuum());
    circular_vacuum.set_substrate(Material::vacuum());
    circular_vacuum.set_polarization(Polarization::TE);
    const auto rcirc = circular_vacuum.solve();
    REQUIRE(rcirc.N == 9);
    REQUIRE(rcirc.R_total == Catch::Approx(0.0).margin(1e-8));
    REQUIRE(rcirc.T_total == Catch::Approx(1.0).margin(1e-8));

    GratingLayer grazing_grating;
    grazing_grating.material_ridge = Material::constant("ridge", {2.25, 0.0});
    grazing_grating.material_groove = Material::vacuum();
    grazing_grating.fill_factor = 0.5;
    grazing_grating.period_um = 1.0;
    grazing_grating.period_y_um = 1.0;
    grazing_grating.thickness_um = 0.1;

    RcwaSolver grazing;
    grazing.set_wavelength(1.0);
    grazing.set_harmonic_orders(1, 0, LatticeTruncation::Parallelogramic);
    grazing.set_superstrate(Material::vacuum());
    grazing.set_substrate(Material::vacuum());
    grazing.set_polarization(Polarization::TE);
    grazing.add_grating_layer(grazing_grating);
    const auto rgrazing = grazing.solve();
    REQUIRE(rgrazing.R_orders.size() == 3);
    REQUIRE(rgrazing.T_orders.size() == 3);
    for (std::size_t i = 0; i < rgrazing.R_orders.size(); ++i) {
        REQUIRE(std::isfinite(rgrazing.R_orders[i]));
        REQUIRE(std::isfinite(rgrazing.T_orders[i]));
    }
    REQUIRE(rgrazing.conservation == Catch::Approx(1.0).margin(1e-8));

    RcwaSolver interface_solver;
    interface_solver.set_harmonic_orders(0, 0, LatticeTruncation::Parallelogramic);
    interface_solver.set_superstrate(Material::vacuum());
    interface_solver.set_substrate(Material::from_index("n1.5", {1.5, 0.0}));
    interface_solver.set_polarization(Polarization::TE);
    const auto ri = interface_solver.solve();
    const double fresnel_R = std::pow((1.0 - 1.5) / (1.0 + 1.5), 2.0);
    REQUIRE(ri.R_total == Catch::Approx(fresnel_R).margin(1e-8));
    REQUIRE(ri.conservation == Catch::Approx(1.0).margin(1e-8));

    for (Polarization pol : {Polarization::TE, Polarization::TM}) {
        RcwaSolver oblique_interface;
        oblique_interface.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
        oblique_interface.set_incidence(37.0, 0.0);
        oblique_interface.set_superstrate(Material::vacuum());
        oblique_interface.set_substrate(Material::from_index("n1.7", {1.7, 0.0}));
        oblique_interface.set_polarization(pol);
        const auto ro = oblique_interface.solve();
        REQUIRE(ro.R_total ==
                Catch::Approx(fresnel_reflectance(1.0, 1.7, 37.0, pol)).margin(1e-8));
        REQUIRE(ro.conservation == Catch::Approx(1.0).margin(1e-8));
    }
}

TEST_CASE("uniform film agrees with Airy result") {
    using namespace rcwa;

    RcwaSolver solver;
    solver.set_wavelength(0.633);
    solver.set_harmonic_orders(0, 0, LatticeTruncation::Parallelogramic);
    solver.set_superstrate(Material::vacuum());
    solver.set_substrate(Material::from_index("glass", {1.52, 0.0}));
    solver.set_polarization(Polarization::TE);
    solver.add_uniform_layer(Material::from_index("film", {2.1, 0.0}), 0.11);
    const auto r = solver.solve();
    REQUIRE(r.R_total == Catch::Approx(airy_reflectance(1.0, 2.1, 1.52, 0.11, 0.633)).margin(1e-8));
    REQUIRE(r.conservation == Catch::Approx(1.0).margin(1e-8));

    RcwaSolver circular_solver;
    circular_solver.set_wavelength(0.633);
    circular_solver.set_harmonic_count(9);
    circular_solver.set_superstrate(Material::vacuum());
    circular_solver.set_substrate(Material::from_index("glass", {1.52, 0.0}));
    circular_solver.set_polarization(Polarization::TE);
    circular_solver.add_uniform_layer(Material::from_index("film", {2.1, 0.0}), 0.11);
    const auto circular_r = circular_solver.solve();
    REQUIRE(circular_r.R_total ==
            Catch::Approx(airy_reflectance(1.0, 2.1, 1.52, 0.11, 0.633)).margin(1e-8));
    REQUIRE(circular_r.conservation == Catch::Approx(1.0).margin(1e-8));

    for (Polarization pol : {Polarization::TE, Polarization::TM}) {
        RcwaSolver oblique;
        oblique.set_wavelength(0.633);
        oblique.set_incidence(31.0, 0.0);
        oblique.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
        oblique.set_superstrate(Material::vacuum());
        oblique.set_substrate(Material::from_index("glass", {1.52, 0.0}));
        oblique.set_polarization(pol);
        oblique.add_uniform_layer(Material::from_index("film", {2.1, 0.0}), 0.11);
        const auto ro = oblique.solve();
        REQUIRE(ro.R_total == Catch::Approx(airy_reflectance_oblique(
            1.0, 2.1, 1.52, 0.11, 0.633, 31.0, pol)).margin(1e-8));
        REQUIRE(ro.conservation == Catch::Approx(1.0).margin(1e-8));
    }
}

TEST_CASE("spectrum and field calculations are separate S4-style entry points") {
    using namespace rcwa;

    RcwaSolver solver;
    solver.set_wavelength(1.0);
    solver.set_harmonic_orders(0, 0, LatticeTruncation::Parallelogramic);
    solver.set_superstrate(Material::vacuum());
    solver.set_substrate(Material::vacuum());
    solver.set_polarization(Polarization::TE);
    solver.add_uniform_layer(Material::vacuum(), 0.5);

    const auto legacy = solver.solve();
    const auto spectrum = solver.solve_spectrum_only();
    REQUIRE(legacy.R_total == Catch::Approx(spectrum.R_total).margin(1e-12));
    REQUIRE(legacy.T_total == Catch::Approx(spectrum.T_total).margin(1e-12));
    REQUIRE(spectrum.conservation == Catch::Approx(1.0).margin(1e-12));

    const auto both_light = solver.solve_spectrum_only_for_polarizations(
        {Polarization::TE, Polarization::TM});
    REQUIRE(both_light.size() == 2);
    REQUIRE(both_light[0].R_total == Catch::Approx(spectrum.R_total).margin(1e-12));
    REQUIRE(both_light[0].T_total == Catch::Approx(spectrum.T_total).margin(1e-12));

    solver.set_polarization(Polarization::TM);
    const auto tm = solver.solve_spectrum_only();
    REQUIRE(both_light[1].R_total == Catch::Approx(tm.R_total).margin(1e-12));
    REQUIRE(both_light[1].T_total == Catch::Approx(tm.T_total).margin(1e-12));
    solver.set_polarization(Polarization::TE);

    const auto s_parameters = solver.solve_s_parameters();
    REQUIRE(s_parameters.N == 1);
    REQUIRE(s_parameters.center_idx == 0);
    REQUIRE(s_parameters.orders.size() == 1);
    REQUIRE(s_parameters.S11.rows() == 2);
    REQUIRE(s_parameters.S11.cols() == 2);
    REQUIRE(s_parameters.S12.rows() == 2);
    REQUIRE(s_parameters.S21.rows() == 2);
    REQUIRE(s_parameters.S22.rows() == 2);
    REQUIRE(max_abs(s_parameters.S11) < 1e-12);
    REQUIRE(max_abs(s_parameters.S22) < 1e-12);
    REQUIRE(std::abs(s_parameters.S12(0, 0)) == Catch::Approx(1.0).margin(1e-12));
    REQUIRE(std::abs(s_parameters.S12(1, 1)) == Catch::Approx(1.0).margin(1e-12));
    REQUIRE(std::abs(s_parameters.S21(0, 0)) == Catch::Approx(1.0).margin(1e-12));
    REQUIRE(std::abs(s_parameters.S21(1, 1)) == Catch::Approx(1.0).margin(1e-12));
    const auto spectrum_after_s_parameters = solver.solve_spectrum_only();
    REQUIRE(spectrum_after_s_parameters.R_total ==
            Catch::Approx(spectrum.R_total).margin(1e-12));
    REQUIRE(spectrum_after_s_parameters.T_total ==
            Catch::Approx(spectrum.T_total).margin(1e-12));

    RcwaSolver fresnel_solver;
    fresnel_solver.set_wavelength(1.0);
    fresnel_solver.set_harmonic_orders(0, 0, LatticeTruncation::Parallelogramic);
    fresnel_solver.set_superstrate(Material::vacuum());
    fresnel_solver.set_substrate(Material::from_index("glass", {1.52, 0.0}));
    fresnel_solver.set_polarization(Polarization::TE);
    const auto fresnel_spectrum = fresnel_solver.solve_spectrum_only();
    const auto fresnel_s = fresnel_solver.solve_s_parameters();
    REQUIRE(std::norm(fresnel_s.S11(0, 0)) ==
            Catch::Approx(fresnel_spectrum.R_total).margin(1e-12));

    const auto zero_order = solver.solve_zero_order_amplitudes();
    REQUIRE(zero_order.N == s_parameters.N);
    REQUIRE(zero_order.center_idx == s_parameters.center_idx);
    REQUIRE(zero_order.R.rows() == 2);
    REQUIRE(zero_order.R.cols() == 2);
    REQUIRE(zero_order.T.rows() == 2);
    REQUIRE(zero_order.T.cols() == 2);
    REQUIRE(zero_order.R(0, 0) == s_parameters.S11(0, 0));
    REQUIRE(zero_order.R(0, 1) == s_parameters.S11(0, 1));
    REQUIRE(zero_order.R(1, 0) == s_parameters.S11(1, 0));
    REQUIRE(zero_order.R(1, 1) == s_parameters.S11(1, 1));
    REQUIRE(zero_order.T(0, 0) == s_parameters.S21(0, 0));
    REQUIRE(zero_order.T(0, 1) == s_parameters.S21(0, 1));
    REQUIRE(zero_order.T(1, 0) == s_parameters.S21(1, 0));
    REQUIRE(zero_order.T(1, 1) == s_parameters.S21(1, 1));

    const auto zero_order_batch = solver.solve_zero_order_amplitudes_batch_only(
        std::vector<double>{0.9, 1.0},
        2);
    REQUIRE(zero_order_batch.size() == 2);
    RcwaSolver zero_order_point = solver;
    zero_order_point.set_wavelength(0.9);
    const auto zero_order_at_09 = zero_order_point.solve_zero_order_amplitudes();
    require_matrix_close(zero_order_batch[0].R, zero_order_at_09.R, 1e-12);
    require_matrix_close(zero_order_batch[0].T, zero_order_at_09.T, 1e-12);
    require_matrix_close(zero_order_batch[1].R, zero_order.R, 1e-12);
    require_matrix_close(zero_order_batch[1].T, zero_order.T, 1e-12);

    const auto batch = solver.solve_spectrum_batch_only(
        std::vector<double>{0.9, 1.0},
        {Polarization::TE, Polarization::TM},
        2);
    const auto batch_totals = solver.solve_spectrum_batch_totals_only(
        std::vector<double>{0.9, 1.0},
        {Polarization::TE, Polarization::TM},
        2);
    REQUIRE(batch.size() == 4);
    REQUIRE(batch_totals.size() == batch.size());
    for (std::size_t iw = 0; iw < 2; ++iw) {
        RcwaSolver point_solver = solver;
        point_solver.set_wavelength(iw == 0 ? 0.9 : 1.0);
        const auto point_results = point_solver.solve_spectrum_only_for_polarizations(
            {Polarization::TE, Polarization::TM});
        REQUIRE(batch[2 * iw].R_total == Catch::Approx(point_results[0].R_total).margin(1e-12));
        REQUIRE(batch[2 * iw].T_total == Catch::Approx(point_results[0].T_total).margin(1e-12));
        REQUIRE(batch[2 * iw + 1].R_total ==
                Catch::Approx(point_results[1].R_total).margin(1e-12));
        REQUIRE(batch[2 * iw + 1].T_total ==
                Catch::Approx(point_results[1].T_total).margin(1e-12));
        REQUIRE(batch_totals[2 * iw].R_total ==
                Catch::Approx(batch[2 * iw].R_total).margin(1e-12));
        REQUIRE(batch_totals[2 * iw].T_total ==
                Catch::Approx(batch[2 * iw].T_total).margin(1e-12));
        REQUIRE(batch_totals[2 * iw + 1].R_total ==
                Catch::Approx(batch[2 * iw + 1].R_total).margin(1e-12));
        REQUIRE(batch_totals[2 * iw + 1].T_total ==
                Catch::Approx(batch[2 * iw + 1].T_total).margin(1e-12));
    }

    const auto angle_batch = solver.solve_spectrum_batch_for_angles(
        std::vector<double>{15.0, -15.0},
        0.0,
        std::vector<double>{0.9, 1.0},
        {Polarization::TE, Polarization::TM},
        2);
    const auto angle_totals = solver.solve_spectrum_batch_totals_for_angles(
        std::vector<double>{15.0, -15.0},
        0.0,
        std::vector<double>{0.9, 1.0},
        {Polarization::TE, Polarization::TM},
        2);
    REQUIRE(angle_batch.size() == 8);
    REQUIRE(angle_totals.size() == angle_batch.size());
    for (std::size_t angle_index = 0; angle_index < 2; ++angle_index) {
        for (std::size_t iw = 0; iw < 2; ++iw) {
            RcwaSolver point_solver = solver;
            point_solver.set_incidence(angle_index == 0 ? 15.0 : -15.0, 0.0);
            point_solver.set_wavelength(iw == 0 ? 0.9 : 1.0);
            const auto point_results = point_solver.solve_spectrum_only_for_polarizations(
                {Polarization::TE, Polarization::TM});
            const std::size_t offset = (angle_index * 2 + iw) * 2;
            REQUIRE(angle_batch[offset].R_total ==
                    Catch::Approx(point_results[0].R_total).margin(1e-12));
            REQUIRE(angle_batch[offset].T_total ==
                    Catch::Approx(point_results[0].T_total).margin(1e-12));
            REQUIRE(angle_batch[offset + 1].R_total ==
                    Catch::Approx(point_results[1].R_total).margin(1e-12));
            REQUIRE(angle_batch[offset + 1].T_total ==
                    Catch::Approx(point_results[1].T_total).margin(1e-12));
            REQUIRE(angle_totals[offset].R_total ==
                    Catch::Approx(angle_batch[offset].R_total).margin(1e-12));
            REQUIRE(angle_totals[offset].T_total ==
                    Catch::Approx(angle_batch[offset].T_total).margin(1e-12));
            REQUIRE(angle_totals[offset + 1].R_total ==
                    Catch::Approx(angle_batch[offset + 1].R_total).margin(1e-12));
            REQUIRE(angle_totals[offset + 1].T_total ==
                    Catch::Approx(angle_batch[offset + 1].T_total).margin(1e-12));
        }
    }

    FieldPlaneRequest field_request;
    field_request.plane = FieldPlane::XZ;
    field_request.u_min_um = 0.0;
    field_request.u_max_um = 0.0;
    field_request.u_points = 1;
    field_request.v_min_um = 0.0;
    field_request.v_max_um = 0.25;
    field_request.v_points = 2;
    field_request.fixed_um = 0.0;
    field_request.components = {
        FieldComponent::Ex,
        FieldComponent::Ey,
        FieldComponent::Ez,
        FieldComponent::Hx,
        FieldComponent::Hy,
        FieldComponent::Hz,
        FieldComponent::E,
    };
    const auto fields = solver.solve_field_plane(field_request);
    REQUIRE(fields.samples.size() == 14);
    REQUIRE(std::abs(fields.samples[0].value) == Catch::Approx(0.0).margin(1e-10));
    REQUIRE(std::abs(fields.samples[1].value) == Catch::Approx(1.0).margin(1e-10));
    REQUIRE(std::abs(fields.samples[2].value) == Catch::Approx(0.0).margin(1e-10));
    REQUIRE(std::abs(fields.samples[3].value) == Catch::Approx(1.0).margin(1e-10));
    REQUIRE(std::abs(fields.samples[4].value) == Catch::Approx(0.0).margin(1e-10));
    REQUIRE(std::abs(fields.samples[5].value) == Catch::Approx(0.0).margin(1e-10));
    REQUIRE(fields.samples[6].magnitude == Catch::Approx(1.0).margin(1e-10));
    REQUIRE(fields.samples[7].iv == 1);
    REQUIRE(fields.samples[7].z_um == Catch::Approx(0.25).margin(1e-12));
    REQUIRE(std::abs(fields.samples[8].value) == Catch::Approx(1.0).margin(1e-10));

    FieldPlaneRequest outside_request;
    outside_request.plane = FieldPlane::XZ;
    outside_request.u_min_um = 0.0;
    outside_request.u_max_um = 0.0;
    outside_request.u_points = 1;
    outside_request.v_min_um = -0.2;
    outside_request.v_max_um = 0.7;
    outside_request.v_points = 3;
    outside_request.fixed_um = 0.0;
    outside_request.components = {FieldComponent::E};
    const auto outside = solver.solve_field_plane(outside_request);
    REQUIRE(outside.samples.size() == 3);
    REQUIRE(outside.samples[0].layer_index == -1);
    REQUIRE(outside.samples[2].layer_index == 1);
    for (const auto& sample : outside.samples) {
        REQUIRE(sample.magnitude == Catch::Approx(1.0).margin(1e-10));
    }

    FieldPlaneRequest substrate_request;
    substrate_request.plane = FieldPlane::XY;
    substrate_request.u_min_um = 0.0;
    substrate_request.u_max_um = 0.0;
    substrate_request.u_points = 1;
    substrate_request.v_min_um = 0.0;
    substrate_request.v_max_um = 0.0;
    substrate_request.v_points = 1;
    substrate_request.fixed_um = 0.75;
    substrate_request.components = {FieldComponent::E};
    const auto substrate_plane = solver.solve_field_plane(substrate_request);
    REQUIRE(substrate_plane.samples.size() == 1);
    REQUIRE(substrate_plane.samples[0].layer_index == 1);
    REQUIRE(substrate_plane.samples[0].magnitude == Catch::Approx(1.0).margin(1e-10));

    RcwaSolver physical_incident;
    physical_incident.set_wavelength(1.0);
    physical_incident.set_harmonic_orders(0, 0, LatticeTruncation::Parallelogramic);
    physical_incident.set_superstrate(Material::from_index("incident", {1.45, 0.0}));
    physical_incident.set_substrate(Material::vacuum());
    physical_incident.set_polarization(Polarization::TM);
    physical_incident.add_uniform_layer(Material::vacuum(), 0.3);
    FieldPlaneRequest transmitted_field_request;
    transmitted_field_request.plane = FieldPlane::XZ;
    transmitted_field_request.u_min_um = 0.0;
    transmitted_field_request.u_max_um = 0.0;
    transmitted_field_request.u_points = 1;
    transmitted_field_request.v_min_um = 0.1;
    transmitted_field_request.v_max_um = 0.4;
    transmitted_field_request.v_points = 2;
    transmitted_field_request.fixed_um = 0.0;
    transmitted_field_request.components = {FieldComponent::E, FieldComponent::H};
    const auto transmitted_field = physical_incident.solve_field_plane(transmitted_field_request);
    const double expected_t = 2.0 * 1.45 / (1.45 + 1.0);
    REQUIRE(transmitted_field.samples.size() == 4);
    REQUIRE(transmitted_field.samples[0].magnitude == Catch::Approx(expected_t).margin(1e-10));
    REQUIRE(transmitted_field.samples[1].magnitude == Catch::Approx(expected_t).margin(1e-10));
    REQUIRE(transmitted_field.samples[2].magnitude == Catch::Approx(expected_t).margin(1e-10));
    REQUIRE(transmitted_field.samples[3].magnitude == Catch::Approx(expected_t).margin(1e-10));

    FieldPlaneRequest xz_plane_request;
    xz_plane_request.plane = FieldPlane::XZ;
    xz_plane_request.u_min_um = 0.0;
    xz_plane_request.u_max_um = 0.2;
    xz_plane_request.u_points = 3;
    xz_plane_request.v_min_um = 0.17;
    xz_plane_request.v_max_um = 0.17;
    xz_plane_request.v_points = 1;
    xz_plane_request.fixed_um = 0.0;
    xz_plane_request.components = {FieldComponent::Ey};
    xz_plane_request.workers = 2;

    RcwaSolver phased;
    phased.set_wavelength(1.0);
    phased.set_incidence(23.0, 0.0);
    phased.set_harmonic_orders(0, 0, LatticeTruncation::Parallelogramic);
    phased.set_superstrate(Material::vacuum());
    phased.set_substrate(Material::vacuum());
    phased.set_polarization(Polarization::TE);
    phased.add_uniform_layer(Material::vacuum(), 0.5);
    const auto xz_plane = phased.solve_field_plane(xz_plane_request);
    REQUIRE(xz_plane.samples.size() == 3);
    REQUIRE(std::string(field_plane_name(xz_plane.plane)) == "xz");
    const Complex expected_x_phase =
        std::exp(Complex{0.0, 2.0 * pi * std::sin(23.0 * pi / 180.0) * 0.1});
    for (std::size_t i = 0; i < xz_plane.samples.size(); ++i) {
        REQUIRE(xz_plane.samples[i].iu == static_cast<int>(i));
        REQUIRE(xz_plane.samples[i].iv == 0);
        REQUIRE(xz_plane.samples[i].y_um == Catch::Approx(0.0).margin(1e-12));
        REQUIRE(xz_plane.samples[i].z_um == Catch::Approx(0.17).margin(1e-12));
    }
    REQUIRE(std::abs(xz_plane.samples[1].value / xz_plane.samples[0].value -
                     expected_x_phase) == Catch::Approx(0.0).margin(1e-12));
    REQUIRE(std::abs(xz_plane.samples[2].value / xz_plane.samples[1].value -
                     expected_x_phase) == Catch::Approx(0.0).margin(1e-12));

    FieldPlaneRequest xy_plane_request;
    xy_plane_request.plane = FieldPlane::XY;
    xy_plane_request.u_min_um = 0.0;
    xy_plane_request.u_max_um = 0.2;
    xy_plane_request.u_points = 3;
    xy_plane_request.v_min_um = 0.0;
    xy_plane_request.v_max_um = 0.0;
    xy_plane_request.v_points = 1;
    xy_plane_request.fixed_um = 0.17;
    xy_plane_request.components = {FieldComponent::Ey};
    xy_plane_request.workers = 2;
    const auto xy_plane = phased.solve_field_plane(xy_plane_request);
    REQUIRE(xy_plane.samples.size() == 3);
    REQUIRE(std::string(field_plane_name(xy_plane.plane)) == "xy");
    for (std::size_t i = 0; i < xy_plane.samples.size(); ++i) {
        REQUIRE(xy_plane.samples[i].x_um == Catch::Approx(xz_plane.samples[i].x_um).margin(1e-12));
        REQUIRE(xy_plane.samples[i].y_um == Catch::Approx(0.0).margin(1e-12));
        REQUIRE(xy_plane.samples[i].z_um == Catch::Approx(0.17).margin(1e-12));
        REQUIRE(std::abs(xy_plane.samples[i].value - xz_plane.samples[i].value) ==
                Catch::Approx(0.0).margin(1e-12));
    }

    FieldPlaneRequest yz_plane_request;
    yz_plane_request.plane = FieldPlane::YZ;
    yz_plane_request.u_min_um = 0.0;
    yz_plane_request.u_max_um = 0.2;
    yz_plane_request.u_points = 3;
    yz_plane_request.v_min_um = 0.17;
    yz_plane_request.v_max_um = 0.17;
    yz_plane_request.v_points = 1;
    yz_plane_request.fixed_um = 0.0;
    yz_plane_request.components = {FieldComponent::Ey};
    yz_plane_request.workers = 2;
    const auto yz_plane = phased.solve_field_plane(yz_plane_request);
    REQUIRE(yz_plane.samples.size() == 3);
    REQUIRE(std::string(field_plane_name(yz_plane.plane)) == "yz");
    for (std::size_t i = 0; i < yz_plane.samples.size(); ++i) {
        REQUIRE(yz_plane.samples[i].x_um == Catch::Approx(0.0).margin(1e-12));
        REQUIRE(yz_plane.samples[i].z_um == Catch::Approx(0.17).margin(1e-12));
        REQUIRE(std::abs(yz_plane.samples[i].value - yz_plane.samples[0].value) ==
                Catch::Approx(0.0).margin(1e-12));
    }

    const auto circular_field_components = [](Polarization pol) {
        RcwaSolver circular;
        circular.set_wavelength(1.0);
        circular.set_harmonic_orders(0, 0, LatticeTruncation::Parallelogramic);
        circular.set_superstrate(Material::vacuum());
        circular.set_substrate(Material::vacuum());
        circular.set_polarization(pol);
        circular.add_uniform_layer(Material::vacuum(), 0.5);

        FieldPlaneRequest request;
        request.plane = FieldPlane::XZ;
        request.u_min_um = 0.0;
        request.u_max_um = 0.0;
        request.u_points = 1;
        request.v_min_um = 0.25;
        request.v_max_um = 0.25;
        request.v_points = 1;
        request.fixed_um = 0.0;
        request.components = {
            FieldComponent::Ex,
            FieldComponent::Ey,
            FieldComponent::Hx,
            FieldComponent::Hy,
        };
        const auto result = circular.solve_field_plane(request);
        REQUIRE(result.samples.size() == 4);
        return std::vector<Complex>{
            result.samples[0].value,
            result.samples[1].value,
            result.samples[2].value,
            result.samples[3].value,
        };
    };
    const auto lcp_field = circular_field_components(Polarization::LCP);
    const auto rcp_field = circular_field_components(Polarization::RCP);
    REQUIRE(std::abs(lcp_field[0] / lcp_field[1] - Complex{0.0, 1.0}) ==
            Catch::Approx(0.0).margin(1e-10));
    REQUIRE(std::abs(rcp_field[0] / rcp_field[1] - Complex{0.0, -1.0}) ==
            Catch::Approx(0.0).margin(1e-10));
    REQUIRE(std::abs(lcp_field[3] / lcp_field[2] - Complex{0.0, -1.0}) ==
            Catch::Approx(0.0).margin(1e-10));
    REQUIRE(std::abs(rcp_field[3] / rcp_field[2] - Complex{0.0, 1.0}) ==
            Catch::Approx(0.0).margin(1e-10));

    FieldPlaneRequest bad = xz_plane_request;
    bad.components.clear();
    REQUIRE_THROWS_AS(solver.solve_field_plane(bad), std::invalid_argument);

    RcwaSolver reflective;
    reflective.set_wavelength(1.0);
    reflective.set_harmonic_orders(0, 0, LatticeTruncation::Parallelogramic);
    reflective.set_superstrate(Material::vacuum());
    reflective.set_substrate(Material::from_index("glass", {1.8, 0.0}));
    reflective.set_polarization(Polarization::TE);
    reflective.add_uniform_layer(Material::vacuum(), 0.5);
    FieldPlaneRequest reflective_request;
    reflective_request.plane = FieldPlane::XZ;
    reflective_request.u_min_um = 0.0;
    reflective_request.u_max_um = 0.0;
    reflective_request.u_points = 1;
    reflective_request.v_min_um = 0.0;
    reflective_request.v_max_um = 0.5;
    reflective_request.v_points = 2;
    reflective_request.fixed_um = 0.0;
    reflective_request.components = {FieldComponent::Ey};
    const auto reflective_fields = reflective.solve_field_plane(reflective_request);
    REQUIRE(reflective_fields.samples.size() == 2);
    REQUIRE(std::abs(reflective_fields.samples[0].value - reflective_fields.samples[1].value) >
            1e-3);

    RcwaSolver continuity;
    continuity.set_wavelength(1.0);
    continuity.set_harmonic_orders(0, 0, LatticeTruncation::Parallelogramic);
    continuity.set_superstrate(Material::vacuum());
    continuity.set_substrate(Material::from_index("glass", {1.8, 0.0}));
    continuity.set_polarization(Polarization::TM);
    continuity.add_uniform_layer(Material::from_index("film", {1.45, 0.0}), 0.37);
    continuity.add_uniform_layer(Material::from_index("film", {1.45, 0.0}), 0.22);
    FieldPlaneRequest continuity_request;
    continuity_request.plane = FieldPlane::XZ;
    continuity_request.u_min_um = 0.0;
    continuity_request.u_max_um = 0.0;
    continuity_request.u_points = 1;
    continuity_request.v_min_um = 0.37 - 1e-9;
    continuity_request.v_max_um = 0.37 + 1e-9;
    continuity_request.v_points = 2;
    continuity_request.fixed_um = 0.0;
    continuity_request.components = {
        FieldComponent::Ex,
        FieldComponent::Ey,
        FieldComponent::Ez,
        FieldComponent::Hx,
        FieldComponent::Hy,
        FieldComponent::Hz,
    };
    const auto continuity_fields = continuity.solve_field_plane(continuity_request);
    REQUIRE(continuity_fields.samples.size() == 12);
    REQUIRE(continuity_fields.samples[0].layer_index == 0);
    REQUIRE(continuity_fields.samples[6].layer_index == 1);
    for (std::size_t component = 0; component < 6; ++component) {
        REQUIRE(std::abs(continuity_fields.samples[component].value -
                         continuity_fields.samples[6 + component].value) ==
                Catch::Approx(0.0).margin(1e-7));
    }

}

TEST_CASE("anisotropic uniform layers remain finite and conservative") {
    using namespace rcwa;

    Tensor3 eps = Tensor3::diagonal({2.25, 0.0}, {2.56, 0.0}, {2.89, 0.0});
    eps(0, 2) = {0.12, 0.0};
    eps(2, 0) = {0.12, 0.0};

    RcwaSolver solver;
    solver.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    solver.set_superstrate(Material::vacuum());
    solver.set_substrate(Material::vacuum());
    solver.add_uniform_layer(Material::anisotropic("biaxial", eps), 0.3);
    const auto r = solver.solve();
    REQUIRE(std::isfinite(r.R_total));
    REQUIRE(std::isfinite(r.T_total));
    REQUIRE(r.conservation == Catch::Approx(1.0).margin(1e-8));

    eps(0, 2) = {0.08, 0.0};
    eps(2, 0) = {0.08, 0.0};
    RcwaSolver tilted;
    tilted.set_wavelength(0.633);
    tilted.set_incidence(15.0, 0.0);
    tilted.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    tilted.set_superstrate(Material::vacuum());
    tilted.set_substrate(Material::vacuum());
    tilted.set_polarization(Polarization::TE);
    tilted.add_uniform_layer(Material::anisotropic("tilted_biaxial", eps), 0.25);
    REQUIRE(tilted.solve().conservation == Catch::Approx(1.0).margin(1e-8));

    Tensor3 mu = Tensor3::diagonal({1.05, 0.0}, {1.12, 0.0}, {0.97, 0.0});
    mu(0, 2) = {0.03, 0.0};
    mu(2, 0) = {0.03, 0.0};
    RcwaSolver magnetic;
    magnetic.set_wavelength(0.71);
    magnetic.set_incidence(11.0, 23.0);
    magnetic.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    magnetic.set_superstrate(Material::vacuum());
    magnetic.set_substrate(Material::vacuum());
    magnetic.add_uniform_layer(Material::anisotropic("tensor_mu_slab", eps, mu), 0.21);
    const auto rm = magnetic.solve();
    REQUIRE(std::isfinite(rm.R_total));
    REQUIRE(std::isfinite(rm.T_total));
    REQUIRE(rm.conservation == Catch::Approx(1.0).margin(1e-7));
}

TEST_CASE("uniform anisotropic modes match periodic tensor route") {
    using namespace rcwa;

    const Real wavelength_um = 0.74;
    const auto basis = make_harmonic_basis_orders(1, 1, LatticeTruncation::Parallelogramic);
    const Matrix Kx = make_kx_matrix(0.18, wavelength_um, basis);
    const Matrix Ky = make_ky_matrix(-0.07, wavelength_um, basis);

    Tensor3 eps = Tensor3::diagonal({2.25, 0.01}, {2.56, 0.02}, {2.89, 0.015});
    eps(0, 1) = {0.04, 0.003};
    eps(1, 0) = {0.04, 0.003};
    eps(0, 2) = {0.09, -0.002};
    eps(2, 0) = {0.09, -0.002};
    eps(1, 2) = {-0.03, 0.001};
    eps(2, 1) = {-0.03, 0.001};

    Tensor3 mu = Tensor3::diagonal({1.04, 0.0}, {1.08, 0.0}, {0.97, 0.0});
    mu(0, 2) = {0.02, 0.0};
    mu(2, 0) = {0.02, 0.0};

    const LayerModes uniform_modes =
        compute_uniform_modes(eps, mu, Kx, Ky, 0.19, wavelength_um);
    const TensorFourierMatrices tensors = tensor_fourier_matrices_uniform(eps, mu, basis);
    const LayerModes periodic_modes =
        compute_periodic_modes(tensors, Kx, Ky, 0.19, wavelength_um);

    require_complex_multiset_close(uniform_modes.gamma, periodic_modes.gamma, 2e-9);
}

TEST_CASE("anisotropic spectra use the spectrum-only path consistently") {
    using namespace rcwa;

    Tensor3 eps = Tensor3::diagonal({2.10, 0.02}, {2.45, 0.01}, {2.80, 0.03});
    eps(0, 1) = {0.05, 0.01};
    eps(1, 0) = {-0.05, -0.01};
    eps(0, 2) = {0.08, 0.00};
    eps(2, 0) = {0.08, 0.00};

    RcwaSolver solver;
    solver.set_wavelength(1.15);
    solver.set_incidence(17.0, 9.0);
    solver.set_harmonic_orders(2, 2, LatticeTruncation::Circular);
    solver.set_superstrate(Material::vacuum());
    solver.set_substrate(Material::from_index("glass", {1.45, 0.0}));
    solver.set_polarization(Polarization::TE);
    solver.add_uniform_layer(Material::anisotropic("gyrotropic slab", eps), 0.35);
    solver.add_uniform_layer(Material::constant("lossy cap", {2.25, 0.08}), 0.12);

    const auto via_solve = solver.solve();
    const auto te = solver.solve_spectrum_only();
    REQUIRE(te.N == via_solve.N);
    REQUIRE(te.R_total == Catch::Approx(via_solve.R_total).margin(1e-12));
    REQUIRE(te.T_total == Catch::Approx(via_solve.T_total).margin(1e-12));
    REQUIRE(std::isfinite(te.conservation));

    const auto both = solver.solve_spectrum_only_for_polarizations(
        {Polarization::TE, Polarization::TM});
    REQUIRE(both.size() == 2);
    REQUIRE(both[0].R_total == Catch::Approx(te.R_total).margin(1e-12));
    REQUIRE(both[0].T_total == Catch::Approx(te.T_total).margin(1e-12));

    solver.set_polarization(Polarization::TM);
    const auto tm = solver.solve_spectrum_only();
    REQUIRE(both[1].R_total == Catch::Approx(tm.R_total).margin(1e-12));
    REQUIRE(both[1].T_total == Catch::Approx(tm.T_total).margin(1e-12));

    const auto batch = solver.solve_spectrum_batch_only(
        std::vector<double>{1.10, 1.15},
        {Polarization::TE, Polarization::TM},
        2);
    REQUIRE(batch.size() == 4);
    REQUIRE(batch[2].R_total == Catch::Approx(both[0].R_total).margin(1e-12));
    REQUIRE(batch[2].T_total == Catch::Approx(both[0].T_total).margin(1e-12));
    REQUIRE(batch[3].R_total == Catch::Approx(both[1].R_total).margin(1e-12));
    REQUIRE(batch[3].T_total == Catch::Approx(both[1].T_total).margin(1e-12));
}

TEST_CASE("circular polarization spectra use coherent TE/TM amplitudes") {
    using namespace rcwa;

    Tensor3 eps = Tensor3::diagonal({2.15, 0.04}, {2.30, 0.06}, {2.65, 0.02});
    eps(0, 1) = {0.08, 0.18};
    eps(1, 0) = {-0.02, -0.12};

    RcwaSolver solver;
    solver.set_wavelength(1.05);
    solver.set_harmonic_orders(0, 0, LatticeTruncation::Parallelogramic);
    solver.set_superstrate(Material::vacuum());
    solver.set_substrate(Material::vacuum());
    solver.add_uniform_layer(Material::anisotropic("coherent tensor slab", eps), 0.42);

    const auto rows = solver.solve_spectrum_only_for_polarizations(
        {Polarization::TE, Polarization::TM, Polarization::Both,
         Polarization::LCP, Polarization::RCP});
    REQUIRE(rows.size() == 5);
    for (const auto& row : rows) {
        REQUIRE(std::isfinite(row.R_total));
        REQUIRE(std::isfinite(row.T_total));
        REQUIRE(std::isfinite(row.conservation));
    }

    const auto s = solver.solve_s_parameters();
    const auto expected_lcp = circular_zero_order_totals(s, true);
    const auto expected_rcp = circular_zero_order_totals(s, false);
    REQUIRE(rows[3].R_total == Catch::Approx(expected_lcp.first).margin(1e-11));
    REQUIRE(rows[3].T_total == Catch::Approx(expected_lcp.second).margin(1e-11));
    REQUIRE(rows[4].R_total == Catch::Approx(expected_rcp.first).margin(1e-11));
    REQUIRE(rows[4].T_total == Catch::Approx(expected_rcp.second).margin(1e-11));
    REQUIRE(std::abs(rows[3].T_total - rows[4].T_total) > 1e-7);

    solver.set_polarization(Polarization::LCP);
    const auto single_lcp = solver.solve_spectrum_only();
    REQUIRE(single_lcp.R_total == Catch::Approx(rows[3].R_total).margin(1e-12));
    REQUIRE(single_lcp.T_total == Catch::Approx(rows[3].T_total).margin(1e-12));

    solver.set_polarization(Polarization::RCP);
    const auto single_rcp = solver.solve_spectrum_only();
    REQUIRE(single_rcp.R_total == Catch::Approx(rows[4].R_total).margin(1e-12));
    REQUIRE(single_rcp.T_total == Catch::Approx(rows[4].T_total).margin(1e-12));
}

TEST_CASE("angle-polarization spectrum batches preserve requested pair rows") {
    using namespace rcwa;

    Tensor3 eps = Tensor3::diagonal({2.10, 0.03}, {2.40, 0.04}, {2.70, 0.02});
    eps(0, 1) = {0.05, 0.11};
    eps(1, 0) = {-0.04, -0.09};

    RcwaSolver solver;
    solver.set_harmonic_orders(0, 0, LatticeTruncation::Parallelogramic);
    solver.set_superstrate(Material::vacuum());
    solver.set_substrate(Material::vacuum());
    solver.add_uniform_layer(Material::anisotropic("pair batch tensor slab", eps), 0.37);

    const std::vector<double> wavelengths{1.02, 1.08, 1.14};
    const std::vector<SpectrumAnglePolarization> requests{
        {-4.0, Polarization::LCP},
        {0.0, Polarization::LCP},
        {0.0, Polarization::RCP},
        {4.0, Polarization::RCP},
        {4.0, Polarization::RCP},
    };
    const double phi_deg = 17.0;

    const auto rows = solver.solve_spectrum_batch_totals_for_angle_polarizations(
        requests,
        phi_deg,
        wavelengths,
        3);
    REQUIRE(rows.size() == requests.size() * wavelengths.size());

    for (std::size_t request_index = 0; request_index < requests.size(); ++request_index) {
        for (std::size_t wavelength_index = 0; wavelength_index < wavelengths.size();
             ++wavelength_index) {
            const auto baseline = solver.solve_spectrum_batch_totals_for_angles(
                {requests[request_index].theta_deg},
                phi_deg,
                {wavelengths[wavelength_index]},
                {requests[request_index].polarization},
                1);
            REQUIRE(baseline.size() == 1);

            const auto& row = rows[request_index * wavelengths.size() + wavelength_index];
            REQUIRE(row.wavelength_um ==
                    Catch::Approx(wavelengths[wavelength_index]).margin(1e-12));
            REQUIRE(row.theta_deg ==
                    Catch::Approx(requests[request_index].theta_deg).margin(1e-12));
            REQUIRE(row.phi_deg == Catch::Approx(phi_deg).margin(1e-12));
            REQUIRE(row.R_total == Catch::Approx(baseline[0].R_total).margin(1e-12));
            REQUIRE(row.T_total == Catch::Approx(baseline[0].T_total).margin(1e-12));
            REQUIRE(row.conservation == Catch::Approx(baseline[0].conservation).margin(1e-12));
        }
    }

    const auto full_rows = solver.solve_spectrum_batch_for_angle_polarizations(
        requests,
        phi_deg,
        wavelengths,
        2);
    REQUIRE(full_rows.size() == rows.size());
    REQUIRE(full_rows[0].R_orders.size() == 1);
    REQUIRE(full_rows[0].R_total == Catch::Approx(rows[0].R_total).margin(1e-12));
    REQUIRE(full_rows[0].T_total == Catch::Approx(rows[0].T_total).margin(1e-12));
}

TEST_CASE("uniform layer runs are handled by the generic local transfer path") {
    using namespace rcwa;

    Tensor3 eps = Tensor3::diagonal({2.15, 0.01}, {2.45, 0.02}, {2.75, 0.01});
    eps(0, 1) = {0.03, 0.0};
    eps(1, 0) = {-0.03, 0.0};

    RcwaSolver solver;
    solver.set_wavelength(1.35);
    solver.set_incidence(21.0, 13.0);
    solver.set_harmonic_orders(2, 2, LatticeTruncation::Circular);
    solver.set_superstrate(Material::vacuum());
    solver.set_substrate(Material::from_index("glass", {1.52, 0.0}));
    solver.set_polarization(Polarization::TE);
    solver.add_uniform_layer(Material::constant("iso film", {2.25, 0.01}), 0.12);
    solver.add_uniform_layer(Material::anisotropic("tensor film", eps), 0.21);
    solver.add_uniform_layer(Material::constant("metal cap", {-12.0, 0.8}), 0.06);

    const auto te = solver.solve_spectrum_only();
    REQUIRE(te.N == 13);
    REQUIRE(std::isfinite(te.R_total));
    REQUIRE(std::isfinite(te.T_total));
    REQUIRE(std::isfinite(te.conservation));

    const auto both = solver.solve_spectrum_only_for_polarizations(
        {Polarization::TE, Polarization::TM});
    REQUIRE(both.size() == 2);
    REQUIRE(both[0].R_total == Catch::Approx(te.R_total).margin(1e-12));
    REQUIRE(both[0].T_total == Catch::Approx(te.T_total).margin(1e-12));
    REQUIRE(std::isfinite(both[1].R_total));
    REQUIRE(std::isfinite(both[1].T_total));
}

TEST_CASE("full S-parameters share uniform run blocks with spectrum and zero-order solves") {
    using namespace rcwa;

    Tensor3 eps = Tensor3::diagonal({2.10, 0.01}, {2.42, 0.02}, {2.80, 0.01});
    eps(0, 1) = {0.04, 0.01};
    eps(1, 0) = {-0.02, -0.01};
    eps(0, 2) = {0.06, 0.0};
    eps(2, 0) = {0.06, 0.0};

    RcwaSolver solver;
    solver.set_wavelength(0.91);
    solver.set_incidence(13.0, 7.0);
    solver.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    solver.set_superstrate(Material::vacuum());
    solver.set_substrate(Material::from_index("glass", {1.52, 0.0}));
    solver.set_polarization(Polarization::TE);
    solver.add_uniform_layer(Material::constant("front film", {2.25, 0.0}), 0.17);
    solver.add_uniform_layer(Material::anisotropic("coupling film", eps), 0.11);
    solver.add_uniform_layer(Material::constant("absorbing cap", {2.05, 0.03}), 0.08);

    const auto s = solver.solve_s_parameters();
    REQUIRE(s.N == 9);
    REQUIRE(s.orders.size() == static_cast<std::size_t>(s.N));
    const std::size_t N = static_cast<std::size_t>(s.N);
    const std::size_t channel_count = 2 * N;
    const std::size_t te0 = static_cast<std::size_t>(s.center_idx);
    const std::size_t tm0 = N + te0;

    for (const Matrix* block : std::array<const Matrix*, 4>{&s.S11, &s.S12, &s.S21, &s.S22}) {
        REQUIRE(block->rows() == channel_count);
        REQUIRE(block->cols() == channel_count);
        for (const Complex value : block->data()) {
            REQUIRE(std::isfinite(std::real(value)));
            REQUIRE(std::isfinite(std::imag(value)));
        }
    }

    const auto zero_order = solver.solve_zero_order_amplitudes();
    REQUIRE(zero_order.N == s.N);
    REQUIRE(zero_order.center_idx == s.center_idx);
    REQUIRE(std::abs(zero_order.R(0, 0) - s.S11(te0, te0)) ==
            Catch::Approx(0.0).margin(1e-12));
    REQUIRE(std::abs(zero_order.R(0, 1) - s.S11(te0, tm0)) ==
            Catch::Approx(0.0).margin(1e-12));
    REQUIRE(std::abs(zero_order.R(1, 0) - s.S11(tm0, te0)) ==
            Catch::Approx(0.0).margin(1e-12));
    REQUIRE(std::abs(zero_order.R(1, 1) - s.S11(tm0, tm0)) ==
            Catch::Approx(0.0).margin(1e-12));
    REQUIRE(std::abs(zero_order.T(0, 0) - s.S21(te0, te0)) ==
            Catch::Approx(0.0).margin(1e-12));
    REQUIRE(std::abs(zero_order.T(0, 1) - s.S21(te0, tm0)) ==
            Catch::Approx(0.0).margin(1e-12));
    REQUIRE(std::abs(zero_order.T(1, 0) - s.S21(tm0, te0)) ==
            Catch::Approx(0.0).margin(1e-12));
    REQUIRE(std::abs(zero_order.T(1, 1) - s.S21(tm0, tm0)) ==
            Catch::Approx(0.0).margin(1e-12));

    for (std::size_t row = 0; row < channel_count; ++row) {
        if (row == te0 || row == tm0) {
            continue;
        }
        REQUIRE(std::abs(s.S11(row, te0)) == Catch::Approx(0.0).margin(1e-10));
        REQUIRE(std::abs(s.S11(row, tm0)) == Catch::Approx(0.0).margin(1e-10));
        REQUIRE(std::abs(s.S21(row, te0)) == Catch::Approx(0.0).margin(1e-10));
        REQUIRE(std::abs(s.S21(row, tm0)) == Catch::Approx(0.0).margin(1e-10));
    }

    const auto te = solver.solve_spectrum_only();
    const double te_R = std::norm(s.S11(te0, te0)) + std::norm(s.S11(tm0, te0));
    const double te_T = std::norm(s.S21(te0, te0)) + std::norm(s.S21(tm0, te0));
    REQUIRE(te.R_total == Catch::Approx(te_R).margin(1e-10));
    REQUIRE(te.T_total == Catch::Approx(te_T).margin(1e-10));

    solver.set_polarization(Polarization::TM);
    const auto tm = solver.solve_spectrum_only();
    const double tm_R = std::norm(s.S11(te0, tm0)) + std::norm(s.S11(tm0, tm0));
    const double tm_T = std::norm(s.S21(te0, tm0)) + std::norm(s.S21(tm0, tm0));
    REQUIRE(tm.R_total == Catch::Approx(tm_R).margin(1e-10));
    REQUIRE(tm.T_total == Catch::Approx(tm_T).margin(1e-10));
}

TEST_CASE("batch spectra with periodic layers reuse wavelength caches consistently") {
    using namespace rcwa;

    const Material air = Material::vacuum();
    const Material dielectric = Material::constant("dielectric", {2.25, 0.0});

    PatternedLayer2D layer;
    layer.background = air;
    layer.period_x_um = 1.0;
    layer.period_y_um = 1.0;
    layer.thickness_um = 0.25;
    layer.regions.push_back(PatternRegion::rectangle(
        dielectric,
        {0.0, 0.0},
        0.0,
        {0.18, 0.28}));

    RcwaSolver solver;
    solver.set_harmonic_orders(1, 1, LatticeTruncation::Circular);
    solver.set_superstrate(air);
    solver.set_substrate(air);
    solver.set_polarization(Polarization::TE);
    solver.add_patterned_layer_2d(layer);

    const auto batch = solver.solve_spectrum_batch_for_angles(
        std::vector<double>{12.0, -12.0},
        0.0,
        std::vector<double>{0.9, 1.0},
        {Polarization::TE, Polarization::TM},
        2);
    REQUIRE(batch.size() == 8);

    for (std::size_t angle_index = 0; angle_index < 2; ++angle_index) {
        for (std::size_t iw = 0; iw < 2; ++iw) {
            RcwaSolver point_solver = solver;
            point_solver.set_incidence(angle_index == 0 ? 12.0 : -12.0, 0.0);
            point_solver.set_wavelength(iw == 0 ? 0.9 : 1.0);
            const auto point_results = point_solver.solve_spectrum_only_for_polarizations(
                {Polarization::TE, Polarization::TM});
            const std::size_t offset = (angle_index * 2 + iw) * 2;
            REQUIRE(batch[offset].R_total ==
                    Catch::Approx(point_results[0].R_total).margin(1e-12));
            REQUIRE(batch[offset].T_total ==
                    Catch::Approx(point_results[0].T_total).margin(1e-12));
            REQUIRE(batch[offset + 1].R_total ==
                    Catch::Approx(point_results[1].R_total).margin(1e-12));
            REQUIRE(batch[offset + 1].T_total ==
                    Catch::Approx(point_results[1].T_total).margin(1e-12));
        }
    }
}

TEST_CASE("single-angle periodic spectrum batches reuse wavelength caches consistently") {
    using namespace rcwa;

    const Material air = Material::vacuum();
    const Material dielectric = Material::constant("dielectric", {2.25, 0.0});

    PatternedLayer2D layer;
    layer.background = air;
    layer.period_x_um = 1.0;
    layer.period_y_um = 1.0;
    layer.thickness_um = 0.25;
    layer.regions.push_back(PatternRegion::rectangle(
        dielectric,
        {0.0, 0.0},
        0.0,
        {0.18, 0.28}));

    RcwaSolver solver;
    solver.set_harmonic_orders(1, 1, LatticeTruncation::Circular);
    solver.set_superstrate(air);
    solver.set_substrate(air);
    solver.set_polarization(Polarization::TE);
    solver.add_patterned_layer_2d(layer);

    const std::vector<double> wavelengths{0.9, 1.0};
    const auto batch = solver.solve_spectrum_batch_only(
        wavelengths,
        {Polarization::TE, Polarization::TM},
        2);
    REQUIRE(batch.size() == 4);

    for (std::size_t iw = 0; iw < wavelengths.size(); ++iw) {
        RcwaSolver point_solver = solver;
        point_solver.set_wavelength(wavelengths[iw]);
        const auto point_results = point_solver.solve_spectrum_only_for_polarizations(
            {Polarization::TE, Polarization::TM});
        REQUIRE(batch[2 * iw].R_total ==
                Catch::Approx(point_results[0].R_total).margin(1e-12));
        REQUIRE(batch[2 * iw].T_total ==
                Catch::Approx(point_results[0].T_total).margin(1e-12));
        REQUIRE(batch[2 * iw + 1].R_total ==
                Catch::Approx(point_results[1].R_total).margin(1e-12));
        REQUIRE(batch[2 * iw + 1].T_total ==
                Catch::Approx(point_results[1].T_total).margin(1e-12));
    }

    const std::vector<SpectrumAnglePolarization> requests{
        {12.0, Polarization::TE},
        {12.0, Polarization::TM},
    };
    const auto angle_batch = solver.solve_spectrum_batch_for_angle_polarizations(
        requests,
        0.0,
        wavelengths,
        2);
    REQUIRE(angle_batch.size() == requests.size() * wavelengths.size());

    for (std::size_t iw = 0; iw < wavelengths.size(); ++iw) {
        RcwaSolver point_solver = solver;
        point_solver.set_incidence(12.0, 0.0);
        point_solver.set_wavelength(wavelengths[iw]);
        const auto point_results = point_solver.solve_spectrum_only_for_polarizations(
            {Polarization::TE, Polarization::TM});
        for (std::size_t request_index = 0; request_index < requests.size(); ++request_index) {
            const auto& row = angle_batch[request_index * wavelengths.size() + iw];
            REQUIRE(row.R_total ==
                    Catch::Approx(point_results[request_index].R_total).margin(1e-12));
            REQUIRE(row.T_total ==
                    Catch::Approx(point_results[request_index].T_total).margin(1e-12));
        }
    }
}

TEST_CASE("uniform limit of patterned grating matches uniform tensor layer") {
    using namespace rcwa;

    Tensor3 eps = Tensor3::diagonal({2.25, 0.0}, {2.56, 0.0}, {2.89, 0.0});
    eps(0, 1) = {0.04, 0.0};
    eps(1, 0) = {0.04, 0.0};
    eps(0, 2) = {0.12, 0.0};
    eps(2, 0) = {0.12, 0.0};

    RcwaSolver uniform;
    uniform.set_wavelength(1.0);
    uniform.set_incidence(20.0, 0.0);
    uniform.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    uniform.set_superstrate(Material::vacuum());
    uniform.set_substrate(Material::vacuum());
    uniform.set_polarization(Polarization::TE);
    uniform.add_uniform_layer(Material::anisotropic("uniform tensor", eps), 0.3);
    const auto ru = uniform.solve();

    GratingLayer g;
    g.material_ridge = Material::anisotropic("same tensor ridge", eps);
    g.material_groove = Material::anisotropic("same tensor groove", eps);
    g.fill_factor = 0.5;
    g.period_um = 1.0;
    g.thickness_um = 0.3;

    RcwaSolver grating;
    grating.set_wavelength(1.0);
    grating.set_incidence(20.0, 0.0);
    grating.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    grating.set_superstrate(Material::vacuum());
    grating.set_substrate(Material::vacuum());
    grating.set_polarization(Polarization::TE);
    grating.add_grating_layer(g);
    const auto rg = grating.solve();
    REQUIRE(rg.conservation == Catch::Approx(1.0).margin(1e-7));
    REQUIRE(rg.R_total == Catch::Approx(ru.R_total).margin(1e-6));
    REQUIRE(rg.T_total == Catch::Approx(ru.T_total).margin(1e-6));
}

TEST_CASE("adaptive tapered grating expands to midpoint lamellar slices") {
    using namespace rcwa;

    const Material air = Material::vacuum();
    const Material silicon = Material::constant("Si", {12.25, 0.0});

    REQUIRE(adaptive_tapered_grating_slice_count(0.2, 0.6, 0.11, 2, 16) == 4);
    REQUIRE(adaptive_tapered_grating_midpoint_fill(0.2, 0.6, 0, 4) ==
            Catch::Approx(0.25).margin(1e-12));
    REQUIRE(adaptive_tapered_grating_midpoint_fill(0.2, 0.6, 3, 4) ==
            Catch::Approx(0.55).margin(1e-12));
    REQUIRE(throws_containing(
        [] {
            (void)adaptive_tapered_grating_slice_count(0.2, 0.6, 0.0, 1, 16);
        },
        "fill_step_tolerance"));

    AdaptiveTaperedGratingLayer tapered;
    tapered.material_ridge = silicon;
    tapered.material_groove = air;
    tapered.top_fill_factor = 0.2;
    tapered.bottom_fill_factor = 0.6;
    tapered.period_um = 0.7;
    tapered.period_y_um = 0.7;
    tapered.ridge_offset_um = 0.08;
    tapered.thickness_um = 0.4;
    tapered.fill_step_tolerance = 0.11;
    tapered.min_slices = 2;
    tapered.max_slices = 16;

    const auto slices = expand_adaptive_tapered_grating_layer(tapered);
    REQUIRE(slices.size() == 4);
    REQUIRE(slices.front().thickness_um == Catch::Approx(0.1).margin(1e-12));
    REQUIRE(slices.front().fill_factor == Catch::Approx(0.25).margin(1e-12));
    REQUIRE(slices.front().ridge_offset_um == Catch::Approx(0.08).margin(1e-12));
    REQUIRE(slices.back().fill_factor == Catch::Approx(0.55).margin(1e-12));
    REQUIRE(slices.back().ridge_offset_um == Catch::Approx(0.08).margin(1e-12));

    RcwaSolver adaptive;
    adaptive.set_wavelength(1.0);
    adaptive.set_incidence(11.0, 0.0);
    adaptive.set_harmonic_orders(2, 0, LatticeTruncation::Parallelogramic);
    adaptive.set_superstrate(air);
    adaptive.set_substrate(air);
    adaptive.set_polarization(Polarization::TE);
    adaptive.add_adaptive_tapered_grating_layer(tapered);
    const auto ra = adaptive.solve();

    RcwaSolver manual;
    manual.set_wavelength(1.0);
    manual.set_incidence(11.0, 0.0);
    manual.set_harmonic_orders(2, 0, LatticeTruncation::Parallelogramic);
    manual.set_superstrate(air);
    manual.set_substrate(air);
    manual.set_polarization(Polarization::TE);
    for (const auto& slice : slices) {
        manual.add_grating_layer(slice);
    }
    const auto rm = manual.solve();

    REQUIRE(ra.N == rm.N);
    REQUIRE(ra.R_total == Catch::Approx(rm.R_total).margin(1e-12));
    REQUIRE(ra.T_total == Catch::Approx(rm.T_total).margin(1e-12));
    REQUIRE(ra.conservation == Catch::Approx(1.0).margin(1e-7));
}

TEST_CASE("adaptive profiled grating allocates slices over nonlinear fill profiles") {
    using namespace rcwa;

    const Material air = Material::vacuum();
    const Material silicon = Material::constant("Si", {12.25, 0.0});
    const std::vector<FillFactorProfilePoint> profile{
        {0.0, 0.2},
        {0.25, 0.5},
        {1.0, 0.35},
    };

    REQUIRE(adaptive_profiled_grating_slice_count(profile, 0.11, 2, 16) == 5);
    REQUIRE(adaptive_profiled_grating_fill_at(profile, 0.125) ==
            Catch::Approx(0.35).margin(1e-12));
    REQUIRE(adaptive_profiled_grating_fill_at(profile, 0.625) ==
            Catch::Approx(0.425).margin(1e-12));
    REQUIRE(throws_containing(
        [&] {
            (void)adaptive_profiled_grating_slice_count(
                {{0.0, 0.2}, {0.5, 0.4}},
                0.1,
                1,
                8);
        },
        "end at 1"));

    AdaptiveProfiledGratingLayer profiled;
    profiled.material_ridge = silicon;
    profiled.material_groove = air;
    profiled.fill_profile = profile;
    profiled.period_um = 0.7;
    profiled.period_y_um = 0.7;
    profiled.ridge_offset_um = -0.06;
    profiled.thickness_um = 0.4;
    profiled.fill_step_tolerance = 0.11;
    profiled.min_slices = 2;
    profiled.max_slices = 16;

    const auto slices = expand_adaptive_profiled_grating_layer(profiled);
    REQUIRE(slices.size() == 5);
    REQUIRE(slices[0].thickness_um == Catch::Approx(0.4 * 0.25 / 3.0).margin(1e-12));
    REQUIRE(slices[0].fill_factor == Catch::Approx(0.25).margin(1e-12));
    REQUIRE(slices[0].ridge_offset_um == Catch::Approx(-0.06).margin(1e-12));
    REQUIRE(slices[2].fill_factor == Catch::Approx(0.45).margin(1e-12));
    REQUIRE(slices[3].thickness_um == Catch::Approx(0.4 * 0.75 / 2.0).margin(1e-12));
    REQUIRE(slices[4].fill_factor == Catch::Approx(0.3875).margin(1e-12));
    REQUIRE(slices[4].ridge_offset_um == Catch::Approx(-0.06).margin(1e-12));

    RcwaSolver adaptive;
    adaptive.set_wavelength(1.0);
    adaptive.set_incidence(9.0, 0.0);
    adaptive.set_harmonic_orders(2, 0, LatticeTruncation::Parallelogramic);
    adaptive.set_superstrate(air);
    adaptive.set_substrate(air);
    adaptive.set_polarization(Polarization::TM);
    adaptive.add_adaptive_profiled_grating_layer(profiled);
    const auto ra = adaptive.solve();

    RcwaSolver manual;
    manual.set_wavelength(1.0);
    manual.set_incidence(9.0, 0.0);
    manual.set_harmonic_orders(2, 0, LatticeTruncation::Parallelogramic);
    manual.set_superstrate(air);
    manual.set_substrate(air);
    manual.set_polarization(Polarization::TM);
    for (const auto& slice : slices) {
        manual.add_grating_layer(slice);
    }
    const auto rm = manual.solve();

    REQUIRE(ra.N == rm.N);
    REQUIRE(ra.R_total == Catch::Approx(rm.R_total).margin(1e-12));
    REQUIRE(ra.T_total == Catch::Approx(rm.T_total).margin(1e-12));
    REQUIRE(ra.conservation == Catch::Approx(1.0).margin(1e-7));
}

TEST_CASE("anisotropic grating and lossy metal cases are stable") {
    using namespace rcwa;

    Tensor3 eps_ridge = Tensor3::diagonal({2.25, 0.0}, {2.56, 0.0}, {2.89, 0.0});
    eps_ridge(0, 1) = {0.04, 0.0};
    eps_ridge(1, 0) = {0.04, 0.0};
    eps_ridge(0, 2) = {0.36, 0.0};
    eps_ridge(2, 0) = {0.36, 0.0};
    eps_ridge(1, 2) = {0.16, 0.0};
    eps_ridge(2, 1) = {0.16, 0.0};

    GratingLayer g;
    g.material_ridge = Material::anisotropic("biaxial ridge", eps_ridge);
    g.material_groove = Material::anisotropic("air groove tensor", Tensor3::isotropic({1.0, 0.0}));
    g.fill_factor = 0.5;
    g.period_um = 1.0;
    g.thickness_um = 0.4;

    RcwaSolver grating;
    grating.set_wavelength(1.0);
    grating.set_incidence(30.0, 0.0);
    grating.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    grating.set_superstrate(Material::vacuum());
    grating.set_substrate(Material::vacuum());
    grating.set_polarization(Polarization::TE);
    grating.add_grating_layer(g);
    const auto rg = grating.solve();
    REQUIRE(std::isfinite(rg.R_total));
    REQUIRE(std::isfinite(rg.T_total));
    REQUIRE(rg.conservation == Catch::Approx(1.0).margin(1e-6));

    RcwaSolver metal;
    metal.set_wavelength(15.0);
    metal.set_incidence(26.0, 0.0);
    metal.set_harmonic_orders(0, 0, LatticeTruncation::Parallelogramic);
    metal.set_superstrate(Material::vacuum());
    metal.set_substrate(Material::vacuum());
    metal.set_polarization(Polarization::TM);
    metal.add_uniform_layer(Material::constant("lossy metal", {-100.0, 10.0}), 1.0);
    const auto rm = metal.solve();
    REQUIRE(std::isfinite(rm.R_total));
    REQUIRE(std::isfinite(rm.T_total));
}

TEST_CASE("lamellar grating uses the same Li factorization in 1D and 2D harmonic grids") {
    using namespace rcwa;

    Tensor3 eps_ridge = Tensor3::diagonal({2.25, 0.0}, {2.56, 0.0}, {2.89, 0.0});
    eps_ridge(0, 1) = {0.04, 0.0};
    eps_ridge(1, 0) = {0.04, 0.0};
    eps_ridge(0, 2) = {0.36, 0.0};
    eps_ridge(2, 0) = {0.36, 0.0};
    eps_ridge(1, 2) = {0.16, 0.0};
    eps_ridge(2, 1) = {0.16, 0.0};

    GratingLayer g;
    g.material_ridge = Material::anisotropic("biaxial ridge", eps_ridge);
    g.material_groove = Material::vacuum();
    g.fill_factor = 0.5;
    g.period_um = 1.0;
    g.period_y_um = 1.0;
    g.thickness_um = 0.4;

    RcwaSolver one_dimensional;
    one_dimensional.set_wavelength(1.0);
    one_dimensional.set_incidence(25.0, 17.0);
    one_dimensional.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    one_dimensional.set_superstrate(Material::vacuum());
    one_dimensional.set_substrate(Material::vacuum());
    one_dimensional.set_polarization(Polarization::TE);
    one_dimensional.add_grating_layer(g);
    const auto r1 = one_dimensional.solve();

    RcwaSolver lifted_to_2d;
    lifted_to_2d.set_wavelength(1.0);
    lifted_to_2d.set_incidence(25.0, 17.0);
    lifted_to_2d.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    lifted_to_2d.set_superstrate(Material::vacuum());
    lifted_to_2d.set_substrate(Material::vacuum());
    lifted_to_2d.set_polarization(Polarization::TE);
    lifted_to_2d.add_grating_layer(g);
    const auto r2 = lifted_to_2d.solve();

    REQUIRE(r2.N == 9);
    REQUIRE(r2.R_total == Catch::Approx(r1.R_total).margin(1e-7));
    REQUIRE(r2.T_total == Catch::Approx(r1.T_total).margin(1e-7));
}

TEST_CASE("y-only sampled tensor layers use y-normal Li factorization") {
    using namespace rcwa;

    const auto basis = make_harmonic_basis_orders(1, 1, LatticeTruncation::Parallelogramic);
    Tensor3 eps_ridge = Tensor3::diagonal({2.25, 0.0}, {3.24, 0.0}, {2.89, 0.0});

    std::vector<Tensor3> eps_samples(25, Tensor3::isotropic({1.0, 0.0}));
    std::vector<Tensor3> mu_samples(25, Tensor3::isotropic({1.0, 0.0}));
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 5; ++x) {
            if (y == 1 || y == 2) {
                eps_samples[static_cast<std::size_t>(y * 5 + x)] = eps_ridge;
            }
        }
    }

    const TensorFourierMatrices tensors = tensor_fourier_matrices_from_samples_2d(
        eps_samples,
        mu_samples,
        5,
        5,
        basis);

    std::vector<Tensor3> inv_eyy_samples;
    inv_eyy_samples.reserve(eps_samples.size());
    for (const Tensor3& eps : eps_samples) {
        inv_eyy_samples.push_back(Tensor3::isotropic(Complex{1.0, 0.0} / eps(1, 1)));
    }
    const TensorFourierMatrices inv_eyy_tensors = tensor_fourier_matrices_from_samples_2d(
        inv_eyy_samples,
        mu_samples,
        5,
        5,
        basis);

    require_matrix_close(tensors.li_eps_q[0][0], tensors.eps[0][0], 1e-12);
    require_matrix_close(
        tensors.li_eps_q[1][1],
        inverse(inv_eyy_tensors.eps[0][0]),
        1e-12);
    require_matrix_close(tensors.li_eps_q[2][2], tensors.eps[2][2], 1e-12);
    REQUIRE(max_abs(tensors.li_eps_q[1][1] - tensors.eps[1][1]) > 1e-3);

    PeriodicLayer2D sampled;
    sampled.sample_count_x = 5;
    sampled.sample_count_y = 5;
    sampled.period_x_um = 1.0;
    sampled.period_y_um = 1.0;
    sampled.thickness_um = 0.2;
    sampled.cells.reserve(25);
    for (const Tensor3& eps : eps_samples) {
        sampled.cells.push_back(Material::anisotropic("sampled tensor", eps));
    }

    RcwaSolver solver;
    solver.set_wavelength(0.9);
    solver.set_incidence(13.0, 9.0);
    solver.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    solver.set_superstrate(Material::vacuum());
    solver.set_substrate(Material::vacuum());
    solver.add_periodic_layer_2d(sampled);
    const auto result = solver.solve();
    REQUIRE(std::isfinite(result.R_total));
    REQUIRE(std::isfinite(result.T_total));
    REQUIRE(result.conservation == Catch::Approx(1.0).margin(1e-6));
}

TEST_CASE("binary 1D grating matches the equivalent centered rectangle layer") {
    using namespace rcwa;

    const Material air = Material::vacuum();
    const Material dielectric = Material::constant("ridge", {3.24, 0.0});
    const Real period_x = 1.3;
    const Real period_y = 0.9;
    const Real fill = 0.37;
    const Real thickness = 0.28;
    const Real wavelength = 0.82;
    const auto basis = make_harmonic_basis_orders(
        2,
        1,
        LatticeTruncation::Parallelogramic);

    const auto [eps_ridge, mu_ridge] = dielectric.tensors(wavelength);
    const auto [eps_groove, mu_groove] = air.tensors(wavelength);
    const TensorFourierMatrices grating_tensors =
        tensor_fourier_matrices_binary_grating(
            fill,
            eps_ridge,
            eps_groove,
            mu_ridge,
            mu_groove,
            basis);

    PatternedLayer2D rectangle;
    rectangle.background = air;
    rectangle.period_x_um = period_x;
    rectangle.period_y_um = period_y;
    rectangle.thickness_um = thickness;
    rectangle.regions.push_back(PatternRegion::rectangle(
        dielectric,
        {0.0, 0.0},
        0.0,
        {0.5 * fill * period_x, 0.5 * period_y}));
    const TensorFourierMatrices rectangle_tensors =
        tensor_fourier_matrices_patterned_layer_2d(rectangle, basis, wavelength);

    require_matrix_close(grating_tensors.eps[0][0], rectangle_tensors.eps[0][0], 1e-12);
    require_matrix_close(grating_tensors.eps[1][1], rectangle_tensors.eps[1][1], 1e-12);
    require_matrix_close(grating_tensors.eps[2][2], rectangle_tensors.eps[2][2], 1e-12);
    require_matrix_close(grating_tensors.mu[0][0], rectangle_tensors.mu[0][0], 1e-12);
    require_matrix_close(grating_tensors.li_eps_q[1][1], rectangle_tensors.eps[1][1], 1e-12);
    require_matrix_close(grating_tensors.li_eps_q[2][2], rectangle_tensors.eps[2][2], 1e-12);
    require_matrix_close(grating_tensors.li_mu_q[1][1], rectangle_tensors.mu[1][1], 1e-12);
    require_matrix_close(grating_tensors.li_mu_q[2][2], rectangle_tensors.mu[2][2], 1e-12);

    GratingLayer grating;
    grating.material_ridge = dielectric;
    grating.material_groove = air;
    grating.fill_factor = fill;
    grating.period_um = period_x;
    grating.period_y_um = period_y;
    grating.thickness_um = thickness;

    RcwaSolver native;
    native.set_wavelength(wavelength);
    native.set_incidence(17.0, 0.0);
    native.set_harmonic_orders(2, 0, LatticeTruncation::Parallelogramic);
    native.set_superstrate(air);
    native.set_substrate(air);
    native.set_polarization(Polarization::TE);
    native.add_grating_layer(grating);
    const auto rn = native.solve();

    RcwaSolver patterned;
    patterned.set_wavelength(wavelength);
    patterned.set_incidence(17.0, 0.0);
    patterned.set_harmonic_orders(2, 0, LatticeTruncation::Parallelogramic);
    patterned.set_superstrate(air);
    patterned.set_substrate(air);
    patterned.set_polarization(Polarization::TE);
    patterned.add_patterned_layer_2d(rectangle);
    const auto rp = patterned.solve();

    REQUIRE(rn.N == rp.N);
    REQUIRE(rn.R_total == Catch::Approx(rp.R_total).margin(1e-10));
    REQUIRE(rn.T_total == Catch::Approx(rp.T_total).margin(1e-10));
    REQUIRE(rn.conservation == Catch::Approx(1.0).margin(1e-8));
}

TEST_CASE("binary 1D grating offset matches the equivalent shifted rectangle layer") {
    using namespace rcwa;

    const Material air = Material::vacuum();
    const Material dielectric = Material::constant("shifted ridge", {3.24, 0.0});
    const Real period_x = 1.3;
    const Real period_y = 0.9;
    const Real fill = 0.37;
    const Real ridge_offset = 0.17;
    const Real thickness = 0.28;
    const Real wavelength = 0.82;
    const auto basis = make_harmonic_basis_orders(
        2,
        1,
        LatticeTruncation::Parallelogramic);

    const auto [eps_ridge, mu_ridge] = dielectric.tensors(wavelength);
    const auto [eps_groove, mu_groove] = air.tensors(wavelength);
    const TensorFourierMatrices grating_tensors =
        tensor_fourier_matrices_binary_grating(
            fill,
            eps_ridge,
            eps_groove,
            mu_ridge,
            mu_groove,
            basis,
            ridge_offset / period_x);

    PatternedLayer2D rectangle;
    rectangle.background = air;
    rectangle.period_x_um = period_x;
    rectangle.period_y_um = period_y;
    rectangle.thickness_um = thickness;
    rectangle.regions.push_back(PatternRegion::rectangle(
        dielectric,
        {ridge_offset, 0.0},
        0.0,
        {0.5 * fill * period_x, 0.5 * period_y}));
    const TensorFourierMatrices rectangle_tensors =
        tensor_fourier_matrices_patterned_layer_2d(rectangle, basis, wavelength);

    require_matrix_close(grating_tensors.eps[0][0], rectangle_tensors.eps[0][0], 1e-12);
    require_matrix_close(grating_tensors.eps[1][1], rectangle_tensors.eps[1][1], 1e-12);
    require_matrix_close(grating_tensors.eps[2][2], rectangle_tensors.eps[2][2], 1e-12);
    require_matrix_close(grating_tensors.mu[0][0], rectangle_tensors.mu[0][0], 1e-12);
    require_matrix_close(grating_tensors.li_eps_q[0][0], rectangle_tensors.li_eps_q[0][0], 1e-10);
    require_matrix_close(grating_tensors.li_eps_q[1][1], rectangle_tensors.li_eps_q[1][1], 1e-12);
    require_matrix_close(grating_tensors.li_eps_q[2][2], rectangle_tensors.li_eps_q[2][2], 1e-12);
    require_matrix_close(grating_tensors.li_mu_q[0][0], rectangle_tensors.li_mu_q[0][0], 1e-10);
    require_matrix_close(grating_tensors.li_mu_q[1][1], rectangle_tensors.li_mu_q[1][1], 1e-12);
    require_matrix_close(grating_tensors.li_mu_q[2][2], rectangle_tensors.li_mu_q[2][2], 1e-12);

    GratingLayer grating;
    grating.material_ridge = dielectric;
    grating.material_groove = air;
    grating.fill_factor = fill;
    grating.period_um = period_x;
    grating.period_y_um = period_y;
    grating.ridge_offset_um = ridge_offset;
    grating.thickness_um = thickness;

    RcwaSolver native;
    native.set_wavelength(wavelength);
    native.set_incidence(17.0, 0.0);
    native.set_harmonic_orders(2, 0, LatticeTruncation::Parallelogramic);
    native.set_superstrate(air);
    native.set_substrate(air);
    native.set_polarization(Polarization::TE);
    native.add_grating_layer(grating);
    const auto rn = native.solve();

    RcwaSolver patterned;
    patterned.set_wavelength(wavelength);
    patterned.set_incidence(17.0, 0.0);
    patterned.set_harmonic_orders(2, 0, LatticeTruncation::Parallelogramic);
    patterned.set_superstrate(air);
    patterned.set_substrate(air);
    patterned.set_polarization(Polarization::TE);
    patterned.add_patterned_layer_2d(rectangle);
    const auto rp = patterned.solve();

    REQUIRE(rn.N == rp.N);
    REQUIRE(rn.R_total == Catch::Approx(rp.R_total).margin(1e-10));
    REQUIRE(rn.T_total == Catch::Approx(rp.T_total).margin(1e-10));
    REQUIRE(rn.conservation == Catch::Approx(1.0).margin(1e-8));
}

TEST_CASE("multi-strip full-height grating uses analytic lamellar Fourier blocks") {
    using namespace rcwa;

    const Material air = Material::vacuum();
    const Material metal = Material::constant("metal", {-80.0, 7.0});
    const Real period_x = 8.8;
    const Real period_y = 8.8;
    const Real w1 = 1.76;
    const Real gap = 3.168;
    const Real w2 = 2.2;
    const auto basis = make_harmonic_basis_orders(2, 0, LatticeTruncation::Parallelogramic);

    PatternedLayer2D single;
    single.background = air;
    single.period_x_um = period_x;
    single.period_y_um = period_y;
    single.thickness_um = 0.55;
    single.regions.push_back(PatternRegion::rectangle(
        metal,
        {0.0, 0.0},
        0.0,
        {0.5 * w1, 0.5 * period_y}));
    const auto single_pattern = tensor_fourier_matrices_patterned_layer_2d(single, basis, 13.25);
    const auto [eps_metal, mu_metal] = metal.tensors(13.25);
    const auto [eps_air, mu_air] = air.tensors(13.25);
    const auto single_grating = tensor_fourier_matrices_binary_grating(
        w1 / period_x,
        eps_metal,
        eps_air,
        mu_metal,
        mu_air,
        basis);
    require_matrix_close(single_pattern.eps[0][0], single_grating.eps[0][0], 1e-11);
    require_matrix_close(single_pattern.li_eps_q[1][1], single_grating.li_eps_q[1][1], 1e-11);

    PatternedLayer2D four_part;
    four_part.background = air;
    four_part.period_x_um = period_x;
    four_part.period_y_um = period_y;
    four_part.thickness_um = 0.55;
    const Real left = -0.5 * period_x;
    four_part.regions.push_back(PatternRegion::rectangle(
        metal,
        {left + 0.5 * w1, 0.0},
        0.0,
        {0.5 * w1, 0.5 * period_y}));
    four_part.regions.push_back(PatternRegion::rectangle(
        metal,
        {left + w1 + gap + 0.5 * w2, 0.0},
        0.0,
        {0.5 * w2, 0.5 * period_y}));
    const auto four_part_tensors =
        tensor_fourier_matrices_patterned_layer_2d(four_part, basis, 13.25);
    REQUIRE(four_part_tensors.eps[0][0].rows() == basis.size());
    REQUIRE(four_part_tensors.li_eps_q[0][0].rows() == basis.size());

    RcwaSolver solver;
    solver.set_wavelength(13.25);
    solver.set_incidence(25.0, 0.0);
    solver.set_harmonic_orders(2, 0, LatticeTruncation::Parallelogramic);
    solver.set_superstrate(air);
    solver.set_substrate(air);
    solver.set_polarization(Polarization::TM);
    solver.add_patterned_layer_2d(four_part);
    const auto result = solver.solve();
    REQUIRE(std::isfinite(result.R_total));
    REQUIRE(std::isfinite(result.T_total));
}

TEST_CASE("tensor permeability patterned layers solve instead of using scalar-mu shortcuts") {
    using namespace rcwa;

    Tensor3 eps = Tensor3::diagonal({2.25, 0.0}, {2.56, 0.0}, {2.89, 0.0});
    Tensor3 mu = Tensor3::diagonal({1.0, 0.0}, {1.1, 0.0}, {0.95, 0.0});
    mu(0, 2) = {0.02, 0.0};
    mu(2, 0) = {0.02, 0.0};

    GratingLayer magnetic_grating;
    magnetic_grating.material_ridge = Material::anisotropic("tensor mu ridge", eps, mu);
    magnetic_grating.material_groove = Material::anisotropic("scalar mu groove", eps);
    magnetic_grating.fill_factor = 0.5;
    magnetic_grating.period_um = 1.0;
    magnetic_grating.thickness_um = 0.2;

    RcwaSolver grating_solver;
    grating_solver.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    grating_solver.set_superstrate(Material::vacuum());
    grating_solver.set_substrate(Material::vacuum());
    grating_solver.add_grating_layer(magnetic_grating);
    const auto grating_result = grating_solver.solve();
    REQUIRE(std::isfinite(grating_result.R_total));
    REQUIRE(std::isfinite(grating_result.T_total));
    REQUIRE(grating_result.conservation == Catch::Approx(1.0).margin(1e-6));

    PatternedLayer2D patterned;
    patterned.background = Material::vacuum();
    patterned.period_x_um = 1.0;
    patterned.period_y_um = 1.0;
    patterned.thickness_um = 0.16;
    patterned.regions.push_back(PatternRegion::rectangle(
        Material::anisotropic("tensor mu rectangle", eps, mu),
        {0.0, 0.0},
        0.0,
        {0.22, 0.18}));
    const auto basis = make_harmonic_basis_orders(1, 1, LatticeTruncation::Parallelogramic);
    REQUIRE(recommended_pattern_sample_count(patterned, basis, 0.92) >= 129);
    const auto default_sampled = sample_patterned_layer_2d(patterned, basis, 0.92);
    REQUIRE(default_sampled.sample_count_x >= 129);
    REQUIRE(default_sampled.sample_count_y >= 129);
    patterned.sample_count_x = 33;
    patterned.sample_count_y = 35;
    const auto user_sampled = sample_patterned_layer_2d(patterned, basis, 0.92);
    REQUIRE(user_sampled.sample_count_x == 33);
    REQUIRE(user_sampled.sample_count_y == 35);
    patterned.sample_count_x = 0;
    patterned.sample_count_y = 0;

    RcwaSolver patterned_solver;
    patterned_solver.set_wavelength(0.92);
    patterned_solver.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    patterned_solver.set_superstrate(Material::vacuum());
    patterned_solver.set_substrate(Material::vacuum());
    patterned_solver.add_patterned_layer_2d(patterned);
    const auto patterned_result = patterned_solver.solve();
    REQUIRE(std::isfinite(patterned_result.R_total));
    REQUIRE(std::isfinite(patterned_result.T_total));
    REQUIRE(patterned_result.conservation == Catch::Approx(1.0).margin(1e-6));
}

TEST_CASE("tensor permeability grating matches fixed numerical benchmark") {
    using namespace rcwa;

    Tensor3 eps = Tensor3::diagonal({2.25, 0.0}, {2.56, 0.0}, {2.89, 0.0});
    eps(0, 2) = {0.05, 0.0};
    eps(2, 0) = {0.05, 0.0};
    Tensor3 mu = Tensor3::diagonal({1.05, 0.0}, {1.12, 0.0}, {0.97, 0.0});
    mu(0, 2) = {0.02, 0.0};
    mu(2, 0) = {0.02, 0.0};

    GratingLayer grating;
    grating.material_ridge = Material::anisotropic("magnetic benchmark ridge", eps, mu);
    grating.material_groove = Material::vacuum();
    grating.fill_factor = 0.45;
    grating.period_um = 1.0;
    grating.period_y_um = 1.0;
    grating.thickness_um = 0.16;

    RcwaSolver solver;
    solver.set_wavelength(1.0);
    solver.set_incidence(7.0, 0.0);
    solver.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    solver.set_superstrate(Material::vacuum());
    solver.set_substrate(Material::vacuum());
    solver.set_polarization(Polarization::TE);
    solver.add_grating_layer(grating);
    const auto result = solver.solve();
    REQUIRE(result.R_total == Catch::Approx(0.15265524353243431).margin(1e-11));
    REQUIRE(result.T_total == Catch::Approx(0.8473447564675656).margin(1e-11));
    REQUIRE(result.conservation == Catch::Approx(1.0).margin(1e-12));
}

TEST_CASE("invalid lattice inputs are rejected") {
    using namespace rcwa;

    PeriodicLayer2D under_sampled;
    under_sampled.sample_count_x = 3;
    under_sampled.sample_count_y = 5;
    under_sampled.period_x_um = 1.0;
    under_sampled.period_y_um = 1.0;
    under_sampled.thickness_um = 0.1;
    under_sampled.cells.assign(15, Material::vacuum());
    RcwaSolver sampled_solver;
    sampled_solver.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    sampled_solver.add_periodic_layer_2d(under_sampled);
    REQUIRE(throws_containing([&] { (void)sampled_solver.solve(); }, "sampling"));

    GratingLayer g;
    g.material_ridge = Material::constant("hi", {2.25, 0.0});
    g.material_groove = Material::vacuum();
    g.period_um = 1.0;
    g.period_y_um = 1.0;
    PeriodicLayer2D p;
    p.sample_count_x = 5;
    p.sample_count_y = 5;
    p.period_x_um = 1.1;
    p.period_y_um = 1.0;
    p.thickness_um = 0.1;
    p.cells.assign(25, Material::vacuum());
    RcwaSolver mixed;
    mixed.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    mixed.add_grating_layer(g);
    mixed.add_periodic_layer_2d(p);
    REQUIRE(throws_containing([&] { (void)mixed.solve(); }, "lattice"));
}

TEST_CASE("invalid global solve parameters are rejected before computation") {
    using namespace rcwa;

    RcwaSolver bad_wavelength;
    bad_wavelength.set_wavelength(0.0);
    REQUIRE(throws_containing([&] { (void)bad_wavelength.solve(); }, "wavelength"));

    RcwaSolver bad_angle;
    bad_angle.set_incidence(std::numeric_limits<double>::quiet_NaN(), 0.0);
    REQUIRE(throws_containing([&] { (void)bad_angle.solve(); }, "theta_deg"));

    RcwaSolver bad_harmonics;
    bad_harmonics.set_harmonic_count(0, LatticeTruncation::Parallelogramic);
    REQUIRE(throws_containing([&] { (void)bad_harmonics.solve(); }, "harmonic count"));
}

TEST_CASE("2D sampled layer cell count is validated without integer overflow") {
    using namespace rcwa;

    PeriodicLayer2D huge;
    huge.sample_count_x = 50000;
    huge.sample_count_y = 50000;
    huge.period_x_um = 1.0;
    huge.period_y_um = 1.0;
    huge.thickness_um = 0.1;
    huge.cells.assign(1, Material::vacuum());

    RcwaSolver solver;
    solver.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    solver.add_periodic_layer_2d(huge);
    REQUIRE(throws_containing([&] { (void)solver.solve(); }, "cells size"));
}

TEST_CASE("sampled 2D periodic layers are finite and match uniform limit") {
    using namespace rcwa;

    PeriodicLayer2D layer;
    layer.sample_count_x = 5;
    layer.sample_count_y = 5;
    layer.period_x_um = 1.0;
    layer.period_y_um = 1.2;
    layer.thickness_um = 0.2;
    layer.cells.reserve(25);
    for (int iy = 0; iy < layer.sample_count_y; ++iy) {
        for (int ix = 0; ix < layer.sample_count_x; ++ix) {
            layer.cells.push_back((ix == iy || ix + iy == 4)
                ? Material::constant("hi", {2.25, 0.0})
                : Material::vacuum());
        }
    }

    RcwaSolver solver;
    solver.set_wavelength(0.8);
    solver.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    solver.set_superstrate(Material::vacuum());
    solver.set_substrate(Material::vacuum());
    solver.set_polarization(Polarization::TE);
    solver.add_periodic_layer_2d(layer);
    const auto r = solver.solve();
    REQUIRE(r.N == 9);
    REQUIRE(r.center_idx == 4);
    REQUIRE(std::isfinite(r.R_total));
    REQUIRE(std::isfinite(r.T_total));
    REQUIRE(std::isfinite(r.conservation));

    Tensor3 eps = Tensor3::diagonal({2.25, 0.0}, {2.56, 0.0}, {2.89, 0.0});
    eps(0, 1) = {0.03, 0.0};
    eps(1, 0) = {0.03, 0.0};
    eps(0, 2) = {0.07, 0.0};
    eps(2, 0) = {0.07, 0.0};
    RcwaSolver uniform;
    uniform.set_wavelength(0.9);
    uniform.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    uniform.set_superstrate(Material::vacuum());
    uniform.set_substrate(Material::vacuum());
    uniform.add_uniform_layer(Material::anisotropic("uniform 3D tensor", eps), 0.18);
    const auto ru = uniform.solve();

    PeriodicLayer2D sampled;
    sampled.sample_count_x = 5;
    sampled.sample_count_y = 5;
    sampled.period_x_um = 1.0;
    sampled.period_y_um = 1.1;
    sampled.thickness_um = 0.18;
    sampled.cells.assign(25, Material::anisotropic("sampled 3D tensor", eps));
    RcwaSolver periodic;
    periodic.set_wavelength(0.9);
    periodic.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    periodic.set_superstrate(Material::vacuum());
    periodic.set_substrate(Material::vacuum());
    periodic.add_periodic_layer_2d(sampled);
    const auto rp = periodic.solve();
    REQUIRE(rp.R_total == Catch::Approx(ru.R_total).margin(1e-7));
    REQUIRE(rp.T_total == Catch::Approx(ru.T_total).margin(1e-7));

    std::vector<Tensor3> eps_samples(sampled.cells.size());
    std::vector<Tensor3> mu_samples(sampled.cells.size());
    for (std::size_t i = 0; i < sampled.cells.size(); ++i) {
        eps_samples[i] = sampled.cells[i].epsilon_tensor(0.9);
        mu_samples[i] = sampled.cells[i].mu_tensor(0.9);
    }
    PrecomputedPeriodicLayer2D precomputed;
    precomputed.tensors = tensor_fourier_matrices_from_samples_2d(
        eps_samples,
        mu_samples,
        sampled.sample_count_x,
        sampled.sample_count_y,
        3,
        3);
    precomputed.period_x_um = sampled.period_x_um;
    precomputed.period_y_um = sampled.period_y_um;
    precomputed.thickness_um = sampled.thickness_um;

    RcwaSolver precomputed_solver;
    precomputed_solver.set_wavelength(0.9);
    precomputed_solver.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    precomputed_solver.set_superstrate(Material::vacuum());
    precomputed_solver.set_substrate(Material::vacuum());
    precomputed_solver.add_precomputed_periodic_layer_2d(precomputed);
    const auto rpre = precomputed_solver.solve();
    REQUIRE(rpre.R_total == Catch::Approx(rp.R_total).margin(1e-10));
    REQUIRE(rpre.T_total == Catch::Approx(rp.T_total).margin(1e-10));
}

TEST_CASE("non-magnetic sampled layers keep uniform mu factorization blocks") {
    using namespace rcwa;

    const auto basis = make_harmonic_basis_orders(2, 2, LatticeTruncation::Parallelogramic);
    PeriodicLayer2D sampled;
    sampled.sample_count_x = 9;
    sampled.sample_count_y = 9;
    sampled.period_x_um = 1.0;
    sampled.period_y_um = 1.0;
    sampled.thickness_um = 0.2;
    sampled.cells.reserve(81);
    for (int iy = 0; iy < sampled.sample_count_y; ++iy) {
        for (int ix = 0; ix < sampled.sample_count_x; ++ix) {
            sampled.cells.push_back((ix == iy || ix + iy == 8)
                ? Material::constant("hi", {3.61, 0.0})
                : Material::vacuum());
        }
    }

    std::vector<Tensor3> eps_samples(sampled.cells.size());
    std::vector<Tensor3> mu_samples(sampled.cells.size());
    for (std::size_t i = 0; i < sampled.cells.size(); ++i) {
        const auto [eps, mu] = sampled.cells[i].tensors(0.9);
        eps_samples[i] = eps;
        mu_samples[i] = mu;
    }
    const TensorFourierMatrices tensors = tensor_fourier_matrices_from_samples_2d(
        eps_samples,
        mu_samples,
        sampled.sample_count_x,
        sampled.sample_count_y,
        basis);

    REQUIRE(max_abs(tensors.eps[0][0] - tensors.mu[0][0]) > 1e-3);
    REQUIRE(max_abs(tensors.li_eps_q[0][0] - tensors.eps[0][0]) > 1e-3);
    REQUIRE(max_abs(tensors.li_eps_q[1][1] - tensors.eps[1][1]) > 1e-3);
    REQUIRE(max_abs(tensors.li_eps_q[0][1]) > 1e-4);
    std::vector<Tensor3> inv_eps_samples;
    inv_eps_samples.reserve(eps_samples.size());
    for (const auto& eps : eps_samples) {
        inv_eps_samples.push_back(Tensor3::isotropic(Complex{1.0, 0.0} / eps(0, 0)));
    }
    const TensorFourierMatrices inv_eps_tensors = tensor_fourier_matrices_from_samples_2d(
        inv_eps_samples,
        mu_samples,
        sampled.sample_count_x,
        sampled.sample_count_y,
        basis);
    require_matrix_close(tensors.li_eps_q_zz_inverse, inv_eps_tensors.eps[0][0], 1e-12);
    require_scalar_identity_matrix(tensors.mu[0][0], {1.0, 0.0}, 1e-12);
    require_scalar_identity_matrix(tensors.li_mu_q[0][0], {1.0, 0.0}, 1e-12);
    require_scalar_identity_matrix(tensors.li_mu_q_zz_inverse, {1.0, 0.0}, 1e-12);
}

TEST_CASE("library patterned 2D layers parse simple regions") {
    using namespace rcwa;

    const Material air = Material::vacuum();
    const Material dielectric = Material::constant("dielectric", {2.25, 0.0});
    const auto basis = make_harmonic_basis_orders(1, 1, LatticeTruncation::Parallelogramic);

    PatternedLayer2D rectangle;
    rectangle.background = air;
    rectangle.period_x_um = 1.0;
    rectangle.period_y_um = 1.0;
    rectangle.thickness_um = 0.2;
    rectangle.sample_count_x = 3;
    rectangle.sample_count_y = 3;
    rectangle.regions.push_back(PatternRegion::rectangle(
        dielectric,
        {0.0, 0.0},
        0.0,
        {0.25, 0.20}));

    const PrecomputedPeriodicLayer2D precomputed =
        precompute_patterned_layer_2d(rectangle, basis, 0.8);
    const int zero_order = basis.center_index();
    const double rectangle_fill = 4.0 * 0.25 * 0.20;
    const double expected_rectangle_average_eps = 1.0 + (2.25 - 1.0) * rectangle_fill;
    REQUIRE(std::real(precomputed.tensors.eps[0][0](zero_order, zero_order)) ==
            Catch::Approx(expected_rectangle_average_eps).margin(1e-12));
    require_scalar_identity_matrix(precomputed.tensors.mu[0][0], {1.0, 0.0}, 1e-12);
    require_scalar_identity_matrix(precomputed.tensors.li_mu_q_zz_inverse, {1.0, 0.0}, 1e-12);
    require_matrix_close(precomputed.tensors.li_eps_q[0][0], precomputed.tensors.eps[0][0], 1e-12);
    require_matrix_close(precomputed.tensors.li_eps_q[1][1], precomputed.tensors.eps[1][1], 1e-12);
    require_matrix_close(precomputed.tensors.li_eps_q[2][2], precomputed.tensors.eps[2][2], 1e-12);

    Tensor3 eps_tensor = Tensor3::diagonal({2.25, 0.0}, {2.56, 0.0}, {2.89, 0.0});
    eps_tensor(0, 1) = {0.07, 0.0};
    eps_tensor(1, 0) = {0.07, 0.0};
    PatternedLayer2D anisotropic_rectangle = rectangle;
    anisotropic_rectangle.regions.clear();
    anisotropic_rectangle.regions.push_back(PatternRegion::rectangle(
        Material::anisotropic("anisotropic rectangle", eps_tensor),
        {0.0, 0.0},
        0.0,
        {0.25, 0.20}));
    const PrecomputedPeriodicLayer2D precomputed_anisotropic =
        precompute_patterned_layer_2d(anisotropic_rectangle, basis, 0.8);
    REQUIRE(std::real(precomputed_anisotropic.tensors.eps[0][0](zero_order, zero_order)) ==
            Catch::Approx(1.0 + (2.25 - 1.0) * rectangle_fill).margin(1e-12));
    REQUIRE(std::real(precomputed_anisotropic.tensors.eps[0][1](zero_order, zero_order)) ==
            Catch::Approx(0.07 * rectangle_fill).margin(1e-12));
    require_matrix_close(
        precomputed_anisotropic.tensors.li_eps_q[0][1],
        precomputed_anisotropic.tensors.eps[0][1],
        1e-12);

    PatternedLayer2D x_lamellar = rectangle;
    x_lamellar.regions.clear();
    x_lamellar.regions.push_back(PatternRegion::rectangle(
        dielectric,
        {0.0, 0.0},
        0.0,
        {0.25, 0.50}));
    const PrecomputedPeriodicLayer2D precomputed_x_lamellar =
        precompute_patterned_layer_2d(x_lamellar, basis, 0.8);
    PatternedLayer2D reciprocal_x_lamellar = x_lamellar;
    reciprocal_x_lamellar.background =
        Material::constant("air reciprocal epsilon", {1.0, 0.0});
    reciprocal_x_lamellar.regions.clear();
    reciprocal_x_lamellar.regions.push_back(PatternRegion::rectangle(
        Material::constant("dielectric reciprocal epsilon", {1.0 / 2.25, 0.0}),
        {0.0, 0.0},
        0.0,
        {0.25, 0.50}));
    const TensorFourierMatrices reciprocal_x_tensors =
        tensor_fourier_matrices_patterned_layer_2d(reciprocal_x_lamellar, basis, 0.8);
    const Matrix expected_x_li = inverse(reciprocal_x_tensors.eps[0][0]);
    require_matrix_close(precomputed_x_lamellar.tensors.li_eps_q[0][0], expected_x_li, 1e-11);
    require_matrix_close(
        precomputed_x_lamellar.tensors.li_eps_q[1][1],
        precomputed_x_lamellar.tensors.eps[1][1],
        1e-12);

    PatternedLayer2D y_lamellar = rectangle;
    y_lamellar.regions.clear();
    y_lamellar.regions.push_back(PatternRegion::rectangle(
        dielectric,
        {0.0, 0.0},
        0.0,
        {0.50, 0.25}));
    const PrecomputedPeriodicLayer2D precomputed_y_lamellar =
        precompute_patterned_layer_2d(y_lamellar, basis, 0.8);
    PatternedLayer2D reciprocal_y_lamellar = y_lamellar;
    reciprocal_y_lamellar.background =
        Material::constant("air reciprocal epsilon y", {1.0, 0.0});
    reciprocal_y_lamellar.regions.clear();
    reciprocal_y_lamellar.regions.push_back(PatternRegion::rectangle(
        Material::constant("dielectric reciprocal epsilon y", {1.0 / 2.25, 0.0}),
        {0.0, 0.0},
        0.0,
        {0.50, 0.25}));
    const TensorFourierMatrices reciprocal_y_tensors =
        tensor_fourier_matrices_patterned_layer_2d(reciprocal_y_lamellar, basis, 0.8);
    const Matrix expected_y_li = inverse(reciprocal_y_tensors.eps[1][1]);
    require_matrix_close(
        precomputed_y_lamellar.tensors.li_eps_q[0][0],
        precomputed_y_lamellar.tensors.eps[0][0],
        1e-12);
    require_matrix_close(precomputed_y_lamellar.tensors.li_eps_q[1][1], expected_y_li, 1e-11);

    RcwaSolver solver;
    solver.set_wavelength(0.8);
    solver.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    solver.set_superstrate(air);
    solver.set_substrate(air);
    solver.set_polarization(Polarization::TE);
    solver.add_patterned_layer_2d(rectangle);
    const auto r = solver.solve();
    REQUIRE(r.N == 9);
    REQUIRE(std::isfinite(r.R_total));
    REQUIRE(std::isfinite(r.T_total));

    PatternedLayer2D square_hole = rectangle;
    square_hole.regions.clear();
    square_hole.regions.push_back(PatternRegion::rectangle(
        dielectric,
        {0.0, 0.0},
        0.0,
        {0.30, 0.30}));
    square_hole.regions.push_back(PatternRegion::rectangle(
        air,
        {0.0, 0.0},
        0.0,
        {0.10, 0.10}));
    const PrecomputedPeriodicLayer2D precomputed_hole =
        precompute_patterned_layer_2d(square_hole, basis, 0.8);
    const double outer_fill = 4.0 * 0.30 * 0.30;
    const double inner_fill = 4.0 * 0.10 * 0.10;
    const double expected_average_eps = 1.0 + (2.25 - 1.0) * (outer_fill - inner_fill);
    REQUIRE(std::real(precomputed_hole.tensors.eps[0][0](zero_order, zero_order)) ==
            Catch::Approx(expected_average_eps).margin(1e-2));
    REQUIRE(std::imag(precomputed_hole.tensors.eps[0][0](zero_order, zero_order)) ==
            Catch::Approx(0.0).margin(1e-12));

    PatternedLayer2D rectangle_cross = rectangle;
    rectangle_cross.sample_count_x = 3;
    rectangle_cross.sample_count_y = 3;
    rectangle_cross.regions.clear();
    rectangle_cross.regions.push_back(PatternRegion::rectangle(
        dielectric,
        {0.0, 0.0},
        0.0,
        {0.15, 0.50}));
    rectangle_cross.regions.push_back(PatternRegion::rectangle(
        dielectric,
        {0.0, 0.0},
        0.0,
        {0.50, 0.15}));
    const PrecomputedPeriodicLayer2D precomputed_cross =
        precompute_patterned_layer_2d(rectangle_cross, basis, 0.8);
    const double cross_fill = 0.30 + 0.30 - 0.09;
    const double expected_cross_average_eps = 1.0 + (2.25 - 1.0) * cross_fill;
    REQUIRE(std::real(precomputed_cross.tensors.eps[0][0](zero_order, zero_order)) ==
            Catch::Approx(expected_cross_average_eps).margin(1e-12));

    PatternedLayer2D three_rectangles = rectangle;
    three_rectangles.sample_count_x = 3;
    three_rectangles.sample_count_y = 3;
    three_rectangles.regions.clear();
    three_rectangles.regions.push_back(PatternRegion::rectangle(
        dielectric,
        {0.0, 0.0},
        0.0,
        {0.10, 0.50}));
    three_rectangles.regions.push_back(PatternRegion::rectangle(
        dielectric,
        {0.20, -0.25},
        0.0,
        {0.10, 0.10}));
    three_rectangles.regions.push_back(PatternRegion::rectangle(
        dielectric,
        {-0.20, 0.25},
        0.0,
        {0.10, 0.10}));
    const PrecomputedPeriodicLayer2D precomputed_three_rectangles =
        precompute_patterned_layer_2d(three_rectangles, basis, 0.8);
    const double three_rectangle_fill = 0.20 + 0.04 + 0.04;
    const double expected_three_rectangle_average_eps =
        1.0 + (2.25 - 1.0) * three_rectangle_fill;
    REQUIRE(std::real(
                precomputed_three_rectangles.tensors.eps[0][0](zero_order, zero_order)) ==
            Catch::Approx(expected_three_rectangle_average_eps).margin(1e-12));

    PatternedLayer2D eccentric_ring = rectangle;
    eccentric_ring.regions.clear();
    eccentric_ring.regions.push_back(PatternRegion::circle(
        dielectric,
        {0.02, -0.03},
        0.30));
    eccentric_ring.regions.push_back(PatternRegion::circle(
        air,
        {0.08, -0.01},
        0.11));
    const PrecomputedPeriodicLayer2D precomputed_ring =
        precompute_patterned_layer_2d(eccentric_ring, basis, 0.8);
    const double outer_circle_fill = rcwa::pi * 0.30 * 0.30;
    const double inner_circle_fill = rcwa::pi * 0.11 * 0.11;
    const double expected_ring_average_eps =
        1.0 + (2.25 - 1.0) * (outer_circle_fill - inner_circle_fill);
    REQUIRE(std::real(precomputed_ring.tensors.eps[0][0](zero_order, zero_order)) ==
            Catch::Approx(expected_ring_average_eps).margin(1e-2));
    REQUIRE(std::imag(precomputed_ring.tensors.eps[0][0](zero_order, zero_order)) ==
            Catch::Approx(0.0).margin(1e-12));

    PatternedLayer2D polygon = rectangle;
    polygon.regions.clear();
    polygon.sample_count_x = 9;
    polygon.sample_count_y = 9;
    polygon.regions.push_back(PatternRegion::polygon(
        dielectric,
        {0.0, 0.0},
        0.0,
        {{-0.2, -0.2}, {0.2, -0.2}, {0.0, 0.2}}));
    const auto sampled = sample_patterned_layer_2d(polygon, basis);
    REQUIRE(sampled.sample_count_x == 9);
    REQUIRE(sampled.sample_count_y == 9);
    REQUIRE(sampled.cells.size() == 81);
}

TEST_CASE("polygon patterned layers use analytic Fourier coefficients when available") {
    using namespace rcwa;

    const Material air = Material::vacuum();
    const Material dielectric = Material::constant("dielectric", {2.25, 0.0});
    const Material high_index = Material::constant("high index", {3.61, 0.0});
    const Real wavelength = 0.83;
    const auto basis = make_harmonic_basis_orders(2, 2, LatticeTruncation::Parallelogramic);

    PatternedLayer2D rectangle;
    rectangle.background = air;
    rectangle.period_x_um = 1.20;
    rectangle.period_y_um = 0.95;
    rectangle.thickness_um = 0.18;
    rectangle.regions.push_back(PatternRegion::rectangle(
        dielectric,
        {0.07, -0.04},
        17.0,
        {0.18, 0.13}));

    PatternedLayer2D polygon_rectangle = rectangle;
    polygon_rectangle.regions.clear();
    polygon_rectangle.regions.push_back(PatternRegion::polygon(
        dielectric,
        {0.07, -0.04},
        17.0,
        {{-0.18, -0.13}, {0.18, -0.13}, {0.18, 0.13}, {-0.18, 0.13}}));

    const TensorFourierMatrices rectangle_tensors =
        tensor_fourier_matrices_patterned_layer_2d(rectangle, basis, wavelength);
    const TensorFourierMatrices polygon_rectangle_tensors =
        tensor_fourier_matrices_patterned_layer_2d(polygon_rectangle, basis, wavelength);
    require_matrix_close(rectangle_tensors.eps[0][0], polygon_rectangle_tensors.eps[0][0], 1e-12);
    require_matrix_close(rectangle_tensors.mu[1][1], polygon_rectangle_tensors.mu[1][1], 1e-12);
    require_matrix_close(
        rectangle_tensors.li_eps_q_zz_inverse,
        polygon_rectangle_tensors.li_eps_q_zz_inverse,
        1e-10);

    PatternedLayer2D triangle;
    triangle.background = air;
    triangle.period_x_um = 1.0;
    triangle.period_y_um = 1.0;
    triangle.thickness_um = 0.20;
    const std::vector<Vec2> triangle_vertices{
        {-0.22, -0.16},
        {0.18, -0.16},
        {-0.04, 0.19},
    };
    triangle.regions.push_back(PatternRegion::polygon(
        dielectric,
        {0.05, -0.03},
        0.0,
        triangle_vertices));
    const PrecomputedPeriodicLayer2D triangle_precomputed =
        precompute_patterned_layer_2d(triangle, basis, wavelength);
    const int zero_order = basis.center_index();
    const double triangle_area = 0.5 * 0.40 * 0.35;
    const double expected_triangle_average_eps = 1.0 + (2.25 - 1.0) * triangle_area;
    REQUIRE(std::real(triangle_precomputed.tensors.eps[0][0](zero_order, zero_order)) ==
            Catch::Approx(expected_triangle_average_eps).margin(1e-3));
    REQUIRE(std::imag(triangle_precomputed.tensors.eps[0][0](zero_order, zero_order)) ==
            Catch::Approx(0.0).margin(1e-12));

    PatternedLayer2D reversed_triangle = triangle;
    reversed_triangle.regions.clear();
    std::vector<Vec2> reversed_vertices = triangle_vertices;
    std::reverse(reversed_vertices.begin(), reversed_vertices.end());
    reversed_triangle.regions.push_back(PatternRegion::polygon(
        dielectric,
        {0.05, -0.03},
        0.0,
        reversed_vertices));
    const PrecomputedPeriodicLayer2D reversed_triangle_precomputed =
        precompute_patterned_layer_2d(reversed_triangle, basis, wavelength);
    require_matrix_close(
        triangle_precomputed.tensors.eps[0][0],
        reversed_triangle_precomputed.tensors.eps[0][0],
        1e-12);

    PatternedLayer2D disjoint_polygons = triangle;
    disjoint_polygons.regions.clear();
    disjoint_polygons.regions.push_back(PatternRegion::polygon(
        dielectric,
        {-0.24, 0.12},
        0.0,
        {{-0.08, -0.07}, {0.08, -0.07}, {0.0, 0.07}}));
    disjoint_polygons.regions.push_back(PatternRegion::polygon(
        high_index,
        {0.24, -0.12},
        30.0,
        {{-0.07, -0.06}, {0.07, -0.06}, {0.0, 0.06}}));
    const PrecomputedPeriodicLayer2D disjoint_precomputed =
        precompute_patterned_layer_2d(disjoint_polygons, basis, wavelength);
    const double first_area = 0.5 * 0.16 * 0.14;
    const double second_area = 0.5 * 0.14 * 0.12;
    const double expected_disjoint_average_eps =
        1.0 + (2.25 - 1.0) * first_area + (3.61 - 1.0) * second_area;
    REQUIRE(std::real(disjoint_precomputed.tensors.eps[0][0](zero_order, zero_order)) ==
            Catch::Approx(expected_disjoint_average_eps).margin(3e-3));

    PatternedLayer2D mixed_disjoint = triangle;
    mixed_disjoint.regions.clear();
    mixed_disjoint.regions.push_back(PatternRegion::circle(
        dielectric,
        {-0.26, -0.20},
        0.075));
    mixed_disjoint.regions.push_back(PatternRegion::rectangle(
        high_index,
        {0.23, 0.20},
        -24.0,
        {0.08, 0.055}));
    const PrecomputedPeriodicLayer2D mixed_disjoint_precomputed =
        precompute_patterned_layer_2d(mixed_disjoint, basis, wavelength);
    const double circle_area = rcwa::pi * 0.075 * 0.075;
    const double rotated_rectangle_area = 4.0 * 0.08 * 0.055;
    const double expected_mixed_average_eps =
        1.0 + (2.25 - 1.0) * circle_area + (3.61 - 1.0) * rotated_rectangle_area;
    REQUIRE(std::real(
                mixed_disjoint_precomputed.tensors.eps[0][0](zero_order, zero_order)) ==
            Catch::Approx(expected_mixed_average_eps).margin(1e-2));

    PatternedLayer2D polygon_hole = triangle;
    polygon_hole.regions.clear();
    polygon_hole.regions.push_back(PatternRegion::polygon(
        high_index,
        {0.0, 0.0},
        0.0,
        {{-0.28, -0.24}, {0.28, -0.24}, {0.28, 0.24}, {-0.28, 0.24}}));
    polygon_hole.regions.push_back(PatternRegion::polygon(
        air,
        {0.0, 0.0},
        15.0,
        {{-0.10, -0.08}, {0.10, -0.08}, {0.10, 0.08}, {-0.10, 0.08}}));
    polygon_hole.regions.push_back(PatternRegion::polygon(
        dielectric,
        {0.0, 0.0},
        -20.0,
        {{-0.035, -0.030}, {0.035, -0.030}, {0.0, 0.035}}));
    const PrecomputedPeriodicLayer2D polygon_hole_precomputed =
        precompute_patterned_layer_2d(polygon_hole, basis, wavelength);
    const double outer_area = 0.56 * 0.48;
    const double hole_area = 0.20 * 0.16;
    const double island_area = 0.5 * 0.07 * 0.065;
    const double expected_hole_average_eps =
        1.0 + (3.61 - 1.0) * outer_area +
        (1.0 - 3.61) * hole_area +
        (2.25 - 1.0) * island_area;
    REQUIRE(std::real(polygon_hole_precomputed.tensors.eps[0][0](zero_order, zero_order)) ==
            Catch::Approx(expected_hole_average_eps).margin(1e-2));

    PatternedLayer2D later_outer_covers_inner = triangle;
    later_outer_covers_inner.regions.clear();
    later_outer_covers_inner.regions.push_back(PatternRegion::polygon(
        dielectric,
        {0.0, 0.0},
        0.0,
        {{-0.04, -0.04}, {0.04, -0.04}, {0.0, 0.05}}));
    later_outer_covers_inner.regions.push_back(PatternRegion::circle(
        high_index,
        {0.0, 0.0},
        0.18));
    const PrecomputedPeriodicLayer2D later_outer_precomputed =
        precompute_patterned_layer_2d(later_outer_covers_inner, basis, wavelength);
    const double expected_later_outer_average_eps =
        1.0 + (3.61 - 1.0) * rcwa::pi * 0.18 * 0.18;
    REQUIRE(std::real(later_outer_precomputed.tensors.eps[0][0](zero_order, zero_order)) ==
            Catch::Approx(expected_later_outer_average_eps).margin(1e-2));

    RcwaSolver solver;
    solver.set_wavelength(wavelength);
    solver.set_harmonic_orders(2, 2, LatticeTruncation::Parallelogramic);
    solver.set_superstrate(air);
    solver.set_substrate(air);
    solver.set_polarization(Polarization::TE);
    solver.add_patterned_layer_2d(disjoint_polygons);
    const auto result = solver.solve();
    REQUIRE(result.N == 25);
    REQUIRE(std::isfinite(result.R_total));
    REQUIRE(std::isfinite(result.T_total));
    REQUIRE(result.conservation == Catch::Approx(1.0).margin(1e-4));
}

TEST_CASE("sampled patterned library supports composed polygon-style shapes") {
    using namespace rcwa;

    const Material air = Material::vacuum();
    const Material dielectric = Material::constant("dielectric", {2.25, 0.0});
    const auto basis = make_harmonic_basis_orders(1, 1, LatticeTruncation::Circular);

    PatternedLayer2D shapes;
    shapes.background = air;
    shapes.period_x_um = 1.0;
    shapes.period_y_um = 1.0;
    shapes.thickness_um = 0.2;
    shapes.sample_count_x = 17;
    shapes.sample_count_y = 17;
    shapes.regions.push_back(PatternRegion::polygon(
        dielectric,
        {-0.22, -0.18},
        15.0,
        {{0.12, 0.0}, {0.06, 0.10}, {-0.06, 0.10},
         {-0.12, 0.0}, {-0.06, -0.10}, {0.06, -0.10}}));
    shapes.regions.push_back(PatternRegion::polygon(
        dielectric,
        {0.20, -0.18},
        0.0,
        {{-0.04, -0.14}, {0.04, -0.14}, {0.04, -0.04}, {0.14, -0.04},
         {0.14, 0.04}, {0.04, 0.04}, {0.04, 0.14}, {-0.04, 0.14},
         {-0.04, 0.04}, {-0.14, 0.04}, {-0.14, -0.04}, {-0.04, -0.04}}));
    shapes.regions.push_back(PatternRegion::circle(
        dielectric,
        {0.18, 0.20},
        0.11));
    shapes.regions.push_back(PatternRegion::circle(
        air,
        {0.18, 0.20},
        0.05));

    const auto sampled = sample_patterned_layer_2d(shapes, basis);
    REQUIRE(sampled.cells.size() == 289);

    RcwaSolver solver;
    solver.set_wavelength(0.8);
    solver.set_harmonic_orders(1, 1, LatticeTruncation::Circular);
    solver.set_superstrate(air);
    solver.set_substrate(air);
    solver.set_polarization(Polarization::TE);
    solver.add_patterned_layer_2d(shapes);
    const auto result = solver.solve();
    REQUIRE(result.N == 5);
    REQUIRE(std::isfinite(result.R_total));
    REQUIRE(std::isfinite(result.T_total));
    REQUIRE(result.conservation == Catch::Approx(1.0).margin(1e-4));
}

TEST_CASE("patterned 2D geometry cache matches sampled tensor construction") {
    using namespace rcwa;

    const Material air = Material::vacuum();
    Tensor3 eps_tensor = Tensor3::diagonal({2.25, 0.0}, {2.56, 0.0}, {2.89, 0.0});
    eps_tensor(0, 1) = {0.04, 0.01};
    eps_tensor(1, 0) = {0.04, -0.01};
    const Material anisotropic = Material::anisotropic("anisotropic", eps_tensor);
    const Material dielectric = Material::constant("dielectric", {3.1, 0.2});

    PatternedLayer2D direct;
    direct.background = air;
    direct.period_x_um = 1.3;
    direct.period_y_um = 1.1;
    direct.thickness_um = 0.18;
    direct.sample_count_x = 17;
    direct.sample_count_y = 15;
    direct.prefer_analytic = false;
    direct.regions.push_back(PatternRegion::circle(anisotropic, {-0.12, 0.06}, 0.24));
    direct.regions.push_back(PatternRegion::rectangle(
        dielectric,
        {0.18, -0.08},
        27.0,
        {0.18, 0.10}));

    const auto basis = make_harmonic_basis_orders(1, 1, LatticeTruncation::Circular);
    const Real wavelength_um = 0.91;
    const TensorFourierMatrices expected =
        tensor_fourier_matrices_patterned_layer_2d(direct, basis, wavelength_um);

    PatternedLayer2D cached = direct;
    cached.geometry_cache = std::make_shared<const PatternedLayer2DGeometryCache>(
        precompute_patterned_layer_2d_geometry(direct, basis, wavelength_um));
    const TensorFourierMatrices actual =
        tensor_fourier_matrices_patterned_layer_2d(cached, basis, wavelength_um);

    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            require_matrix_close(actual.eps[r][c], expected.eps[r][c], 1e-12);
            require_matrix_close(actual.mu[r][c], expected.mu[r][c], 1e-12);
            require_matrix_close(actual.li_eps_q[r][c], expected.li_eps_q[r][c], 1e-12);
            require_matrix_close(actual.li_mu_q[r][c], expected.li_mu_q[r][c], 1e-12);
        }
    }
    require_matrix_close(actual.li_eps_q_zz_inverse, expected.li_eps_q_zz_inverse, 1e-12);
    require_matrix_close(actual.li_mu_q_zz_inverse, expected.li_mu_q_zz_inverse, 1e-12);
}

TEST_CASE("in-plane tensor patterned layers match full tensor mode route") {
    using namespace rcwa;

    auto eps_tensor = [](Complex exz) {
        Tensor3 eps = Tensor3::diagonal({4.0, 0.04}, {4.3, 0.03}, {4.8, 0.02});
        eps(0, 1) = {0.18, 0.12};
        eps(1, 0) = {-0.18, -0.12};
        eps(0, 2) = exz;
        eps(2, 0) = exz;
        return eps;
    };

    auto make_layer = [&](Complex exz) {
        PatternedLayer2D layer;
        layer.background = Material::anisotropic("background", eps_tensor(exz));
        layer.period_x_um = 1.25;
        layer.period_y_um = 1.10;
        layer.thickness_um = 0.22;
        layer.sample_count_x = 17;
        layer.sample_count_y = 17;
        layer.prefer_analytic = false;
        Tensor3 region_eps = eps_tensor(exz);
        region_eps(0, 0) += Complex{1.1, 0.02};
        region_eps(1, 1) += Complex{0.8, 0.01};
        layer.regions.push_back(PatternRegion::circle(
            Material::anisotropic("region", region_eps),
            {-0.10, 0.05},
            0.24));
        return layer;
    };

    const auto basis = make_harmonic_basis_orders(2, 2, LatticeTruncation::Circular);
    const Real wavelength_um = 0.92;
    const Matrix Kx = make_kx_matrix(0.12, wavelength_um / 1.25, basis);
    const Matrix Ky = make_ky_matrix(0.05, wavelength_um / 1.10, basis);

    auto reduced_tensors =
        tensor_fourier_matrices_patterned_layer_2d(make_layer({0.0, 0.0}), basis, wavelength_um);
    auto full_tensors =
        tensor_fourier_matrices_patterned_layer_2d(make_layer({1e-6, 0.0}), basis, wavelength_um);
    annotate_tensor_fourier_metadata(reduced_tensors, basis.size());
    annotate_tensor_fourier_metadata(full_tensors, basis.size());
    const LayerModes reduced =
        compute_periodic_modes(reduced_tensors, Kx, Ky, 0.22, wavelength_um);
    const LayerModes full =
        compute_periodic_modes(full_tensors, Kx, Ky, 0.22, wavelength_um);

    REQUIRE(reduced.W.rows() == full.W.rows());
    REQUIRE(reduced.gamma.size() == full.gamma.size());
    for (const Complex gamma : reduced.gamma) {
        double nearest = std::numeric_limits<double>::infinity();
        for (const Complex reference : full.gamma) {
            nearest = std::min(nearest, std::abs(gamma - reference));
        }
        REQUIRE(nearest < 1e-4);
    }
}

TEST_CASE("sampled 2D anisotropic patterned layers solve through full tensor route") {
    using namespace rcwa;

    Tensor3 eps = Tensor3::diagonal({2.25, 0.0}, {2.56, 0.0}, {2.89, 0.0});
    eps(0, 1) = {0.05, 0.0};
    eps(1, 0) = {0.05, 0.0};

    PeriodicLayer2D sampled;
    sampled.sample_count_x = 5;
    sampled.sample_count_y = 5;
    sampled.period_x_um = 1.0;
    sampled.period_y_um = 1.0;
    sampled.thickness_um = 0.18;
    sampled.cells.assign(25, Material::vacuum());
    sampled.cells[12] = Material::anisotropic("anisotropic cell", eps);

    std::vector<Tensor3> eps_samples(sampled.cells.size());
    std::vector<Tensor3> mu_samples(sampled.cells.size());
    for (std::size_t i = 0; i < sampled.cells.size(); ++i) {
        eps_samples[i] = sampled.cells[i].epsilon_tensor(0.9);
        mu_samples[i] = sampled.cells[i].mu_tensor(0.9);
    }
    const auto basis = make_harmonic_basis_orders(1, 1, LatticeTruncation::Parallelogramic);
    const auto tensors = tensor_fourier_matrices_from_samples_2d(
        eps_samples,
        mu_samples,
        sampled.sample_count_x,
        sampled.sample_count_y,
        basis);
    REQUIRE(std::abs(tensors.eps[0][1](basis.center_index(), basis.center_index())) >
            0.0);

    RcwaSolver solver;
    solver.set_wavelength(0.9);
    solver.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    solver.set_superstrate(Material::vacuum());
    solver.set_substrate(Material::vacuum());
    solver.add_periodic_layer_2d(sampled);
    const auto result = solver.solve();
    REQUIRE(result.N == 9);
    REQUIRE(std::isfinite(result.R_total));
    REQUIRE(std::isfinite(result.T_total));
    REQUIRE(result.conservation == Catch::Approx(1.0).margin(1e-6));
}

TEST_CASE("periodic modes handle scalar and tensor epsilon blocks") {
    using namespace rcwa;

    const Real wavelength_um = 0.9;
    const auto basis = make_harmonic_basis_orders(1, 1, LatticeTruncation::Parallelogramic);
    const Matrix Kx = make_kx_matrix(0.0, wavelength_um, basis);
    const Matrix Ky = make_ky_matrix(0.0, wavelength_um, basis);

    std::vector<Tensor3> eps_scalar(25, Tensor3::isotropic({1.0, 0.0}));
    std::vector<Tensor3> mu_samples(25, Tensor3::isotropic({1.0, 0.0}));
    eps_scalar[12] = Tensor3::isotropic({2.25, 0.0});
    const auto scalar_tensors = tensor_fourier_matrices_from_samples_2d(
        eps_scalar,
        mu_samples,
        5,
        5,
        basis);
    const auto scalar_auto = compute_periodic_modes(
        scalar_tensors,
        Kx,
        Ky,
        0.18,
        wavelength_um);
    REQUIRE(scalar_auto.W.rows() == 4 * basis.size());
    REQUIRE(scalar_auto.kind == LayerComputationKind::PatternedRcwa);

    TensorFourierMatrices stale_metadata_tensors = scalar_tensors;
    stale_metadata_tensors.metadata.valid = true;
    stale_metadata_tensors.metadata.harmonic_count = basis.size();
    stale_metadata_tensors.metadata.factorization_complete = false;
    stale_metadata_tensors.metadata.scalar_epsilon_blocks = true;
    stale_metadata_tensors.metadata.common_scalar_mu_identity = true;
    stale_metadata_tensors.metadata.common_scalar_mu = {2.0, 0.0};
    stale_metadata_tensors.metadata.diagonal_epsilon_blocks = true;
    const auto stale_metadata_auto = compute_periodic_modes(
        stale_metadata_tensors,
        Kx,
        Ky,
        0.18,
        wavelength_um);
    require_complex_multiset_close(scalar_auto.gamma, stale_metadata_auto.gamma, 1e-10);

    std::vector<Tensor3> eps_tensor = eps_scalar;
    Tensor3 anisotropic_eps =
        Tensor3::diagonal({2.25, 0.0}, {2.56, 0.0}, {2.89, 0.0});
    anisotropic_eps(0, 1) = {0.05, 0.0};
    anisotropic_eps(1, 0) = {0.05, 0.0};
    eps_tensor[12] = anisotropic_eps;
    const auto tensor_tensors = tensor_fourier_matrices_from_samples_2d(
        eps_tensor,
        mu_samples,
        5,
        5,
        basis);
    require_matrix_close(tensor_tensors.li_eps_q[0][0], tensor_tensors.eps[0][0], 1e-12);
    const auto tensor_auto = compute_periodic_modes(
        tensor_tensors,
        Kx,
        Ky,
        0.18,
        wavelength_um);
    REQUIRE(tensor_auto.W.rows() == 4 * basis.size());
    REQUIRE(tensor_auto.kind == LayerComputationKind::PatternedRcwa);

    std::vector<Tensor3> mu_tensor_samples = mu_samples;
    Tensor3 tensor_mu = Tensor3::diagonal({1.05, 0.0}, {1.12, 0.0}, {0.97, 0.0});
    tensor_mu(0, 2) = {0.02, 0.0};
    tensor_mu(2, 0) = {0.02, 0.0};
    mu_tensor_samples[12] = tensor_mu;
    const auto tensor_mu_tensors = tensor_fourier_matrices_from_samples_2d(
        eps_scalar,
        mu_tensor_samples,
        5,
        5,
        basis);
    REQUIRE(tensor_mu_tensors.li_mu_q[2][2].rows() == basis.size());
    const auto tensor_mu_auto = compute_periodic_modes(
        tensor_mu_tensors,
        Kx,
        Ky,
        0.18,
        wavelength_um);
    REQUIRE(tensor_mu_auto.W.rows() == 4 * basis.size());
    REQUIRE(tensor_mu_auto.kind == LayerComputationKind::PatternedRcwa);

    TensorFourierMatrices legacy_tensors = tensor_mu_tensors;
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            legacy_tensors.li_mu_q[r][c] = Matrix{};
        }
    }
    legacy_tensors.li_mu_q_zz_inverse = Matrix{};
    const auto legacy_auto = compute_periodic_modes(
        legacy_tensors,
        Kx,
        Ky,
        0.18,
        wavelength_um);
    REQUIRE(legacy_auto.W.rows() == 4 * basis.size());

    PrecomputedPeriodicLayer2D legacy_precomputed;
    legacy_precomputed.tensors = legacy_tensors;
    legacy_precomputed.period_x_um = 1.0;
    legacy_precomputed.period_y_um = 1.0;
    legacy_precomputed.thickness_um = 0.18;
    RcwaSolver legacy_solver;
    legacy_solver.set_wavelength(wavelength_um);
    legacy_solver.set_harmonic_orders(1, 1, LatticeTruncation::Parallelogramic);
    legacy_solver.set_superstrate(Material::vacuum());
    legacy_solver.set_substrate(Material::vacuum());
    legacy_solver.add_precomputed_periodic_layer_2d(legacy_precomputed);
    const auto legacy_result = legacy_solver.solve();
    REQUIRE(std::isfinite(legacy_result.R_total));
    REQUIRE(std::isfinite(legacy_result.T_total));
    FieldPlaneRequest request;
    request.plane = FieldPlane::XY;
    request.u_points = 1;
    request.v_points = 1;
    request.fixed_um = 0.09;
    request.components = {FieldComponent::Hz};
    const auto field = legacy_solver.solve_field_plane(request);
    REQUIRE(field.samples.size() == 1);
    REQUIRE(std::isfinite(std::real(field.samples[0].value)));
    REQUIRE(std::isfinite(std::imag(field.samples[0].value)));
}
