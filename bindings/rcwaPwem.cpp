#include "rcwa/pwem.hpp"
#include "rcwaPwem.hpp"

#include <algorithm>
#include <limits>
#include <string>

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace {

rcwa::PwemInverseRule inverseRule(const std::string& name) {
    if (name == "matrix") return rcwa::PwemInverseRule::Matrix;
    if (name == "fourier") return rcwa::PwemInverseRule::Fourier;
    throw std::invalid_argument("PWE inverse rule must be matrix or fourier");
}

using RealArray = py::array_t<rcwa::Real, py::array::c_style | py::array::forcecast>;

} // namespace

void bindRcwaPwem(py::module_& module) {
    py::class_<rcwa::PwemCrystal>(module, "PwemCrystal")
        .def(py::init([](const RealArray& epsilon, std::vector<rcwa::Real> periods,
                         std::vector<int> orders,
                         std::vector<std::vector<rcwa::Real>> latticeVectors) {
            const bool tensor = epsilon.ndim() == 5 && epsilon.shape(3) == 3 && epsilon.shape(4) == 3;
            if (!tensor && (epsilon.ndim() < 1 || epsilon.ndim() > 3))
                throw std::invalid_argument("PWE epsilon needs a scalar grid or (N1,N2,N3,3,3) tensor grid");
            const auto dimension = tensor ? 3 : epsilon.ndim();
            std::vector<int> shape;
            for (py::ssize_t axis = 0; axis < dimension; ++axis) {
                if (epsilon.shape(axis) > std::numeric_limits<int>::max())
                    throw std::invalid_argument("PWE grid dimension exceeds the integer range");
                shape.push_back(static_cast<int>(epsilon.shape(axis)));
            }
            std::vector<rcwa::Real> samples(epsilon.data(), epsilon.data() + epsilon.size());
            py::gil_scoped_release release;
            return rcwa::PwemCrystal(std::move(samples), std::move(shape),
                                     std::move(periods), std::move(orders), std::move(latticeVectors));
        }), py::arg("epsilon"), py::arg("periods"), py::arg("orders"),
            py::arg("lattice_vectors") = std::vector<std::vector<rcwa::Real>>{})
        .def_property_readonly("dimension", &rcwa::PwemCrystal::dimension)
        .def_property_readonly("anisotropic", &rcwa::PwemCrystal::anisotropic)
        .def_property_readonly("plane_wave_count", &rcwa::PwemCrystal::planeWaveCount)
        .def_property_readonly("sample_shape", &rcwa::PwemCrystal::sampleShape)
        .def_property_readonly("periods", &rcwa::PwemCrystal::periods)
        .def_property_readonly("orders", &rcwa::PwemCrystal::orders)
        .def("solve", [](const rcwa::PwemCrystal& crystal,
                          const std::vector<rcwa::Real>& k,
                          const std::string& pol, std::size_t bands,
                          const std::string& rule) {
            const auto p = rcwa::parsePwemPolarization(pol);
            const auto r = inverseRule(rule);
            std::vector<rcwa::Real> values;
            { py::gil_scoped_release release; values = crystal.solve(k, p, bands, r); }
            py::array_t<rcwa::Real> result(values.size());
            std::copy(values.begin(), values.end(), result.mutable_data());
            return result;
        }, py::arg("kpoint"), py::arg("polarization"), py::arg("num_bands") = 0,
           py::arg("inverse_rule") = "fourier")
        .def("solve_modes", [](const rcwa::PwemCrystal& crystal,
                                const std::vector<rcwa::Real>& k,
                                const std::string& pol, std::size_t bands,
                                const std::string& rule) {
            const auto p = rcwa::parsePwemPolarization(pol);
            const auto r = inverseRule(rule);
            std::vector<rcwa::Real> values;
            rcwa::Matrix vectors;
            { py::gil_scoped_release release; values = crystal.solve(k, p, bands, r, &vectors); }
            py::array_t<rcwa::Real> frequencies(values.size());
            std::copy(values.begin(), values.end(), frequencies.mutable_data());
            py::array_t<rcwa::Complex> states({static_cast<py::ssize_t>(vectors.rows()),
                                              static_cast<py::ssize_t>(vectors.cols())});
            std::copy(vectors.data().begin(), vectors.data().end(), states.mutable_data());
            return py::make_tuple(frequencies, states);
        }, py::arg("kpoint"), py::arg("polarization"), py::arg("num_bands") = 0,
           py::arg("inverse_rule") = "fourier")
        .def("berry_curvature", [](const rcwa::PwemCrystal& crystal,
                                    const std::array<rcwa::Real, 4>& bounds,
                                    const std::array<std::size_t, 2>& mesh,
                                    const std::string& pol, std::size_t band,
                                    const std::string& rule) {
            const auto p = rcwa::parsePwemPolarization(pol);
            const auto r = inverseRule(rule);
            rcwa::PwemBerry values;
            { py::gil_scoped_release release;
              values = crystal.berryCurvature(bounds, mesh, p, band, r); }
            py::array_t<rcwa::Real> flux({static_cast<py::ssize_t>(mesh[0]),
                                         static_cast<py::ssize_t>(mesh[1])});
            std::copy(values.flux.begin(), values.flux.end(), flux.mutable_data());
            return py::make_tuple(flux, values.minimumGap);
        }, py::arg("bounds"), py::arg("mesh"), py::arg("polarization"), py::arg("band") = 0,
           py::arg("inverse_rule") = "fourier")
        .def("solve_path", [](const rcwa::PwemCrystal& crystal,
                               const RealArray& path, const std::string& pol,
                               std::size_t bands, const std::string& rule) {
            if (path.ndim() != 2 || path.shape(1) != crystal.dimension())
                throw std::invalid_argument("PWE path must have shape (points, dimension)");
            const auto p = rcwa::parsePwemPolarization(pol);
            const auto r = inverseRule(rule);
            std::vector<rcwa::Real> points(path.data(), path.data() + path.size());
            rcwa::PwemBands values;
            { py::gil_scoped_release release;
              values = crystal.solvePath(points, static_cast<std::size_t>(path.shape(0)), p, bands, r); }
            py::array_t<rcwa::Real> result({static_cast<py::ssize_t>(values.pointCount),
                                           static_cast<py::ssize_t>(values.bandCount)});
            std::copy(values.k0.begin(), values.k0.end(), result.mutable_data());
            return result;
        }, py::arg("kpoints"), py::arg("polarization"), py::arg("num_bands") = 0,
           py::arg("inverse_rule") = "fourier");
}
