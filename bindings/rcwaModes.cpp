#include "rcwaModes.hpp"
#include "rcwa/modes.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>
namespace py = pybind11;
namespace {
py::array_t<rcwa::Complex> array(const rcwa::Matrix &a) {
    py::array_t<rcwa::Complex> out(
        {static_cast<py::ssize_t>(a.rows()), static_cast<py::ssize_t>(a.cols())});
    std::copy(a.data().begin(), a.data().end(), out.mutable_data());
    return out;
}
using Array = py::array_t<rcwa::Complex, py::array::c_style | py::array::forcecast>;
using RealArray = py::array_t<rcwa::Real, py::array::c_style | py::array::forcecast>;
rcwa::Matrix matrix(py::handle h) {
    auto a = Array::ensure(h);
    if (!a || a.ndim() != 2)
        throw std::invalid_argument("matrix must be two dimensional");
    return {static_cast<std::size_t>(a.shape(0)), static_cast<std::size_t>(a.shape(1)),
            std::vector<rcwa::Complex>(a.data(), a.data() + a.size())};
}
py::array_t<rcwa::Complex> vectorArray(const std::vector<rcwa::Complex> &v) {
    py::array_t<rcwa::Complex> a(v.size());
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}
rcwa::SMatrix scattering(py::dict s) {
    return {matrix(s["S11"]), matrix(s["S12"]), matrix(s["S21"]), matrix(s["S22"])};
}
py::dict scattering(const rcwa::SMatrix &s) {
    py::dict d;
    d["S11"] = array(s.S11);
    d["S12"] = array(s.S12);
    d["S21"] = array(s.S21);
    d["S22"] = array(s.S22);
    return d;
}
rcwa::TensorFourierMatrices tensors(py::dict d) {
    rcwa::TensorFourierMatrices t;
    const char *axes = "xyz";
    for (auto entry : {std::pair{"li_eps_q", &t.liEpsQ}, std::pair{"li_mu_q", &t.liMuQ}}) {
        auto blocks = d[entry.first].cast<py::dict>();
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) {
                std::string key{axes[r], axes[c]};
                (*entry.second)[r][c] = matrix(blocks[py::str(key)]);
            }
    }
    t.liEpsQZzInverse = matrix(d["li_eps_q_zz_inverse"]);
    t.liMuQZzInverse = matrix(d["li_mu_q_zz_inverse"]);
    return t;
}
std::vector<rcwa::HarmonicIndex> orders(py::handle h) {
    py::object value = py::reinterpret_borrow<py::object>(h);
    if (py::hasattr(value, "dtype") && !value.attr("dtype").attr("names").is_none()) {
        auto a = value.attr("__getitem__")("m").cast<std::vector<int>>(),
             b = value.attr("__getitem__")("n").cast<std::vector<int>>();
        std::vector<rcwa::HarmonicIndex> out;
        for (std::size_t j = 0; j < a.size(); ++j)
            out.push_back({a[j], b[j]});
        return out;
    }
    auto a = RealArray::ensure(h);
    if (!a || a.ndim() != 2 || a.shape(1) != 2)
        throw std::invalid_argument("orders must be integer pairs");
    std::vector<rcwa::HarmonicIndex> out;
    auto v = a.unchecked<2>();
    for (py::ssize_t j = 0; j < a.shape(0); ++j) {
        for (int c = 0; c < 2; ++c)
            if (!std::isfinite(v(j, c)) || v(j, c) != std::round(v(j, c)) ||
                v(j, c) < std::numeric_limits<int>::min() || v(j, c) > std::numeric_limits<int>::max())
                throw std::invalid_argument("orders must be integer pairs");
        out.push_back({static_cast<int>(v(j, 0)), static_cast<int>(v(j, 1))});
    }
    return out;
}
rcwa::InvariantLayer invariant(const std::vector<rcwa::Real> &b, const std::vector<rcwa::Complex> &e,
                               const std::vector<rcwa::Complex> &x, const std::vector<rcwa::Complex> &z,
                               int order, rcwa::Real period, rcwa::Real wavelength, rcwa::Complex bloch,
                               rcwa::Real angle, std::optional<rcwa::CoordinateMap> mapping) {
    return {b, e, x, z, order, period, wavelength, angle, bloch, mapping};
}

} // namespace
void bindRcwaModes(py::module_ &m) {
    py::class_<rcwa::ModeSolution>(m, "ModeSolution")
        .def_property_readonly("effective_indices",
                               [](const rcwa::ModeSolution &s) { return s.effectiveIndices; })
        .def_property_readonly("multipliers", [](const rcwa::ModeSolution &s) { return s.multipliers; })
        .def_property_readonly("residuals", [](const rcwa::ModeSolution &s) { return s.residuals; })
        .def_property_readonly("fluxes", [](const rcwa::ModeSolution &s) { return s.fluxes; })
        .def_property_readonly("directions", [](const rcwa::ModeSolution &s) { return s.directions; })
        .def_property_readonly("finite", [](const rcwa::ModeSolution &s) { return s.finite; })
        .def_property_readonly("tangential_modes",
                               [](const rcwa::ModeSolution &s) { return array(s.tangentialModes); })
        .def_property_readonly("period_z_um", [](const rcwa::ModeSolution &s) { return s.periodZUm; })
        .def_property_readonly("wavelength_um",
                               [](const rcwa::ModeSolution &s) { return s.wavelengthUm; })
        .def(
            "GetFields",
            [](const rcwa::ModeSolution &s, std::size_t mode,
               const std::vector<std::array<rcwa::Real, 3>> &points, bool periodic) {
                std::vector<rcwa::Vec3> positions;
                for (auto p : points)
                    positions.push_back({p[0], p[1], p[2]});
                rcwa::Matrix result;
                {
                    py::gil_scoped_release release;
                    result = s.fields(mode, positions, periodic);
                }
                return array(result);
            },
            py::arg("Mode"), py::arg("Points"), py::arg("PeriodicPart") = false);
    py::class_<rcwa::CoordinateMap>(m, "CoordinateMap")
        .def(py::init<rcwa::Real, rcwa::Real, rcwa::Real, rcwa::Real>(), py::arg("period"),
             py::arg("center"), py::arg("width"), py::arg("strength") = 0)
        .def_readonly("period", &rcwa::CoordinateMap::period)
        .def_readonly("center", &rcwa::CoordinateMap::center)
        .def_readonly("width", &rcwa::CoordinateMap::width)
        .def_readonly("strength", &rcwa::CoordinateMap::strength)
        .def("coefficients",
             [](const rcwa::CoordinateMap &self, const RealArray &a) {
                 py::array_t<rcwa::Complex> out(a.request().shape);
                 {
                     py::gil_scoped_release release;
                     for (py::ssize_t j = 0; j < a.size(); ++j)
                         out.mutable_data()[j] = self.coefficient(a.data()[j]);
                 }
                 return out;
             })
        .def(
            "derivative",
            [](const rcwa::CoordinateMap &self, const std::vector<rcwa::Complex> &b, bool apodize) {
                rcwa::Matrix out;
                {
                    py::gil_scoped_release release;
                    out = self.derivative(b, apodize);
                }
                return array(out);
            },
            py::arg("wavevectors"), py::kw_only(), py::arg("apodize") = true)
        .def("physical",
             [](const rcwa::CoordinateMap &self, const RealArray &a) {
                 py::array_t<rcwa::Complex> out(a.request().shape);
                 {
                     py::gil_scoped_release release;
                     for (py::ssize_t j = 0; j < a.size(); ++j)
                         out.mutable_data()[j] = self.physical(a.data()[j]);
                 }
                 return out;
             })
        .def("numerical", [](const rcwa::CoordinateMap &self, const RealArray &a) {
            py::array_t<rcwa::Real> out(a.request().shape);
            {
                py::gil_scoped_release release;
                for (py::ssize_t j = 0; j < a.size(); ++j)
                    out.mutable_data()[j] = self.numerical(a.data()[j]);
            }
            return out;
        });
    m.def(
        "invariant_operator",
        [](const std::vector<rcwa::Real> &b, const std::vector<rcwa::Complex> &e,
           const std::vector<rcwa::Complex> &x, const std::vector<rcwa::Complex> &z, int o, rcwa::Real p,
           rcwa::Real w, rcwa::Complex bx, rcwa::Real a, std::optional<rcwa::CoordinateMap> map) {
            std::pair<rcwa::Matrix, std::vector<rcwa::Complex>> out;
            {
                py::gil_scoped_release release;
                out = rcwa::invariantOperator(invariant(b, e, x, z, o, p, w, bx, a, map));
            }
            return py::make_tuple(array(out.first), vectorArray(out.second));
        },
        py::arg("boundaries"), py::arg("epsilon"), py::arg("mu_x"), py::arg("mu_z"), py::kw_only(),
        py::arg("order"), py::arg("period"), py::arg("wavelength"), py::arg("bloch") = 0,
        py::arg("angle_deg") = 0, py::arg("coordinate_map") = py::none());
    m.def(
        "invariant_scattering",
        [](const std::vector<rcwa::Real> &b, const std::vector<rcwa::Complex> &e,
           const std::vector<rcwa::Complex> &x, const std::vector<rcwa::Complex> &z, rcwa::Real height,
           int o, rcwa::Real p, rcwa::Real w, rcwa::Complex bx, rcwa::Real a,
           std::optional<rcwa::CoordinateMap> map, std::array<rcwa::Complex, 2> top,
           std::array<rcwa::Complex, 2> bottom) {
            rcwa::InvariantScattering out;
            {
                py::gil_scoped_release release;
                out = rcwa::invariantScattering(invariant(b, e, x, z, o, p, w, bx, a, map), height, top,
                                                bottom);
            }
            auto d = scattering(out.scattering);
            d["top_modes"] = array(out.topModes);
            d["bottom_modes"] = array(out.bottomModes);
            d["eigenvalues"] = vectorArray(out.eigenvalues);
            d["beta"] = vectorArray(out.beta);
            d["eigen_residual"] = out.eigenResidual;
            return d;
        },
        py::arg("boundaries"), py::arg("epsilon"), py::arg("mu_x"), py::arg("mu_z"), py::kw_only(),
        py::arg("thickness"), py::arg("order"), py::arg("period"), py::arg("wavelength"),
        py::arg("bloch") = 0, py::arg("angle_deg") = 0, py::arg("coordinate_map") = py::none(),
        py::arg("top") = std::array<rcwa::Complex, 2>{1, 1},
        py::arg("bottom") = std::array<rcwa::Complex, 2>{1, 1});
    m.def("cascade", [](py::dict a, py::dict b) {
        auto upper = scattering(a), lower = scattering(b);
        rcwa::SMatrix out;
        {
            py::gil_scoped_release release;
            out = rcwa::cascadeSelectedPorts(upper, lower);
        }
        return scattering(out);
    });
    m.def(
        "mapped_wavevectors",
        [](py::object h, std::array<rcwa::Real, 2> period, rcwa::Real wavelength,
           std::array<rcwa::Complex, 2> bloch, rcwa::CoordinateMaps maps) {
            auto basis = orders(h);
            std::pair<rcwa::Matrix, rcwa::Matrix> out;
            {
                py::gil_scoped_release release;
                out = rcwa::mappedWavevectors(basis, {period[0], period[1]}, wavelength, bloch, maps);
            }
            return py::make_tuple(array(out.first), array(out.second));
        },
        py::arg("orders"), py::kw_only(), py::arg("period"), py::arg("wavelength"),
        py::arg("bloch") = std::array<rcwa::Complex, 2>{}, py::arg("maps") = rcwa::CoordinateMaps{});
    m.def("maxwell_operator", [](py::dict d, py::object x, py::object y) {
        auto t = tensors(d);
        auto kx = matrix(x), ky = matrix(y);
        rcwa::Matrix out;
        {
            py::gil_scoped_release release;
            out = rcwa::mappedMaxwellOperator(t, kx, ky);
        }
        return array(out);
    });
    py::class_<rcwa::MappedModes>(m, "MappedModes")
        .def_property_readonly("gamma", [](const rcwa::MappedModes &s) { return vectorArray(s.gamma); })
        .def_property_readonly("vectors", [](const rcwa::MappedModes &s) { return array(s.vectors); })
        .def_readonly("residual", &rcwa::MappedModes::residual);
    m.def(
        "mapped_modes",
        [](py::dict d, std::array<rcwa::Real, 2> period, rcwa::Real wavelength,
           std::array<rcwa::Complex, 2> bloch, rcwa::CoordinateMaps maps) {
            auto t = tensors(d);
            auto h = orders(d["orders"]);
            py::gil_scoped_release release;
            auto k = rcwa::mappedWavevectors(h, {period[0], period[1]}, wavelength, bloch, maps);
            return rcwa::mappedModes(t, k.first, k.second);
        },
        py::arg("tensors"), py::kw_only(), py::arg("period"), py::arg("wavelength"),
        py::arg("bloch") = std::array<rcwa::Complex, 2>{}, py::arg("maps") = rcwa::CoordinateMaps{});
    py::class_<rcwa::MappedStack>(m, "MappedStack")
        .def(py::init([](py::sequence ds, std::array<rcwa::Real, 2> period, rcwa::Real wavelength,
                         std::array<rcwa::Complex, 2> bloch, rcwa::CoordinateMaps maps) {
                 std::vector<rcwa::TensorFourierMatrices> ts;
                 std::vector<rcwa::HarmonicIndex> basis;
                 for (auto item : ds) {
                     auto d = py::cast<py::dict>(item);
                     auto h = orders(d["orders"]);
                     if (ts.empty())
                         basis = h;
                     else {
                         if (h.size() != basis.size())
                             throw std::invalid_argument("layer bases differ");
                         for (std::size_t j = 0; j < h.size(); ++j)
                             if (h[j].m != basis[j].m || h[j].n != basis[j].n)
                                 throw std::invalid_argument("layer bases differ");
                     }
                     ts.push_back(tensors(d));
                 }
                 py::gil_scoped_release release;
                 return rcwa::MappedStack(ts, basis, {period[0], period[1]}, wavelength, bloch, maps);
             }),
             py::arg("tensors"), py::kw_only(), py::arg("period"), py::arg("wavelength"),
             py::arg("bloch") = std::array<rcwa::Complex, 2>{}, py::arg("maps") = rcwa::CoordinateMaps{})
        .def_property_readonly("modes", &rcwa::MappedStack::modes)
        .def("scattering", [](const rcwa::MappedStack &s, const std::vector<rcwa::Real> &h) {
            rcwa::SMatrix out;
            {
                py::gil_scoped_release release;
                out = s.scattering(h);
            }
            return scattering(out);
        });
}
