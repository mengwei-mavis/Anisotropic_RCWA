#include "rcwaAnalysis.hpp"
#include "rcwa/fourier.hpp"
#include "rcwa/field.hpp"
#include "rcwa/excitation.hpp"
#include "rcwa/material.hpp"
#include "rcwa/smatrix.hpp"
#include "rcwa/physics.hpp"

#include "rcwa/computation.hpp"
#include "rcwa/spectrum.hpp"
#include "rcwaBindingUtils.hpp"
#include <pybind11/stl/filesystem.h>

#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>
#include <pybind11/functional.h>

namespace py = pybind11;

namespace {

using ComplexArray = py::array_t<rcwa::Complex, py::array::c_style | py::array::forcecast>;

py::array_t<rcwa::Complex> toArray(const rcwa::Matrix &matrix) {
    py::array_t<rcwa::Complex> result(
        {static_cast<py::ssize_t>(matrix.rows()), static_cast<py::ssize_t>(matrix.cols())});
    std::copy(matrix.data().begin(), matrix.data().end(), result.mutable_data());
    return result;
}

rcwa::Matrix toMatrix(const ComplexArray &a) {
    if (a.ndim() != 2)
        throw std::invalid_argument("expected a matrix");
    return {static_cast<std::size_t>(a.shape(0)), static_cast<std::size_t>(a.shape(1)),
            std::vector<rcwa::Complex>(a.data(), a.data() + a.size())};
}
py::array_t<rcwa::Complex> toVector(const std::vector<rcwa::Complex> &v) {
    py::array_t<rcwa::Complex> a(v.size());
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}
py::dict projection(const rcwa::LeastSquaresResult &r, bool vector = false) {
    py::dict d;
    d["coefficients"] =
        vector ? py::object(toVector(r.coefficients.data())) : py::object(toArray(r.coefficients));
    d["relative_residual"] = r.relativeResidual;
    d["rank"] = r.rank;
    d["condition"] = r.condition;
    return d;
}
std::vector<rcwa::Complex> rootSeeds(py::object initial) {
    if (py::isinstance<py::int_>(initial) || py::isinstance<py::float_>(initial) ||
        PyComplex_Check(initial.ptr()))
        return {initial.cast<rcwa::Complex>()};
    return initial.cast<std::vector<rcwa::Complex>>();
}

template <typename Input, typename Evaluate>
py::array_t<rcwa::Complex> catalogValues(
    const py::array_t<Input, py::array::c_style | py::array::forcecast>& input,
    Evaluate evaluate) {
    if (input.ndim() != 1)
        throw std::invalid_argument("catalog evaluation expects a one-dimensional array");
    py::array_t<rcwa::Complex> output(input.size());
    {
        py::gil_scoped_release release;
        for (py::ssize_t j = 0; j < input.size(); ++j)
            output.mutable_data()[j] = evaluate(input.data()[j]);
    }
    return output;
}
} // namespace

void bindRcwaAnalysis(py::module_ &module) {
    module.def("planarSurfacePlasmon", [](rcwa::Complex metalEpsilon,
        rcwa::Complex dielectricEpsilon, rcwa::Real wavelength, rcwa::Complex ky) {
        const auto r = rcwa::planarSurfacePlasmon(metalEpsilon, dielectricEpsilon, wavelength, ky);
        py::dict out;
        out["beta"] = r.beta; out["q_metal"] = r.metalQ;
        out["q_dielectric"] = r.dielectricQ;
        out["boundary_residual"] = r.boundaryResidual; out["bound"] = r.bound;
        out["propagation_length_um"] = r.propagationLengthUm;
        out["metal_penetration_um"] = r.metalPenetrationUm;
        out["dielectric_penetration_um"] = r.dielectricPenetrationUm;
        out["attenuation_db_per_mm"] = r.attenuationDbPerMm;
        out["poynting"] = r.poynting; out["lorentz_integral"] = r.lorentzIntegral;
        return out;
    }, py::arg("metal_epsilon"), py::arg("dielectric_epsilon") = rcwa::Complex{1},
       py::arg("wavelength_um") = 1.0, py::arg("ky_normalized") = rcwa::Complex{},
       "Planar nonmagnetic TM surface mode from relative permittivities. "
       "Returns k0-normalized beta/q, bound-mode status and intensity 1/e lengths in um. "
       "Check bound before interpreting the algebraic root as a surface plasmon.");
    py::class_<rcwa::CatalogMaterial>(module, "_CatalogMaterial")
        .def_readonly("name", &rcwa::CatalogMaterial::name)
        .def_readonly("citation", &rcwa::CatalogMaterial::citation)
        .def_readonly("version", &rcwa::CatalogMaterial::version)
        .def_readonly("source_file", &rcwa::CatalogMaterial::sourceFile)
        .def_readonly("source_sha256", &rcwa::CatalogMaterial::sourceSha256)
        .def_readonly("strengths", &rcwa::CatalogMaterial::strengths)
        .def_readonly("poles_squared", &rcwa::CatalogMaterial::polesSquared)
        .def_readonly("wavelength_um", &rcwa::CatalogMaterial::wavelengths)
        .def_readonly("n", &rcwa::CatalogMaterial::n)
        .def_readonly("k", &rcwa::CatalogMaterial::k)
        .def_readonly("alloy_parameters", &rcwa::CatalogMaterial::alloyParameters)
        .def_readonly("temperature_k", &rcwa::CatalogMaterial::temperature)
        .def_readonly("composition", &rcwa::CatalogMaterial::composition)
        .def_property_readonly("valid_range_um", [](const rcwa::CatalogMaterial& material) {
            return std::make_pair(material.validRange[0], material.validRange[1]);
        })
        .def("index", &rcwa::CatalogMaterial::index,
             py::call_guard<py::gil_scoped_release>())
        .def("epsilon", &rcwa::CatalogMaterial::epsilon,
             py::call_guard<py::gil_scoped_release>())
        .def("epsilonK0", &rcwa::CatalogMaterial::epsilonK0,
             py::call_guard<py::gil_scoped_release>())
        .def("indexBatch", [](const rcwa::CatalogMaterial& material,
            const py::array_t<rcwa::Real, py::array::c_style | py::array::forcecast>& values) {
            return catalogValues(values, [&](rcwa::Real wavelength) {
                return material.index(wavelength);
            });
        })
        .def("epsilonBatch", [](const rcwa::CatalogMaterial& material,
            const py::array_t<rcwa::Real, py::array::c_style | py::array::forcecast>& values) {
            return catalogValues(values, [&](rcwa::Real wavelength) {
                return material.epsilon(wavelength);
            });
        })
        .def("epsilonK0Batch", [](const rcwa::CatalogMaterial& material,
            const ComplexArray& values) {
            return catalogValues(values, [&](rcwa::Complex k0) {
                return material.epsilonK0(k0);
            });
        });
    module.def("_analyticMaterialCatalog", &rcwa::analyticMaterialCatalog);
    module.def("_catalogMaterial", &rcwa::catalogMaterial,
               py::arg("name"), py::arg("temperature_k") = py::none(),
               py::arg("composition") = py::none());
    module.def("_tabulatedCatalogMaterial", &rcwa::tabulatedCatalogMaterial,
               py::arg("name"), py::arg("path"), py::arg("citation"),
               py::arg("source_file"), py::arg("source_sha256"));

    module.def("convergenceScan", [](py::function evaluate, std::size_t levels, rcwa::Real atol,
        rcwa::Real rtol, std::size_t stableSteps, bool stop) {
        rcwa::ConvergenceResult result;
        {
            py::gil_scoped_release release;
            result = rcwa::convergenceScan([&](std::size_t i) {
                py::gil_scoped_acquire acquire;
                const auto values = evaluate(i).cast<ComplexArray>();
                if (values.ndim() != 1)
                    throw std::invalid_argument("convergence callback must return a flat vector");
                return std::vector<rcwa::Complex>(values.data(), values.data() + values.size());
            }, levels, atol, rtol, stableSteps, stop);
        }
        py::dict out;
        out["converged"] = result.converged;
        py::list history;
        for (const auto& step : result.history) {
            py::dict entry;
            entry["absolute_change"] = step.absoluteChange;
            entry["scaled_change"] = step.scaledChange;
            entry["accepted"] = step.accepted;
            history.append(std::move(entry));
        }
        out["history"] = std::move(history);
        return out;
    }, py::arg("evaluate"), py::arg("levels"), py::arg("atol") = 1e-4, py::arg("rtol") = 1e-3,
       py::arg("stable_steps") = 2, py::arg("stop_on_convergence") = true);
    module.def(
        "piecewiseConvolution",
        [](const std::vector<rcwa::Real> &boundaries, const ComplexArray &values, int order,
           rcwa::Real period) {
            if (values.ndim() != 1) {
                throw std::invalid_argument("values must be one-dimensional");
            }
            std::vector<rcwa::Complex> profile(values.data(), values.data() + values.size());
            rcwa::Matrix result;
            {
                py::gil_scoped_release release;
                result = rcwa::piecewiseConvolution(boundaries, profile, order, period);
            }
            return toArray(result);
        },
        py::arg("Boundaries"), py::arg("Values"), py::arg("Order"), py::arg("Period"));

    module.def(
        "fieldOverlap",
        [](const ComplexArray &first, const ComplexArray &second,
           const py::array_t<rcwa::Real, py::array::c_style | py::array::forcecast> &weights,
           std::array<rcwa::Real, 3> normal, bool reciprocity) {
            if (first.ndim() != 2 || second.ndim() != 2 || first.shape(1) != 6 || second.shape(1) != 6 ||
                first.shape(0) != second.shape(0) || weights.ndim() != 1 ||
                weights.shape(0) != first.shape(0)) {
                throw std::invalid_argument("fields must have shape (points, 6)");
            }
            std::vector<rcwa::Complex> a(first.data(), first.data() + first.size());
            std::vector<rcwa::Complex> b(second.data(), second.data() + second.size());
            std::vector<rcwa::Real> w(weights.data(), weights.data() + weights.size());
            rcwa::Complex result;
            {
                py::gil_scoped_release release;
                result = rcwa::fieldOverlap(a, b, w, {normal[0], normal[1], normal[2]}, reciprocity);
            }
            return result;
        },
        py::arg("first"), py::arg("second"), py::arg("weights"),
        py::arg("normal") = std::array<rcwa::Real, 3>{0, 0, 1}, py::arg("reciprocity") = false);

    module.def(
        "solveSourceFeedback",
        [](const ComplexArray &response, const ComplexArray &susceptibility, const ComplexArray &drive) {
            if (response.ndim() != 2 || susceptibility.ndim() != 2 || drive.ndim() != 1)
                throw std::invalid_argument("feedback arrays have invalid dimensions");
            rcwa::Matrix g(
                response.shape(0), response.shape(1),
                std::vector<rcwa::Complex>(response.data(), response.data() + response.size()));
            rcwa::Matrix chi(susceptibility.shape(0), susceptibility.shape(1),
                             std::vector<rcwa::Complex>(susceptibility.data(),
                                                        susceptibility.data() + susceptibility.size()));
            std::vector<rcwa::Complex> input(drive.data(), drive.data() + drive.size());
            rcwa::FeedbackResult result;
            {
                py::gil_scoped_release release;
                result = rcwa::solveSourceFeedback(g, chi, input);
            }
            py::dict out;
            py::array_t<rcwa::Complex> amplitudes(result.amplitudes.size());
            py::array_t<rcwa::Complex> field(result.field.size());
            std::copy(result.amplitudes.begin(), result.amplitudes.end(), amplitudes.mutable_data());
            std::copy(result.field.begin(), result.field.end(), field.mutable_data());
            out["amplitudes"] = std::move(amplitudes);
            out["field"] = std::move(field);
            out["relative_residual"] = result.relativeResidual;
            out["supplied_power"] = result.suppliedPower;
            out["condition"] = result.condition;
            return out;
        },
        py::arg("response"), py::arg("susceptibility"), py::arg("drive"));
    module.def(
        "projectModes",
        [](const ComplexArray &samples, const ComplexArray &basis,
           std::optional<std::vector<rcwa::Real>> weights, std::optional<rcwa::Real> rcond) {
            auto field = toMatrix(samples);
            if (basis.ndim() != 3 || basis.shape(0) != samples.shape(0) ||
                basis.shape(1) != samples.shape(1))
                throw std::invalid_argument("basis must have shape (points,components,modes)");
            rcwa::Matrix modes(field.size(), basis.shape(2),
                               std::vector<rcwa::Complex>(basis.data(), basis.data() + basis.size()));
            rcwa::LeastSquaresResult out;
            {
                py::gil_scoped_release release;
                out =
                    rcwa::projectModes(field, modes, field.cols(),
                                       weights.value_or(std::vector<rcwa::Real>{}), rcond.value_or(-1));
            }
            return projection(out, true);
        },
        py::arg("samples"), py::arg("basis"), py::kw_only(), py::arg("weights") = py::none(),
        py::arg("rcond") = py::none());
    module.def(
        "projectFieldSamples",
        [](const std::vector<std::array<rcwa::Real, 2>> &points, const ComplexArray &electric,
           const py::array_t<rcwa::Real, py::array::c_style | py::array::forcecast> &orders,
           std::array<rcwa::Real, 2> period, std::array<rcwa::Complex, 2> bloch,
           std::optional<std::vector<rcwa::Real>> weights, std::string method, rcwa::Real reference,
           bool bottom) {
            auto field = toMatrix(electric);
            if (field.cols() != 2)
                throw std::invalid_argument("electric samples must have two columns: Ex, Ey");
            std::vector<rcwa::Vec2> xy;
            for (auto p : points)
                xy.push_back({p[0], p[1]});
            if (orders.ndim() != 2 || orders.shape(1) != 2)
                throw std::invalid_argument("orders must be integer pairs");
            std::vector<rcwa::HarmonicIndex> h;
            auto values = orders.unchecked<2>();
            for (py::ssize_t j = 0; j < orders.shape(0); ++j) {
                for (int c = 0; c < 2; ++c)
                    if (!std::isfinite(values(j, c)) || values(j, c) != std::round(values(j, c)) ||
                        values(j, c) < std::numeric_limits<int>::min() ||
                        values(j, c) > std::numeric_limits<int>::max())
                        throw std::invalid_argument("orders must be integer pairs");
                h.push_back({static_cast<int>(values(j, 0)), static_cast<int>(values(j, 1))});
            }
            if (method != "quadrature" && method != "least_squares")
                throw std::invalid_argument("method must be quadrature or least_squares");
            rcwa::requireFinite(reference, "reference z");
            rcwa::LeastSquaresResult out;
            {
                py::gil_scoped_release release;
                out = rcwa::projectFieldSamples(xy, field, h, {period[0], period[1]}, bloch,
                                                weights.value_or(std::vector<rcwa::Real>{}),
                                                method == "quadrature");
            }
            auto d = projection(out);
            py::dict excitation, entry;
            py::list orderList, coefficientList;
            for (std::size_t j = 0; j < h.size(); ++j) {
                orderList.append(py::make_tuple(h[j].m, h[j].n));
                coefficientList.append(py::make_tuple(out.coefficients(j, 0), out.coefficients(j, 1)));
            }
            entry["Orders"] = orderList;
            entry["Electric"] = coefficientList;
            entry["BlochReduced"] = bloch;
            entry["ReferenceZ"] = reference;
            entry["FromBottom"] = bottom;
            py::list fields;
            fields.append(entry);
            excitation["FourierFields"] = fields;
            d["excitation"] = excitation;
            return d;
        },
        py::arg("points"), py::arg("electric"), py::arg("orders"), py::kw_only(), py::arg("period"),
        py::arg("bloch") = std::array<rcwa::Complex, 2>{}, py::arg("weights") = py::none(),
        py::arg("method") = "least_squares", py::arg("reference_z") = 0, py::arg("from_bottom") = false);
    py::class_<rcwa::RootResult>(module, "RootResult")
        .def_readonly("root", &rcwa::RootResult::root)
        .def_readonly("value", &rcwa::RootResult::value)
        .def_readonly("residual", &rcwa::RootResult::residual)
        .def_readonly("error", &rcwa::RootResult::error)
        .def_readonly("iterations", &rcwa::RootResult::iterations)
        .def_readonly("converged", &rcwa::RootResult::converged)
        .def_readonly("status", &rcwa::RootResult::status)
        .def_readonly("history", &rcwa::RootResult::history);
    module.def(
        "findComplexRoot",
        [](rcwa::ComplexFunction function, py::object initial, rcwa::Real tolerance, rcwa::Real residual,
           int iterations, std::optional<std::array<rcwa::Real, 4>> bounds, bool analytic) {
            auto seeds = rootSeeds(initial);
            py::gil_scoped_release release;
            return rcwa::findComplexRoot(function, seeds,
                                         {tolerance, residual, iterations, bounds, analytic});
        },
        py::arg("function"), py::arg("initial"), py::kw_only(), py::arg("tolerance") = 1e-11,
        py::arg("residual_tolerance") = 1e-10, py::arg("max_iterations") = 60,
        py::arg("bounds") = py::none(), py::arg("analytic") = true);
    module.def(
        "findZerosPoles",
        [](rcwa::ComplexFunction function, std::array<rcwa::Real, 4> bounds, int zeros, int poles,
           unsigned seed, rcwa::Real tolerance, rcwa::Real residual, int iterations, bool analytic) {
            rcwa::ZerosPolesResult result;
            {
                py::gil_scoped_release release;
                result = rcwa::findZerosPoles(function, bounds, zeros, poles, seed,
                                              {tolerance, residual, iterations, bounds, analytic});
            }
            py::dict d;
            d["zeros"] = result.zeros;
            d["poles"] = result.poles;
            py::list attempts;
            for (auto &a : result.attempts) {
                py::dict r;
                r["kind"] = a.pole ? "pole" : "zero";
                r["accepted"] = a.accepted;
                r["result"] = std::move(a.result);
                attempts.append(r);
            }
            d["attempts"] = attempts;
            return d;
        },
        py::arg("function"), py::arg("bounds"), py::kw_only(), py::arg("zero_attempts") = 12,
        py::arg("pole_attempts") = 12, py::arg("seed") = 0, py::arg("tolerance") = 1e-11,
        py::arg("residual_tolerance") = 1e-10, py::arg("max_iterations") = 60,
        py::arg("analytic") = true);
    module.def("contourCount", &rcwa::contourCount, py::arg("function"), py::arg("contour"),
               py::kw_only(), py::arg("max_phase_step") = rcwa::pi / 2,
               py::call_guard<py::gil_scoped_release>());
    module.def(
        "qualityFactor",
        [](rcwa::Complex pole, std::string variable) {
            if (variable != "frequency" && variable != "wavelength")
                throw std::invalid_argument("variable must be frequency or wavelength");
            return rcwa::qualityFactor(pole, variable == "wavelength");
        },
        py::arg("pole"), py::kw_only(), py::arg("variable") = "frequency");
    module.def(
        "qualityFromThicknessPoles",
        [](std::vector<rcwa::Complex> waves, std::vector<rcwa::Complex> poles,
           std::optional<rcwa::Real> h) {
            auto [wave, height] = rcwa::qualityFromThicknessPoles(waves, poles, h);
            py::dict d;
            d["Q"] = rcwa::qualityFactor(wave, true);
            d["wavelength_pole"] = wave;
            d["height"] = height;
            return d;
        },
        py::arg("wavelengths"), py::arg("thickness_poles"), py::arg("height") = py::none());
    py::class_<rcwa::PeakMetrics>(module, "PeakMetrics")
        .def_readonly("wavelength_um", &rcwa::PeakMetrics::wavelengthUm)
        .def_readonly("value", &rcwa::PeakMetrics::value)
        .def_readonly("fwhm_um", &rcwa::PeakMetrics::fwhmUm)
        .def_readonly("left_half_max_um", &rcwa::PeakMetrics::leftHalfMaxUm)
        .def_readonly("right_half_max_um", &rcwa::PeakMetrics::rightHalfMaxUm);
    module.def("measurePeak", &rcwa::measurePeak, py::arg("wavelengths_um"), py::arg("values"),
               py::kw_only(), py::arg("window_um") = py::none(),
               py::call_guard<py::gil_scoped_release>());

    module.def(
        "bismuthIronGarnetEpsilonTensor",
        [](rcwa::Real wavelength, rcwa::Real nA, rcwa::Real nB, rcwa::Real kA, rcwa::Real kB,
           rcwa::Real g, rcwa::Real decay, rcwa::Real floor, rcwa::Real sign) {
            auto t = rcwa::bismuthIronGarnetEpsilon(wavelength, {nA, nB, kA, kB, g, decay, floor, sign});
            py::array_t<rcwa::Complex> out({3, 3});
            std::copy(t.v.begin(), t.v.end(), out.mutable_data());
            return out;
        },
        py::arg("wavelength_um"), py::kw_only(), py::arg("refractive_index_a") = 2.36,
        py::arg("refractive_index_b_nm") = 413., py::arg("extinction_a_nm") = 1660.,
        py::arg("extinction_b") = 15.2, py::arg("gyration_prefactor") = 100.,
        py::arg("gyration_decay_per_nm") = .011, py::arg("gyration_floor") = 0.,
        py::arg("magnetization_sign") = 1.);

    using Range = std::array<std::size_t, 2>;
    py::class_<rcwa::DiskMatrix>(module, "DiskMatrix")
        .def_property_readonly(
            "shape", [](const rcwa::DiskMatrix &a) { return py::make_tuple(a.rows(), a.cols()); })
        .def_property_readonly("path", &rcwa::DiskMatrix::path)
        .def(
            "read",
            [](const rcwa::DiskMatrix &a, std::optional<Range> rows, std::optional<Range> cols) {
                auto r = rows.value_or(Range{0, a.rows()}), c = cols.value_or(Range{0, a.cols()});
                if (r[1] < r[0] || c[1] < c[0])
                    throw std::out_of_range("reversed block range");
                rcwa::Matrix out;
                {
                    py::gil_scoped_release release;
                    out = a.read(r[0], c[0], r[1] - r[0], c[1] - c[0]);
                }
                return toArray(out);
            },
            py::arg("rows") = py::none(), py::arg("columns") = py::none())
        .def("write", [](const rcwa::DiskMatrix &a, Range r, Range c, const ComplexArray &values) {
            auto m = toMatrix(values);
            if (r[1] < r[0] || c[1] < c[0] || r[1] - r[0] != m.rows() || c[1] - c[0] != m.cols())
                throw std::invalid_argument("block shape mismatch");
            py::gil_scoped_release release;
            a.write(r[0], c[0], m);
        });
    py::class_<rcwa::DiskWorkspace>(module, "DiskWorkspace")
        .def(py::init(
                 [](std::optional<std::filesystem::path> dir, std::size_t budget, std::size_t block) {
                     return rcwa::DiskWorkspace(dir.value_or(std::filesystem::path{}), budget, block);
                 }),
             py::arg("directory") = py::none(), py::kw_only(),
             py::arg("memory_budget") = 64 * 1024 * 1024, py::arg("block_size") = 128)
        .def(
            "__enter__", [](rcwa::DiskWorkspace &s) -> rcwa::DiskWorkspace & { return s; },
            py::return_value_policy::reference_internal)
        .def("__exit__", [](rcwa::DiskWorkspace &s, py::object, py::object, py::object) { s.close(); })
        .def("close", &rcwa::DiskWorkspace::close)
        .def_property_readonly("closed", &rcwa::DiskWorkspace::closed)
        .def_property_readonly("directory", &rcwa::DiskWorkspace::directory)
        .def("empty", [](rcwa::DiskWorkspace &s, Range shape) { return s.empty(shape[0], shape[1]); })
        .def("array",
             [](rcwa::DiskWorkspace &s, py::object a) {
                 if (py::isinstance<rcwa::DiskMatrix>(a)) {
                     auto source = a.cast<rcwa::DiskMatrix>();
                     py::gil_scoped_release release;
                     return s.array(source);
                 }
                 auto source = toMatrix(a.cast<ComplexArray>());
                 py::gil_scoped_release release;
                 return s.array(source);
             })
        .def("identity", &rcwa::DiskWorkspace::identity, py::call_guard<py::gil_scoped_release>())
        .def(
            "block",
            [](rcwa::DiskWorkspace &s, const rcwa::DiskMatrix &a, Range r, Range c) {
                if (r[1] < r[0] || c[1] < c[0])
                    throw std::out_of_range("reversed block");
                return s.block(a, r[0], c[0], r[1] - r[0], c[1] - c[0]);
            },
            py::call_guard<py::gil_scoped_release>())
        .def("concatenate", &rcwa::DiskWorkspace::concatenate, py::call_guard<py::gil_scoped_release>())
        .def("add", &rcwa::DiskWorkspace::add, py::arg("a"), py::arg("b"), py::kw_only(),
             py::arg("alpha") = 1, py::arg("beta") = 1, py::call_guard<py::gil_scoped_release>())
        .def("matmul", &rcwa::DiskWorkspace::matmul, py::call_guard<py::gil_scoped_release>())
        .def("solve", &rcwa::DiskWorkspace::solve, py::call_guard<py::gil_scoped_release>())
        .def("scattering",
             [](rcwa::DiskWorkspace &s, py::dict blocks) {
                 py::dict out;
                 for (auto key : {"S11", "S12", "S21", "S22"}) {
                     auto a = toMatrix(blocks[key].cast<ComplexArray>());
                     rcwa::DiskMatrix disk;
                     {
                         py::gil_scoped_release release;
                         disk = s.array(a);
                     }
                     out[key] = disk;
                 }
                 return out;
             })
        .def("cascade", [](rcwa::DiskWorkspace &s, py::dict a, py::dict b) {
            rcwa::DiskScattering upper, lower, out;
            std::array<const char *, 4> keys{"S11", "S12", "S21", "S22"};
            for (int j = 0; j < 4; ++j) {
                upper[j] = a[keys[j]].cast<rcwa::DiskMatrix>();
                lower[j] = b[keys[j]].cast<rcwa::DiskMatrix>();
            }
            {
                py::gil_scoped_release release;
                out = s.cascade(upper, lower);
            }
            py::dict d;
            for (int j = 0; j < 4; ++j)
                d[keys[j]] = out[j];
            return d;
        });

    module.def(
        "combineForwardReverseSpectrum",
        [](py::array spectrum, py::array forward, py::array reverse, rcwa::Real fa, rcwa::Real ra) {
            auto rows = [](py::array a, bool thermal) {
                if (a.ndim() != 1)
                    throw std::invalid_argument("expected one dimensional structured rows");
                const auto field = [&](const char *name) {
                    return py::array_t<rcwa::Real, py::array::c_style | py::array::forcecast>(
                        a.attr("__getitem__")(name));
                };
                auto waves = field("lambda_um"), theta = field("theta_deg"), phi = field("phi_deg"),
                     harmonics = field("harmonics");
                auto pol =
                    a.attr("__getitem__")("pol").attr("tolist")().cast<std::vector<std::string>>();
                auto absorption = field(thermal ? "absorptivity" : "A"),
                     first = field(thermal ? "emissivity" : "R"),
                     second = field(thermal ? "incident_scattering" : "T");
                std::vector<rcwa::DirectionalSpectrumRow> out;
                for (py::ssize_t j = 0; j < a.shape(0); ++j) {
                    const auto h = harmonics.data()[j];
                    if (!std::isfinite(h) || h != std::round(h) || h > std::numeric_limits<int>::max() ||
                        h < 1)
                        throw std::invalid_argument("invalid harmonic count");
                    rcwa::DirectionalSpectrumRow r{waves.data()[j], theta.data()[j], phi.data()[j],
                                                   static_cast<int>(h), pol[j]};
                    r.absorption = absorption.data()[j];
                    if (thermal) {
                        r.emissivity = first.data()[j];
                        r.incidentScattering = second.data()[j];
                    } else {
                        r.reflection = first.data()[j];
                        r.transmission = second.data()[j];
                    }
                    out.push_back(r);
                }
                return out;
            };
            auto a = rows(spectrum, false), b = rows(forward, true), c = rows(reverse, true);
            std::vector<rcwa::PairedSpectrumRow> result;
            {
                py::gil_scoped_release release;
                result = rcwa::combineDirectionalSpectra(a, b, c, fa, ra);
            }
            return rcwaPy::pairedSpectrumArray(result);
        },
        py::arg("raw"), py::arg("forward_channels"), py::arg("reverse_channels"), py::kw_only(),
        py::arg("forward_angle_deg"), py::arg("reverse_angle_deg"));

    module.def(
        "interpolateScattering",
        [](const std::vector<rcwa::Real> &x, const ComplexArray &input,
           const py::array_t<rcwa::Real, py::array::c_style | py::array::forcecast> &points, int axis,
           std::string method, std::string representation, std::optional<std::size_t> reference) {
            if (input.ndim() < 3 || axis < 0 || axis >= input.ndim() - 2 ||
                static_cast<std::size_t>(input.shape(axis)) != x.size() || points.ndim() > 1)
                throw std::invalid_argument("invalid scattering interpolation axes");
            auto shape = input.request().shape;
            std::size_t before = 1, after = 1;
            for (int j = 0; j < axis; ++j)
                before *= shape[j];
            for (py::ssize_t j = axis + 1; j < input.ndim(); ++j)
                after *= shape[j];
            rcwa::Matrix table(x.size(), before * after);
            for (std::size_t a = 0; a < before; ++a)
                for (std::size_t j = 0; j < x.size(); ++j)
                    std::copy_n(input.data() + (a * x.size() + j) * after, after,
                                table.data().data() + j * before * after + a * after);
            std::vector<rcwa::Real> p(points.data(), points.data() + points.size());
            rcwa::Matrix result;
            {
                py::gil_scoped_release release;
                result = rcwa::interpolateScattering(x, table, p, shape[shape.size() - 2], shape.back(),
                                                     method, representation, reference);
            }
            if (points.ndim() == 0)
                shape.erase(shape.begin() + axis);
            else
                shape[axis] = points.size();
            py::array_t<rcwa::Complex> out(shape);
            for (std::size_t a = 0; a < before; ++a)
                for (std::size_t j = 0; j < p.size(); ++j)
                    std::copy_n(result.data().data() + j * before * after + a * after, after,
                                out.mutable_data() + (a * p.size() + j) * after);
            return out;
        },
        py::arg("x"), py::arg("scattering"), py::arg("points"), py::kw_only(), py::arg("axis") = 0,
        py::arg("method") = "cubic", py::arg("representation") = "reciprocal",
        py::arg("reference") = py::none());

    module.def("fileSha256", &rcwa::fileSha256, py::call_guard<py::gil_scoped_release>());
    module.def("solverFingerprint", &rcwa::solverFingerprint, py::call_guard<py::gil_scoped_release>());
    module.def("validateMaterialProvenance", &rcwa::validateMaterialProvenance,
               py::call_guard<py::gil_scoped_release>());
    py::class_<rcwa::ScanStore>(module, "ScanStore")
        .def(py::init<std::filesystem::path, std::string, std::string>(),
             py::call_guard<py::gil_scoped_release>())
        .def("get",
             [](const rcwa::ScanStore &s, std::string point) -> py::object {
                 std::optional<std::string> result;
                 {
                     py::gil_scoped_release release;
                     result = s.get(point);
                 }
                 return result ? py::object(py::bytes(*result)) : py::none();
             })
        .def("put",
             [](rcwa::ScanStore &s, std::string point, py::bytes payload) {
                 auto bytes = payload.cast<std::string>();
                 py::gil_scoped_release release;
                 s.put(point, bytes);
             })
        .def("close", &rcwa::ScanStore::close);
}
