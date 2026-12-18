#include "rcwaModes.hpp"
#include "rcwaBindingUtils.hpp"
#include "rcwa/modes.hpp"
#include "rcwa/bands.hpp"
#include "rcwa/computation.hpp"
#include "rcwa/physics.hpp"
#include <pybind11/stl/filesystem.h>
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
rcwa::Tensor3 constitutiveTensor(py::handle value) {
    auto a=Array::ensure(value);
    if (a && a.ndim()==0) return rcwa::Tensor3::isotropic(*a.data());
    return rcwaPy::tensorFromArray(value);
}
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
    if (d.contains("field_grid") && !d["field_grid"].is_none()) {
        const auto g=d["field_grid"].cast<py::dict>();
        auto grid=std::make_shared<rcwa::PiecewiseMaterialGrid>();
        grid->x=g["x"].cast<std::vector<rcwa::Real>>(); grid->y=g["y"].cast<std::vector<rcwa::Real>>();
        if (g.contains("origin")) {
            const auto p=g["origin"].cast<std::array<rcwa::Real,2>>(); grid->originFraction={p[0],p[1]};
        }
        if (g.contains("midpoint_quadrature")) grid->midpointQuadrature=g["midpoint_quadrature"].cast<bool>();
        for (auto [name,values] : {std::pair{"epsilon",&grid->epsilon},std::pair{"mu",&grid->mu}}) {
            auto a=Array::ensure(g[name]);
            if (!a || a.ndim()!=3 || a.shape(1)!=3 || a.shape(2)!=3)
                throw std::invalid_argument("material grid tensors must have shape (cells,3,3)");
            values->resize(a.shape(0));
            for (std::size_t i=0;i<values->size();++i)
                std::copy_n(a.data()+9*i,9,(*values)[i].v.begin());
        }
        rcwa::validateMaterialGrid(*grid);
        t.fieldGrid=std::move(grid);
    }
    if (d.contains("metadata")) {
        auto meta=d["metadata"].cast<py::dict>();
        if (meta.contains("li_order")) {
            const auto order=meta["li_order"].cast<std::string>();
            if (order!="YThenX" && order!="XThenY" && order!="Auto") throw std::invalid_argument("invalid Li order");
            t.metadata.liOrder=order=="Auto" ? rcwa::LiOrder::Auto : order=="XThenY" ? rcwa::LiOrder::XThenY : rcwa::LiOrder::YThenX;
        }
        if (meta.contains("li_orders") && !meta["li_orders"].is_none()) {
            const auto entries=meta["li_orders"].cast<std::array<int,12>>();
            rcwa::LiOperatorOrders orders;
            for (std::size_t j=0;j<12;++j) {
                if (entries[j]<-1 || entries[j]>1) throw std::invalid_argument("invalid Li operator order");
                orders[j]=entries[j]==0 ? rcwa::LiOrder::Auto : entries[j]==-1 ? rcwa::LiOrder::XThenY : rcwa::LiOrder::YThenX;
            }
            t.metadata.liOperatorOrders=orders;
        }
        if (meta.contains("fourier_formulation") && meta["fourier_formulation"].cast<std::string>()!="Default")
            t.metadata.formulation=rcwa::FourierFormulation::PolBasisVL;
        if (meta.contains("lanczos_smoothing_applied")) t.metadata.lanczosSmoothingApplied=meta["lanczos_smoothing_applied"].cast<bool>();
    }
    return t;
}
rcwa::GMatrix generalized(py::dict g) {
    return {matrix(g["G1"]), matrix(g["G2"]), g["n1"].cast<std::size_t>(),
        g["n2"].cast<std::size_t>(), g["n3"].cast<std::size_t>(), g["n4"].cast<std::size_t>()};
}
py::dict generalized(const rcwa::GMatrix& g) {
    py::dict out;
    out["G1"]=array(g.G1); out["G2"]=array(g.G2);
    out["n1"]=g.n1; out["n2"]=g.n2; out["n3"]=g.n3; out["n4"]=g.n4;
    return out;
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

std::vector<rcwa::Vec3> fieldPoints(const std::vector<std::array<rcwa::Real, 3>>& points) {
    std::vector<rcwa::Vec3> out;
    out.reserve(points.size());
    for (const auto& p : points) out.push_back({p[0], p[1], p[2]});
    return out;
}

std::optional<std::pair<rcwa::Tensor3,rcwa::Tensor3>> sourceHost(py::handle host) {
    if (host.is_none()) return {};
    auto pair=py::cast<py::sequence>(host);
    if (pair.size()!=2) throw std::invalid_argument("source host requires epsilon and mu tensors");
    return std::pair{constitutiveTensor(pair[0]),constitutiveTensor(pair[1])};
}
py::dict projection(const rcwa::LeastSquaresResult& result) {
    py::dict out;
    out["coefficients"]=array(result.coefficients); out["rank"]=result.rank;
    out["relative_residual"]=result.relativeResidual; out["condition"]=result.condition;
    out["singular_values"]=result.singularValues;
    return out;
}

}
void bindRcwaModes(py::module_ &m) {
    m.def("reciprocalPath", [](const std::vector<std::vector<rcwa::Real>>& vertices,
                              int steps, const std::vector<std::vector<rcwa::Real>>& basis) {
        rcwa::ReciprocalPath path;
        { py::gil_scoped_release release; path=rcwa::reciprocalPath(vertices,steps,basis); }
        py::array_t<rcwa::Real> points({py::ssize_t(path.distance.size()),py::ssize_t(path.dimension)});
        std::copy(path.points.begin(),path.points.end(),points.mutable_data());
        py::array_t<rcwa::Real> distance(path.distance.size());
        std::copy(path.distance.begin(),path.distance.end(),distance.mutable_data());
        py::array_t<py::ssize_t> indices(path.vertexIndices.size());
        std::copy(path.vertexIndices.begin(),path.vertexIndices.end(),indices.mutable_data());
        return py::make_tuple(points,distance,indices);
    },py::arg("vertices"),py::arg("points_per_segment"),
       py::arg("reciprocal_vectors")=std::vector<std::vector<rcwa::Real>>{});
    m.def("jonesToMueller",[](const Array& input) {
        if (input.ndim()!=2 || input.shape(0)!=2 || input.shape(1)!=2)
            throw std::invalid_argument("Jones matrix must have shape (2,2)");
        std::array<rcwa::Complex,4> jones;
        std::copy_n(input.data(),4,jones.begin());
        const auto values=rcwa::jonesToMueller(jones);
        py::array_t<rcwa::Real> out({4,4});
        std::copy(values.begin(),values.end(),out.mutable_data());
        return out;
    },py::arg("Jones"),
      "Convert a finite [s,p] Jones matrix to Mueller [I,Q,U,V], V=2Im(conj(s)*p). No intensity renormalization.");
    m.def("matrixExponential",[](const Array& input) {
        auto a=matrix(input);
        rcwa::Matrix result;
        { py::gil_scoped_release release; result=rcwa::matrixExponential(a); }
        return array(result);
    },py::arg("matrix"));
    m.def("uniformFourier",[](py::object epsilon,py::object mu,py::object harmonics) {
        rcwa::HarmonicBasis basis; basis.orders=orders(harmonics);
        if (basis.orders.empty()) throw std::invalid_argument("orders must not be empty");
        const auto e=constitutiveTensor(epsilon),u=constitutiveTensor(mu);
        const auto t=rcwa::tensorFourierMatricesUniform(e,u,basis);
        const char* axes="xyz";
        py::dict out;
        for (const auto& [name,blocks] : {std::pair{"li_eps_q",&t.liEpsQ},std::pair{"li_mu_q",&t.liMuQ}}) {
            py::dict values;
            for (int i=0;i<3;++i) for (int j=0;j<3;++j) values[py::str(std::string{axes[i],axes[j]})]=array((*blocks)[i][j]);
            out[name]=std::move(values);
        }
        out["li_eps_q_zz_inverse"]=array(t.liEpsQZzInverse);
        out["li_mu_q_zz_inverse"]=array(t.liMuQZzInverse);
        out["orders"]=harmonics;
        py::dict grid;
        grid["x"]=py::make_tuple(-.5,.5);grid["y"]=py::make_tuple(-.5,.5);
        grid["origin"]=py::make_tuple(0,0);
        py::array_t<rcwa::Complex> eps({1,3,3}), muv({1,3,3});
        std::copy(e.v.begin(),e.v.end(),eps.mutable_data());
        std::copy(u.v.begin(),u.v.end(),muv.mutable_data());
        grid["epsilon"]=std::move(eps);grid["mu"]=std::move(muv);
        out["field_grid"]=std::move(grid);
        return out;
    },py::arg("epsilon"),py::arg("mu")=rcwa::Complex{1},
      py::arg("orders")=std::vector<std::array<int,2>>{{0,0}});
    py::class_<rcwa::ResonanceMode>(m,"ResonanceMode")
        .def_readonly("k0",&rcwa::ResonanceMode::k0)
        .def_readonly("multiplicity",&rcwa::ResonanceMode::multiplicity)
        .def_readonly("residual",&rcwa::ResonanceMode::residual)
        .def_readonly("quality_factor",&rcwa::ResonanceMode::qualityFactor)
        .def_readonly("quality_status",&rcwa::ResonanceMode::qualityStatus)
        .def_readonly("k0_error",&rcwa::ResonanceMode::k0Error)
        .def("radiationChannels",[](const rcwa::ResonanceMode& mode) {
            py::list out;
            for (const auto& channel:mode.radiationChannels()) {
                py::dict row;
                row["side"]=channel.top?"top":"bottom";
                row["order"]=py::make_tuple(channel.order.m,channel.order.n);
                row["te_flux"]=channel.teFlux;
                row["tm_flux"]=channel.tmFlux;
                row["relative_amplitude"]=channel.relativeAmplitude;
                out.append(row);
            }
            return out;
        })
        .def_readonly("derivative_pairing",&rcwa::ResonanceMode::derivativePairing)
        .def_readonly("derivative_error",&rcwa::ResonanceMode::derivativeError)
        .def_readonly("singular_values",&rcwa::ResonanceMode::singularValues)
        .def_property_readonly("matching_size",&rcwa::ResonanceMode::matchingSize)
        .def_property_readonly("qnm_normalization",[](const rcwa::ResonanceMode& mode) {
            return mode.normalization().norm;
        })
        .def_property_readonly("qnm_normalization_factor",[](const rcwa::ResonanceMode& mode) {
            return rcwa::Complex{1}/std::sqrt(mode.normalization().norm);
        })
        .def("normalization",[](const rcwa::ResonanceMode& mode,int quadrature,
             std::optional<rcwa::Real> step,rcwa::Real tolerance) {
            const auto result=mode.normalization(quadrature,step,tolerance);
            py::dict out;out["norm"]=result.norm;out["volume"]=result.volume;
            out["exterior"]=result.exterior;out["quadrature_error"]=result.quadratureError;
            out["derivative_error"]=result.derivativeError;return out;
        },py::kw_only(),py::arg("quadrature")=24,py::arg("derivative_step")=py::none(),
          py::arg("tolerance")=2e-6)
        .def("fields",[](const rcwa::ResonanceMode& mode,
             const std::vector<std::array<rcwa::Real,3>>& points) {
            return array(mode.fields(fieldPoints(points)));
        },py::arg("points"))
        .def("qnmFields",[](const rcwa::ResonanceMode& mode,
             const std::vector<std::array<rcwa::Real,3>>& points) {
            return array(mode.qnmFields(fieldPoints(points)));
        },py::arg("points"))
        .def("residue",[](const rcwa::ResonanceMode& mode,const Array& rhs) {
            if (rhs.ndim()!=1 && rhs.ndim()!=2)
                throw std::invalid_argument("residue RHS must be a vector or matrix");
            const auto rows=static_cast<std::size_t>(rhs.shape(0));
            const auto cols=rhs.ndim()==1?std::size_t{1}:static_cast<std::size_t>(rhs.shape(1));
            rcwa::Matrix input(rows,cols,std::vector<rcwa::Complex>(rhs.data(),rhs.data()+rhs.size()));
            const auto result=mode.residue(input);
            if (rhs.ndim()==2) return py::array(array(result));
            py::array_t<rcwa::Complex> out(result.rows());
            std::copy(result.data().begin(),result.data().end(),out.mutable_data());
            return py::array(out);
        },py::arg("rhs"));
    m.def("guidedSlabBands",[](std::array<rcwa::Real,2> period,rcwa::Real thickness,
        rcwa::Real core,rcwa::Real top,rcwa::Real bottom,
        const std::vector<std::vector<rcwa::Real>>& vertices,int points,int harmonics,
        const std::string& polarization) {
        if (polarization!="TE" && polarization!="TM")
            throw std::invalid_argument("slab polarization must be TE or TM");
        rcwa::GuidedSlabResult result;
        {
            py::gil_scoped_release release;
            result=rcwa::guidedSlabBands({period[0],period[1]},thickness,core,top,bottom,
                vertices,points,harmonics,polarization=="TE"?rcwa::Polarization::TE:rcwa::Polarization::TM);
        }
        std::vector<std::array<int,2>> orders;
        for (auto h:result.harmonics) orders.push_back({h.m,h.n});
        py::array_t<rcwa::Real> k0({py::ssize_t(result.path.distance.size()),py::ssize_t(result.indices.size())});
        std::copy(result.k0.begin(),result.k0.end(),k0.mutable_data());
        return py::make_tuple(k0,result.indices,orders,result.path.points,result.path.distance,
                              result.path.vertexIndices);
    });
    m.def("metasurfaceBands",[](const rcwa::ResonanceProblem& problem,
        const std::vector<std::array<rcwa::Real,2>>& path,int points,
        std::array<rcwa::Real,2> range,rcwa::Real depth,int quadrature,
        rcwa::Real minimumOverlap,bool storeModes,std::vector<rcwa::Complex> seeds,
        std::size_t seedPoint) {
        std::vector<rcwa::Vec2> vertices;
        for (auto v:path) vertices.push_back({v[0],v[1]});
        rcwa::ResonanceBandResult result;
        {
            py::gil_scoped_release release;
            result=rcwa::metasurfaceBands(problem,vertices,points,range,depth,
                {quadrature,minimumOverlap,storeModes,std::move(seeds),seedPoint});
        }
        py::dict out;
        const auto shape=std::vector<py::ssize_t>{py::ssize_t(result.blochVectors.size()),py::ssize_t(result.bandCount)};
        const auto realArray=[&](const std::vector<rcwa::Real>& v) {
            py::array_t<rcwa::Real> a(shape);std::copy(v.begin(),v.end(),a.mutable_data());return a;
        };
        py::array_t<rcwa::Complex> frequency(shape);
        std::copy(result.k0.begin(),result.k0.end(),frequency.mutable_data());
        py::array_t<bool> resolved(shape);
        for (std::size_t i=0;i<result.resolved.size();++i) resolved.mutable_data()[i]=result.resolved[i];
        py::array_t<rcwa::Real> wavevectors({py::ssize_t(result.blochVectors.size()),py::ssize_t(2)});
        for (std::size_t i=0;i<result.blochVectors.size();++i) {
            wavevectors.mutable_data()[2*i]=result.blochVectors[i].x;
            wavevectors.mutable_data()[2*i+1]=result.blochVectors[i].y;
        }
        out["k0"]=frequency;out["quality_factor"]=realArray(result.qualityFactors);
        out["k0_error"]=realArray(result.k0Errors);out["quality_status"]=result.qualityStatus;
        out["residual"]=realArray(result.residuals);out["overlap"]=realArray(result.overlaps);
        out["resolved"]=resolved;out["status"]=result.status;
        out["bloch_vectors"]=wavevectors;out["distance"]=result.distance;
        out["vertex_indices"]=result.vertexIndices;out["modes"]=result.modes;
        const auto period=problem.period();out["period_um"]=py::make_tuple(period.x,period.y);
        out["search_status"]=result.searchStatus;
        out["root_counts"]=result.rootCounts;
        out["candidate_counts"]=result.candidateCounts;
        out["contour_evaluations"]=result.contourEvaluations;
        return out;
    });
    py::class_<rcwa::ResonanceProblem>(m,"ResonanceProblem")
        .def(py::init([](py::iterable layers,const std::vector<rcwa::Real>& thicknesses,
             rcwa::Real reference,std::vector<std::array<int,2>> harmonics,
             std::array<rcwa::Real,2> period,py::sequence top,py::sequence bottom,
             std::array<rcwa::Complex,2> bloch,py::object subdivisions) {
            std::vector<rcwa::HarmonicIndex> basis;
            for (auto h:harmonics) basis.push_back({h[0],h[1]});
            std::vector<rcwa::ResonanceProblem::Layer> callbacks;
            for (py::handle item:layers) {
                if (!PyCallable_Check(item.ptr())) throw std::invalid_argument("resonance layers must be callbacks");
                auto fn=rcwaPy::sharePython(py::reinterpret_borrow<py::function>(item));
                callbacks.emplace_back([fn,basis](rcwa::Complex k) {
                    py::gil_scoped_acquire acquire;
                    py::dict raw=(*fn)(k).cast<py::dict>();
                    const auto callbackBasis=raw.contains("orders") ? orders(raw["orders"]) :
                        std::vector<rcwa::HarmonicIndex>{};
                    if (callbackBasis.size()!=basis.size() || !std::equal(callbackBasis.begin(),
                        callbackBasis.end(),basis.begin(),[](auto a,auto b) {return a.m==b.m && a.n==b.n;}))
                        throw std::invalid_argument("complex-frequency layer basis changed");
                    return tensors(raw);
                });
            }
            const auto ports=[](py::sequence values) {
                if (values.size()!=2) throw std::invalid_argument("resonance ports require (epsilon,mu)");
                std::array<rcwa::ComplexFunction,2> out;
                for (int i=0;i<2;++i) {
                    py::object value=py::reinterpret_borrow<py::object>(values[i]);
                    if (PyCallable_Check(value.ptr())) {
                        auto fn=rcwaPy::sharePython(std::move(value));
                        out[i]=[fn](rcwa::Complex k) {
                            py::gil_scoped_acquire acquire;return (*fn)(k).cast<rcwa::Complex>();
                        };
                    }
                    else {const auto constant=value.cast<rcwa::Complex>();
                        out[i]=[constant](rcwa::Complex) {return constant;};}
                }
                return out;
            };
            std::vector<int> steps;
            if (!subdivisions.is_none()) {
                if (py::isinstance<py::int_>(subdivisions))
                    steps.assign(thicknesses.size(),subdivisions.cast<int>());
                else steps=subdivisions.cast<std::vector<int>>();
            }
            return rcwa::ResonanceProblem(std::move(callbacks),thicknesses,std::move(basis),
                {period[0],period[1]},reference,ports(top),ports(bottom),bloch,std::move(steps));
        }),py::arg("layers"),py::arg("thicknesses"),py::kw_only(),
           py::arg("reference_k0"),py::arg("orders")=std::vector<std::array<int,2>>{{0,0}},
           py::arg("period")=std::array<rcwa::Real,2>{1,1},
           py::arg("top")=py::make_tuple(1,1),py::arg("bottom")=py::make_tuple(1,1),
           py::arg("bloch")=std::array<rcwa::Complex,2>{},py::arg("subdivisions")=1)
        .def("matrix",[](const rcwa::ResonanceProblem& p,rcwa::Complex k) {return array(p.matrix(k));},
             py::arg("k0"))
        .def("withBloch", &rcwa::ResonanceProblem::withBloch,
             py::arg("Bloch"), py::arg("ReferenceK0") = py::none(),
             "Return the same resonance problem at a different reduced Bloch vector.")
        .def("solve",[](const rcwa::ResonanceProblem& p,rcwa::Complex initial,
             rcwa::Real tolerance,rcwa::Real residual,int iterations,py::object bounds) {
            rcwa::RootOptions options;options.tolerance=tolerance;
            options.residualTolerance=residual;options.maxIterations=iterations;
            if (!bounds.is_none()) options.bounds=bounds.cast<std::array<rcwa::Real,4>>();
            py::gil_scoped_release release;
            return p.solve(initial,options);
        },py::arg("initial"),py::kw_only(),py::arg("tolerance")=1e-10,
          py::arg("residual_tolerance")=1e-8,py::arg("max_iterations")=80,
          py::arg("bounds")=py::none())
        .def("solveModes",[](const rcwa::ResonanceProblem& p,rcwa::Complex initial,
             rcwa::Real tolerance,rcwa::Real residual,int iterations,py::object bounds) {
            rcwa::RootOptions options;options.tolerance=tolerance;
            options.residualTolerance=residual;options.maxIterations=iterations;
            if (!bounds.is_none()) options.bounds=bounds.cast<std::array<rcwa::Real,4>>();
            py::gil_scoped_release release;
            return p.solveModes(initial,options);
        },py::arg("initial"),py::kw_only(),py::arg("tolerance")=1e-10,
          py::arg("residual_tolerance")=1e-8,py::arg("max_iterations")=80,
          py::arg("bounds")=py::none());
    m.def("sToG", [](py::dict s) { return generalized(rcwa::sMatrixToGMatrix(scattering(s))); });
    m.def("gToS", [](py::dict g) {
        auto input=generalized(g);
        rcwa::SMatrix result;
        { py::gil_scoped_release release; result=rcwa::gMatrixToSMatrix(input); }
        return scattering(result);
    });
    m.def("cascadeG", [](py::dict upper, py::dict lower) {
        auto a=generalized(upper), b=generalized(lower);
        rcwa::GMatrix result;
        { py::gil_scoped_release release; result=rcwa::cascadeGMatrix(a,b); }
        return generalized(result);
    });
    m.def("translateS", [](py::dict s, py::object harmonics,
                            std::array<rcwa::Real,2> shift, std::array<rcwa::Real,2> period) {
        auto input=scattering(s);
        const auto basis=orders(harmonics);
        rcwa::SMatrix translated;
        { py::gil_scoped_release release;
          translated=rcwa::translateSMatrix(std::move(input),basis,{shift[0],shift[1]},{period[0],period[1]}); }
        auto result=s.attr("copy")().cast<py::dict>();
        result.attr("update")(scattering(translated));
        return result;
    },py::arg("s"),py::arg("orders"),py::arg("shift"),py::arg("period"));
    m.def("translateG", [](py::dict g, py::object harmonics,
                            std::array<rcwa::Real,2> shift, std::array<rcwa::Real,2> period) {
        auto input=generalized(g);
        const auto basis=orders(harmonics);
        rcwa::GMatrix translated;
        { py::gil_scoped_release release;
          translated=rcwa::translateGMatrix(std::move(input),basis,{shift[0],shift[1]},{period[0],period[1]}); }
        auto result=g.attr("copy")().cast<py::dict>();
        result.attr("update")(generalized(translated));
        return result;
    },py::arg("g"),py::arg("orders"),py::arg("shift"),py::arg("period"));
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
            "fields",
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
        "invariantOperator",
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
        "invariantScattering",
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
        "mappedWavevectors",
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
    m.def("maxwellOperator", [](py::dict d, py::object x, py::object y) {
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
        "mappedModes",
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
    py::class_<rcwa::MappedFieldSolution>(m, "MappedFieldSolution")
        .def_property_readonly("boundaries",&rcwa::MappedFieldSolution::boundaries)
        .def_property_readonly("source_depths",&rcwa::MappedFieldSolution::sourceDepths)
        .def("powerDensity", [](const rcwa::MappedFieldSolution& s,
            const std::vector<std::array<rcwa::Real,3>>& points, bool physical, bool upper) {
            const auto p=fieldPoints(points);
            std::vector<rcwa::PowerDensity> values;
            { py::gil_scoped_release release; values=s.powerDensity(p,physical,upper); }
            py::array_t<rcwa::Real> losses({static_cast<py::ssize_t>(values.size()),py::ssize_t{2}});
            py::array_t<rcwa::Real> flux({static_cast<py::ssize_t>(values.size()),py::ssize_t{3}});
            for (std::size_t i=0;i<values.size();++i) {
                losses.mutable_data()[2*i]=values[i].electricLoss;
                losses.mutable_data()[2*i+1]=values[i].magneticLoss;
                std::copy(values[i].poynting.begin(),values[i].poynting.end(),flux.mutable_data()+3*i);
            }
            py::dict result; result["loss"]=std::move(losses); result["poynting"]=std::move(flux);
            return result;
        },py::arg("points"),py::kw_only(),py::arg("physical_coordinates")=false,py::arg("upper_trace")=false)
        .def_property_readonly("reflected", [](const rcwa::MappedFieldSolution& s) {
            return array(s.reflected());
        })
        .def_property_readonly("transmitted", [](const rcwa::MappedFieldSolution& s) {
            return array(s.transmitted());
        })
        .def("fields", [](const rcwa::MappedFieldSolution& s,
            const std::vector<std::array<rcwa::Real,3>>& points, bool physical, bool upper) {
            const auto p = fieldPoints(points);
            rcwa::Matrix result;
            { py::gil_scoped_release release; result = s.fields(p, physical, upper); }
            return array(result);
        }, py::arg("points"), py::kw_only(), py::arg("physical_coordinates") = false,
           py::arg("upper_trace") = false)
        .def("poynting", [](const rcwa::MappedFieldSolution& s,
            const std::vector<std::array<rcwa::Real,3>>& points, bool physical, bool upper) {
            const auto p = fieldPoints(points);
            std::vector<std::array<rcwa::Real,3>> result;
            { py::gil_scoped_release release; result = s.poynting(p, physical, upper); }
            py::array_t<rcwa::Real> out({static_cast<py::ssize_t>(result.size()), py::ssize_t{3}});
            for (std::size_t i=0; i<result.size(); ++i)
                std::copy(result[i].begin(), result[i].end(), out.mutable_data()+3*i);
            return out;
        }, py::arg("points"), py::kw_only(), py::arg("physical_coordinates") = false,
           py::arg("upper_trace") = false)
        .def("flux", [](const rcwa::MappedFieldSolution& s,
            const std::vector<std::array<rcwa::Real,3>>& points, const std::vector<rcwa::Real>& weights,
            std::array<rcwa::Real,3> normal, bool physical, bool upper) {
            const auto p = fieldPoints(points);
            py::gil_scoped_release release;
            return s.flux(p, weights, {normal[0],normal[1],normal[2]}, physical, upper);
        }, py::arg("points"), py::arg("weights"), py::kw_only(),
           py::arg("normal") = std::array<rcwa::Real,3>{0,0,1}, py::arg("physical_coordinates") = false,
           py::arg("upper_trace") = false);
    m.def("mappedBalance",[](const rcwa::MappedFieldSolution& solution,
        const std::array<std::array<rcwa::Real,2>,3>& bounds,std::array<int,3> order,
        const std::array<std::vector<rcwa::Real>,3>& splits) {
        rcwa::MappedBalanceResult result;
        { py::gil_scoped_release release; result=solution.balance(bounds,order,splits); }
        py::dict out;
        out["electric"]=result.electric;out["magnetic"]=result.magnetic;
        out["absorbed"]=result.absorbed;out["outward"]=result.outward;
        out["supplied"]=result.supplied;out["residual"]=result.residual;
        py::array_t<rcwa::Real> faces(6);
        std::copy(result.faceFlux.begin(),result.faceFlux.end(),faces.mutable_data());
        out["face_flux"]=std::move(faces);
        py::list intervals,sources;
        for (const auto& interval:result.intervals) {
            py::dict row;row["z"]=py::make_tuple(interval.z[0],interval.z[1]);
            row["electric"]=interval.electric;row["magnetic"]=interval.magnetic;
            intervals.append(std::move(row));
        }
        for (const auto& source:result.sources) {
            py::dict row;row["z"]=source.z;row["supplied"]=source.supplied;
            sources.append(std::move(row));
        }
        out["intervals"]=std::move(intervals);out["sources"]=std::move(sources);
        return out;
    },py::arg("solution"),py::arg("bounds"),py::kw_only(),
      py::arg("order")=std::array<int,3>{10,10,16},
      py::arg("splits")=std::array<std::vector<rcwa::Real>,3>{});
    py::class_<rcwa::MappedStack>(m, "MappedStack")
        .def("pointSheet",[](const rcwa::MappedStack& s, std::array<rcwa::Real,3> point,
            std::array<rcwa::Complex,6> current, bool physical, rcwa::Real apodization, py::object host) {
            auto material=sourceHost(host);
            rcwa::MappedCurrentSheet result;
            { py::gil_scoped_release release; result=s.pointSheet({point[0],point[1],point[2]},current,physical,apodization,material); }
            py::dict out; out["z"]=result.z; out["currents"]=array(result.currents);
            if (!host.is_none()) out["host"]=host;
            return out;
        },py::arg("position"),py::arg("current"),py::kw_only(),py::arg("physical_coordinates")=false,
          py::arg("apodization")=0,py::arg("host")=py::none())
        .def("projectIncident",[](const rcwa::MappedStack& s,
            const std::vector<std::array<rcwa::Real,2>>& points,py::object samples,
            bool bottom,bool physical,const std::vector<rcwa::Real>& weights,rcwa::Real z) {
            std::vector<rcwa::Vec2> xy; for (auto p : points) xy.push_back({p[0],p[1]});
            const auto values=matrix(samples);
            rcwa::LeastSquaresResult result;
            { py::gil_scoped_release release; result=s.projectIncident(xy,values,bottom,physical,weights,z); }
            return projection(result);
        },py::arg("points"),py::arg("fields"),py::kw_only(),py::arg("bottom")=false,
          py::arg("physical_coordinates")=false,py::arg("weights")=std::vector<rcwa::Real>{},py::arg("reference_z")=0)
        .def("projectCurrents",[](const rcwa::MappedStack& s,
            const std::vector<std::array<rcwa::Real,2>>& points,py::object samples,
            bool physical,const std::vector<rcwa::Real>& weights,rcwa::Real z) {
            std::vector<rcwa::Vec2> xy; for (auto p : points) xy.push_back({p[0],p[1]});
            const auto values=matrix(samples);
            rcwa::LeastSquaresResult result;
            { py::gil_scoped_release release; result=s.projectCurrents(xy,values,physical,weights,z); }
            return projection(result);
        },py::arg("points"),py::arg("currents"),py::kw_only(),
          py::arg("physical_coordinates")=false,py::arg("weights")=std::vector<rcwa::Real>{},py::arg("reference_z")=0)
        .def(py::init([](py::sequence ds, std::array<rcwa::Real, 2> period, rcwa::Real wavelength,
                         std::array<rcwa::Complex, 2> bloch, rcwa::CoordinateMaps maps, std::string reconstruction,
                         std::array<rcwa::Real,2> tilt) {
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
                 if (reconstruction!="Fourier" && reconstruction!="Continuous")
                     throw std::invalid_argument("reconstruction must be Fourier or Continuous");
                 py::gil_scoped_release release;
                 return rcwa::MappedStack(ts, basis, {period[0], period[1]}, wavelength, bloch, maps,
                     reconstruction=="Continuous" ? rcwa::FieldReconstruction::Continuous : rcwa::FieldReconstruction::Fourier,
                     {tilt[0],tilt[1]});
             }),
             py::arg("tensors"), py::kw_only(), py::arg("period"), py::arg("wavelength"),
             py::arg("bloch") = std::array<rcwa::Complex, 2>{}, py::arg("maps") = rcwa::CoordinateMaps{},
             py::arg("reconstruction") = "Fourier",py::arg("tilt")=std::array<rcwa::Real,2>{})
        .def_property_readonly("modes", &rcwa::MappedStack::modes)
        .def("solve", [](const rcwa::MappedStack& s, const std::vector<rcwa::Real>& heights,
            const std::vector<rcwa::Complex>& top, const std::vector<rcwa::Complex>& bottom,
            py::sequence sheets,std::size_t memory,const std::filesystem::path& directory,std::size_t block) {
            rcwa::validateWorkspaceMemoryOptions({memory,block,directory}, "field");
            std::vector<rcwa::MappedCurrentSheet> sources;
            sources.reserve(sheets.size());
            for (auto item : sheets) {
                if (!py::isinstance<py::dict>(item))
                    throw std::invalid_argument("each mapped sheet must be a dict with z and currents");
                auto d = py::reinterpret_borrow<py::dict>(item);
                if (!d.contains("z") || !d.contains("currents") ||
                    d.size()!=(d.contains("host") ? 3 : 2))
                    throw std::invalid_argument("each mapped sheet requires z, currents and optional host=(epsilon,mu)");
                rcwa::MappedCurrentSheet source{d["z"].cast<rcwa::Real>(),matrix(d["currents"])};
                if (d.contains("host")) source.host=sourceHost(d["host"]);
                sources.push_back(std::move(source));
            }
            py::gil_scoped_release release;
            auto options=rcwa::computationOptions();
            options.fieldMemory={memory,block,directory};
            const rcwa::ComputationScope scope(options);
            return s.solve(heights, top, bottom, sources);
        }, py::arg("thicknesses"), py::kw_only(),
             py::arg("top") = std::vector<rcwa::Complex>{},
             py::arg("bottom") = std::vector<rcwa::Complex>{}, py::arg("sheets") = py::tuple(),
             py::arg("memory_budget")=0,py::arg("directory")="",py::arg("block_size")=128)
        .def("scattering", [](const rcwa::MappedStack &s, const std::vector<rcwa::Real> &h) {
            rcwa::SMatrix out;
            {
                py::gil_scoped_release release;
                out = s.scattering(h);
            }
            return scattering(out);
        });
}
