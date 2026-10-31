#include "rcwaThermal.hpp"
#include "rcwa/thermal.hpp"
#include <pybind11/complex.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py=pybind11;
using namespace rcwa;

namespace {
py::array_t<Real> array(const std::vector<Real>& values,const std::vector<py::ssize_t>& shape) {
    py::array_t<Real> out(shape);
    std::copy(values.begin(),values.end(),out.mutable_data());return out;
}
py::array_t<Real> realMatrix(const Matrix& matrix) {
    py::array_t<Real> out({py::ssize_t(matrix.rows()),py::ssize_t(matrix.cols())});
    for(std::size_t i=0;i<matrix.size();++i) out.mutable_data()[i]=matrix.data()[i].real();
    return out;
}
std::vector<Vec2> vectors(const std::vector<std::array<Real,2>>& values) {
    std::vector<Vec2> out;for(auto v:values) out.push_back({v[0],v[1]});return out;
}
std::vector<Vec3> positions(const std::vector<std::array<Real,3>>& values) {
    std::vector<Vec3> out;
    for (auto p : values) out.push_back({p[0],p[1],p[2]});
    return out;
}
py::array_t<Complex> correlations(const std::vector<Matrix>& values) {
    py::array_t<Complex> out({py::ssize_t(values.size()),py::ssize_t(6),py::ssize_t(6)});
    for (std::size_t i=0;i<values.size();++i)
        std::copy(values[i].data().begin(),values[i].data().end(),out.mutable_data()+36*i);
    return out;
}
std::vector<py::ssize_t> shape(const ThermalTransmission& t,bool full=true) {
    std::vector<py::ssize_t> result{py::ssize_t(t.gapsUm.size()),py::ssize_t(t.wavelengthsUm.size()),py::ssize_t(t.wavevectorsUmInv.size())};
    if(full) {result.push_back(t.reservoirs.size());result.push_back(t.reservoirs.size());}
    return result;
}
}

void bindRcwaThermal(py::module_& m) {
    py::class_<ThermalBody>(m,"ThermalBody")
        .def("layerGroups",[](const ThermalBody& body,const std::vector<std::size_t>& boundaries) {
            return thermalLayerGroups(body,boundaries);
        },py::arg("Boundaries"));
    py::class_<ThermalTransmission>(m,"ThermalTransmission")
        .def_property_readonly("total",[](const ThermalTransmission& t){return array(t.total,shape(t));})
        .def_property_readonly("te",[](const ThermalTransmission& t){return array(t.te,shape(t));})
        .def_property_readonly("tm",[](const ThermalTransmission& t){return array(t.tm,shape(t));})
        .def_property_readonly("balance_residual",[](const ThermalTransmission& t){return array(t.balanceResidual,shape(t,false));})
        .def_readonly("wavelengths_um",&ThermalTransmission::wavelengthsUm)
        .def_readonly("gaps_um",&ThermalTransmission::gapsUm)
        .def_readonly("reservoirs",&ThermalTransmission::reservoirs)
        .def_property_readonly("k_parallel_um_inv",[](const ThermalTransmission& t) {
            py::array_t<Real> out({py::ssize_t(t.wavevectorsUmInv.size()),py::ssize_t(2)});
            for(std::size_t i=0;i<t.wavevectorsUmInv.size();++i) {out.mutable_data()[2*i]=t.wavevectorsUmInv[i].x;out.mutable_data()[2*i+1]=t.wavevectorsUmInv[i].y;}
            return out;
        })
        .def("integrateWavevectors",[](const ThermalTransmission& t,const std::vector<Real>& weights) {
            std::vector<Real> values;
            {py::gil_scoped_release release;values=integrateThermalWavevectors(t,weights);}
            return array(values,{py::ssize_t(t.gapsUm.size()),py::ssize_t(t.wavelengthsUm.size()),
                                py::ssize_t(t.reservoirs.size()),py::ssize_t(t.reservoirs.size())});
        },py::arg("Weights"));
    py::class_<ThermalPoint>(m,"ThermalPoint")
        .def("transmission",&ThermalPoint::transmission,py::arg("GapProfiles"),py::call_guard<py::gil_scoped_release>())
        .def("gapCorrelation",[](const ThermalPoint& point,const std::vector<Real>& gaps,std::size_t gap,
            const std::vector<std::array<Real,3>>& positions,const std::vector<Real>& temperatures) {
            std::vector<Vec3> xyz;for(auto p:positions) xyz.push_back({p[0],p[1],p[2]});
            std::vector<Matrix> values;
            {py::gil_scoped_release release;values=point.gapCorrelation(gaps,gap,xyz,temperatures);}
            return correlations(values);
        },py::arg("Gaps"),py::arg("Gap"),py::arg("Points"),py::arg("Temperatures"))
        .def("gapCrossCorrelation",[](const ThermalPoint& point,const std::vector<Real>& gaps,
            std::size_t gap,const std::vector<std::array<Real,3>>& points,std::size_t otherGap,
            const std::vector<std::array<Real,3>>& other,const std::vector<Real>& temperatures) {
            const auto left=positions(points),right=positions(other);
            std::vector<Matrix> values;
            {py::gil_scoped_release release;values=point.gapCrossCorrelation(gaps,gap,left,otherGap,right,temperatures);}
            return correlations(values);
        },py::arg("Gaps"),py::arg("Gap"),py::arg("Points"),py::arg("OtherGap"),py::arg("OtherPoints"),py::arg("Temperatures"))
        .def("bodyExcess",[](const ThermalPoint& point,const std::vector<Real>& gaps,std::size_t body,
            const std::vector<std::array<Real,3>>& points,const std::vector<Real>& temperatures) {
            const auto xyz=positions(points);
            ThermalField values;
            {py::gil_scoped_release release;values=point.bodyExcess(gaps,body,xyz,temperatures);}
            py::dict out;
            out["correlation"]=correlations(values.correlation);
            out["net_loss_integrand_W_m3"]=array(values.loss,{py::ssize_t(values.loss.size())});
            out["reference_temperature_K"]=temperatures.at(body);
            return out;
        },py::arg("Gaps"),py::arg("Body"),py::arg("Points"),py::arg("Temperatures"));
    py::class_<ThermalSystem>(m,"NativeThermalSystem")
        .def(py::init<std::vector<ThermalBody>,std::vector<Real>>(),py::arg("Bodies"),py::arg("Gaps"))
        .def("prepare",[](const ThermalSystem& system,Real wavelength,std::array<Real,2> k) {
            py::gil_scoped_release release;return system.prepare(wavelength,{k[0],k[1]});
        },py::arg("Wavelength"),py::arg("KParallel"))
        .def("transmission",[](const ThermalSystem& system,const std::vector<Real>& wavelengths,
            const std::vector<std::array<Real,2>>& k,const std::vector<std::vector<Real>>& gaps,int workers) {
            const auto wavevectors=vectors(k);py::gil_scoped_release release;
            return system.transmission(wavelengths,wavevectors,gaps,workers);
        },py::arg("Wavelengths"),py::arg("KParallel"),py::arg("GapProfiles")=std::vector<std::vector<Real>>{},py::arg("Workers")=1)
        .def_property_readonly("gaps_um",&ThermalSystem::gaps)
        .def_property_readonly("planar",&ThermalSystem::planar);
    m.def("planckEnergy",&planckEnergy,py::arg("Omega"),py::arg("Temperature"));
    m.def("planckTemperatureDerivative",&planckTemperatureDerivative,py::arg("Omega"),py::arg("Temperature"));
    m.def("solveThermalBalance",[](const ThermalFunction& power,const std::vector<Real>& temperatures,
        const std::vector<std::size_t>& fixed,Real time,Real tolerance,int limit) {
        ThermalBalance result;
        {py::gil_scoped_release release;result=solveThermalBalance(power,temperatures,fixed,time,tolerance,limit);}
        py::dict out;
        out["temperatures_K"]=array(result.temperatures,{py::ssize_t(temperatures.size())});
        out["residual_W_m2"]=array(result.residual,{py::ssize_t(temperatures.size())});
        out["jacobian_W_m2_K"]=realMatrix(result.jacobian);
        out["iterations"]=result.iterations;out["evaluations"]=result.evaluations;out["converged"]=true;
        return out;
    },py::arg("Power"),py::arg("Temperatures"),py::arg("Fixed"),py::arg("Time"),py::arg("Tolerance"),py::arg("MaxIterations"));
    m.def("evolveThermalTemperatures",[](const ThermalFunction& rate,const std::vector<Real>& temperatures,
        const std::vector<std::size_t>& fixed,const std::vector<Real>& times,Real absolute,Real relative,
        Real maxStep,std::size_t maxSteps) {
        ThermalHistory result;
        {py::gil_scoped_release release;result=evolveThermalTemperatures(rate,temperatures,fixed,times,absolute,relative,maxStep,maxSteps);}
        py::dict out;
        out["times_s"]=array(times,{py::ssize_t(times.size())});
        out["temperatures_K"]=array(result.temperatures,{py::ssize_t(times.size()),py::ssize_t(temperatures.size())});
        out["accepted_steps"]=result.accepted;out["rejected_steps"]=result.rejected;out["evaluations"]=result.evaluations;
        return out;
    },py::arg("Rate"),py::arg("Temperatures"),py::arg("Fixed"),py::arg("Times"),py::arg("AbsoluteTolerance"),
        py::arg("RelativeTolerance"),py::arg("MaxStep"),py::arg("MaxSteps"));
    m.def("integrateThermalAdaptive",[](const std::function<std::vector<Real>(Real)>& evaluate,
        const std::vector<Real>& edges,Real absolute,Real relative,std::size_t limit) {
        ThermalIntegral result;
        {py::gil_scoped_release release;result=integrateThermalAdaptive(evaluate,edges,absolute,relative,limit);}
        py::dict out;
        out["value"]=array(result.value,{py::ssize_t(result.value.size())});
        out["error"]=array(result.error,{py::ssize_t(result.error.size())});
        out["evaluations"]=result.evaluations;out["intervals"]=result.intervals;out["converged"]=result.converged;
        return out;
    },py::arg("Evaluate"),py::arg("Edges"),py::arg("AbsoluteTolerance"),py::arg("RelativeTolerance"),py::arg("MaxIntervals"));
    m.def("integrateThermalExchange",[](const std::vector<Real>& omega,const std::vector<Real>& weights,
        py::array_t<Real,py::array::c_style|py::array::forcecast> kernel,const std::vector<Real>& temperatures) {
        const auto nr=py::ssize_t(temperatures.size());
        if(kernel.ndim()!=3||kernel.shape(0)!=py::ssize_t(omega.size())||kernel.shape(1)!=nr||kernel.shape(2)!=nr)
            throw std::invalid_argument("kernel shape must be (frequency,source,receiver)");
        std::vector<Real> values(kernel.data(),kernel.data()+kernel.size());ThermalExchange result;
        {py::gil_scoped_release release;result=integrateThermalExchange(omega,weights,values,temperatures);}
        py::dict out;out["directed_W_m2"]=realMatrix(result.directed);out["net_W_m2"]=array(result.net,{nr});
        out["conductance_W_m2_K"]=realMatrix(result.conductance);out["net_photons_m2_s"]=array(result.photonsNet,{nr});
        return out;
    },py::arg("Omega"),py::arg("Weights"),py::arg("Kernel"),py::arg("Temperatures"));
}
