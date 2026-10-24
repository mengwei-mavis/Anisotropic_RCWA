#include "rcwaPreparedSimulation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>

#include <pybind11/complex.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "rcwaBindingUtils.hpp"
#include "rcwaSimulationResults.hpp"

namespace py = pybind11;

namespace rcwaPy {

using rcwa::Complex;
using rcwa::DirectionalThermalChannelResult;
using rcwa::FieldGridResult;
using rcwa::Polarization;
using rcwa::Real;
using rcwa::SParameterResult;
using rcwa::SpectrumResult;

PreparedSimulation::PreparedSimulation(rcwa::PreparedStackSolver solver,
    std::vector<std::string> layerNames, Polarization polarization,
    rcwa::PlaneWaveExcitation excitation)
    : mSolver(std::move(solver)), mLayerNames(std::move(layerNames)),
      mPolarization(polarization), mExcitation(excitation) {
    if (mLayerNames.size() != mSolver.thicknesses().size())
        throw std::invalid_argument("prepared layer names must match the finite stack");
}

void PreparedSimulation::save(const std::filesystem::path& path) const {
    std::ostringstream metadata;
    metadata.imbue(std::locale::classic());
    metadata << std::setprecision(std::numeric_limits<Real>::max_digits10)
             << "rcwa-python-prepared-1 " << int(mPolarization) << ' '
             << mExcitation.sAmplitude.real() << ' ' << mExcitation.sAmplitude.imag() << ' '
             << mExcitation.pAmplitude.real() << ' ' << mExcitation.pAmplitude.imag() << ' '
             << mExcitation.fromBottom << ' ' << mExcitation.order.m << ' ' << mExcitation.order.n << ' '
             << mLayerNames.size();
    for (const auto& name:mLayerNames) metadata << ' ' << std::quoted(name);
    mSolver.save(path,metadata.str());
}
PreparedSimulation PreparedSimulation::load(const std::filesystem::path& path) {
    std::string metadata;
    auto solver=rcwa::PreparedStackSolver::load(path,&metadata);
    std::istringstream input(metadata);
    input.imbue(std::locale::classic());
    std::string version;
    int pol{},side{};
    Real sr{},si{},pr{},pi{};
    rcwa::PlaneWaveExcitation excitation;
    std::size_t count{};
    input >> version >> pol >> sr >> si >> pr >> pi >> side
          >> excitation.order.m >> excitation.order.n >> count;
    if (!input || version!="rcwa-python-prepared-1" || pol<0 || pol>int(Polarization::RCP) ||
        (side!=0 && side!=1) || count!=solver.thicknesses().size())
        throw std::runtime_error("invalid Python prepared archive metadata");
    excitation.sAmplitude={sr,si}; excitation.pAmplitude={pr,pi}; excitation.fromBottom=side!=0;
    rcwa::requireFinite(excitation.sAmplitude,"prepared s amplitude");
    rcwa::requireFinite(excitation.pAmplitude,"prepared p amplitude");
    std::vector<std::string> names(count);
    for (auto& name:names) input >> std::quoted(name);
    if (!input) throw std::runtime_error("truncated prepared layer names");
    input >> std::ws;
    if (!input.eof()) throw std::runtime_error("trailing prepared metadata");
    return {std::move(solver),std::move(names),static_cast<Polarization>(pol),excitation};
}

void bindPreparedStack(py::module_& m) {
    const auto heights = [](const PreparedSimulation& self, py::object values) {
        return values.is_none() ? self.solver().thicknesses()
            : realVectorFromObject(values, "Thicknesses");
    };
    const auto textureIndex=[](const PreparedSimulation& self,py::handle value) {
        if (!py::isinstance<py::str>(value)) {
            const auto index=py::cast<std::size_t>(value);
            if (index>=self.layerNames().size()+2) throw std::out_of_range("texture index out of range");
            return index;
        }
        const auto name=py::cast<std::string>(value);
        std::optional<std::size_t> found;
        for (std::size_t i=0;i<self.layerNames().size()+2;++i) {
            const auto candidate=i<self.layerNames().size()?self.layerNames()[i]:
                i==self.layerNames().size()?"Superstrate":"Substrate";
            if (candidate!=name) continue;
            if (found) throw std::invalid_argument("ambiguous texture name; use its integer index: "+name);
            found=i;
        }
        if (!found) throw std::invalid_argument("unknown texture name: "+name);
        return *found;
    };
    const auto textureIndices=[textureIndex](const PreparedSimulation& self,py::iterable values) {
        std::vector<std::size_t> indices;
        for (auto value:values) indices.push_back(textureIndex(self,value));
        return indices;
    };
    const auto modulesFromObject = [textureIndices](const PreparedSimulation& self,py::iterable values) {
        std::vector<rcwa::ProfileModule> modules;
        for (py::handle item : values) {
            const auto d = py::cast<py::dict>(item);
            for (auto entry : d) {
                const auto key = py::cast<std::string>(entry.first);
                if (key != "Textures" && key != "Thicknesses" && key != "Repetitions" && key != "Shift")
                    throw std::invalid_argument("unknown profile module key: " + key);
            }
            modules.push_back({textureIndices(self,d["Textures"].cast<py::iterable>()),
                realVectorFromObject(d["Thicknesses"], "Thicknesses"),
                d.contains("Repetitions") ? d["Repetitions"].cast<std::uint64_t>() : 1});
            if (d.contains("Shift")) {
                const auto shift = d["Shift"].cast<std::array<Real, 2>>();
                modules.back().shiftUm = {shift[0], shift[1]};
            }
        }
        return modules;
    };
    py::class_<PreparedSimulation>(m, "PreparedStack")
        .def("save", &PreparedSimulation::save, py::arg("Path"), py::call_guard<py::gil_scoped_release>())
        .def_static("load", &PreparedSimulation::load, py::arg("Path"), py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("layer_names", [](const PreparedSimulation& self) { return self.layerNames(); })
        .def_property_readonly("thicknesses_um", [](const PreparedSimulation& self) { return self.solver().thicknesses(); })
        .def_property_readonly("modal_basis_builds", [](const PreparedSimulation& self) { return self.solver().modalBasisBuilds(); })
        .def_property_readonly("texture_names", [](const PreparedSimulation& self) {
            auto names=self.layerNames();names.push_back("Superstrate");names.push_back("Substrate");return names;
        })
        .def("withProfile", [textureIndices,textureIndex](const PreparedSimulation& self, py::iterable values,
                               const std::vector<Real>& thicknesses, py::object topValue,
                               py::object bottomValue,py::object shiftValues) {
            const auto textures=textureIndices(self,values);
            const auto top=topValue.is_none()?std::optional<std::size_t>{}:textureIndex(self,topValue);
            const auto bottom=bottomValue.is_none()?std::optional<std::size_t>{}:textureIndex(self,bottomValue);
            std::vector<rcwa::Vec2> shifts;
            if (!shiftValues.is_none()) for (const auto shift:shiftValues.cast<std::vector<std::array<Real,2>>>())
                shifts.push_back({shift[0],shift[1]});
            std::vector<std::string> names;
            for (const auto i : textures) {
                if (i<self.layerNames().size()) names.push_back(self.layerNames()[i]);
                else if (i==self.layerNames().size()) names.push_back("Superstrate");
                else if (i==self.layerNames().size()+1) names.push_back("Substrate");
                else throw std::out_of_range("profile texture index out of range");
            }
            py::gil_scoped_release release;
            return PreparedSimulation{self.solver().withProfile(textures, thicknesses,top,bottom,shifts), std::move(names), self.polarization(), self.excitation()};
        }, py::arg("Textures"), py::arg("Thicknesses"),py::kw_only(),
           py::arg("SuperstrateTexture")=py::none(),py::arg("SubstrateTexture")=py::none(),
           py::arg("Shifts")=py::none())
        .def("withModules", [modulesFromObject](const PreparedSimulation& self, py::iterable values) {
            const auto modules = modulesFromObject(self,values);
            py::gil_scoped_release release;
            auto solver = self.solver().withModules(modules);
            std::vector<std::string> names;
            for (const auto& module : modules) {
                if (module.textures.empty()) continue;
                const auto count=rcwa::checkedProduct(module.textures.size(),module.repetitions,"expanded profile names");
                if (count>names.max_size()-names.size()) throw std::length_error("expanded profile names too large");
                for (std::uint64_t r=0;r<module.repetitions;++r)
                    for (const auto i : module.textures) names.push_back(self.layerNames().at(i));
            }
            return PreparedSimulation{std::move(solver), std::move(names), self.polarization(), self.excitation()};
        }, py::arg("Modules"))
        .def("moduleSParameters", [modulesFromObject](const PreparedSimulation& self, py::iterable values) {
            const auto modules = modulesFromObject(self,values);
            SParameterResult result;
            { py::gil_scoped_release release; result = self.solver().solveModules(modules); }
            return sparameterArray(result);
        }, py::arg("Modules"))
        .def("fieldGrid", [heights](const PreparedSimulation& self, py::object values,
                const std::string& plane, const std::array<std::array<Real,2>,2>& bounds,
                const std::array<int,2>& points, Real fixed, py::object components,
                py::object polarization, int workers) {
            const auto thicknesses = heights(self, values);
            const auto pols = polarizationsFromObject(polarization, self.polarization());
            if (pols.size() != 1) throw std::invalid_argument("prepared field requires one polarization");
            auto excitation = self.excitation();
            if (!polarization.is_none()) {
                const auto amplitudes = rcwa::planeWavePolarization(pols[0]);
                excitation.sAmplitude = amplitudes.sAmplitude;
                excitation.pAmplitude = amplitudes.pAmplitude;
            }
            rcwa::FieldPlaneRequest request;
            request.plane = parseFieldPlane(plane);
            request.uMinUm = bounds[0][0]; request.uMaxUm = bounds[0][1];
            request.vMinUm = bounds[1][0]; request.vMaxUm = bounds[1][1];
            request.uPoints = points[0]; request.vPoints = points[1];
            request.fixedUm = fixed; request.workers = workers; request.components.clear();
            if (py::isinstance<py::str>(components)) request.components.push_back(parseFieldComponent(components.cast<std::string>()));
            else for (py::handle c : components) request.components.push_back(parseFieldComponent(py::cast<std::string>(c)));
            FieldGridResult result;
            { py::gil_scoped_release release;
              result = self.solver().solveFieldGrid(thicknesses, request, excitation); }
            auto out = fieldGridDict(polarization.is_none() ? "Coherent" : polarizationName(pols[0]), std::move(result));
            out["excitation"] = excitationDict(excitation);
            out["layer_names"] = self.layerNames(); out["layer_thickness_um"] = thicknesses;
            return out;
        }, py::arg("Thicknesses") = py::none(), py::kw_only(), py::arg("Plane"), py::arg("Bounds"),
           py::arg("Points"), py::arg("fixed_um"), py::arg("Components") = py::str("E"),
           py::arg("Polarization") = py::none(), py::arg("Workers") = 1)
        .def("incidentSpectrum", [heights](const PreparedSimulation& self, py::object values) {
            const auto thicknesses=heights(self,values);
            SpectrumResult result;
            { py::gil_scoped_release release;
              result=self.solver().solveIncidentSpectrum(thicknesses,self.excitation()); }
            return incidentSpectrumDict({result},self.excitation());
        }, py::arg("Thicknesses")=py::none())
        .def("diffractionAmplitudes", [heights](const PreparedSimulation& self, py::object values) {
            const auto thicknesses=heights(self,values);
            std::vector<rcwa::DiffractionAmplitude> result;
            { py::gil_scoped_release release;
              result=self.solver().solveDiffractionAmplitudes(thicknesses,self.excitation()); }
            return diffractionAmplitudeList(result);
        }, py::arg("Thicknesses")=py::none())
        .def("directionalThermalChannels", [heights](const PreparedSimulation& self,
                py::object values, py::object polarizations) {
            const auto thicknesses=heights(self,values);
            const auto channels=thermalChannelPolarizations(polarizations);
            DirectionalThermalChannelResult result;
            { py::gil_scoped_release release;
              result=self.solver().solveDirectionalThermalChannels(thicknesses); }
            return directionalThermalChannelArray({result},channels);
        }, py::arg("Thicknesses")=py::none(), py::arg("Polarizations")=py::none())
        .def("observables", [heights](const PreparedSimulation& self,
                py::object values, py::object polarizations) {
            const auto thicknesses=heights(self,values);
            const auto channels=thermalChannelPolarizations(polarizations);
            rcwa::PreparedObservables result;
            { py::gil_scoped_release release;
              result=self.solver().solveObservables(thicknesses,self.excitation()); }
            return py::make_tuple(incidentSpectrumDict({result.spectrum},self.excitation()),
                                 directionalThermalChannelArray({result.thermal},channels));
        }, py::arg("Thicknesses")=py::none(), py::arg("Polarizations")=py::none())
        .def("observablesBatch", [](const PreparedSimulation& self, py::iterable profiles,
                py::object polarizations, int workers) {
            std::vector<std::vector<Real>> thicknesses;
            for (py::handle values:profiles) thicknesses.push_back(realVectorFromObject(values,"Thicknesses"));
            const auto channels=thermalChannelPolarizations(polarizations);
            std::vector<rcwa::PreparedObservables> results;
            { py::gil_scoped_release release;
              results=self.solver().solveObservablesBatch(thicknesses,self.excitation(),workers); }
            std::vector<SpectrumResult> spectra;
            std::vector<DirectionalThermalChannelResult> thermal;
            spectra.reserve(results.size());thermal.reserve(results.size());
            for (auto& result:results) {
                spectra.push_back(std::move(result.spectrum));thermal.push_back(std::move(result.thermal));
            }
            return py::make_tuple(incidentSpectrumDict(spectra,self.excitation()),
                                 directionalThermalChannelArray(thermal,channels));
        }, py::arg("ThicknessProfiles"), py::arg("Polarizations")=py::none(), py::arg("Workers")=1)
        .def("layerAbsorption", [heights](const PreparedSimulation& self, py::object values,
                std::array<int,3> quadrature, py::object layers, std::array<int,3> subdivisions, bool density,
                int maxRefinements, Real absoluteTolerance, Real relativeTolerance) {
            const auto thicknesses = heights(self, values);
            const auto options=absorptionOptions(quadrature,layers,subdivisions,density,
                maxRefinements,absoluteTolerance,relativeTolerance);
            std::vector<rcwa::LayerAbsorption> result;
            { py::gil_scoped_release release;
              result = self.solver().solveLayerAbsorption(thicknesses,
                  options, self.excitation()); }
            return layerAbsorptionList(result, self.layerNames());
        }, py::arg("Thicknesses") = py::none(), py::kw_only(),
           py::arg("Quadrature") = std::array<int,3>{8,8,8}, py::arg("LayerQuadrature")=py::none(),
           py::arg("Subdivisions")=std::array<int,3>{1,1,1}, py::arg("ReturnDensity")=false,
           py::arg("MaxRefinements")=0, py::arg("AbsoluteTolerance")=1e-8,
           py::arg("RelativeTolerance")=1e-4)
        .def("powerDensity", [heights](const PreparedSimulation& self, std::array<Real,3> point,
                py::object values) {
            const auto thicknesses = heights(self, values);
            std::vector<rcwa::PowerDensity> result;
            { py::gil_scoped_release release;
              result = self.solver().solvePowerDensity(thicknesses, {{point[0],point[1],point[2]}}, self.excitation()); }
            const auto& value = result.front();
            py::dict out;
            out["Poynting"] = py::cast(value.poynting);
            out["electric_loss"] = value.electricLoss; out["magnetic_loss"] = value.magneticLoss;
            out["loss"] = value.electricLoss + value.magneticLoss;
            return out;
        }, py::arg("Position"), py::arg("Thicknesses") = py::none())
        .def("powerFlux", [heights](const PreparedSimulation& self, py::object layer,
                Real z, py::object values) {
            const auto thicknesses = heights(self, values);
            int index;
            if (py::isinstance<py::int_>(layer)) index = layer.cast<int>();
            else {
                const auto name = layer.cast<std::string>();
                const auto found = std::find(self.layerNames().begin(), self.layerNames().end(), name);
                if (found != self.layerNames().end()) index = static_cast<int>(found - self.layerNames().begin());
                else if (name == "Superstrate") index = -1;
                else if (name == "Substrate") index = static_cast<int>(self.layerNames().size());
                else throw std::invalid_argument("unknown prepared layer name");
            }
            rcwa::PowerFluxResult result;
            { py::gil_scoped_release release;
              result = self.solver().solvePowerFlux(thicknesses, index, z, self.excitation()); }
            if (!std::isfinite(result.forward) || !std::isfinite(result.backward))
                throw std::domain_error("directional conductor flux is undefined at exact aperture cutoff; net absorption remains available");
            py::array_t<Real> out(2);
            out.mutable_data()[0] = result.forward; out.mutable_data()[1] = result.backward;
            return out;
        }, py::arg("Layer"), py::arg("zOffset") = 0., py::arg("Thicknesses") = py::none())
        .def("spectrum", [heights](const PreparedSimulation& self, py::object values, py::object polarizations) {
            const auto thicknesses = heights(self, values);
            const auto pols = polarizationsFromObject(polarizations, self.polarization());
            std::vector<SpectrumResult> results;
            { py::gil_scoped_release release; results = self.solver().solveSpectrum(thicknesses, pols); }
            return spectrumArray(results, pols);
        }, py::arg("Thicknesses") = py::none(), py::arg("Polarizations") = py::none())
        .def("diffractionOrders", [heights](const PreparedSimulation& self, py::object values, py::object polarizations) {
            const auto thicknesses = heights(self, values);
            const auto pols = polarizationsFromObject(polarizations, self.polarization());
            std::vector<SpectrumResult> results;
            { py::gil_scoped_release release; results = self.solver().solveSpectrum(thicknesses, pols); }
            return diffractionOrdersArray(results, pols, self.solver().geometry().basis.orders);
        }, py::arg("Thicknesses") = py::none(), py::arg("Polarizations") = py::none())
        .def("diffractionMueller", [heights](const PreparedSimulation& self,py::object values,
                std::optional<bool> fromBottom,std::array<int,2> incidentOrder) {
            const auto thicknesses=heights(self,values);
            std::vector<rcwa::DiffractionMuellerResult> rows;
            { py::gil_scoped_release release;
              rows=self.solver().solveDiffractionMueller(thicknesses,fromBottom,
                  {incidentOrder[0],incidentOrder[1]}); }
            return diffractionMuellerList(rows);
        },py::arg("Thicknesses")=py::none(),py::arg("FromBottom")=false,
          py::arg("IncidentOrder")=std::array<int,2>{0,0},
          "Per-order power Mueller matrices in [I,Q,U,V], with the same convention as Simulation.diffractionMueller.")
        .def("diffractionJones", [heights](const PreparedSimulation& self, py::object values,
                std::optional<bool> fromBottom, std::array<int,2> incidentOrder) {
            const auto thicknesses = heights(self, values);
            std::vector<rcwa::DiffractionJonesResult> rows;
            { py::gil_scoped_release release;
              rows = self.solver().solveDiffractionJones(
                  thicknesses, fromBottom, {incidentOrder[0], incidentOrder[1]}); }
            return diffractionJonesList(rows);
        }, py::arg("Thicknesses") = py::none(), py::arg("FromBottom") = false,
           py::arg("IncidentOrder") = std::array<int,2>{0,0})
        .def("S", [heights](const PreparedSimulation& self, py::object values) {
            const auto thicknesses = heights(self, values);
            SParameterResult result;
            { py::gil_scoped_release release; result = self.solver().solveSParameters(thicknesses); }
            return sparameterArray(result);
        }, py::arg("Thicknesses") = py::none())
        .def("sParametersComplexThickness", [](const PreparedSimulation& self, const std::vector<Complex>& values) {
            SParameterResult result;
            { py::gil_scoped_release release; result = self.solver().solveComplexThickness(values); }
            return sparameterArray(result);
        }, py::arg("Thicknesses"))
        .def("scattering", [heights](const PreparedSimulation& self, py::object values, Real cutoff,
                py::object topIn, py::object bottomIn, py::object topOut, py::object bottomOut) {
            const auto thicknesses=heights(self,values);
            const auto indices=[&](py::object ids) {
                if(!ids.is_none()) return ids.cast<std::vector<std::size_t>>();
                std::vector<std::size_t> all(2*self.solver().geometry().totalHarmonics);
                std::iota(all.begin(),all.end(),0);return all;
            };
            const auto ti=indices(topIn),bi=indices(bottomIn),to=indices(topOut),bo=indices(bottomOut);
            rcwa::TruncatedScattering result;
            { py::gil_scoped_release release;
              result=self.solver().solveTruncated(thicknesses,cutoff);
              result.scattering=rcwa::selectScatteringPorts(result.scattering,ti,bi,to,bo); }
            py::dict out;
            out["S11"]=matrixToArray(result.scattering.S11);out["S12"]=matrixToArray(result.scattering.S12);
            out["S21"]=matrixToArray(result.scattering.S21);out["S22"]=matrixToArray(result.scattering.S22);
            out["top_in"]=ti;out["bottom_in"]=bi;out["top_out"]=to;out["bottom_out"]=bo;
            out["retained_down"]=result.retainedDown;out["retained_up"]=result.retainedUp;out["cutoff"]=cutoff;
            return out;
        },py::arg("Thicknesses")=py::none(),py::kw_only(),py::arg("Cutoff")=0,
          py::arg("TopIn")=py::none(),py::arg("BottomIn")=py::none(),
          py::arg("TopOut")=py::none(),py::arg("BottomOut")=py::none())
        .def("spectrumBatch", [](const PreparedSimulation& self, py::iterable profiles,
                                     py::object polarizations, int workers) {
            std::vector<std::vector<Real>> thicknesses;
            for (py::handle values : profiles) thicknesses.push_back(realVectorFromObject(values, "Thicknesses"));
            const auto pols = polarizationsFromObject(polarizations, self.polarization());
            std::vector<SpectrumResult> results;
            { py::gil_scoped_release release; results = self.solver().solveSpectrumBatch(thicknesses, pols, workers); }
            return spectrumArray(results, pols);
        }, py::arg("ThicknessProfiles"), py::arg("Polarizations") = py::none(), py::arg("Workers") = 1);
}

} // namespace rcwaPy
