#include "rcwa/computation.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "rcwaBindingUtils.hpp"
#include "rcwaSimulation.hpp"
#include "rcwaSimulationModel.hpp"
#include "rcwaPreparedSimulation.hpp"
#include "rcwaSimulationResults.hpp"
#include "rcwaAnalysis.hpp"
#include "rcwaSparse.hpp"
#include "rcwaModes.hpp"
#include "rcwa/bands.hpp"

#include "rcwa/fourier.hpp"
#include "rcwa/geometry.hpp"
#include "rcwa/layer.hpp"
#include "rcwa/material.hpp"
#include "rcwa/pattern.hpp"
#include "rcwa/solver.hpp"
#include "rcwa/types.hpp"
#include "rcwa/thermal.hpp"

namespace py = pybind11;

namespace {

using rcwa::Complex;
using rcwa::DirectionalThermalChannelResult;
using rcwa::FieldComponent;
using rcwa::FieldGridResult;
using rcwa::FieldPlane;
using rcwa::FieldPlaneBounds;
using rcwa::FieldPlaneRequest;
using rcwa::FieldSamplingOptions;
using rcwa::LatticeTruncation;
using rcwa::Polarization;
using rcwa::Real;
using rcwa::SParameterResult;
using rcwa::checkedProduct;
using rcwa::SpectrumResult;
using rcwa::SpectrumAnglePolarization;
using rcwa::ZeroOrderAmplitudeResult;

using namespace rcwaPy;

py::array_t<std::complex<double>> tensorToArray(const rcwa::Tensor3& tensor);

struct SamplingPlane {
    py::array_t<Real> u, v;
    std::vector<rcwa::Vec3> positions;

    explicit SamplingPlane(const FieldPlaneRequest& request):u(request.uPoints),v(request.vPoints) {
        const auto axis=[](Real lo,Real hi,int n,int i) {return n==1?lo:lo+(hi-lo)*i/(n-1);};
        positions.reserve(checkedProduct(request.uPoints,request.vPoints,"sampling plane"));
        for(int i=0;i<request.uPoints;++i) u.mutable_data()[i]=axis(request.uMinUm,request.uMaxUm,request.uPoints,i);
        for(int j=0;j<request.vPoints;++j) {
            v.mutable_data()[j]=axis(request.vMinUm,request.vMaxUm,request.vPoints,j);
            for(int i=0;i<request.uPoints;++i) {
                const Real x=u.data()[i],y=v.data()[j];
                positions.push_back(request.plane==FieldPlane::XY?rcwa::Vec3{x,y,request.fixedUm}:
                    request.plane==FieldPlane::XZ?rcwa::Vec3{x,request.fixedUm,y}:rcwa::Vec3{request.fixedUm,x,y});
            }
        }
    }
    py::dict metadata(const FieldPlaneRequest& request) const {
        py::dict out;out["u_um"]=u;out["v_um"]=v;
        out["plane"]=rcwa::fieldPlaneName(request.plane);out["fixed_um"]=request.fixedUm;
        return out;
    }
};

class Simulation {
public:
    PreparedSimulation prepareStack(py::object wavelength, py::object theta, py::object phi) const {
        auto solver = makeAnalysisSolver(wavelength.is_none() ? mWavelengthUm : wavelength.cast<Real>());
        solver.setIncidence(theta.is_none() ? mThetaDeg : theta.cast<Real>(),
                            phi.is_none() ? mPhiDeg : phi.cast<Real>());
        std::vector<std::string> names;
        names.reserve(mLayers.size());
        for (const auto& layer : mLayers) names.push_back(layer.name);
        py::gil_scoped_release release;
        return {solver.prepareStackSolver(), std::move(names), mPolarization, mExcitation};
    }

    void setFieldReconstruction(const std::string& method) {
        using Method = rcwa::FieldReconstruction;
        mFieldReconstruction = parseChoice<Method>(method,
            {{"Fourier", Method::Fourier}, {"Continuous", Method::Continuous}},
            "Field reconstruction must be Fourier or Continuous");
    }
    void setSymmetry(std::optional<Real> x, std::optional<Real> y,
                     std::optional<std::string> polarization, bool automatic) {
        if(x) rcwa::requireFinite(*x, "mirror X");
        if(y) rcwa::requireFinite(*y, "mirror Y");
        if(polarization) {
            const auto pol = parsePolarization(*polarization);
            if(pol != Polarization::TE && pol != Polarization::TM)
                throw std::invalid_argument("Symmetry Polarization must be TE or TM");
            mPolarization=pol;
            mExcitation.sAmplitude=pol==Polarization::TE?Complex{1}:Complex{};
            mExcitation.pAmplitude=pol==Polarization::TM?Complex{1}:Complex{};
        }
        mComputation.symmetry={automatic,x,y};
    }
    void setCache(const std::filesystem::path& directory, bool readOnly) {
        mComputation.cacheDirectory=directory;
        mComputation.cacheReadOnly=readOnly;
    }
    void setSparseProducts(bool enabled) {mComputation.sparseProducts=enabled;}
    void setMatrixMemory(std::size_t budget) {
        const auto& account = mComputation.matrixMemory;
        if (budget && budget < account->live.load())
            throw std::invalid_argument("BudgetBytes is below currently retained Matrix storage");
        account->limit = budget;
    }
    void setScatteringMemory(std::size_t budget, const std::filesystem::path& directory, std::size_t block) {
        rcwa::ScatteringMemoryOptions options{budget,block,directory};
        rcwa::validateWorkspaceMemoryOptions(options, "scattering");
        mComputation.scatteringMemory=std::move(options);
    }
    void setFieldMemory(std::size_t budget, const std::filesystem::path& directory, std::size_t block) {
        rcwa::ScatteringMemoryOptions options{budget,block,directory};
        rcwa::validateWorkspaceMemoryOptions(options, "field");
        mComputation.fieldMemory=std::move(options);
    }
    py::dict getComputationInfo() const {
        py::dict out;
        const auto& s=*mComputation.statistics;
        out["cache_hits"]=s.cacheHits.load(); out["cache_misses"]=s.cacheMisses.load();
        out["cache_writes"]=s.cacheWrites.load(); out["cache_rejected"]=s.cacheRejected.load();
        out["sparse_products"]=s.sparseProducts.load(); out["symmetry_blocks"]=s.symmetryBlocks.load();
        out["symmetry_interfaces"]=s.symmetryInterfaces.load(); out["symmetry_cascades"]=s.symmetryCascades.load();
        out["symmetry_max_port"]=s.symmetryMaxPort.load();
        out["cache_directory"]=mComputation.cacheDirectory.string();
        out["cache_read_only"]=mComputation.cacheReadOnly;
        out["sparse_products_enabled"]=mComputation.sparseProducts;
        out["automatic_symmetry"]=mComputation.symmetry.automatic;
        out["mirror_x_um"]=mComputation.symmetry.xUm;
        out["mirror_y_um"]=mComputation.symmetry.yUm;
        out["scattering_workspace_budget_bytes"]=mComputation.scatteringMemory.budgetBytes;
        out["scattering_workspace_directory"]=mComputation.scatteringMemory.directory.string();
        out["scattering_workspace_block_size"]=mComputation.scatteringMemory.blockSize;
        out["disk_cascades"]=s.diskCascades.load();
        out["disk_cascade_bypasses"]=s.diskCascadeBypasses.load();
        out["field_workspace_budget_bytes"]=mComputation.fieldMemory.budgetBytes;
        out["field_workspace_directory"]=mComputation.fieldMemory.directory.string();
        out["field_workspace_block_size"]=mComputation.fieldMemory.blockSize;
        out["disk_field_solves"]=s.diskFieldSolves.load();
        out["disk_field_bypasses"]=s.diskFieldBypasses.load();
        out["peak_workspace_bytes"]=s.peakWorkspaceBytes.load();
        const auto& account = *mComputation.matrixMemory;
        out["matrix_budget_bytes"]=account.limit.load();
        out["matrix_live_bytes"]=account.live.load();
        out["matrix_peak_bytes"]=account.peak.load();
        out["matrix_rejected_allocations"]=account.rejected.load();
        return out;
    }

    Simulation(py::object lattice, py::object orders) {
        setLattice(lattice);
        configureOrders(std::move(orders));
    }

    void setMaterial(const std::string& name, py::handle epsilon, py::object mu) {
        rcwa::Material material;
        if (!mu.is_none()) {
            const bool epsTensor = py::isinstance<py::array>(epsilon);
            const bool muTensor = py::isinstance<py::array>(mu);
            if (epsTensor || muTensor) {
                const rcwa::Tensor3 eps = epsTensor
                    ? tensorFromArray(epsilon)
                    : rcwa::Tensor3::isotropic(epsilon.cast<Complex>());
                const rcwa::Tensor3 muv = muTensor
                    ? tensorFromArray(mu)
                    : rcwa::Tensor3::isotropic(mu.cast<Complex>());
                material = rcwa::Material::anisotropic(name, eps, muv);
            } else {
                material =
                    rcwa::Material::constant(name, epsilon.cast<Complex>(), mu.cast<Complex>());
            }
            assignMaterial(name, std::move(material));
            return;
        }
        assignMaterial(name, materialFromObject(epsilon, name));
    }

    void setMaterialModel(const std::string& name,
                          const std::string& model,
                          py::handle parameters) {
        assignMaterial(name, builtinMaterialModelFromObject(name, model, parameters));
    }

    void setPmlMaterial(const std::string& name,
                        const std::string& baseMaterial,
                        Complex stretchX,
                        Complex stretchY,
                        Complex stretchZ) {
        assignMaterial(
            name,
            rcwa::coordinateStretchMaterial(
                requireMaterial(baseMaterial), stretchX, stretchY, stretchZ, name));
    }

    void setMaterialNk(const std::string& name,
                       const std::filesystem::path& path,
                       std::string wavelengthUnit,
                       std::string extrapolation) {
        const Real scale = parseChoice<Real>(wavelengthUnit,
            {{"um", Real{1}}, {"nm", Real{1e-3}}, {"m", Real{1e6}}},
            "WavelengthUnit must be 'um', 'nm', or 'm'");
        assignMaterial(name, rcwa::Material::fromNkFile(
            name, path, scale, parseExtrapolation(extrapolation)));
    }

    void setSuperstrate(const std::string& material) {
        requireMaterial(material);
        mSuperstrateName = material;
    }

    void setSubstrate(const std::string& material) {
        requireMaterial(material);
        mSubstrateName = material;
    }

    void addLayer(const std::string& name, Real thicknessUm, const std::string& material) {
        requireMaterial(material);
        mLayers.emplace_back(name, thicknessUm, material);
    }

    void addConductorLayer(const std::string& name, Real thicknessUm, const std::string& boundary) {
        if (boundary != "PEC" && boundary != "PMC") {
            throw std::invalid_argument("Boundary must be PEC or PMC");
        }
        rcwa::ConductorLayer geometry;
        geometry.periodXUm = mPeriodXUm;
        geometry.periodYUm = mPeriodYUm;
        geometry.thicknessUm = thicknessUm;
        rcwa::validateConductorLayer(geometry);
        Layer layer(name, thicknessUm, "");
        layer.conductorBoundary = boundary == "PEC" ? rcwa::PerfectBoundary::PEC : rcwa::PerfectBoundary::PMC;
        mLayers.push_back(std::move(layer));
    }

    void addConductorAperture(const std::string& name, const std::string& material,
                              py::object center, py::object widths, std::pair<int, int> orders) {
        auto& layer = layerByName(name);
        if (!layer.conductorBoundary) {
            throw std::invalid_argument("addConductorAperture requires a conductor layer");
        }
        const auto c = pairFromObject(center, "Center");
        // Widths allow +infinity for a slit; ordinary geometry pairs are finite.
        const auto w = widths.cast<std::pair<Real, Real>>();
        rcwa::ConductorAperture aperture{requireMaterial(material), {c.first, c.second},
            {w.first, w.second}, orders.first, orders.second};
        auto geometry = conductorLayer(layer);
        geometry.apertures.push_back(aperture);
        rcwa::validateConductorLayer(geometry);
        layer.apertures.push_back({material, std::move(aperture)});
    }

    void setRegionCircle(const std::string& layer,
                         const std::string& material,
                         py::object center,
                         Real radius,
                         int rectangles = 10) {
        requireMaterial(material);
        if (rectangles < 2 || rectangles > 4096) {
            throw std::invalid_argument("Rectangles must be in [2, 4096]");
        }
        auto& target = layerByName(layer);
        const auto c = pairFromObject(center, "Center");
        Region region;
        region.shape = Region::Shape::Circle;
        region.material = material;
        region.x = c.first;
        region.y = c.second;
        region.radius = radius;
        region.reticoloRectangleCount = rectangles;
        target.regions.push_back(std::move(region));
        target.cache.clear();
    }

    void setRegionRectangle(const std::string& layer,
                            const std::string& material,
                            py::object center,
                            Real angle,
                            py::object halfwidths) {
        requireMaterial(material);
        auto& target = layerByName(layer);
        const auto c = pairFromObject(center, "Center");
        const auto hw = pairFromObject(halfwidths, "Halfwidths");
        Region region;
        region.shape = Region::Shape::Rectangle;
        region.material = material;
        region.x = c.first;
        region.y = c.second;
        region.angleDeg = angle;
        region.halfwidthX = hw.first;
        region.halfwidthY = hw.second;
        target.regions.push_back(std::move(region));
        target.cache.clear();
    }

    void setRegionSegments(const std::string& layer,
                           py::object segments,
                           std::string axis) {
        auto& target = layerByName(layer);
        if (target.conductorBoundary) {
            throw std::invalid_argument(
                "conductor layers use addConductorAperture, not setRegionSegments");
        }
        const bool alongX = axis == "X";
        if (!alongX && axis != "Y") {
            throw std::invalid_argument("Axis must be X or Y");
        }
        if (!py::isinstance<py::sequence>(segments)) {
            throw std::invalid_argument(
                "Segments must be a sequence of (Start, End, Material) records");
        }

        struct Segment {
            Real start{};
            Real end{};
            std::string material;
        };
        std::vector<Segment> parsed;
        const Real period = alongX ? mPeriodXUm : mPeriodYUm;
        const Real lower = -Real{0.5} * period;
        const Real upper = Real{0.5} * period;
        const Real tolerance = Real{128} * std::numeric_limits<Real>::epsilon() *
            std::max(Real{1.0}, period);
        for (py::handle item : segments) {
            if (!py::isinstance<py::sequence>(item)) {
                throw std::invalid_argument(
                    "each segment must be (Start, End, Material)");
            }
            const py::sequence record = py::reinterpret_borrow<py::sequence>(item);
            if (record.size() != 3) {
                throw std::invalid_argument(
                    "each segment must be (Start, End, Material)");
            }
            const Real start = record[0].cast<Real>();
            const Real end = record[1].cast<Real>();
            const std::string material = record[2].cast<std::string>();
            if (!std::isfinite(start) || !std::isfinite(end) || !(end > start)) {
                throw std::invalid_argument(
                    "segment bounds must be finite and strictly increasing");
            }
            if (start < lower - tolerance || end > upper + tolerance) {
                throw std::invalid_argument(
                    "segment bounds must lie inside the periodic cell");
            }
            if (!parsed.empty() && start < parsed.back().end - tolerance) {
                throw std::invalid_argument(
                    "segments must be sorted and non-overlapping");
            }
            requireMaterial(material);
            parsed.push_back({std::max(start, lower), std::min(end, upper), material});
        }
        if (parsed.empty()) {
            throw std::invalid_argument("at least one segment is required");
        }

        for (const auto& segment : parsed) {
            Region region;
            region.shape = Region::Shape::Rectangle;
            region.material = segment.material;
            const Real center = Real{0.5} * (segment.start + segment.end);
            const Real halfwidth = Real{0.5} * (segment.end - segment.start);
            region.x = alongX ? center : Real{0.0};
            region.y = alongX ? Real{0.0} : center;
            region.halfwidthX = alongX ? halfwidth : Real{0.5} * mPeriodXUm;
            region.halfwidthY = alongX ? Real{0.5} * mPeriodYUm : halfwidth;
            target.regions.push_back(std::move(region));
        }
        target.cache.clear();
    }

    void setRegionPolygon(const std::string& layer,
                          const std::string& material,
                          py::object center,
                          Real angle,
                          py::object vertices) {
        const auto c = pairFromObject(center, "Center");
        const Real theta = angle * rcwa::pi / 180.0;
        std::vector<rcwa::Vec2> transformed;
        for (py::handle item : vertices) {
            const auto v = pairFromObject(py::reinterpret_borrow<py::object>(item), "Vertex");
            const Real xr = v.first * std::cos(theta) - v.second * std::sin(theta);
            const Real yr = v.first * std::sin(theta) + v.second * std::cos(theta);
            transformed.push_back({c.first + xr, c.second + yr});
        }
        addPolygonRegion(layer, material, transformed);
    }

    void setRegionPolygons(py::iterable entries, bool replace) {
        // Stage all regions before swapping so a failed import leaves layers and caches unchanged.
        std::map<std::size_t,std::vector<Region>> staged;
        for (const py::handle item:entries) {
            const auto entry=py::cast<py::dict>(item);
            if (entry.size()!=3 || !entry.contains("Layer") ||
                !entry.contains("Material") || !entry.contains("Vertices"))
                throw std::invalid_argument("polygon entries require Layer, Material and Vertices");
            const auto name=entry["Layer"].cast<std::string>();
            const auto material=entry["Material"].cast<std::string>();
            const auto& value=requireMaterial(material);
            std::optional<std::size_t> index;
            for (std::size_t i=0;i<mLayers.size();++i) if (mLayers[i].name==name) {
                if (index) throw std::invalid_argument("ambiguous layer name: "+name);
                index=i;
            }
            if (!index) throw std::invalid_argument("unknown layer: "+name);
            if (mLayers[*index].conductorBoundary)
                throw std::invalid_argument("GDS polygons require a material layer, not an ideal conductor");
            std::vector<rcwa::Vec2> vertices;
            for (py::handle vertex:entry["Vertices"].cast<py::iterable>()) {
                const auto point=pairFromObject(py::reinterpret_borrow<py::object>(vertex),"Vertex");
                vertices.push_back({point.first,point.second});
            }
            if (vertices.size()>1 && vertices.front().x==vertices.back().x && vertices.front().y==vertices.back().y)
                vertices.pop_back();
            auto pattern=rcwa::PatternRegion::polygon(value,{},0,vertices);
            // Preserve the exact rectangle/Li route for GDS Manhattan boxes.
            if (vertices.size()==4) {
                Real xmin=vertices[0].x,xmax=xmin,ymin=vertices[0].y,ymax=ymin;
                for (const auto& p:vertices) {
                    xmin=std::min(xmin,p.x);xmax=std::max(xmax,p.x);
                    ymin=std::min(ymin,p.y);ymax=std::max(ymax,p.y);
                }
                bool rectangle=xmax>xmin && ymax>ymin;
                std::set<std::pair<Real,Real>> corners;
                for (std::size_t i=0;i<4;++i) {
                    const auto p=vertices[i],q=vertices[(i+1)%4];
                    rectangle=rectangle && (p.x==xmin || p.x==xmax) &&
                        (p.y==ymin || p.y==ymax) && ((p.x==q.x)!=(p.y==q.y));
                    corners.emplace(p.x,p.y);
                }
                if (rectangle && corners.size()==4) pattern=rcwa::PatternRegion::rectangle(value,
                    {xmin/2+xmax/2,ymin/2+ymax/2},0,{(xmax-xmin)/2,(ymax-ymin)/2});
            }
            auto [it,inserted]=staged.try_emplace(*index);
            if (inserted && !replace) it->second=mLayers[*index].regions;
            Region region;region.shape=Region::Shape::Native;
            region.material=material;region.native=std::move(pattern);
            it->second.push_back(std::move(region));
        }
        if (staged.empty()) throw std::invalid_argument("polygon batch must not be empty");
        for (auto& [index,regions]:staged) {
            mLayers[index].regions.swap(regions);
            mLayers[index].cache.clear();
        }
    }

    py::dict setRegionFunction(const std::string& layer, const std::string& material,
            std::array<Real, 2> xBounds, py::object lower, py::object upper,
            int samples, std::array<Real, 2> center, Real angle) {
        requireMaterial(material);
        if (layerByName(layer).conductorBoundary)
            throw std::invalid_argument("conductor layers use addConductorAperture, not setRegion shapes");
        if (samples < 2 || samples > 2048)
            throw std::invalid_argument("Samples must be in [2, 2048]");
        if (!std::isfinite(xBounds[0]) || !std::isfinite(xBounds[1]) || !(xBounds[1] > xBounds[0]))
            throw std::invalid_argument("X must contain two increasing finite coordinates");
        rcwa::requireFinite(center[0], "Center x");
        rcwa::requireFinite(center[1], "Center y");
        rcwa::requireFinite(angle, "Angle");
        std::vector<Real> x(static_cast<std::size_t>(samples));
        for (int i = 0; i < samples; ++i) {
            const Real t = static_cast<Real>(i) / static_cast<Real>(samples - 1);
            x[i] = (1 - t) * xBounds[0] + t * xBounds[1];
        }
        const auto evaluate = [&](const py::object& boundary) {
            // Vectorized callbacks run only during geometry construction. No
            // Python objects or callbacks survive into the numerical solver.
            py::array_t<Real> coordinates(samples);
            std::copy(x.begin(), x.end(), coordinates.mutable_data());
            coordinates.attr("setflags")(false);
            const py::object values = PyCallable_Check(boundary.ptr()) ? boundary(coordinates) : boundary;
            const auto array = py::array::ensure(values);
            if (!array || (array.dtype().kind() != 'f' && array.dtype().kind() != 'i' &&
                           array.dtype().kind() != 'u'))
                throw std::invalid_argument("function boundary must return real numeric values");
            if (array.ndim() != 0 && (array.ndim() != 1 || array.size() != samples))
                throw std::invalid_argument("function boundary must return a scalar or Samples values");
            const auto real = py::array_t<Real, py::array::c_style | py::array::forcecast>::ensure(array);
            if (!real) throw std::invalid_argument("invalid function boundary values");
            std::vector<Real> result(x.size());
            if (array.ndim() == 0) std::fill(result.begin(), result.end(), *real.data());
            else std::copy_n(real.data(), samples, result.begin());
            return result;
        };
        const auto yLower = evaluate(lower), yUpper = evaluate(upper);
        auto region = rcwa::PatternRegion::functionBand(requireMaterial(material),
            {center[0], center[1]}, angle, x, yLower, yUpper);
        py::dict result;
        result["x_um"] = x; result["lower_um"] = yLower; result["upper_um"] = yUpper;
        result["center_um"] = center; result["angle_deg"] = angle;
        result["vertices"] = region.shape == rcwa::PatternRegionShape::Rectangle
            ? std::size_t{4} : region.vertices.size();
        result["representation"] = region.shape == rcwa::PatternRegionShape::Rectangle ? "Rectangle" : "Polygon";
        addNativeRegion(layer, material, std::move(region));
        return result;
    }

    void addPolygonRegion(const std::string& layer,
                            const std::string& material,
                            const std::vector<rcwa::Vec2>& vertices) {
        requireMaterial(material);
        if (vertices.size() < 3) {
            throw std::invalid_argument("polygon region must contain at least three vertices");
        }
        auto& target = layerByName(layer);
        Region region;
        region.shape = Region::Shape::Polygon;
        region.material = material;
        region.vertices = vertices;
        target.regions.push_back(std::move(region));
        target.cache.clear();
    }

    void rotateLastRegionAbout(const std::string& layer,
                                  Real centerX,
                                  Real centerY,
                                  Real angleDeg) {
        auto& target = layerByName(layer);
        if (target.regions.empty()) {
            throw std::logic_error("cannot transform an empty region list");
        }
        Region& region = target.regions.back();
        if (region.shape != Region::Shape::Polygon) {
            throw std::logic_error("last region is not a polygon");
        }
        const Real theta = angleDeg * rcwa::pi / Real{180.0};
        for (auto& vertex : region.vertices) {
            const Real xr = vertex.x * std::cos(theta) - vertex.y * std::sin(theta);
            const Real yr = vertex.x * std::sin(theta) + vertex.y * std::cos(theta);
            vertex.x = centerX + xr;
            vertex.y = centerY + yr;
        }
        target.cache.clear();
    }

    void addNativeRegion(const std::string& layer, const std::string& material,
                         rcwa::PatternRegion pattern) {
        auto& target = layerByName(layer);
        Region region;
        region.shape = Region::Shape::Native;
        region.material = material;
        region.native = std::move(pattern);
        target.regions.push_back(std::move(region));
        target.cache.clear();
    }

    void setRegionEllipse(const std::string& layer, const std::string& material,
                          py::object center, Real angle, py::object radii,
                          int vertices = 96) {
        const auto c = pairFromObject(center, "Center");
        const auto r = pairFromObject(radii, "Radii");
        addNativeRegion(layer, material, rcwa::PatternRegion::ellipse(
            requireMaterial(material), {c.first, c.second}, angle, {r.first, r.second}, vertices));
    }

    void setRegionRegularPolygon(const std::string& layer,
                                 const std::string& material,
                                 py::object center,
                                 Real angle,
                                 int sides,
                                 Real radius) {
        const auto c = pairFromObject(center, "Center");
        addPolygonRegion(
            layer,
            material,
            rcwa::regularPolygonVertices(sides, radius));
        rotateLastRegionAbout(layer, c.first, c.second, angle);
    }

    void setRegionCross(const std::string& layer, const std::string& material,
                        py::object center, Real angle, Real armLength, Real armWidth) {
        const auto c = pairFromObject(center, "Center");
        addNativeRegion(layer, material, rcwa::PatternRegion::cross(
            requireMaterial(material), {c.first, c.second}, angle,
            {armLength / Real{2}, armLength / Real{2}},
            {armWidth / Real{2}, armWidth / Real{2}}));
    }

    void setRegionRing(const std::string& layer, const std::string& material,
                       const std::string& holeMaterial, py::object center,
                       Real outerRadius, Real innerRadius) {
        const auto c = pairFromObject(center, "Center");
        const auto& hole = requireMaterial(holeMaterial);
        auto ring = rcwa::PatternRegion::ring(
            requireMaterial(material), {c.first, c.second}, outerRadius, innerRadius);
        auto disk = rcwa::PatternRegion::circle(hole, {c.first, c.second}, innerRadius);
        addNativeRegion(layer, material, std::move(ring));
        if (innerRadius > Real{0}) {
            addNativeRegion(layer, holeMaterial, std::move(disk));
        }
    }

    void setRegionRoundedRectangle(const std::string& layer, const std::string& material,
                                   py::object center, Real angle, py::object halfwidths,
                                   Real cornerRadius, int verticesPerCorner = 16) {
        const auto c = pairFromObject(center, "Center");
        const auto hw = pairFromObject(halfwidths, "Halfwidths");
        addNativeRegion(layer, material, rcwa::PatternRegion::roundedRectangle(
            requireMaterial(material), {c.first, c.second}, angle,
            {hw.first, hw.second}, cornerRadius, verticesPerCorner));
    }

    void setRegionCapsule(const std::string& layer, const std::string& material,
                          py::object center, Real angle, Real length, Real radius,
                          int verticesPerCap = 32) {
        const auto c = pairFromObject(center, "Center");
        addNativeRegion(layer, material, rcwa::PatternRegion::capsule(
            requireMaterial(material), {c.first, c.second}, angle, length, radius, verticesPerCap));
    }

    void setRegionTrapezoid(const std::string& layer, const std::string& material,
                           py::object center, Real angle, Real bottomWidth,
                           Real topWidth, Real height) {
        rcwa::requirePositive(bottomWidth, "trapezoid bottom width");
        rcwa::requirePositive(topWidth, "trapezoid top width");
        rcwa::requirePositive(height, "trapezoid height");
        const auto c = pairFromObject(center, "Center");
        const Real b = bottomWidth / Real{2}, t = topWidth / Real{2}, h = height / Real{2};
        addNativeRegion(layer, material, rcwa::PatternRegion::trapezoid(
            requireMaterial(material), {c.first, c.second}, angle,
            {{-b, -h}, {b, -h}, {t, h}, {-t, h}}));
    }

    void setExcitationPlanewave(py::object angles,
                                Complex sAmplitude,
                                Complex pAmplitude,
                                py::object order, bool fromBottom) {
        const auto indices = py::isinstance<py::int_>(order)
            ? std::array<int,2>{order.cast<int>(),0} : order.cast<std::array<int,2>>();
        const auto basis = harmonicBasis();
        if (std::none_of(basis.orders.begin(),basis.orders.end(),[&](auto h) {
                return h.m==indices[0] && h.n==indices[1]; }))
            throw std::invalid_argument("incident order is not in the retained harmonic basis");
        const auto pair = pairFromObject(angles, "Angles");
        rcwa::requireFinite(pair.first,"incident theta");
        rcwa::requireFinite(pair.second,"incident phi");
        if (!rcwa::isFinite(sAmplitude) || !rcwa::isFinite(pAmplitude)) {
            throw std::invalid_argument("planewave amplitudes must be finite");
        }
        mExcitation = {sAmplitude,pAmplitude,fromBottom,{indices[0],indices[1]}};
        mThetaDeg = pair.first;
        mPhiDeg = pair.second;
        if (isCircularAmplitudePair(sAmplitude, pAmplitude, {0.0, 1.0})) {
            mPolarization = Polarization::LCP;
        } else if (isCircularAmplitudePair(sAmplitude, pAmplitude, {0.0, -1.0})) {
            mPolarization = Polarization::RCP;
        } else if (std::abs(sAmplitude) > 0.0 && std::abs(pAmplitude) > 0.0) {
            mPolarization = Polarization::Both;
        } else if (std::abs(pAmplitude) > 0.0) {
            mPolarization = Polarization::TM;
        } else {
            mPolarization = Polarization::TE;
        }
    }

    void setWavelength(Real wavelengthUm) {
        if (!(wavelengthUm > 0.0)) {
            throw std::invalid_argument("wavelength must be positive");
        }
        mWavelengthUm = wavelengthUm;
    }

    rcwa::ResonanceProblem prepareResonance(py::object wavelength, py::dict models,
                                           py::object subdivisions) const {
        const Real referenceWavelength=optionalReal(wavelength,mWavelengthUm);
        rcwa::requirePositive(referenceWavelength,"reference wavelength");
        models=py::dict(models.attr("copy")());
        auto snapshot=std::make_shared<Simulation>(*this);
        std::set<std::string> used{mSuperstrateName,mSubstrateName};
        std::vector<Real> thickness;
        for (const auto& layer:mLayers) {
            if (layer.conductorBoundary)
                throw std::invalid_argument("open resonance bands require finite constitutive materials, not ideal conductor layers");
            if (layer.thicknessUm<=0)
                throw std::invalid_argument("open resonance layers must have positive thickness");
            thickness.push_back(layer.thicknessUm);
            used.insert(layer.background);
            for (const auto& region:layer.regions) used.insert(region.material);
        }
        for (const auto& item:models) {
            const auto name=py::cast<std::string>(item.first);
            if (!used.contains(name)) throw std::invalid_argument("unused resonance material override: "+name);
            if (!PyCallable_Check(item.second.ptr()))
                throw std::invalid_argument("MaterialModels values must be complex k0 callbacks");
        }
        for (const auto& name:used)
            if (requireMaterial(name).isDispersive() && !models.contains(py::str(name)))
                throw std::invalid_argument("complex-frequency MaterialModels callback required for dispersive material: "+name);
        struct Evaluation {
            std::mutex mutex;
            std::optional<Complex> frequency;
            std::vector<rcwa::TensorFourierMatrices> layers;
        };
        auto cache=std::make_shared<Evaluation>();
        const auto lockEvaluation=[cache] {
            std::unique_lock<std::mutex> lock(cache->mutex,std::defer_lock);
            // Do not hold the GIL while waiting for another evaluation that
            // may itself be inside a Python material callback.
            { py::gil_scoped_release release; lock.lock(); }
            return lock;
        };
        // One material/geometry evaluation per complex frequency, shared by
        // all layer callbacks. The snapshot is independent of later edits.
        auto callbacks=sharePython(std::move(models));
        const auto evaluate=[snapshot,callbacks,cache,referenceWavelength](Complex k) {
            py::gil_scoped_acquire acquire;
            if (cache->frequency && (callbacks->empty() || *cache->frequency==k)) return;
            cache->frequency.reset();
            for (const auto& item:*callbacks) {
                auto value=py::reinterpret_borrow<py::function>(item.second)(k);
                py::object epsilon=value,mu=py::none();
                if (py::isinstance<py::tuple>(value)) {
                    const auto pair=value.cast<py::tuple>();
                    if (pair.size()!=2) throw std::invalid_argument("material model returns epsilon or (epsilon,mu)");
                    epsilon=py::reinterpret_borrow<py::object>(pair[0]);
                    mu=py::reinterpret_borrow<py::object>(pair[1]);
                }
                snapshot->setMaterial(py::cast<std::string>(item.first),epsilon,mu);
            }
            cache->layers.clear();
            const rcwa::ComputationScope scope(snapshot->mComputation);
            for (const auto& layer:snapshot->mLayers)
                cache->layers.push_back(snapshot->layerFourierMatrices(layer,referenceWavelength));
            cache->frequency=k;
        };
        std::vector<rcwa::ResonanceProblem::Layer> layers;
        for (std::size_t i=0;i<thickness.size();++i)
            layers.emplace_back([evaluate,lockEvaluation,cache,i](Complex k) {
                py::gil_scoped_acquire acquire;
                const auto lock=lockEvaluation();
                evaluate(k);
                return cache->layers[i];
            });
        const auto port=[snapshot,evaluate,lockEvaluation,referenceWavelength](const std::string& name) {
            std::array<rcwa::ComplexFunction,2> result;
            for (int component=0;component<2;++component)
                result[component]=[snapshot,evaluate,lockEvaluation,referenceWavelength,name,component](Complex k) {
                    py::gil_scoped_acquire acquire;
                    const auto lock=lockEvaluation();
                    evaluate(k);
                    const auto tensors=snapshot->requireMaterial(name).tensors(referenceWavelength);
                    Complex value;
                    if (!rcwa::tensorIsScalar(component==0?tensors.first:tensors.second,&value))
                        throw std::invalid_argument("resonance exterior materials must be isotropic");
                    return value;
                };
            return result;
        };
        std::vector<int> steps;
        if (py::isinstance<py::int_>(subdivisions)) steps.assign(thickness.size(),subdivisions.cast<int>());
        else steps=subdivisions.cast<std::vector<int>>();
        return rcwa::ResonanceProblem(std::move(layers),thickness,harmonicBasis().orders,
            {mPeriodXUm,mPeriodYUm},rcwa::twoPi/referenceWavelength,
            port(mSuperstrateName),port(mSubstrateName),{},steps);
    }

    rcwa::ModeSolution blochModes(std::array<Complex,2> bloch,py::object wavelength,int branch) const {
        const Real w=optionalReal(wavelength,mWavelengthUm);
        auto solver=makeSolverImpl(w,mPolarization,false,true);
        return solver.blochModes({mPeriodXUm,mPeriodYUm},bloch[0],bloch[1],branch);
    }
    py::dict trackBands(py::object wavelengths,const std::vector<std::array<Complex,2>>& blochs,
                        int branch,bool track,bool unwrap,Real degeneracyTolerance,Real minimumOverlap,const std::string& axis) const {
        const auto ws=realVectorFromObject(wavelengths,"Wavelengths",true);
        if(ws.empty()||blochs.empty()) throw std::invalid_argument("band scan requires wavelengths and Bloch vectors");
        if(axis!="Wavelength"&&axis!="BlochVector") throw std::invalid_argument("TrackingAxis must be Wavelength or BlochVector");
        if(track && axis=="Wavelength") for(std::size_t i=1;i<ws.size();++i)
            if(ws[i]==ws[i-1] || (i>1 && (ws[i]-ws[i-1])*(ws[1]-ws[0])<=0))
                throw std::invalid_argument("tracked wavelength scans must be strictly monotonic");
        rcwa::BandTrackingOptions options{track,unwrap,degeneracyTolerance,minimumOverlap};
        const auto count=4*harmonicBasis().size();
        py::array_t<Complex> values({py::ssize_t(ws.size()),py::ssize_t(blochs.size()),py::ssize_t(count)});
        py::array_t<Real> overlap({py::ssize_t(ws.size()),py::ssize_t(blochs.size()),py::ssize_t(count)});
        py::array_t<Real> residual({py::ssize_t(ws.size()),py::ssize_t(blochs.size()),py::ssize_t(count)});
        py::array_t<bool> resolved({py::ssize_t(ws.size()),py::ssize_t(blochs.size()),py::ssize_t(count)});
        auto v=values.mutable_unchecked<3>();auto o=overlap.mutable_unchecked<3>();auto r=residual.mutable_unchecked<3>();auto q=resolved.mutable_unchecked<3>();
        py::array_t<long long> indices({py::ssize_t(ws.size()),py::ssize_t(blochs.size()),py::ssize_t(count)});
        py::array_t<int> clusters({py::ssize_t(ws.size()),py::ssize_t(blochs.size()),py::ssize_t(count)});
        py::array_t<int> sizes({py::ssize_t(ws.size()),py::ssize_t(blochs.size()),py::ssize_t(count)});
        auto ix=indices.mutable_unchecked<3>();auto cl=clusters.mutable_unchecked<3>();auto sz=sizes.mutable_unchecked<3>();
        const bool alongW=axis=="Wavelength";
        for(std::size_t line=0;line<(alongW?blochs.size():ws.size());++line) {
            std::optional<rcwa::BandFrame> previous;
            for(std::size_t point=0;point<(alongW?ws.size():blochs.size());++point) {
                const auto w=alongW?point:line,k=alongW?line:point;
                auto solver=makeSolverImpl(ws[w],mPolarization,false,true);
                auto mode=solver.blochModes({mPeriodXUm,mPeriodYUm},blochs[k][0],blochs[k][1],branch,false);
                auto frame=rcwa::trackBandFrame(mode,options,previous?&*previous:nullptr);
                for(std::size_t c=0;c<count;++c) {
                    v(w,k,c)=frame.kz[c]*ws[w]/rcwa::twoPi;o(w,k,c)=frame.overlaps[c];r(w,k,c)=frame.residuals[c];q(w,k,c)=frame.resolved[c];
                    ix(w,k,c)=frame.modeIndices[c];cl(w,k,c)=frame.clusterIds[c];sz(w,k,c)=static_cast<int>(frame.clusterSizes[c]);
                }
                previous=std::move(frame);
            }
        }
        py::dict out;out["effective_indices"]=values;out["overlaps"]=overlap;out["residuals"]=residual;out["resolved"]=resolved;
        out["mode_indices"]=indices;out["cluster_ids"]=clusters;out["cluster_sizes"]=sizes;
        out["wavelengths_um"]=ws;out["bloch_vectors"]=blochs;out["tracking"]=track;out["unwrap"]=track&&unwrap;out["branch"]=branch;out["tracking_axis"]=axis;
        out["ordering"]=track?"subspace continuation; labels are local to each scan line":"independent real/imaginary sorting";
        return out;
    }
    rcwa::ModeSolution layerEigenmodes(const std::string& layer,std::array<Complex,2> bloch,py::object wavelength) const {
        const Real w=optionalReal(wavelength,mWavelengthUm);
        std::size_t index=0;
        while(index<mLayers.size() && mLayers[index].name!=layer) ++index;
        if(index==mLayers.size()) throw std::invalid_argument("unknown layer");
        auto solver=makeSolverImpl(w,mPolarization,false,true);
        return solver.layerEigenmodes(index,{mPeriodXUm,mPeriodYUm},bloch[0],bloch[1]);
    }
    void setHarmonicRanges(std::array<int,2> x, std::array<int,2> y) {
        const rcwa::HarmonicRanges ranges{x[0],x[1],y[0],y[1]};
        (void)rcwa::makeHarmonicBasisRanges(ranges);
        mHarmonicRanges=ranges;
        clearCachedLayers();
    }
    void setHarmonicOrders(int orderX, int orderY, const std::string& truncation = "Parallelogramic") {
        if (orderX < 0 || orderY < 0) {
            throw std::invalid_argument("harmonic orders must be non-negative");
        }
        if (truncation != "Parallelogramic" && truncation != "Circular")
            throw std::invalid_argument("Truncation must be Parallelogramic or Circular");
        mHarmonicRanges.reset();
        mOrderX = orderX;
        mOrderY = orderY;
        mTruncation = truncation == "Circular" ? LatticeTruncation::Circular : LatticeTruncation::Parallelogramic;
        clearCachedLayers();
    }

    void setGeometrySampling(int samplesX, int samplesY) {
        if (samplesX < 0 || samplesY < 0 || (samplesX == 0) != (samplesY == 0)) {
            throw std::invalid_argument(
                "Geometry sampling must use two positive counts, or (0, 0) for automatic sampling");
        }
        if (samplesX > 0 && samplesY > 0 &&
            (samplesX < 3 || samplesY < 3)) {
            throw std::invalid_argument("Geometry sampling counts must be at least 3");
        }
        mGeometrySamplesX = samplesX;
        mGeometrySamplesY = samplesY;
        clearCachedLayers();
    }

    void setFourierConvergenceOptions(
        bool polarizationDecomposition,
        std::string polarizationBasis,
        bool subpixelSmoothing,
        bool lanczosSmoothing,
        int lanczosPower,
        Real lanczosWidth,
        int resolution,
        bool analyticCircularGeometry,
        std::string liOrder,
        std::optional<std::vector<int>> liOrders) {
        rcwa::FourierConvergenceOptions options;
        options.polarizationDecomposition = polarizationDecomposition;
        using Basis = rcwa::PolarizationBasis;
        options.polarizationBasis = parseChoice<Basis>(polarizationBasis,
            {{"VectorField", Basis::VectorField}, {"Normal", Basis::Normal}, {"Jones", Basis::Jones}},
            "PolarizationBasis must be 'VectorField', 'Normal', or 'Jones'");
        options.subpixelSmoothing = subpixelSmoothing;
        options.lanczosSmoothing = lanczosSmoothing;
        options.lanczosPower = lanczosPower;
        options.lanczosWidth = lanczosWidth;
        options.resolution = resolution;
        options.analyticCircularGeometry = analyticCircularGeometry;
        using Order = rcwa::LiOrder;
        options.liOrder = parseChoice<Order>(liOrder,
            {{"YThenX", Order::YThenX}, {"XThenY", Order::XThenY}, {"Auto", Order::Auto}},
            "LiOrder must be 'YThenX', 'XThenY' or 'Auto'");
        if (liOrders) {
            if (liOrders->size() != 12)
                throw std::invalid_argument("LiOrders must contain exactly 12 integers in {-1, 0, 1}, in V10 operator order");
            options.liOperatorOrders.emplace();
            for (std::size_t i = 0; i < liOrders->size(); ++i) {
                const int value = (*liOrders)[i];
                if (value < -1 || value > 1)
                    throw std::invalid_argument("LiOrders entries must be -1 (XThenY), 0 (Auto), or 1 (YThenX)");
                (*options.liOperatorOrders)[i] = value == 0 ? rcwa::LiOrder::Auto :
                    value == 1 ? rcwa::LiOrder::YThenX : rcwa::LiOrder::XThenY;
            }
        }
        rcwa::validateFourierConvergenceOptions(options);
        mFourierOptions = options;
        clearCachedLayers();
    }

    py::array getHarmonicBasis() const {
        return harmonicBasisArray(harmonicBasis());
    }

    py::dict getWavevectorMatrices(py::object wavelength, py::object theta, py::object phi) const {
        const Real wavelengthUm = optionalReal(wavelength, mWavelengthUm);
        const Real thetaDeg = optionalReal(theta, mThetaDeg);
        const Real phiDeg = optionalReal(phi, mPhiDeg);
        const auto basis = harmonicBasis();
        const auto [Kx, Ky] = wavevectorOperators(wavelengthUm, thetaDeg, phiDeg, basis);

        py::dict out;
        out[py::str("wavelength_um")] = wavelengthUm;
        out[py::str("theta_deg")] = thetaDeg;
        out[py::str("phi_deg")] = phiDeg;
        out[py::str("period_x_um")] = mPeriodXUm;
        out[py::str("period_y_um")] = mPeriodYUm;
        out[py::str("harmonics")] = static_cast<int>(basis.size());
        out[py::str("orders")] = harmonicBasisArray(basis);
        out[py::str("Kx")] = matrixToArray(Kx.toDense());
        out[py::str("Ky")] = matrixToArray(Ky.toDense());
        out[py::str("kx_diag")] = complexVectorToArray(Kx.values());
        out[py::str("ky_diag")] = complexVectorToArray(Ky.values());
        return out;
    }

    py::dict getLayerFourierMatrices(const std::string& layer, py::object wavelength) const {
        const Real wavelengthUm = optionalReal(wavelength, mWavelengthUm);
        const auto basis = harmonicBasis();
        auto tensors = layerFourierMatrices(layerByName(layer), wavelengthUm);
        rcwa::annotateTensorFourierMetadata(tensors, basis.size());

        py::dict out;
        out[py::str("layer")] = layer;
        out[py::str("wavelength_um")] = wavelengthUm;
        out[py::str("harmonics")] = static_cast<int>(basis.size());
        out[py::str("orders")] = harmonicBasisArray(basis);
        out[py::str("eps")] = tensorMatrixBlocksToDict(tensors.eps);
        out[py::str("mu")] = tensorMatrixBlocksToDict(tensors.mu);
        out[py::str("li_eps_q")] = tensorMatrixBlocksToDict(tensors.liEpsQ);
        out[py::str("li_mu_q")] = tensorMatrixBlocksToDict(tensors.liMuQ);
        out[py::str("li_eps_q_zz_inverse")] = matrixToArray(tensors.liEpsQZzInverse);
        out[py::str("li_mu_q_zz_inverse")] = matrixToArray(tensors.liMuQZzInverse);
        out[py::str("metadata")] = tensorMetadataDict(tensors.metadata);
        out["field_grid"]=py::none();
        if (const auto& grid=tensors.fieldGrid) {
            py::dict geometry;
            geometry["x"]=grid->x; geometry["y"]=grid->y;
            geometry["origin"]=py::make_tuple(grid->originFraction.x,grid->originFraction.y);
            geometry["midpoint_quadrature"]=grid->midpointQuadrature;
            for (const auto& [name,values] : {std::pair{"epsilon",&grid->epsilon},std::pair{"mu",&grid->mu}}) {
                py::array_t<Complex> a({static_cast<py::ssize_t>(values->size()),py::ssize_t{3},py::ssize_t{3}});
                for (std::size_t i=0;i<values->size();++i)
                    std::copy((*values)[i].v.begin(),(*values)[i].v.end(),a.mutable_data()+9*i);
                geometry[name]=std::move(a);
            }
            out["field_grid"]=std::move(geometry);
        }
        return out;
    }

    py::dict getLayerModes(const std::string& layer,
                           py::object wavelength,
                           py::object theta,
                           py::object phi) const {
        const Real wavelengthUm = optionalReal(wavelength, mWavelengthUm);
        const Real thetaDeg = optionalReal(theta, mThetaDeg);
        const Real phiDeg = optionalReal(phi, mPhiDeg);
        const auto basis = harmonicBasis();
        const auto [Kx, Ky] = wavevectorOperators(wavelengthUm, thetaDeg, phiDeg, basis);
        const Layer& target = layerByName(layer);
        rcwa::LayerModes modes = layerModes(target, wavelengthUm, Kx, Ky, basis);

        py::dict out;
        out[py::str("layer")] = layer;
        out[py::str("wavelength_um")] = wavelengthUm;
        out[py::str("theta_deg")] = thetaDeg;
        out[py::str("phi_deg")] = phiDeg;
        out[py::str("harmonics")] = static_cast<int>(basis.size());
        out[py::str("kind")] = layerModeKindName(modes.kind);
        out[py::str("uses_analytic_scalar_basis")] =
            modes.usesAnalyticScalarBasis;
        out[py::str("used_y_mirror_symmetry_split")] =
            modes.usedYMirrorSymmetrySplit;
        out[py::str("W")] = matrixToArray(rcwa::materializeModeMatrix(modes));
        out[py::str("gamma")] = complexVectorToArray(modes.gamma);
        out[py::str("phase")] = complexVectorToArray(modes.phase);
        if (modes.conductor) {
            out[py::str("port_basis")] = "HomogeneousReference";
            std::vector<Complex> apertureGamma;
            for (const auto& mode : modes.conductor->modes) { apertureGamma.push_back(mode.gamma); }
            out[py::str("aperture_gamma")] = complexVectorToArray(apertureGamma);
            out[py::str("S11")] = matrixToArray(modes.scattering->S11);
            out[py::str("S12")] = matrixToArray(modes.scattering->S12);
            out[py::str("S21")] = matrixToArray(modes.scattering->S21);
            out[py::str("S22")] = matrixToArray(modes.scattering->S22);
        }
        return out;
    }

    py::dict findAbsorptivityPeak(
        py::object wavelengthBracket,
        const std::string& polarization,
        py::object theta,
        py::object phi,
        int gridPoints,
        int refinements,
        int workers) const {
        const auto bracket = pairFromObject(wavelengthBracket, "WavelengthBracket");
        const Polarization pol = parsePolarization(polarization);
        const Real thetaDeg = optionalReal(theta, mThetaDeg);
        const Real phiDeg = optionalReal(phi, mPhiDeg);
        auto solver = makeSolver(Real{0.5} * (bracket.first + bracket.second), pol);
        solver.setIncidence(thetaDeg, phiDeg);
        SpectrumResult result;
        {
            py::gil_scoped_release release;
            result = solver.findAbsorptivityPeak(
                bracket.first,
                bracket.second,
                pol,
                gridPoints,
                refinements,
                workers);
        }
        py::dict out;
        out[py::str("wavelength_um")] = result.wavelengthUm;
        out[py::str("polarization")] = rcwa::toString(pol);
        out[py::str("theta_deg")] = result.thetaDeg;
        out[py::str("phi_deg")] = result.phiDeg;
        out[py::str("harmonics")] = result.N;
        out[py::str("R")] = result.rTotal;
        out[py::str("T")] = result.tTotal;
        out[py::str("A")] = Real{1.0} - result.rTotal - result.tTotal;
        out[py::str("conservation")] = result.conservation;
        return out;
    }

    py::list precomputeLayerCache(py::object layerName, py::object wavelength) const {
        const Real wavelengthUm = optionalReal(wavelength, mWavelengthUm);
        if (layerName.is_none()) {
            for (const auto& layer : mLayers) {
                warmLayerCache(layer, wavelengthUm);
            }
            return layerCacheInfoList(py::none());
        }
        const std::string name = layerName.cast<std::string>();
        warmLayerCache(layerByName(name), wavelengthUm);
        return layerCacheInfoList(layerName);
    }

    py::list getLayerCacheInfo(py::object layerName) const {
        return layerCacheInfoList(layerName);
    }

    py::dict getIncidentSpectrum(py::object wavelengths, int workers) const {
        const auto values=vectorFromArray(wavelengths);
        const int workerCount=normalizedWorkerCount(workers,values.size());
        std::vector<SpectrumResult> results(values.size());
        if (!values.empty()) {
            auto configured=makeBatchSolver(values.front(),mPolarization);
            py::gil_scoped_release release;
            rcwa::runIndexedJobs(values.size(),workerCount,[&](std::size_t i) {
                auto solver=configured;
                solver.setWavelength(values[i]);
                results[i]=solver.solveIncidentSpectrum(mExcitation);
            });
        }
        return incidentSpectrumDict(results,mExcitation);
    }

    py::array getSpectrum(py::object wavelengths, py::object polarizations, int workers) const {
        const auto wavelengthValues = vectorFromArray(wavelengths);
        const auto pols = polarizationsFromObject(polarizations, mPolarization);
        if (wavelengthValues.empty() || pols.empty()) {
            return spectrumArray(std::vector<rcwa::SpectrumTotalsResult>{}, pols);
        }
        const int workerCount = normalizedWorkerCount(workers, wavelengthValues.size());
        std::vector<rcwa::SpectrumTotalsResult> results;

        {
            py::gil_scoped_release release;
            auto solver = makeBatchSolver(wavelengthValues.front(), mPolarization);
            results = solver.solveSpectrumBatchTotalsOnly(
                wavelengthValues,
                pols,
                workerCount);
        }

        return spectrumArray(results, pols);
    }

    py::array getSpectrumWithPerfectBoundary(
        Real wavelengthUm,
        rcwa::PerfectBoundary boundary,
        py::object theta,
        py::object phi) const {
        const Real thetaDeg = theta.is_none() ? mThetaDeg : theta.cast<Real>();
        const Real phiDeg = phi.is_none() ? mPhiDeg : phi.cast<Real>();
        auto solver = makeSolver(wavelengthUm, mPolarization);
        solver.setIncidence(thetaDeg, phiDeg);
        SpectrumResult result;
        {
            py::gil_scoped_release release;
            result = solver.solveSpectrumWithPerfectBoundary(boundary);
        }
        return spectrumArray(
            std::vector<SpectrumResult>{std::move(result)},
            std::vector<Polarization>{mPolarization});
    }

    py::array getDiffractionOrders(py::object wavelengths,
                                   py::object polarizations,
                                   int workers) const {
        const auto wavelengthValues = vectorFromArray(wavelengths);
        const auto pols = polarizationsFromObject(polarizations, mPolarization);
        if (wavelengthValues.empty() || pols.empty()) {
            return diffractionOrdersArray({}, pols, {});
        }
        const int workerCount = normalizedWorkerCount(workers, wavelengthValues.size());
        std::vector<SpectrumResult> results;

        {
            py::gil_scoped_release release;
            auto solver = makeBatchSolver(wavelengthValues.front(), mPolarization);
            results = solver.solveSpectrumBatchOnly(
                wavelengthValues,
                pols,
                workerCount);
        }

        return diffractionOrdersArray(results, pols, harmonicBasis().orders);
    }

    py::array getDiffractionOrdersWithPerfectBoundary(
        Real wavelengthUm,
        rcwa::PerfectBoundary boundary,
        py::object theta,
        py::object phi) const {
        const Real thetaDeg = theta.is_none() ? mThetaDeg : theta.cast<Real>();
        const Real phiDeg = phi.is_none() ? mPhiDeg : phi.cast<Real>();
        auto solver = makeSolver(wavelengthUm, mPolarization);
        solver.setIncidence(thetaDeg, phiDeg);
        SpectrumResult result;
        {
            py::gil_scoped_release release;
            result = solver.solveSpectrumWithPerfectBoundary(boundary);
        }
        return diffractionOrdersArray(
            std::vector<SpectrumResult>{std::move(result)},
            std::vector<Polarization>{mPolarization},
            harmonicBasis().orders);
    }

    py::array getSpectrumForAngles(py::object wavelengths,
                                   py::object angles,
                                   py::object polarizations,
                                   Real phiDeg,
                                   int workers) const {
        const auto wavelengthValues = vectorFromArray(wavelengths);
        const auto thetaValues = vectorFromArray(angles);
        const auto pols = polarizationsFromObject(polarizations, mPolarization);
        if (wavelengthValues.empty() || thetaValues.empty() || pols.empty()) {
            return spectrumArray(std::vector<rcwa::SpectrumTotalsResult>{}, pols);
        }
        const std::size_t jobCount = checkedProduct(
            wavelengthValues.size(),
            thetaValues.size(),
            "angle spectrum job");
        const int workerCount = normalizedWorkerCount(workers, jobCount);
        std::vector<rcwa::SpectrumTotalsResult> results;

        {
            py::gil_scoped_release release;
            const Real referenceWavelength = wavelengthValues.front();
            auto solver = makeBatchSolver(referenceWavelength, mPolarization);
            results = solver.solveSpectrumBatchTotalsForAngles(
                thetaValues,
                phiDeg,
                wavelengthValues,
                pols,
                workerCount);
        }

        return spectrumArray(results, pols);
    }

    py::tuple getSpectrumAndDirectionalThermalChannelsForAngles(
        py::object wavelengths,
        py::object angles,
        py::object polarizations,
        Real phiDeg,
        int workers) const {
        const auto wavelengthValues = vectorFromArray(wavelengths);
        const auto thetaValues = vectorFromArray(angles);
        const auto pols = polarizationsFromObject(polarizations, mPolarization);
        const auto channels = thermalChannelPolarizations(polarizations);
        if (wavelengthValues.empty() || thetaValues.empty() || pols.empty()) {
            return py::make_tuple(
                spectrumArray(std::vector<rcwa::SpectrumTotalsResult>{}, pols),
                directionalThermalChannelArray({}, channels));
        }
        const std::size_t jobCount = checkedProduct(
            wavelengthValues.size(),
            thetaValues.size(),
            "combined angle spectrum/thermal job");
        const int workerCount = normalizedWorkerCount(workers, jobCount);
        rcwa::SpectrumThermalBatchResult results;
        {
            py::gil_scoped_release release;
            auto solver = makeBatchSolver(wavelengthValues.front(), mPolarization);
            results = solver.solveSpectrumThermalBatchForAngles(
                thetaValues,
                phiDeg,
                wavelengthValues,
                pols,
                workerCount);
        }
        return py::make_tuple(
            spectrumArray(results.spectra, pols),
            directionalThermalChannelArray(results.thermalChannels, channels));
    }

    py::array getDiffractionOrdersForAngles(py::object wavelengths,
                                            py::object angles,
                                            py::object polarizations,
                                            Real phiDeg,
                                            int workers) const {
        const auto wavelengthValues = vectorFromArray(wavelengths);
        const auto thetaValues = vectorFromArray(angles);
        const auto pols = polarizationsFromObject(polarizations, mPolarization);
        if (wavelengthValues.empty() || thetaValues.empty() || pols.empty()) {
            return diffractionOrdersArray({}, pols, {});
        }
        const std::size_t jobCount = checkedProduct(
            wavelengthValues.size(),
            thetaValues.size(),
            "angle diffraction-order job");
        const int workerCount = normalizedWorkerCount(workers, jobCount);
        std::vector<SpectrumResult> results;

        {
            py::gil_scoped_release release;
            auto solver = makeBatchSolver(wavelengthValues.front(), mPolarization);
            results = solver.solveSpectrumBatchForAngles(
                thetaValues,
                phiDeg,
                wavelengthValues,
                pols,
                workerCount);
        }

        return diffractionOrdersArray(results, pols, harmonicBasis().orders);
    }

    py::array getSpectrumForAnglePolarizationPairs(py::object wavelengths,
                                                   py::object angles,
                                                   py::object polarizations,
                                                   Real phiDeg,
                                                   int workers) const {
        const auto wavelengthValues = vectorFromArray(wavelengths);
        const auto thetaValues = vectorFromArray(angles);
        const auto pols = polarizationsFromObject(polarizations, mPolarization);
        if (wavelengthValues.empty() || thetaValues.empty() || pols.empty()) {
            return spectrumArray(std::vector<rcwa::SpectrumTotalsResult>{}, pols);
        }
        auto [requests, requestPolarizations] =
            anglePolarizationRequests(thetaValues, pols, "spectrumForPairs");

        const std::size_t jobCount = checkedProduct(
            wavelengthValues.size(),
            thetaValues.size(),
            "angle/polarization spectrum job");
        const int workerCount = normalizedWorkerCount(workers, jobCount);
        std::vector<rcwa::SpectrumTotalsResult> results;

        {
            py::gil_scoped_release release;
            auto solver = makeBatchSolver(wavelengthValues.front(), mPolarization);
            results = solver.solveSpectrumBatchTotalsForAnglePolarizations(
                requests,
                phiDeg,
                wavelengthValues,
                workerCount);
        }

        return spectrumTotalsArrayForAnglePolarizations(
            results,
            requestPolarizations,
            wavelengthValues.size());
    }

    py::array getDiffractionOrdersForAnglePolarizationPairs(py::object wavelengths,
                                                            py::object angles,
                                                            py::object polarizations,
                                                            Real phiDeg,
                                                            int workers) const {
        const auto wavelengthValues = vectorFromArray(wavelengths);
        const auto thetaValues = vectorFromArray(angles);
        const auto pols = polarizationsFromObject(polarizations, mPolarization);
        if (wavelengthValues.empty() || thetaValues.empty() || pols.empty()) {
            return diffractionOrdersArray({}, pols, {});
        }
        auto [requests, requestPolarizations] = anglePolarizationRequests(
            thetaValues,
            pols,
            "diffractionOrdersForPairs");

        const std::size_t jobCount = checkedProduct(
            wavelengthValues.size(),
            thetaValues.size(),
            "angle/polarization diffraction-order job");
        const int workerCount = normalizedWorkerCount(workers, jobCount);
        std::vector<SpectrumResult> results;

        {
            py::gil_scoped_release release;
            auto solver = makeBatchSolver(wavelengthValues.front(), mPolarization);
            results = solver.solveSpectrumBatchForAnglePolarizations(
                requests,
                phiDeg,
                wavelengthValues,
                workerCount);
        }

        return diffractionOrdersArrayForAnglePolarizations(
            results,
            requestPolarizations,
            wavelengthValues.size(),
            harmonicBasis().orders);
    }

    py::array getS(Real wavelengthUm, py::object theta, py::object phi) const {
        const Real thetaDeg = theta.is_none() ? mThetaDeg : theta.cast<Real>();
        const Real phiDeg = phi.is_none() ? mPhiDeg : phi.cast<Real>();
        auto solver = makeSolver(wavelengthUm, mPolarization);
        solver.setIncidence(thetaDeg, phiDeg);
        SParameterResult result;
        {
            py::gil_scoped_release release;
            result = solver.solveSParameters();
        }
        return sparameterArray(result);
    }

    py::array getSParametersWithPerfectBoundary(
        Real wavelengthUm,
        rcwa::PerfectBoundary boundary,
        py::object theta,
        py::object phi) const {
        const Real thetaDeg = theta.is_none() ? mThetaDeg : theta.cast<Real>();
        const Real phiDeg = phi.is_none() ? mPhiDeg : phi.cast<Real>();
        auto solver = makeSolver(wavelengthUm, mPolarization);
        solver.setIncidence(thetaDeg, phiDeg);
        SParameterResult result;
        {
            py::gil_scoped_release release;
            result = solver.solveSParametersWithPerfectBoundary(boundary);
        }
        return sparameterArray(result);
    }

    py::array getSParametersAnalyticContinuation(
        Real wavelengthUm,
        py::object blochWavevector) const {
        const auto [blochKxReduced, blochKyReduced] =
            blochWavevector.cast<std::pair<Complex, Complex>>();
        auto solver = makeSolver(wavelengthUm, mPolarization);
        SParameterResult result;
        {
            py::gil_scoped_release release;
            result = solver.solveSParametersAnalyticContinuation(
                blochKxReduced,
                blochKyReduced,
                rcwa::Vec2{mPeriodXUm, mPeriodYUm});
        }
        return sparameterArray(result);
    }

    py::array getZeroOrderAmplitudes(py::object wavelengths,
                                     py::object theta,
                                     py::object phi,
                                     int workers) const {
        const auto wavelengthValues = vectorFromArray(wavelengths);
        if (wavelengthValues.empty()) {
            return zeroOrderAmplitudeArray({});
        }
        const Real thetaDeg = theta.is_none() ? mThetaDeg : theta.cast<Real>();
        const Real phiDeg = phi.is_none() ? mPhiDeg : phi.cast<Real>();
        const int workerCount = normalizedWorkerCount(workers, wavelengthValues.size());
        std::vector<ZeroOrderAmplitudeResult> results;
        {
            py::gil_scoped_release release;
            auto solver = makeBatchSolver(wavelengthValues.front(), mPolarization);
            solver.setIncidence(thetaDeg, phiDeg);
            results = solver.solveZeroOrderAmplitudesBatchOnly(
                wavelengthValues,
                workerCount);
        }
        return zeroOrderAmplitudeArray(results);
    }

    py::array getDirectionalThermalChannels(py::object wavelengths,
                                            py::object theta,
                                            py::object phi,
                                            int workers,
                                            py::object polarizations) const {
        const auto channels = thermalChannelPolarizations(polarizations);
        const auto wavelengthValues = vectorFromArray(wavelengths);
        if (wavelengthValues.empty()) {
            return directionalThermalChannelArray({}, channels);
        }
        const Real thetaDeg = theta.is_none() ? mThetaDeg : theta.cast<Real>();
        const Real phiDeg = phi.is_none() ? mPhiDeg : phi.cast<Real>();
        const int workerCount = normalizedWorkerCount(workers, wavelengthValues.size());
        std::vector<DirectionalThermalChannelResult> results;
        {
            py::gil_scoped_release release;
            auto solver = makeBatchSolver(wavelengthValues.front(), mPolarization);
            solver.setIncidence(thetaDeg, phiDeg);
            results = solver.solveDirectionalThermalChannelsBatchOnly(
                wavelengthValues,
                workerCount);
        }
        return directionalThermalChannelArray(results, channels);
    }

    py::tuple getFields(Real x, Real y, Real z) const {
        rcwa::requireFinite(x, "field x");
        rcwa::requireFinite(y, "field y");
        rcwa::requireFinite(z, "field z");
        FieldPlaneRequest request;
        request.uMinUm = request.uMaxUm = x;
        request.vMinUm = request.vMaxUm = y;
        request.fixedUm = z;
        request.components = {FieldComponent::Ex, FieldComponent::Ey, FieldComponent::Ez,
                              FieldComponent::Hx, FieldComponent::Hy, FieldComponent::Hz};
        auto solver = makeSolver(mWavelengthUm, mPolarization);
        const auto excitation = mExcitation;
        FieldGridResult result;
        {
            py::gil_scoped_release release;
            result = solver.solveFieldGrid(request, excitation);
        }
        py::array_t<Complex> electric(3), magnetic(3);
        std::copy_n(result.values.begin(), 3, electric.mutable_data());
        std::copy_n(result.values.begin() + 3, 3, magnetic.mutable_data());
        return py::make_tuple(std::move(electric), std::move(magnetic));
    }

    py::dict getFieldGridAutomatic(py::object wavelength,
                                   py::object components,
                                   py::object plane,
                                   py::object bounds,
                                   py::object points,
                                   py::object fixedUm,
                                   py::object padding,
                                   py::object polarization,
                                   py::object theta,
                                   py::object phi,
                                   int workers) const {
        const AutomaticFieldRequest automatic = makeAutomaticFieldRequest(
            std::move(wavelength),
            std::move(components),
            std::move(plane),
            std::move(bounds),
            std::move(points),
            std::move(fixedUm),
            std::move(padding),
            std::move(polarization),
            std::move(theta),
            std::move(phi),
            workers);
        auto solver = makeSolver(automatic.wavelengthUm, automatic.polarization);
        solver.setIncidence(automatic.thetaDeg, automatic.phiDeg);
        FieldGridResult result;
        {
            py::gil_scoped_release release;
            result = solver.solveFieldGrid(solver.makeFieldPlaneRequest(automatic.options),automatic.excitation);
        }
        py::dict out = fieldGridDict(
            automatic.configuredExcitation?"Coherent":polarizationName(automatic.polarization), std::move(result));
        addFieldStructureMetadata(out);
        out["excitation"] = excitationDict(automatic.excitation);
        return out;
    }

    py::dict getExcitedFieldGrid(py::dict specification, py::object wavelength,
        py::object components, py::object plane, py::object bounds, py::object points,
        py::object fixedUm, int workers, py::object samplePoints=py::none()) const {
        auto excitation = parseFieldExcitation(specification);
        const auto automatic=makeAutomaticFieldRequest(wavelength,components,plane,bounds,points,fixedUm,
            py::none(),py::none(),py::none(),py::none(),workers);
        auto solver=makeSolver(automatic.wavelengthUm,automatic.polarization);
        auto request=solver.makeFieldPlaneRequest(automatic.options);
        if (!samplePoints.is_none()) {
            for (const auto p : samplePoints.cast<std::vector<std::array<Real,3>>>()) request.samplePoints.push_back({p[0],p[1],p[2]});
            if (request.samplePoints.empty() || request.samplePoints.size()>static_cast<std::size_t>(std::numeric_limits<int>::max()))
                throw std::invalid_argument("Points must contain a nonempty, representable list of positions");
            request.plane=FieldPlane::XZ;request.uPoints=1;request.vPoints=static_cast<int>(request.samplePoints.size());
        }
        rcwa::FieldGridResult result;
        {
            py::gil_scoped_release release;
            result=solver.solveExcitedFieldGrid(request,excitation);
        }
        auto out=fieldGridDict("Coherent",std::move(result));
        addFieldStructureMetadata(out);
        out["theta_deg"]=py::none(); out["phi_deg"]=py::none();
        out["source_representation"]=excitation.sources.empty() ? "None" :
            excitation.sourceBlochPointsX>0 ? "BrillouinZoneQuadrature" : "BlochPeriodic";
        return out;
    }

    py::array getPowerFlux(py::object layer, Real zOffset) const {
        if (layer.is_none()) throw std::invalid_argument("powerFlux requires an explicit Layer");
        auto solver=makeAnalysisSolver(mWavelengthUm);
        rcwa::PowerFluxResult flux;
        const int index=analysisLayerIndex(layer);
        { py::gil_scoped_release release;
          flux=solver.solvePowerFlux(index,zOffset,mExcitation); }
        if (!std::isfinite(flux.forward) || !std::isfinite(flux.backward))
            throw std::domain_error("directional conductor flux is undefined at exact aperture cutoff; net absorption remains available");
        py::array_t<Real> out(2);
        out.mutable_data()[0]=flux.forward;out.mutable_data()[1]=flux.backward;
        return out;
    }

    py::list getDiffractionAmplitudes(py::object wavelength) const {
        auto solver=makeAnalysisSolver(wavelength.is_none()?mWavelengthUm:wavelength.cast<Real>());
        std::vector<rcwa::DiffractionAmplitude> values;
        {py::gil_scoped_release release;values=solver.solveDiffractionAmplitudes(mExcitation);}
        return diffractionAmplitudeList(values);
    }

    py::array getRepeatedSParameters(std::uint64_t repetitions, py::object wavelength) const {
        auto solver = makeAnalysisSolver(optionalReal(wavelength, mWavelengthUm));
        SParameterResult result;
        {
            py::gil_scoped_release release;
            result = solver.solveRepeatedSParameters(repetitions);
        }
        return sparameterArray(result);
    }

    py::list getDiffractionMueller(py::object wavelength, std::optional<bool> fromBottom,
                                 std::array<int,2> incidentOrder) const {
        auto solver=makeAnalysisSolver(optionalReal(wavelength,mWavelengthUm));
        std::vector<rcwa::DiffractionMuellerResult> rows;
        { py::gil_scoped_release release;
          rows=solver.solveDiffractionMueller(fromBottom,{incidentOrder[0],incidentOrder[1]}); }
        return diffractionMuellerList(rows);
    }

    rcwa::ThermalBody thermalBody(std::array<Real,2> shift) const {
        return {makeSolverImpl(mWavelengthUm,mPolarization,true,true).state(),{shift[0],shift[1]}};
    }

    py::list getDiffractionJones(py::object wavelength, std::optional<bool> fromBottom,
                                 std::array<int,2> incidentOrder) const {
        auto solver = makeAnalysisSolver(optionalReal(wavelength, mWavelengthUm));
        std::vector<rcwa::DiffractionJonesResult> values;
        {
            py::gil_scoped_release release;
            values = solver.solveDiffractionJones(fromBottom, {incidentOrder[0], incidentOrder[1]});
        }
        return diffractionJonesList(values);
    }

    py::dict opticalForce(py::object wavelength,py::object upper,py::object lower,Real zu,Real zl) const {
        auto solver=makeAnalysisSolver(optionalReal(wavelength,mWavelengthUm));
        solver.setPeriod({mPeriodXUm,mPeriodYUm});
        const int a=upper.is_none()?-1:analysisLayerIndex(upper);
        const int b=lower.is_none()?static_cast<int>(mLayers.size()):analysisLayerIndex(lower);
        const auto excitation=mExcitation;
        rcwa::OpticalForce f;
        {py::gil_scoped_release release;f=solver.solveOpticalForce(a,b,excitation,zu,zl);}
        const auto tensor=[](const std::array<Real,9>& values) {
            py::array_t<Real> result({3,3});
            std::copy_n(values.data(),9,result.mutable_data());return result;
        };
        py::dict out;
        out["upper_stress_pa"]=tensor(f.upper);out["lower_stress_pa"]=tensor(f.lower);
        out["pressure_pa"]=f.pressurePa;out["force_n"]=f.forceN;out["area_um2"]=f.areaUm2;
        return out;
    }

    py::dict dipoleRadiation(py::dict source,Real wavelength,std::array<int,2> points,
                            const std::string& side,Real na) const {
        if(side!="top" && side!="bottom") throw std::invalid_argument("Side must be top or bottom");
        py::dict spec;py::list sources;sources.append(source);spec["Sources"]=sources;
        const auto excitation=parseFieldExcitation(spec);
        auto solver=makeAnalysisSolver(wavelength);
        solver.setPeriod({mPeriodXUm,mPeriodYUm});
        rcwa::DipoleRadiation r;
        {py::gil_scoped_release release;
         r=solver.solveDipoleRadiation(excitation.sources.at(0),points,side=="bottom",na);}
        py::dict out;
        out["supplied_power"]=r.supplied;out["reference_power"]=r.reference;
        out["purcell"]=r.supplied/r.reference;out["absorbed"]=r.absorbed;
        out["top_outgoing"]=r.top;out["bottom_outgoing"]=r.bottom;
        out["balance_residual"]=r.supplied-r.top-r.bottom-r.absorbed;
        out["angular_residual"]=r.angularResidual;out["collected_power"]=r.collected;
        out["collection_efficiency"]=r.collected/r.supplied;
        out["radiated_fraction"]=r.top+r.bottom>0?r.collected/(r.top+r.bottom):
            std::numeric_limits<Real>::quiet_NaN();
        out["radiative_efficiency"]=(r.top+r.bottom)/r.supplied;
        for(bool bottom:{false,true}) {
            const auto count=std::count_if(r.rays.begin(),r.rays.end(),[&](const auto& ray){return ray.bottom==bottom;});
            py::array_t<Real> rays({static_cast<py::ssize_t>(count),py::ssize_t{9}});
            auto* v=rays.mutable_data();
            for(const auto& ray:r.rays) if(ray.bottom==bottom) {
                *v++=ray.order.m;*v++=ray.order.n;*v++=ray.kx;*v++=ray.ky;
                *v++=ray.thetaDeg;*v++=ray.phiDeg;*v++=ray.solidAngle;
                *v++=ray.power;*v++=ray.power/ray.solidAngle;
            }
            out[bottom?"bottom":"top"]=std::move(rays);
        }
        out["columns"]=py::make_tuple("m","n","kx_k0","ky_k0","theta_deg","phi_deg",
                                      "solid_angle_sr","power","power_per_sr");
        return out;
    }

    py::dict sheetResponse(py::dict sheets,py::object wavelength,bool returnS) const {
        std::vector<rcwa::ConductiveSheet> inputs;
        for(auto item:sheets) {
            if(!py::isinstance<py::int_>(item.first) || py::isinstance<py::bool_>(item.first))
                throw std::invalid_argument("sheet interface must be a nonnegative integer");
            const int index=py::cast<int>(item.first);
            if(index<0) throw std::invalid_argument("sheet interface must be nonnegative");
            auto a=py::array_t<Complex,py::array::c_style|py::array::forcecast>::ensure(item.second);
            rcwa::ConductiveSheet sheet;
            sheet.interfaceIndex=static_cast<std::size_t>(index);
            if(a && a.ndim()==0) sheet.sigma[0]=sheet.sigma[3]=*a.data();
            else if(a && a.ndim()==2 && a.shape(0)==2 && a.shape(1)==2)
                std::copy_n(a.data(),4,sheet.sigma.begin());
            else throw std::invalid_argument("sheet conductivity must be scalar or a 2x2 array in siemens");
            inputs.push_back(sheet);
        }
        auto solver=makeAnalysisSolver(optionalReal(wavelength,mWavelengthUm));
        const auto excitation=mExcitation;
        rcwa::SheetResponse result;
        {py::gil_scoped_release release;result=solver.solveSheetResponse(inputs,excitation,returnS);}
        py::dict out,losses;
        out["R"]=result.R;out["T"]=result.T;out["A"]=result.A;
        out["balance_residual"]=result.balanceResidual;
        out["layer_fractions"]=result.layerFractions;
        for(const auto& loss:result.sheets) {
            py::dict row;
            row["fraction"]=loss.fraction;row["flux_difference"]=loss.fluxDifference;
            row["electric_residual"]=loss.electricResidual;row["magnetic_residual"]=loss.magneticResidual;
            losses[py::int_(loss.interfaceIndex)]=std::move(row);
        }
        out["sheets"]=std::move(losses);
        if(result.scattering) {
            const auto& s=*result.scattering;
            py::dict blocks;
            blocks["S11"]=matrixToArray(s.S11);blocks["S12"]=matrixToArray(s.S12);
            blocks["S21"]=matrixToArray(s.S21);blocks["S22"]=matrixToArray(s.S22);
            out["S"]=std::move(blocks);
        }
        return out;
    }

    py::dict getPowerFluxByOrder(py::object layer,Real zOffset) const {
        auto solver=makeAnalysisSolver(mWavelengthUm);
        const int index=analysisLayerIndex(layer);
        rcwa::PowerFluxResult f;
        {py::gil_scoped_release release;f=solver.solvePowerFlux(index,zOffset,mExcitation);}
        if(f.forwardOrders.empty()) throw std::invalid_argument("conductor aperture modes are not diffraction orders; use powerFlux or layerAbsorption");
        py::dict out;py::list orders;
        for(const auto& h:harmonicBasis().orders) orders.append(py::make_tuple(h.m,h.n));
        out["orders"]=orders;out["forward"]=py::cast(f.forwardOrders);out["backward"]=py::cast(f.backwardOrders);
        out["net"]=f.net;out["incident"]=f.incident;
        return out;
    }

    py::dict getPowerDensity(py::object position,py::object wavelength) const {
        const auto p=position.cast<std::array<Real,3>>();
        auto solver=makeAnalysisSolver(wavelength.is_none()?mWavelengthUm:wavelength.cast<Real>());
        std::vector<rcwa::PowerDensity> values;
        {py::gil_scoped_release release;values=solver.solvePowerDensity({{p[0],p[1],p[2]}},mExcitation);}
        py::dict out;out["Poynting"]=py::cast(values[0].poynting);
        out["electric_loss"]=values[0].electricLoss;out["magnetic_loss"]=values[0].magneticLoss;
        out["loss"]=values[0].electricLoss+values[0].magneticLoss;return out;
    }

    py::dict getExcitedPowerDensity(const py::dict& specification,
        const std::vector<std::array<Real,3>>& points, py::object wavelength) const {
        const auto excitation = parseFieldExcitation(specification);
        auto solver = makeAnalysisSolver(wavelength.is_none() ? mWavelengthUm : wavelength.cast<Real>());
        std::vector<rcwa::Vec3> positions;
        positions.reserve(points.size());
        for (const auto& p : points) positions.push_back({p[0], p[1], p[2]});
        std::vector<rcwa::PowerDensity> values;
        { py::gil_scoped_release release; values = solver.solveExcitedPowerDensity(positions, excitation); }
        const auto count = static_cast<py::ssize_t>(values.size());
        py::array_t<Real> poynting({count, py::ssize_t{3}}), electric(count), magnetic(count), loss(count);
        for (std::size_t i = 0; i < values.size(); ++i) {
            std::copy(values[i].poynting.begin(), values[i].poynting.end(), poynting.mutable_data()+3*i);
            electric.mutable_data()[i] = values[i].electricLoss;
            magnetic.mutable_data()[i] = values[i].magneticLoss;
            loss.mutable_data()[i] = values[i].electricLoss + values[i].magneticLoss;
        }
        py::dict out;
        out["Poynting"] = std::move(poynting);
        out["electric_loss"] = std::move(electric);
        out["magnetic_loss"] = std::move(magnetic);
        out["loss"] = std::move(loss);
        return out;
    }

    py::list getExcitedLayerAbsorption(const py::dict& specification, py::object wavelength,
        std::array<int,3> quadrature, py::object layers, std::array<int,3> subdivisions, bool density,
        int maxRefinements, Real absoluteTolerance, Real relativeTolerance) const {
        const auto excitation = parseFieldExcitation(specification);
        const auto options = absorptionOptions(quadrature, layers, subdivisions, density,
            maxRefinements, absoluteTolerance, relativeTolerance);
        auto solver = makeAnalysisSolver(wavelength.is_none() ? mWavelengthUm : wavelength.cast<Real>());
        std::vector<rcwa::LayerAbsorption> values;
        { py::gil_scoped_release release; values = solver.solveExcitedLayerAbsorption(excitation, options); }
        std::vector<std::string> names;
        for (const auto& layer : mLayers) names.push_back(layer.name);
        return layerAbsorptionList(values, names);
    }

    py::dict getPowerDensityGrid(py::object wavelength,py::object plane,py::object bounds,
                                py::object points,py::object fixedUm) const {
        const auto automatic=makeAutomaticFieldRequest(wavelength,py::str("E"),plane,bounds,points,fixedUm,
            py::none(),py::none(),py::none(),py::none(),py::int_(1));
        auto solver=makeAnalysisSolver(automatic.wavelengthUm);
        const auto request=solver.makeFieldPlaneRequest(automatic.options);
        const SamplingPlane grid(request);
        std::vector<rcwa::PowerDensity> values;
        {py::gil_scoped_release release;values=solver.solvePowerDensity(grid.positions,mExcitation);}
        py::array_t<Real> poynting({request.vPoints,request.uPoints,3}),electric({request.vPoints,request.uPoints}),
            magnetic({request.vPoints,request.uPoints}),loss({request.vPoints,request.uPoints});
        for(std::size_t i=0;i<values.size();++i) {
            for(int j=0;j<3;++j) poynting.mutable_data()[3*i+j]=values[i].poynting[j];
            electric.mutable_data()[i]=values[i].electricLoss;magnetic.mutable_data()[i]=values[i].magneticLoss;
            loss.mutable_data()[i]=values[i].electricLoss+values[i].magneticLoss;
        }
        auto out=grid.metadata(request);
        out["Poynting"]=poynting;out["electric_loss"]=electric;
        out["magnetic_loss"]=magnetic;out["loss"]=loss;return out;
    }

    py::dict getMaterialAt(std::array<Real,3> position,py::object wavelength) const {
        const Real w=optionalReal(wavelength,mWavelengthUm);
        auto solver=makeMaterialSolver(w);
        std::vector<rcwa::MaterialSample> values;
        {py::gil_scoped_release release;values=solver.sampleMaterials({{position[0],position[1],position[2]}});}
        const auto& sample=values.front();
        py::dict out;
        out["epsilon"]=tensorToArray(sample.epsilon);out["mu"]=tensorToArray(sample.mu);
        out["material"]=sample.perfectBoundary?py::none():py::cast(sample.material);
        out["perfect_boundary"]=sample.perfectBoundary?
            py::cast(*sample.perfectBoundary==rcwa::PerfectBoundary::PEC?"PEC":"PMC"):py::none();
        out["layer_index"]=sample.layerIndex;out["z_local_um"]=sample.zLocalUm;
        out["lambda_um"]=w;
        return out;
    }

    py::dict getMaterialGrid(py::object wavelength,py::object plane,py::object bounds,
                             py::object points,py::object fixedUm) const {
        const auto automatic=makeAutomaticFieldRequest(wavelength,py::str("E"),plane,bounds,points,fixedUm,
            py::none(),py::none(),py::none(),py::none(),1);
        auto solver=makeMaterialSolver(automatic.wavelengthUm);
        const auto request=solver.makeFieldPlaneRequest(automatic.options);
        const SamplingPlane grid(request);
        std::vector<rcwa::MaterialSample> values;
        {py::gil_scoped_release release;values=solver.sampleMaterials(grid.positions);}
        py::array_t<Complex> eps({request.vPoints,request.uPoints,3,3}),mu({request.vPoints,request.uPoints,3,3});
        py::array_t<int> ids({request.vPoints,request.uPoints}),layers({request.vPoints,request.uPoints}),
            boundary({request.vPoints,request.uPoints});
        std::map<std::string,int> materialIds;
        py::list names;
        for (std::size_t i=0;i<values.size();++i) {
            const auto& sample=values[i];
            std::copy(sample.epsilon.v.begin(),sample.epsilon.v.end(),eps.mutable_data()+9*i);
            std::copy(sample.mu.v.begin(),sample.mu.v.end(),mu.mutable_data()+9*i);
            layers.mutable_data()[i]=sample.layerIndex;
            boundary.mutable_data()[i]=sample.perfectBoundary?
                (*sample.perfectBoundary==rcwa::PerfectBoundary::PEC?1:2):0;
            int id=-1;
            if (!sample.perfectBoundary) {
                const auto [found,inserted]=materialIds.try_emplace(sample.material,static_cast<int>(materialIds.size()));
                if(inserted) names.append(sample.material);
                id=found->second;
            }
            ids.mutable_data()[i]=id;
        }
        auto out=grid.metadata(request);
        out["epsilon"]=eps;out["mu"]=mu;out["material_id"]=ids;out["materials"]=names;
        out["layer_index"]=layers;out["perfect_boundary"]=boundary;out["lambda_um"]=automatic.wavelengthUm;
        return out;
    }

    py::list getLayerAbsorption(py::object wavelength,std::array<int,3> quadrature,
        py::object layers, std::array<int,3> subdivisions, bool density,
        int maxRefinements, Real absoluteTolerance, Real relativeTolerance) const {
        const auto options=absorptionOptions(quadrature,layers,subdivisions,density,
            maxRefinements,absoluteTolerance,relativeTolerance);
        auto solver=makeAnalysisSolver(wavelength.is_none()?mWavelengthUm:wavelength.cast<Real>());
        std::vector<rcwa::LayerAbsorption> values;
        {py::gil_scoped_release release;values=solver.solveLayerAbsorption(options,mExcitation,
            rcwa::Vec2{mPeriodXUm,mPeriodYUm});}
        std::vector<std::string> names;
        for (const auto& layer : mLayers) names.push_back(layer.name);
        return layerAbsorptionList(values, names);
    }

    py::array forwardReverseSpectrum(const std::vector<Real>& wavelengths,
        const std::vector<std::string>& polarizations, const std::vector<Real>& angles,
        Real phi, int workers) const {
        std::vector<Polarization> pols;
        for (const auto& name : polarizations) pols.push_back(parsePolarization(name));
        auto solver = makeBatchSolver(wavelengths.empty() ? mWavelengthUm : wavelengths.front(), mPolarization);
        std::vector<rcwa::PairedSpectrumRow> result;
        {
            py::gil_scoped_release release;
            result = solver.solveForwardReverseSpectrum(wavelengths, pols, angles, phi, workers);
        }
        return pairedSpectrumArray(result);
    }

    rcwa::Matrix sourceResponse(py::list sources, Real wavelength, Real offset,
        int quadrature, std::array<Complex, 2> bloch, std::array<int, 2> blochPoints,
        int workers) const {
        py::dict specification;
        specification["Sources"] = sources;
        const auto excitation = parseFieldExcitation(specification);
        auto solver = makeSolver(wavelength, mPolarization);
        solver.setPeriod({mPeriodXUm, mPeriodYUm});
        py::gil_scoped_release release;
        return solver.solveSourceResponse(excitation.sources, offset, quadrature,
                                           bloch, blochPoints, workers);
    }

    py::dict sourceObservables(py::list sources, py::object wavelength,
        std::array<Real,2> bloch, std::array<int,3> quadrature, py::object layers,
        std::array<int,3> subdivisions, bool density, bool reference, std::array<int,2> blochPoints,
        int maxRefinements, Real absoluteTolerance, Real relativeTolerance) const {
        py::dict specification;specification["Sources"]=sources;
        const auto excitation=parseFieldExcitation(specification);
        const auto options=absorptionOptions(quadrature,layers,subdivisions,density,
            maxRefinements,absoluteTolerance,relativeTolerance);
        auto solver=makeAnalysisSolver(wavelength.is_none()?mWavelengthUm:wavelength.cast<Real>());
        solver.setPeriod({mPeriodXUm,mPeriodYUm});
        rcwa::SourceObservables result;
        { py::gil_scoped_release release;
          result=solver.solveSourceObservables(excitation.sources,bloch,options,reference,blochPoints); }
        py::dict out;
        py::array_t<Complex> response({static_cast<py::ssize_t>(result.response.rows()),static_cast<py::ssize_t>(result.response.cols())});
        std::copy(result.response.data().begin(),result.response.data().end(),response.mutable_data());
        out["response"]=std::move(response);out["source_power"]=result.sourcePower;
        out["supplied_power"]=result.suppliedPower;out["top_outgoing"]=result.topOutgoing;
        out["bottom_outgoing"]=result.bottomOutgoing;out["absorbed"]=result.absorbed;
        out["balance_residual"]=result.balanceResidual;
        out["radiative_efficiency"]=result.radiativeEfficiency;out["absorbed_fraction"]=result.absorbedFraction;
        out["reference_self_response"]=result.referenceSelfResponse;
        out["scattered_self_response"]=result.scatteredSelfResponse;
        out["emission_enhancement"]=result.emissionEnhancement;
        out["self_term"]= "SymmetricFourierTrace";
        out["source_representation"]=blochPoints[0]>0?"BrillouinZoneQuadrature":"BlochPeriodic";
        out["density_representation"]=blochPoints[0]>0?"LatticeSummedIsolated":"PeriodicCell";
        std::vector<std::string> names;
        for (const auto& layer:mLayers) names.push_back(layer.name);
        out["layers"]=layerAbsorptionList(result.layers,names);
        return out;
    }

private:
    rcwa::FieldExcitation parseFieldExcitation(const py::dict& specification) const {
        rcwa::FieldExcitation excitation;
        excitation.periodUm=rcwa::Vec2{mPeriodXUm,mPeriodYUm};
        const auto profile=[](const std::string& name) {
            if (name=="Point") return rcwa::SourceProfile::Point;
            if (name=="Gaussian") return rcwa::SourceProfile::Gaussian;
            if (name=="Rectangle") return rcwa::SourceProfile::Rectangle;
            throw std::invalid_argument("Profile must be Point, Gaussian or Rectangle");
        };
        const auto vec2=[](py::handle value) { auto v=py::cast<std::array<Real,2>>(value); return rcwa::Vec2{v[0],v[1]}; };
        const auto vec3=[](py::handle value) { auto v=py::cast<std::array<Real,3>>(value); return rcwa::Vec3{v[0],v[1],v[2]}; };
        const auto check=[](const py::dict& d, std::initializer_list<const char*> keys) {
            for (const auto& item : d) {
                const auto key=py::cast<std::string>(item.first);
                bool known=false; for (const auto* allowed : keys) { known |= key==allowed; }
                if (!known) throw std::invalid_argument("unknown excitation key: "+key);
            }
        };
        check(specification,{"Waves","Beams","Sources","SourceBloch","SourceBlochPoints","FourierFields"});
        if (specification.contains("FourierFields")) for (py::handle item : specification["FourierFields"]) {
            const auto d=py::cast<py::dict>(item);
            check(d,{"Orders","Electric","BlochReduced","ReferenceZ","FromBottom"});
            rcwa::FourierIncidentField input;
            for (const auto order : d["Orders"].cast<std::vector<std::array<int,2>>>()) input.orders.push_back({order[0],order[1]});
            input.electric=d["Electric"].cast<std::vector<std::array<Complex,2>>>();
            if (d.contains("BlochReduced")) input.blochReduced=d["BlochReduced"].cast<std::array<Complex,2>>();
            if (d.contains("ReferenceZ")) input.referenceZUm=d["ReferenceZ"].cast<Real>();
            if (d.contains("FromBottom")) input.fromBottom=d["FromBottom"].cast<bool>();
            excitation.fourierFields.push_back(std::move(input));
        }
        if (specification.contains("SourceBloch")) excitation.sourceBlochReduced=specification["SourceBloch"].cast<std::array<Complex,2>>();
        if (specification.contains("SourceBlochPoints")) {
            const auto p=specification["SourceBlochPoints"].cast<std::array<int,2>>();
            excitation.sourceBlochPointsX=p[0]; excitation.sourceBlochPointsY=p[1];
        }
        if (specification.contains("Waves")) for (py::handle item : specification["Waves"]) {
            const auto d=py::cast<py::dict>(item);
            check(d,{"KParallel","Electric","ReferenceZ","FromBottom"});
            const auto k=d["KParallel"].cast<std::array<Complex,2>>();
            const auto e=d["Electric"].cast<std::array<Complex,2>>();
            rcwa::IncidentWave wave{k[0],k[1],0,e[0],e[1],false};
            if (d.contains("ReferenceZ")) wave.referenceZUm=d["ReferenceZ"].cast<Real>();
            if (d.contains("FromBottom")) wave.fromBottom=d["FromBottom"].cast<bool>();
            excitation.waves.push_back(wave);
        }
        if (specification.contains("Beams")) for (py::handle item : specification["Beams"]) {
            const auto d=py::cast<py::dict>(item);
            check(d,{"Profile","Widths","Center","KParallel","Electric","FromBottom","NA","Quadrature"});
            rcwa::BeamExcitation beam;
            if (d.contains("Profile")) beam.profile=profile(d["Profile"].cast<std::string>());
            if (d.contains("Widths")) beam.widthsUm=vec2(d["Widths"]);
            if (d.contains("Center")) beam.centerUm=vec3(d["Center"]);
            if (d.contains("KParallel")) beam.carrierNormalized=vec2(d["KParallel"]);
            if (d.contains("Electric")) { auto e=d["Electric"].cast<std::array<Complex,2>>(); beam.ex=e[0]; beam.ey=e[1]; }
            if (d.contains("FromBottom")) beam.fromBottom=d["FromBottom"].cast<bool>();
            if (d.contains("NA")) beam.numericalAperture=d["NA"].cast<Real>();
            if (d.contains("Quadrature")) { auto q=d["Quadrature"].cast<std::array<int,2>>(); beam.radialPoints=q[0]; beam.azimuthalPoints=q[1]; }
            excitation.beams.push_back(beam);
        }
        if (specification.contains("Sources")) for (py::handle item : specification["Sources"]) {
            const auto d=py::cast<py::dict>(item);
            check(d,{"Position","Electric","Magnetic","Profile","Widths","Host","FourierTransform","Orders","Coefficients"});
            rcwa::CurrentSource source;
            source.positionUm=vec3(d["Position"]);
            if (d.contains("Electric")) source.electric=d["Electric"].cast<std::array<Complex,3>>();
            if (d.contains("Magnetic")) source.magnetic=d["Magnetic"].cast<std::array<Complex,3>>();
            if (d.contains("Profile")) source.profile=profile(d["Profile"].cast<std::string>());
            if (d.contains("Widths")) source.widthsUm=vec2(d["Widths"]);
            if (d.contains("Host")) source.host=requireMaterial(d["Host"].cast<std::string>());
            if (d.contains("FourierTransform")) {
                if (!PyCallable_Check(d["FourierTransform"].ptr())) throw std::invalid_argument("FourierTransform must be callable");
                auto fn=sharePython(py::object(d["FourierTransform"]));
                source.fourierTransform=[fn](const std::vector<std::array<Complex,2>>& q) {
                    py::gil_scoped_acquire acquire;
                    py::array_t<Complex> values({static_cast<py::ssize_t>(q.size()),py::ssize_t{2}});
                    for (std::size_t i=0;i<q.size();++i) for (int c=0;c<2;++c) values.mutable_data()[2*i+c]=q[i][c];
                    return (*fn)(values).cast<std::vector<Complex>>();
                };
            }
            if (d.contains("Orders")) for (const auto& order:d["Orders"].cast<std::vector<std::array<int,2>>>())
                source.orders.push_back({order[0],order[1]});
            if (d.contains("Coefficients")) source.coefficients=d["Coefficients"].cast<std::vector<std::array<Complex,6>>>();
            if ((d.contains("Orders") || d.contains("Coefficients")) &&
                (source.orders.empty() || source.orders.size()!=source.coefficients.size()))
                throw std::invalid_argument("source Orders and Coefficients must be matching and nonempty");
            if ((!source.orders.empty() || !source.coefficients.empty()) &&
                (d.contains("Electric") || d.contains("Magnetic") || d.contains("Profile") || d.contains("Widths")))
                throw std::invalid_argument("Coefficients specify the full current; omit Electric, Magnetic, Profile and Widths");
            if (source.fourierTransform && (d.contains("Profile") || d.contains("Widths")))
                throw std::invalid_argument("FourierTransform replaces Profile and Widths");
            excitation.sources.push_back(std::move(source));
        }
        return excitation;
    }

    rcwa::RcwaSolver makeMaterialSolver(Real wavelength) const {
        rcwa::RcwaSolver solver;
        solver.setWavelength(wavelength);solver.setPeriod({mPeriodXUm,mPeriodYUm});
        solver.setIncidence(mThetaDeg,mPhiDeg);
        solver.setHarmonicOrders(mOrderX,mOrderY,mTruncation);
        if(mHarmonicRanges) solver.setHarmonicRanges(*mHarmonicRanges);
        solver.setSuperstrate(requireMaterial(mSuperstrateName));solver.setSubstrate(requireMaterial(mSubstrateName));
        for(const auto& layer:mLayers) solver.addLayer(layerSpecForAnalysis(layer,wavelength,false));
        return solver;
    }

    int analysisLayerIndex(py::object layer) const {
        if(py::isinstance<py::int_>(layer)) return layer.cast<int>();
        const auto name=layer.cast<std::string>();
        for(std::size_t i=0;i<mLayers.size();++i) if(mLayers[i].name==name) return static_cast<int>(i);
        if(name=="Superstrate") return -1;
        if(name=="Substrate") return static_cast<int>(mLayers.size());
        throw std::invalid_argument("unknown Layer; use a finite layer name, Superstrate, Substrate, or an integer index");
    }
    rcwa::RcwaSolver makeAnalysisSolver(Real wavelength) const {
        return makeSolverImpl(wavelength,mPolarization,false,true);
    }
    struct AutomaticFieldRequest {
        FieldSamplingOptions options;
        Real wavelengthUm{};
        Real thetaDeg{};
        Real phiDeg{};
        Polarization polarization{Polarization::TE};
        rcwa::PlaneWaveExcitation excitation;
        bool configuredExcitation{};
    };

    [[nodiscard]] std::vector<FieldComponent> fieldComponentsFromObject(
        py::object components) const {
        if (components.is_none()) {
            return {FieldComponent::E};
        }
        if (py::isinstance<py::str>(components)) {
            return {parseFieldComponent(components.cast<std::string>())};
        }
        std::vector<FieldComponent> out;
        for (py::handle component : components) {
            out.push_back(parseFieldComponent(component.cast<std::string>()));
        }
        if (out.empty()) {
            throw std::invalid_argument("field component list must not be empty");
        }
        return out;
    }

    static std::pair<Real, Real> nonnegativePaddingFromObject(py::object padding) {
        if (padding.is_none()) {
            return {0.0, 0.0};
        }
        std::pair<Real, Real> out;
        if (py::isinstance<py::float_>(padding) || py::isinstance<py::int_>(padding)) {
            const Real value = padding.cast<Real>();
            out = {value, value};
        } else {
            out = pairFromObject(std::move(padding), "Padding");
        }
        if (!std::isfinite(out.first) || !std::isfinite(out.second) ||
            out.first < 0.0 || out.second < 0.0) {
            throw std::invalid_argument("Padding must contain finite non-negative values");
        }
        return out;
    }

    static std::array<Real, 4> fieldBoundsFromObject(py::object bounds) {
        py::sequence axes = py::reinterpret_borrow<py::sequence>(bounds);
        if (axes.size() != 2) {
            throw std::invalid_argument("Bounds must contain the u and v axis ranges");
        }
        const auto u = pairFromObject(
            py::reinterpret_borrow<py::object>(axes[0]), "Bounds[0]");
        const auto v = pairFromObject(
            py::reinterpret_borrow<py::object>(axes[1]), "Bounds[1]");
        if (!std::isfinite(u.first) || !std::isfinite(u.second) ||
            !std::isfinite(v.first) || !std::isfinite(v.second)) {
            throw std::invalid_argument("Bounds must contain only finite values");
        }
        return {u.first, u.second, v.first, v.second};
    }

    [[nodiscard]] AutomaticFieldRequest makeAutomaticFieldRequest(
        py::object wavelength,
        py::object components,
        py::object plane,
        py::object bounds,
        py::object points,
        py::object fixedUm,
        py::object padding,
        py::object polarization,
        py::object theta,
        py::object phi,
        int workers) const {
        AutomaticFieldRequest out;
        out.wavelengthUm = optionalReal(wavelength, mWavelengthUm);
        out.thetaDeg = optionalReal(theta, mThetaDeg);
        out.phiDeg = optionalReal(phi, mPhiDeg);
        out.polarization = polarization.is_none()
            ? mPolarization
            : parsePolarization(polarization.cast<std::string>());

        out.configuredExcitation = polarization.is_none();
        out.excitation = mExcitation;
        if (!out.configuredExcitation) {
            const auto amplitudes = rcwa::planeWavePolarization(out.polarization);
            out.excitation.sAmplitude = amplitudes.sAmplitude;
            out.excitation.pAmplitude = amplitudes.pAmplitude;
        }
        out.options.components = fieldComponentsFromObject(std::move(components));
        out.options.periodXUm = mPeriodXUm;
        out.options.periodYUm = mPeriodYUm;
        if (!plane.is_none() && plane.cast<std::string>() != "auto") {
            out.options.plane = parseFieldPlane(plane.cast<std::string>());
        }
        if (!bounds.is_none()) {
            const auto requestedBounds = fieldBoundsFromObject(std::move(bounds));
            out.options.bounds = FieldPlaneBounds{
                requestedBounds[0],
                requestedBounds[1],
                requestedBounds[2],
                requestedBounds[3],
            };
        }
        if (!points.is_none()) {
            if (py::isinstance<py::int_>(points)) {
                const int count = exactPositiveInteger(
                    points.cast<Real>(), "Points");
                out.options.uPoints = count;
                out.options.vPoints = count;
            } else {
                const auto pair = pairFromObject(std::move(points), "Points");
                out.options.uPoints = exactPositiveInteger(pair.first, "Points[0]");
                out.options.vPoints = exactPositiveInteger(pair.second, "Points[1]");
            }
        }
        if (!fixedUm.is_none()) {
            out.options.fixedUm = fixedUm.cast<Real>();
        }
        const auto [beforeUm, afterUm] = nonnegativePaddingFromObject(
            std::move(padding));
        out.options.paddingBeforeUm = beforeUm;
        out.options.paddingAfterUm = afterUm;
        out.options.workers = workers;
        return out;
    }

    void setLattice(py::object lattice) {
        if (py::isinstance<py::float_>(lattice) || py::isinstance<py::int_>(lattice)) {
            mPeriodXUm = lattice.cast<Real>();
            mPeriodYUm = mPeriodXUm;
            return;
        }
        const auto pair = pairFromObject(lattice, "Lattice");
        mPeriodXUm = pair.first;
        mPeriodYUm = pair.second;
    }

    void configureOrders(py::object orders) {
        if (orders.is_none()) {
            setHarmonicOrders(0, 0);
            return;
        }
        const auto pair = pairFromObject(std::move(orders), "Orders");
        setHarmonicOrders(
            exactNonnegativeInteger(pair.first, "Orders[0]"),
            exactNonnegativeInteger(pair.second, "Orders[1]"));
    }

    rcwa::HarmonicBasis harmonicBasis() const {
        if(mHarmonicRanges) return rcwa::makeHarmonicBasisRanges(*mHarmonicRanges);
        return rcwa::makeHarmonicBasisOrders(
            mOrderX,
            mOrderY,
            mTruncation,
            mPeriodXUm,
            mPeriodYUm);
    }

    std::pair<rcwa::DiagonalOperator, rcwa::DiagonalOperator> wavevectorOperators(
        Real wavelengthUm,
        Real thetaDeg,
        Real phiDeg,
        const rcwa::HarmonicBasis& basis) const {
        rcwa::requirePositive(wavelengthUm, "wavelength");
        rcwa::requirePositive(mPeriodXUm, "period_x");
        rcwa::requirePositive(mPeriodYUm, "period_y");
        const Real theta = rcwa::degToRad(thetaDeg);
        const Real phi = rcwa::degToRad(phiDeg);
        const Complex nInc = requireMaterial(mSuperstrateName).refractiveIndex(wavelengthUm);
        const Real kx0 = std::real(nInc) * std::sin(theta) * std::cos(phi);
        const Real ky0 = std::real(nInc) * std::sin(theta) * std::sin(phi);
        return rcwa::makeTransverseWavevectorOperators(
            kx0,
            ky0,
            wavelengthUm / mPeriodXUm,
            wavelengthUm / mPeriodYUm,
            basis);
    }

    static Real optionalReal(py::object value, Real fallback) {
        return value.is_none() ? fallback : value.cast<Real>();
    }

    static int exactNonnegativeInteger(Real value, const char* name) {
        if (!std::isfinite(value) || value < Real{0} ||
            value > static_cast<Real>(std::numeric_limits<int>::max()) ||
            std::floor(value) != value) {
            throw std::invalid_argument(
                std::string(name) + " must be an exact non-negative integer");
        }
        return static_cast<int>(value);
    }

    static int exactPositiveInteger(Real value, const char* name) {
        const int out = exactNonnegativeInteger(value, name);
        if (out == 0) {
            throw std::invalid_argument(std::string(name) + " must be positive");
        }
        return out;
    }

    static std::pair<Real, Real> pairFromObject(py::object obj, const char* name) {
        py::sequence seq = py::reinterpret_borrow<py::sequence>(obj);
        if (seq.size() != 2) {
            throw std::invalid_argument(std::string(name) + " must contain two values");
        }
        return {seq[0].cast<Real>(), seq[1].cast<Real>()};
    }

    static std::vector<Real> vectorFromArray(py::handle values) {
        return realVectorFromObject(values, "real input array");
    }

    static std::pair<std::vector<SpectrumAnglePolarization>, std::vector<Polarization>>
    anglePolarizationRequests(const std::vector<Real>& thetaValues,
                                const std::vector<Polarization>& polarizations,
                                const char* methodName) {
        if (polarizations.size() != 1 && polarizations.size() != thetaValues.size()) {
            throw std::invalid_argument(
                std::string(methodName) +
                " expects one polarization or one polarization per angle");
        }

        std::vector<SpectrumAnglePolarization> requests;
        std::vector<Polarization> requestPolarizations;
        requests.reserve(thetaValues.size());
        requestPolarizations.reserve(thetaValues.size());
        for (std::size_t i = 0; i < thetaValues.size(); ++i) {
            const Polarization pol =
                polarizations.size() == 1 ? polarizations.front() : polarizations[i];
            requests.push_back({thetaValues[i], pol});
            requestPolarizations.push_back(pol);
        }
        return {std::move(requests), std::move(requestPolarizations)};
    }

    static bool realClose(Real a, Real b) {
        const Real scale = std::max({Real{1.0}, std::abs(a), std::abs(b)});
        return std::abs(a - b) <= Real{1e-10} * scale;
    }

    static bool complexClose(Complex a, Complex b) {
        const Real scale = std::max({Real{1.0}, std::abs(a), std::abs(b)});
        return std::abs(a - b) <= Real{1e-10} * scale;
    }

    static bool isCircularAmplitudePair(Complex sAmplitude,
                                           Complex pAmplitude,
                                           Complex handedPhase) {
        const Real sAbs = std::abs(sAmplitude);
        const Real pAbs = std::abs(pAmplitude);
        if (sAbs == Real{0.0} || pAbs == Real{0.0} || !realClose(sAbs, pAbs)) {
            return false;
        }
        return complexClose(pAmplitude / sAmplitude, handedPhase);
    }

    void addFieldStructureMetadata(py::dict& out) const {
        py::tuple layerNames(mLayers.size());
        py::array_t<Real> layerThicknesses(mLayers.size());
        py::array_t<Real> interfaces(mLayers.size() + 1);
        Real zUm = 0.0;
        interfaces.mutable_data()[0] = zUm;
        for (std::size_t i = 0; i < mLayers.size(); ++i) {
            layerNames[i] = py::str(mLayers[i].name);
            layerThicknesses.mutable_data()[i] = mLayers[i].thicknessUm;
            zUm += mLayers[i].thicknessUm;
            interfaces.mutable_data()[i + 1] = zUm;
        }
        out[py::str("layer_names")] = std::move(layerNames);
        out[py::str("layer_thickness_um")] = std::move(layerThicknesses);
        out[py::str("interfaces_z_um")] = std::move(interfaces);
        out[py::str("stack_bounds_z_um")] = py::make_tuple(Real{0.0}, zUm);
    }

    const rcwa::Material& requireMaterial(const std::string& name) const {
        const auto it = mMaterials.find(name);
        if (it == mMaterials.end()) {
            throw std::invalid_argument("unknown material: " + name);
        }
        return it->second;
    }

    Layer& layerByName(const std::string& name) {
        for (auto& layer : mLayers) {
            if (layer.name == name) {
                return layer;
            }
        }
        throw std::invalid_argument("unknown layer: " + name);
    }

    const Layer& layerByName(const std::string& name) const {
        for (const auto& layer : mLayers) {
            if (layer.name == name) {
                return layer;
            }
        }
        throw std::invalid_argument("unknown layer: " + name);
    }

    void clearCachedLayers() {
        for (auto& layer : mLayers) {
            layer.cache.clear();
        }
    }

    bool materialIsDispersive(const std::string& name) const {
        return requireMaterial(name).isDispersive();
    }

    bool layerDependsOnDispersiveMaterial(const Layer& layer) const {
        if (layer.conductorBoundary) {
            return std::any_of(layer.apertures.begin(), layer.apertures.end(),
                [&](const Layer::Aperture& aperture) { return materialIsDispersive(aperture.material); });
        }
        if (materialIsDispersive(layer.background)) {
            return true;
        }
        for (const auto& region : layer.regions) {
            if (materialIsDispersive(region.material)) {
                return true;
            }
        }
        return false;
    }

    void assignMaterial(const std::string& name, rcwa::Material material) {
        const auto old = mMaterials.find(name);
        if (old != mMaterials.end() &&
            old->second.isDispersive() == material.isDispersive() &&
            materialsIdenticalAtReferenceWavelength(old->second, material)) {
            old->second = std::move(material);
            return;
        }
        mMaterials[name] = std::move(material);
        invalidateLayersUsingMaterial(name);
    }

    void invalidateLayersUsingMaterial(const std::string& material) {
        for (auto& layer : mLayers) {
            if (layer.cache.precomputedExcludes(material)) {
                continue;
            }
            if (layer.background == material) {
                layer.cache.clear();
                continue;
            }
            for (const auto& region : layer.regions) {
                if (region.material == material) {
                    layer.cache.clear();
                    break;
                }
            }
        }
    }

    rcwa::ConductorLayer conductorLayer(const Layer& layer) const {
        rcwa::ConductorLayer result;
        result.periodXUm = mPeriodXUm;
        result.periodYUm = mPeriodYUm;
        result.thicknessUm = layer.thicknessUm;
        result.boundary = *layer.conductorBoundary;
        for (const auto& aperture : layer.apertures) {
            auto resolved = aperture.geometry;
            resolved.material = requireMaterial(aperture.material);
            result.apertures.push_back(std::move(resolved));
        }
        return result;
    }

    rcwa::LayerSpec layerSpecForAnalysis(
        const Layer& layer,
        Real wavelengthUm,
        bool useCachedPatternGeometry) const {
        if (layer.conductorBoundary) {
            if (!layer.regions.empty()) {
                throw std::invalid_argument("conductor layers use addConductorAperture, not setRegion shapes");
            }
            return conductorLayer(layer);
        }
        if (layer.regions.empty()) {
            return rcwa::UniformLayer{requireMaterial(layer.background), layer.thicknessUm};
        }
        return patternedLayer(layer, useCachedPatternGeometry, wavelengthUm);
    }

    rcwa::TensorFourierMatrices layerFourierMatrices(const Layer& layer,
                                                       Real wavelengthUm) const {
        const auto basis = harmonicBasis();
        if (!layer.regions.empty()) {
            return rcwa::tensorMatricesForLayer(
                layerSpecForAnalysis(layer, wavelengthUm, true),
                basis,
                wavelengthUm);
        }
        return rcwa::tensorMatricesForLayer(
            layerSpecForAnalysis(layer, wavelengthUm, false),
            basis,
            wavelengthUm);
    }

    rcwa::LayerModes layerModes(const Layer& layer,
                                 Real wavelengthUm,
                                 const rcwa::DiagonalOperator& Kx,
                                 const rcwa::DiagonalOperator& Ky,
                                 const rcwa::HarmonicBasis& basis) const {
        const rcwa::ComputationScope scope(mComputation);
        return rcwa::computeLayerModes(
            layerSpecForAnalysis(layer, wavelengthUm, true),
            Kx,
            Ky,
            basis,
            wavelengthUm);
    }

    void warmLayerCache(const Layer& layer, Real wavelengthUm) const {
        if (layer.conductorBoundary) { return; }
        if (layer.regions.empty()) {
            return;
        }
        const rcwa::PatternedLayer2D patterned = patternedLayer(layer, false, wavelengthUm);
        if (rcwa::patternedLayerHasTensorBoundary(patterned, wavelengthUm) ||
            patterned.regions.size() > 1) {
            (void)patternedGeometryCache(layer, patterned);
        }
        (void)precomputeLayer(layer, wavelengthUm);
    }

    py::dict layerCacheInfo(const Layer& layer) const {
        const auto cache = layer.cache.snapshot();
        py::dict out;
        out[py::str("layer")] = layer.name;
        out[py::str("kind")] = layer.conductorBoundary ? "Conductor" : (layer.regions.empty() ? "Uniform" : "Patterned");
        out[py::str("aperture_count")] = layer.apertures.size();
        out[py::str("region_count")] = static_cast<int>(layer.regions.size());
        out[py::str("has_precomputed_tensor_cache")] =
            static_cast<bool>(cache.precomputed);
        out[py::str("has_geometry_cache")] = static_cast<bool>(cache.geometry);
        out[py::str("sample_count_x")] = cache.geometry
            ? cache.geometry->sampleCountX
            : 0;
        out[py::str("sample_count_y")] = cache.geometry
            ? cache.geometry->sampleCountY
            : 0;
        out[py::str("material_slot_count")] = cache.geometry
            ? static_cast<int>(cache.geometry->materialSlotCount)
            : 0;
        out[py::str("cached_material_dependencies")] =
            py::cast(std::vector<std::string>(
                cache.materialDependencies.begin(),
                cache.materialDependencies.end()));
        return out;
    }

    py::list layerCacheInfoList(py::object layerName) const {
        py::list out;
        if (layerName.is_none()) {
            for (const auto& layer : mLayers) {
                out.append(layerCacheInfo(layer));
            }
            return out;
        }
        out.append(layerCacheInfo(layerByName(layerName.cast<std::string>())));
        return out;
    }

    rcwa::PatternRegion patternRegionFromRegion(const Region& region) const {
        switch (region.shape) {
        case Region::Shape::Native: {
            auto out = *region.native;
            // Resolve by name so setMaterial and dispersive updates remain live.
            out.material = requireMaterial(region.material);
            return out;
        }
        case Region::Shape::Circle:
            return rcwa::PatternRegion::circle(
                requireMaterial(region.material),
                {region.x, region.y},
                region.radius,
                region.reticoloRectangleCount);
        case Region::Shape::Rectangle:
            return rcwa::PatternRegion::rectangle(
                requireMaterial(region.material),
                {region.x, region.y},
                region.angleDeg,
                {region.halfwidthX, region.halfwidthY});
        case Region::Shape::Polygon: {
            rcwa::PatternRegion out;
            out.shape = rcwa::PatternRegionShape::Polygon;
            out.material = requireMaterial(region.material);
            out.center = {0.0, 0.0};
            out.vertices = region.vertices;
            return out;
        }
        }
        throw std::invalid_argument("unsupported pattern region shape");
    }

    std::shared_ptr<const rcwa::PatternedLayer2DGeometryCache> patternedGeometryCache(
        const Layer& layer,
        const rcwa::PatternedLayer2D& patterned) const {
        return layer.cache.geometry([&] {
            return std::make_shared<const rcwa::PatternedLayer2DGeometryCache>(
                rcwa::precomputePatternedLayer2dGeometry(patterned, harmonicBasis()));
        });
    }

    rcwa::PatternedLayer2D patternedLayer(
        const Layer& layer,
        bool attachGeometryCache = false,
        Real wavelengthUm = Real{1.0}) const {
        rcwa::PatternedLayer2D out;
        out.background = requireMaterial(layer.background);
        out.periodXUm = mPeriodXUm;
        out.periodYUm = mPeriodYUm;
        out.thicknessUm = layer.thicknessUm;
        const int defaultSampleCount = rcwa::recommendedPatternSampleCount(harmonicBasis());
        out.sampleCountX = mGeometrySamplesX > 0 ? mGeometrySamplesX : defaultSampleCount;
        out.sampleCountY = mGeometrySamplesY > 0 ? mGeometrySamplesY : defaultSampleCount;
        out.preferAnalytic = true;
        out.fourierOptions = mFourierOptions;
        out.regions.reserve(layer.regions.size());
        for (const auto& region : layer.regions) {
            out.regions.push_back(patternRegionFromRegion(region));
        }
        if (attachGeometryCache &&
            (out.regions.size() > 1 ||
             rcwa::patternedLayerHasTensorBoundary(out, wavelengthUm))) {
            out.geometryCache = patternedGeometryCache(layer, out);
        }
        return out;
    }

    std::shared_ptr<const rcwa::PrecomputedPeriodicLayer2D> precomputeLayer(
        const Layer& layer,
        Real wavelengthUm) const {
        const bool wavelengthIndependent = !layerDependsOnDispersiveMaterial(layer);
        if (wavelengthIndependent) {
            return layer.cache.precomputed(
                [&] {
                    return std::make_shared<const rcwa::PrecomputedPeriodicLayer2D>(
                    rcwa::precomputePatternedLayer2d(
                        patternedLayer(layer, false, wavelengthUm),
                        harmonicBasis(),
                        wavelengthUm));
                },
                [&] {
                    LayerCache::MaterialDependencies dependencies{layer.background};
                    for (const auto& region : layer.regions)
                        dependencies.insert(region.material);
                    return dependencies;
                });
        }

        return std::make_shared<const rcwa::PrecomputedPeriodicLayer2D>(
            rcwa::precomputePatternedLayer2d(
                patternedLayer(layer, false, wavelengthUm),
                harmonicBasis(),
                wavelengthUm));
    }

    rcwa::RcwaSolver makeSolver(Real wavelengthUm, Polarization pol) const {
        return makeSolverImpl(wavelengthUm, pol, false);
    }

    rcwa::RcwaSolver makeBatchSolver(Real referenceWavelengthUm, Polarization pol) const {
        return makeSolverImpl(referenceWavelengthUm, pol, true);
    }

    rcwa::RcwaSolver makeSolverImpl(
        Real wavelengthUm,
        Polarization pol,
        bool deferDispersivePatternedLayers,
        bool retainMaterialGeometry = false) const {
        rcwa::RcwaSolver solver;
        solver.setPeriod({mPeriodXUm,mPeriodYUm});
        solver.setComputationOptions(mComputation);
        solver.setWavelength(wavelengthUm);
        solver.setIncidence(mThetaDeg, mPhiDeg);
        solver.setHarmonicOrders(
            mOrderX,
            mOrderY,
            mTruncation);
        if(mHarmonicRanges) solver.setHarmonicRanges(*mHarmonicRanges);
        solver.setPolarization(pol);
        solver.setFourierConvergenceOptions(mFourierOptions);
        solver.setFieldReconstruction(mFieldReconstruction);
        solver.setSuperstrate(requireMaterial(mSuperstrateName));
        solver.setSubstrate(requireMaterial(mSubstrateName));
        for (const auto& layer : mLayers) {
            if (retainMaterialGeometry || mFieldReconstruction == rcwa::FieldReconstruction::Continuous) {
                solver.addLayer(layerSpecForAnalysis(layer,wavelengthUm,true));
            } else if (layer.conductorBoundary) {
                solver.addLayer(layerSpecForAnalysis(layer, wavelengthUm, false));
            } else if (layer.regions.empty()) {
                solver.addUniformLayer(requireMaterial(layer.background), layer.thicknessUm);
            } else if (deferDispersivePatternedLayers &&
                       layerDependsOnDispersiveMaterial(layer)) {
                solver.addPatternedLayer2d(patternedLayer(layer, true, wavelengthUm));
            } else {
                solver.addPrecomputedPeriodicLayer2d(precomputeLayer(layer, wavelengthUm));
            }
        }
        return solver;
    }

    rcwa::SpectrumResult solveOne(Polarization pol) const {
        auto solver = makeSolver(mWavelengthUm, pol);
        return solver.solveSpectrumOnly();
    }

    Real mPeriodXUm{1.0};
    Real mPeriodYUm{1.0};
    std::optional<rcwa::HarmonicRanges> mHarmonicRanges;
    int mOrderX{0};
    LatticeTruncation mTruncation{LatticeTruncation::Parallelogramic};
    int mOrderY{0};
    int mGeometrySamplesX{0};
    int mGeometrySamplesY{0};
    Real mWavelengthUm{1.0};
    Real mThetaDeg{0.0};
    Real mPhiDeg{0.0};
    Polarization mPolarization{Polarization::TE};
    rcwa::PlaneWaveExcitation mExcitation;
    rcwa::FourierConvergenceOptions mFourierOptions{};
    rcwa::FieldReconstruction mFieldReconstruction{rcwa::FieldReconstruction::Fourier};
    rcwa::ComputationOptions mComputation{.statistics=std::make_shared<rcwa::ComputationStatistics>(),
        .matrixMemory=std::make_shared<rcwa::MatrixMemoryAccount>()};
    std::map<std::string, rcwa::Material> mMaterials{
        {"Air", rcwa::Material::air()},
        {"Vacuum", rcwa::Material::vacuum()},
    };
    std::string mSuperstrateName{"Air"};
    std::string mSubstrateName{"Air"};
    std::vector<Layer> mLayers;
};

py::array wavelengthGrid(Real startUm, Real stopUm, int points) {
    if (points <= 0) {
        throw std::invalid_argument("points must be positive");
    }
    if (!std::isfinite(startUm) || !std::isfinite(stopUm)) {
        throw std::invalid_argument("wavelength grid bounds must be finite");
    }
    py::array_t<Real> out(static_cast<py::ssize_t>(points));
    auto view = out.mutable_unchecked<1>();
    if (points == 1) {
        view(0) = startUm;
        return out;
    }
    for (int i = 0; i < points; ++i) {
        const Real t = static_cast<Real>(i) / static_cast<Real>(points - 1);
        view(i) = startUm + (stopUm - startUm) * t;
    }
    return out;
}

py::array_t<std::complex<double>> tensorToArray(const rcwa::Tensor3& tensor) {
    py::array_t<std::complex<double>> out({py::ssize_t{3}, py::ssize_t{3}});
    auto view = out.mutable_unchecked<2>();
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            const Complex value = tensor(r, c);
            view(static_cast<py::ssize_t>(r), static_cast<py::ssize_t>(c)) =
                std::complex<double>{static_cast<double>(std::real(value)),
                                     static_cast<double>(std::imag(value))};
        }
    }
    return out;
}

py::dict materialModelTensors(const std::string& model,
                              Real wavelengthUm,
                              py::object parameters) {
    const rcwa::Material material =
        builtinMaterialModelFromObject("material", model, parameters);
    const auto [epsilon, mu] = material.tensors(wavelengthUm);
    py::dict out;
    out[py::str("epsilon")] = tensorToArray(epsilon);
    out[py::str("mu")] = tensorToArray(mu);
    return out;
}

py::dict materialModelTensorsBatch(const std::string& model,
                                   py::object wavelengths,
                                   py::object parameters) {
    const auto wavelengthValues = realVectorFromObject(
        wavelengths,
        "wavelengths_um",
        true);
    const rcwa::Material material =
        builtinMaterialModelFromObject("material", model, parameters);
    py::array_t<std::complex<double>> epsilon({
        static_cast<py::ssize_t>(wavelengthValues.size()),
        py::ssize_t{3},
        py::ssize_t{3}});
    py::array_t<std::complex<double>> mu({
        static_cast<py::ssize_t>(wavelengthValues.size()),
        py::ssize_t{3},
        py::ssize_t{3}});
    auto epsilonView = epsilon.mutable_unchecked<3>();
    auto muView = mu.mutable_unchecked<3>();
    {
        py::gil_scoped_release release;
        for (std::size_t index = 0; index < wavelengthValues.size(); ++index) {
            const auto [epsTensor, muTensor] =
                material.tensors(wavelengthValues[index]);
            for (std::size_t row = 0; row < 3; ++row) {
                for (std::size_t column = 0; column < 3; ++column) {
                    const Complex epsValue = epsTensor(row, column);
                    const Complex muValue = muTensor(row, column);
                    epsilonView(
                        static_cast<py::ssize_t>(index),
                        static_cast<py::ssize_t>(row),
                        static_cast<py::ssize_t>(column)) =
                        std::complex<double>{
                            static_cast<double>(std::real(epsValue)),
                            static_cast<double>(std::imag(epsValue))};
                    muView(
                        static_cast<py::ssize_t>(index),
                        static_cast<py::ssize_t>(row),
                        static_cast<py::ssize_t>(column)) =
                        std::complex<double>{
                            static_cast<double>(std::real(muValue)),
                            static_cast<double>(std::imag(muValue))};
                }
            }
        }
    }
    py::dict out;
    out[py::str("epsilon")] = std::move(epsilon);
    out[py::str("mu")] = std::move(mu);
    return out;
}

py::array_t<Real> materialTensorComponentRatio(const std::string& model,
                                               py::object wavelengths,
                                               py::object parameters,
                                               std::array<int, 2> numerator,
                                               std::array<int, 2> denominator) {
    const auto wavelengthValues = realVectorFromObject(wavelengths, "wavelengths_um", true);
    const rcwa::Material material = builtinMaterialModelFromObject("material", model, parameters);
    std::vector<Real> values;
    { py::gil_scoped_release release;
      values = rcwa::materialTensorComponentRatio(material, wavelengthValues, numerator, denominator); }
    py::array_t<Real> result(values.size());
    std::copy(values.begin(), values.end(), result.mutable_data());
    return result;
}

Simulation newSimulation(py::object lattice, py::object orders) {
    return Simulation(std::move(lattice), std::move(orders));
}

}

void bindRcwaCpp(py::module_& m) {
    bindRcwaSparse(m);
    bindRcwaModes(m);
    bindRcwaAnalysis(m);
    rcwaPy::bindPreparedStack(m);
    py::class_<Simulation>(m, "Simulation")
        .def("prepareStack", &Simulation::prepareStack,
             py::arg("Wavelength") = py::none(), py::arg("Theta") = py::none(), py::arg("Phi") = py::none())
        .def("setMaterial",
             &Simulation::setMaterial,
             py::arg("Name"),
             py::arg("Epsilon"),
             py::arg("Mu") = py::none())
        .def("setMaterialModel",
             [](Simulation& self,
                const std::string& name,
                const std::string& model,
                py::object parameters) {
                 self.setMaterialModel(name, model, parameters);
             },
             py::arg("Name"),
             py::arg("Model"),
             py::arg("Parameters") = py::none())
        .def("setPMLMaterial",
             &Simulation::setPmlMaterial,
             py::arg("Name"),
             py::arg("BaseMaterial"),
             py::arg("StretchX") = Complex{1.0, 0.0},
             py::arg("StretchY") = Complex{1.0, 0.0},
             py::arg("StretchZ") = Complex{1.0, 0.0})
        .def("setMaterialNK",
             &Simulation::setMaterialNk,
             py::arg("Name"),
             py::arg("Path"),
             py::arg("WavelengthUnit") = "um",
             py::arg("Extrapolation") = "error")
        .def("setSuperstrate", &Simulation::setSuperstrate, py::arg("Material"))
        .def("setSubstrate", &Simulation::setSubstrate, py::arg("Material"))
        .def("addLayer",
             &Simulation::addLayer,
             py::arg("Name"),
             py::arg("Thickness"),
             py::arg("Material"))
        .def("addConductorLayer", &Simulation::addConductorLayer,
             py::arg("Name"), py::arg("Thickness"), py::arg("Boundary") = "PEC")
        .def("addConductorAperture", &Simulation::addConductorAperture,
             py::arg("Layer"), py::arg("Material"), py::arg("Center"), py::arg("Widths"),
             py::arg("ModeOrders") = std::pair<int, int>{0, 0})
        .def("setRegionCircle",
             &Simulation::setRegionCircle,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Radius"),
             py::arg("Rectangles") = 10)
        .def("setRegionRectangle",
             &Simulation::setRegionRectangle,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("Halfwidths"))
        .def("setRegionSegments",
             &Simulation::setRegionSegments,
             py::arg("Layer"),
             py::arg("Segments"),
             py::arg("Axis") = "X")
        .def("setRegionPolygon",
             &Simulation::setRegionPolygon,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("Vertices"))
        .def("setRegionPolygons",&Simulation::setRegionPolygons,py::arg("Regions"),
             py::kw_only(),py::arg("Replace")=false,
             "Atomically apply polygon dictionaries {Layer,Material,Vertices}; coordinates in um. "
             "Replace clears prior regions only in touched layers. Later entries win overlaps.")
        .def("GDS",[](Simulation& self,py::object filename,py::dict mapping,
                            py::object cell,py::object window,py::object center,
                            std::array<Real,2> offset,Real angle,Real scale,Real tolerance,
                            bool replace,std::size_t maxPolygons,std::size_t maxInstances) {
            const auto reader=py::module_::import("sRCWA.gds").attr("readGDS");
            const auto layout=reader(filename,py::arg("Cell")=cell,py::arg("Layers")=mapping.attr("keys")(),
                py::arg("Window")=window,py::arg("Center")=center,py::arg("Offset")=offset,
                py::arg("Angle")=angle,py::arg("Scale")=scale,py::arg("Tolerance")=tolerance,
                py::arg("MaxPolygons")=maxPolygons,py::arg("MaxInstances")=maxInstances);
            return layout.attr("applyTo")(py::cast(&self,py::return_value_policy::reference),mapping,
                                          py::arg("Replace")=replace);
        },py::arg("Filename"),py::arg("Mapping"),py::kw_only(),py::arg("Cell")=py::none(),
          py::arg("Window")=py::none(),py::arg("Center")=py::none(),
          py::arg("Offset")=std::array<Real,2>{0,0},py::arg("Angle")=0.,py::arg("Scale")=1.,
          py::arg("Tolerance")=1e-3,py::arg("Replace")=false,
          py::arg("MaxPolygons")=100000,py::arg("MaxInstances")=100000,
          "Read GDSII and atomically map (GDS layer,datatype) to (RCWA layer,material). "
          "Units are converted to um. Periods, materials and z layers must already exist.")
        .def("setRegionFunction", &Simulation::setRegionFunction,
             py::arg("Layer"), py::arg("Material"), py::arg("X"), py::arg("Lower"), py::arg("Upper"),
             py::kw_only(), py::arg("Samples") = 129,
             py::arg("Center") = std::array<Real, 2>{0, 0}, py::arg("Angle") = 0.)
        .def("setRegionEllipse",
             &Simulation::setRegionEllipse,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("Radii"),
             py::arg("Vertices") = 96)
        .def("setRegionRegularPolygon",
             &Simulation::setRegionRegularPolygon,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("Sides"),
             py::arg("Radius"))
        .def("setRegionCross",
             &Simulation::setRegionCross,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("ArmLength"),
             py::arg("ArmWidth"))
        .def("setRegionRing",
             &Simulation::setRegionRing,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("HoleMaterial"),
             py::arg("Center"),
             py::arg("OuterRadius"),
             py::arg("InnerRadius"))
        .def("setRegionRoundedRectangle",
             &Simulation::setRegionRoundedRectangle,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("Halfwidths"),
             py::arg("CornerRadius"),
             py::arg("VerticesPerCorner") = 16)
        .def("setRegionCapsule",
             &Simulation::setRegionCapsule,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("Length"),
             py::arg("Radius"),
             py::arg("VerticesPerCap") = 32)
        .def("setRegionTrapezoid", &Simulation::setRegionTrapezoid,
             py::arg("Layer"), py::arg("Material"), py::arg("Center"),
             py::arg("Angle"), py::arg("BottomWidth"), py::arg("TopWidth"),
             py::arg("Height"))
        .def("setExcitationPlanewave",
             &Simulation::setExcitationPlanewave,
             py::arg("Angles"),
             py::arg("sAmplitude") = Complex{1.0, 0.0},
             py::arg("pAmplitude") = Complex{0.0, 0.0},
             py::arg("Order") = 0, py::kw_only(), py::arg("FromBottom") = false)
        .def("setFieldReconstruction", &Simulation::setFieldReconstruction, py::arg("Method"))
        .def("setSymmetry", &Simulation::setSymmetry,
             py::arg("X")=py::none(), py::arg("Y")=py::none(),
             py::arg("Polarization")=py::none(), py::arg("Automatic")=true)
        .def("setCache", &Simulation::setCache, py::arg("Directory")="", py::arg("ReadOnly")=false)
        .def("setSparseProducts", &Simulation::setSparseProducts, py::arg("Enabled")=true)
        .def("setMatrixMemory", &Simulation::setMatrixMemory, py::arg("BudgetBytes")=0)
        .def("setFieldMemory", &Simulation::setFieldMemory, py::arg("BudgetBytes")=0,
             py::kw_only(), py::arg("Directory")="", py::arg("BlockSize")=128)
        .def("setScatteringMemory", &Simulation::setScatteringMemory, py::arg("BudgetBytes")=0,
             py::arg("Directory")="", py::arg("BlockSize")=128)
        .def("computationInfo", &Simulation::getComputationInfo)
        .def("setWavelength", &Simulation::setWavelength, py::arg("Wavelength"))
        .def("prepareResonance", &Simulation::prepareResonance,
             py::arg("ReferenceWavelength")=py::none(),py::kw_only(),
             py::arg("MaterialModels")=py::dict(),py::arg("Subdivisions")=1)
        .def("blochModes", &Simulation::blochModes, py::arg("BlochVector")=std::array<Complex,2>{}, py::arg("Wavelength")=py::none(), py::arg("Branch")=0)
        .def("thermalBody", &Simulation::thermalBody, py::arg("Shift")=std::array<Real,2>{},
             "Snapshot this existing electromagnetic model for thermal exchange; coordinates remain global +z.")
        .def("layerEigenmodes", &Simulation::layerEigenmodes, py::arg("Layer"), py::arg("BlochVector")=std::array<Complex,2>{}, py::arg("Wavelength")=py::none())
        .def("bandStructure", &Simulation::trackBands, py::arg("Wavelengths"), py::arg("BlochVectors"), py::arg("Branch")=0, py::arg("Track")=true, py::arg("Unwrap")=true, py::arg("DegeneracyTolerance")=1e-7, py::arg("MinimumOverlap")=.5, py::arg("TrackingAxis")="Wavelength")
        .def("setHarmonicRanges", &Simulation::setHarmonicRanges, py::arg("X"), py::arg("Y")=std::array<int,2>{0,0})
        .def("setHarmonicOrders",
             &Simulation::setHarmonicOrders,
             py::arg("OrderX"),
             py::arg("OrderY"), py::kw_only(), py::arg("Truncation")="Parallelogramic")
        .def("setGeometrySampling",
             &Simulation::setGeometrySampling,
             py::arg("SamplesX") = 0,
             py::arg("SamplesY") = 0,
             "Set the midpoint grid used to sample general patterned geometry. "
             "(0, 0) selects the harmonic-order-based automatic grid.")
        .def("setFourierConvergenceOptions",
             &Simulation::setFourierConvergenceOptions,
             py::arg("PolarizationDecomposition") = false,
             py::arg("PolarizationBasis") = "VectorField",
             py::arg("SubpixelSmoothing") = false,
             py::arg("LanczosSmoothing") = false,
             py::arg("LanczosPower") = 1,
             py::arg("LanczosWidth") = 1.0,
             py::arg("Resolution") = 8,
             py::arg("AnalyticCircularGeometry") = false,
             py::arg("LiOrder") = "YThenX",
             py::arg("LiOrders") = py::none(),
             "Configure Fourier factorization and convergence controls. "
             "AnalyticCircularGeometry uses the exact disk transform when a "
             "patterned layer contains circles only.")
        .def("harmonicBasis",
             &Simulation::getHarmonicBasis)
        .def("wavevectorMatrices",
             &Simulation::getWavevectorMatrices,
             py::arg("Wavelength") = py::none(),
             py::arg("Theta") = py::none(),
             py::arg("Phi") = py::none())
        .def("layerFourierMatrices",
             &Simulation::getLayerFourierMatrices,
             py::arg("Layer"),
             py::arg("Wavelength") = py::none())
        .def("layerModes",
             &Simulation::getLayerModes,
             py::arg("Layer"),
             py::arg("Wavelength") = py::none(),
             py::arg("Theta") = py::none(),
             py::arg("Phi") = py::none())
        .def("findAbsorptivityPeak",
             &Simulation::findAbsorptivityPeak,
             py::arg("WavelengthBracket"),
             py::arg("Polarization"),
             py::arg("Theta") = py::none(),
             py::arg("Phi") = py::none(),
             py::arg("GridPoints") = 65,
             py::arg("Refinements") = 5,
             py::arg("Workers") = 1)
        .def("precomputeLayerCache",
             &Simulation::precomputeLayerCache,
             py::arg("Layer") = py::none(),
             py::arg("Wavelength") = py::none())
        .def("layerCacheInfo",
             &Simulation::getLayerCacheInfo,
             py::arg("Layer") = py::none())
        .def("incidentSpectrum", &Simulation::getIncidentSpectrum,
             py::arg("Wavelengths"), py::arg("Workers")=1)
        .def("spectrum",
             &Simulation::getSpectrum,
             py::arg("Wavelengths"),
             py::arg("Polarizations") = py::none(),
             py::arg("Workers") = 1)
        .def("spectrumWithPerfectBoundary",
             &Simulation::getSpectrumWithPerfectBoundary,
             py::arg("Wavelength"),
             py::arg("Boundary"),
             py::arg("Theta") = py::none(),
             py::arg("Phi") = py::none())
        .def("powerFlux",
             &Simulation::getPowerFlux,
             py::arg("Layer"),
             py::arg("zOffset") = 0.0,
             "Signed forward/backward cell-averaged flux in Layer at zOffset.")
        .def("powerFluxByOrder",&Simulation::getPowerFluxByOrder,py::arg("Layer"),py::arg("zOffset")=0.0)
        .def("sheetResponse",&Simulation::sheetResponse,py::arg("Sheets"),py::arg("Wavelength")=py::none(),
             py::arg("ReturnS")=false)
        .def("opticalForce",&Simulation::opticalForce,py::arg("Wavelength")=py::none(),
             py::kw_only(),py::arg("Upper")=py::none(),py::arg("Lower")=py::none(),
             py::arg("UpperZ")=0,py::arg("LowerZ")=0)
        .def("dipoleRadiation",&Simulation::dipoleRadiation,py::arg("Source"),py::arg("Wavelength"),
             py::kw_only(),py::arg("SourceBlochPoints"),py::arg("Side")="top",py::arg("NA")=1.)
        .def("diffractionAmplitudes",&Simulation::getDiffractionAmplitudes,py::arg("Wavelength")=py::none())
        .def("diffractionMueller",&Simulation::getDiffractionMueller,
             py::arg("Wavelength")=py::none(),py::arg("FromBottom")=false,
             py::arg("IncidentOrder")=std::array<int,2>{0,0},
             "Per-order power Mueller matrices for Stokes [I,Q,U,V] in local [s,p] coordinates. "
             "Q=|s|^2-|p|^2, U=2Re(conj(s)*p), V=2Im(conj(s)*p). "
             "Unpolarized unit input is [1,0,0,0]. Lossless evanescent orders return zero; "
             "absorbing output ports return NaN. FromBottom=None evaluates both incidence sides.")
        .def("diffractionJones",&Simulation::getDiffractionJones,
             py::arg("Wavelength")=py::none(), py::arg("FromBottom")=false,
             py::arg("IncidentOrder")=std::array<int,2>{0,0},
             "Return the complete 2x2 (output s/p, input TE/TM) Jones matrix "
             "for every reflected and transmitted diffraction order. "
             "FromBottom=None samples both incidence ports with one prepared stack.")
        .def("repeatedSParameters", &Simulation::getRepeatedSParameters,
             py::arg("Repetitions"), py::arg("Wavelength")=py::none(),
             "Repeat the finite cell with logarithmic S-matrix cascading; exterior materials must match.")
        .def("materialAt",&Simulation::getMaterialAt,py::arg("Position"),py::arg("Wavelength")=py::none())
        .def("materialGrid",&Simulation::getMaterialGrid,py::arg("Wavelength")=py::none(),py::kw_only(),
             py::arg("Plane")="auto",py::arg("Bounds")=py::none(),py::arg("Points")=py::none(),py::arg("fixed_um")=py::none())
        .def("powerDensity",&Simulation::getPowerDensity,py::arg("Position"),py::arg("Wavelength")=py::none())
        .def("excitedPowerDensity", &Simulation::getExcitedPowerDensity,
             py::arg("Excitation"), py::arg("Points"), py::arg("Wavelength")=py::none())
        .def("excitedLayerAbsorption", &Simulation::getExcitedLayerAbsorption,
             py::arg("Excitation"), py::arg("Wavelength")=py::none(), py::kw_only(),
             py::arg("Quadrature")=std::array<int,3>{10,10,16}, py::arg("LayerQuadrature")=py::none(),
             py::arg("Subdivisions")=std::array<int,3>{1,1,1}, py::arg("ReturnDensity")=false,
             py::arg("MaxRefinements")=0, py::arg("AbsoluteTolerance")=1e-8,
             py::arg("RelativeTolerance")=1e-4)
        .def("powerDensityGrid",&Simulation::getPowerDensityGrid,py::arg("Wavelength")=py::none(),py::kw_only(),
             py::arg("Plane")=py::str("auto"),py::arg("Bounds")=py::none(),py::arg("Points")=py::none(),py::arg("fixed_um")=py::none())
        .def("layerAbsorption",&Simulation::getLayerAbsorption,py::arg("Wavelength")=py::none(),
             py::arg("Quadrature")=std::array<int,3>{10,10,16}, py::kw_only(),
             py::arg("LayerQuadrature")=py::none(), py::arg("Subdivisions")=std::array<int,3>{1,1,1},
              py::arg("ReturnDensity")=false, py::arg("MaxRefinements")=0,
              py::arg("AbsoluteTolerance")=1e-8, py::arg("RelativeTolerance")=1e-4)
        .def("sourceObservables",&Simulation::sourceObservables,py::arg("Sources"),
             py::arg("Wavelength")=py::none(),py::kw_only(),py::arg("SourceBloch")=std::array<Real,2>{},
             py::arg("Quadrature")=std::array<int,3>{10,10,16},py::arg("LayerQuadrature")=py::none(),
             py::arg("Subdivisions")=std::array<int,3>{1,1,1},py::arg("ReturnDensity")=false,
             py::arg("ReferenceSelf")=false,py::arg("SourceBlochPoints")=std::array<int,2>{},
             py::arg("MaxRefinements")=0,py::arg("AbsoluteTolerance")=1e-8,
             py::arg("RelativeTolerance")=1e-4)
        .def("diffractionOrders",
             &Simulation::getDiffractionOrders,
             py::arg("Wavelengths"),
             py::arg("Polarizations") = py::none(),
             py::arg("Workers") = 1)
        .def("diffractionOrdersWithPerfectBoundary",
             &Simulation::getDiffractionOrdersWithPerfectBoundary,
             py::arg("Wavelength"),
             py::arg("Boundary"),
             py::arg("Theta") = py::none(),
             py::arg("Phi") = py::none())
        .def("spectrumForAngles",
             &Simulation::getSpectrumForAngles,
             py::arg("Wavelengths"),
             py::arg("Angles"),
             py::arg("Polarizations") = py::none(),
             py::arg("Phi") = 0.0,
             py::arg("Workers") = 1)
        .def("spectrumAndThermalForAngles",
             &Simulation::getSpectrumAndDirectionalThermalChannelsForAngles,
             py::arg("Wavelengths"),
             py::arg("Angles"),
             py::arg("Polarizations") = py::none(),
             py::arg("Phi") = 0.0,
             py::arg("Workers") = 1)
        .def("diffractionOrdersForAngles",
             &Simulation::getDiffractionOrdersForAngles,
             py::arg("Wavelengths"),
             py::arg("Angles"),
             py::arg("Polarizations") = py::none(),
             py::arg("Phi") = 0.0,
             py::arg("Workers") = 1)
        .def("spectrumForPairs",
             &Simulation::getSpectrumForAnglePolarizationPairs,
             py::arg("Wavelengths"),
             py::arg("Angles"),
             py::arg("Polarizations"),
             py::arg("Phi") = 0.0,
             py::arg("Workers") = 1)
        .def("diffractionOrdersForPairs",
             &Simulation::getDiffractionOrdersForAnglePolarizationPairs,
             py::arg("Wavelengths"),
             py::arg("Angles"),
             py::arg("Polarizations"),
             py::arg("Phi") = 0.0,
             py::arg("Workers") = 1)
        .def("S",
             &Simulation::getS,
             py::arg("Wavelength"),
             py::arg("Theta") = py::none(),
             py::arg("Phi") = py::none())
        .def("sParametersWithPerfectBoundary",
             &Simulation::getSParametersWithPerfectBoundary,
             py::arg("Wavelength"),
             py::arg("Boundary"),
             py::arg("Theta") = py::none(),
             py::arg("Phi") = py::none())
        .def("sParametersAnalyticContinuation",
             &Simulation::getSParametersAnalyticContinuation,
             py::arg("Wavelength"),
             py::arg("BlochWavevector"),
             "Return the complete unnormalized amplitude S matrix at a direct "
             "Bloch wavevector (kx*a_x/(2*pi), ky*a_y/(2*pi)).")
        .def("zeroOrderAmplitudes",
             &Simulation::getZeroOrderAmplitudes,
             py::arg("Wavelengths"),
             py::arg("Theta") = py::none(),
             py::arg("Phi") = py::none(),
             py::arg("Workers") = 1)
        .def("directionalThermalChannels",
             &Simulation::getDirectionalThermalChannels,
             py::arg("Wavelengths"),
             py::arg("Theta") = py::none(),
             py::arg("Phi") = py::none(),
             py::arg("Workers") = 1,
             py::arg("Polarizations") = py::none())
         .def("excitedFieldGrid", &Simulation::getExcitedFieldGrid,
             py::arg("Excitation"), py::arg("Wavelength")=py::none(),
             py::arg("Components")=py::str("E"), py::kw_only(),
             py::arg("Plane")=py::str("auto"), py::arg("Bounds")=py::none(),
             py::arg("Points")=py::none(), py::arg("fixed_um")=py::none(), py::arg("Workers")=0,
             py::arg("SamplePoints")=py::none())
         .def("fields", &Simulation::getFields,
             py::arg("x"), py::arg("y"), py::arg("z"),
             "Return (E, H) at global coordinates (x, y, z) in micrometers. "
             "Each vector is a complex NumPy array of shape (3,) in Cartesian order. "
             "Uses the current wavelength, full plane-wave excitation and field reconstruction. "
             "H uses the same normalized magnetic-field scale as fieldGrid.")
         .def("fieldGrid",
             &Simulation::getFieldGridAutomatic,
             py::arg("Wavelength") = py::none(),
             py::arg("Components") = py::str("E"),
             py::kw_only(),
             py::arg("Plane") = py::str("auto"),
             py::arg("Bounds") = py::none(),
             py::arg("Points") = py::none(),
             py::arg("fixed_um") = py::none(),
             py::arg("Padding") = py::none(),
             py::arg("Polarization") = py::none(),
             py::arg("Theta") = py::none(),
             py::arg("Phi") = py::none(),
             py::arg("Workers") = 0,
             "Return a plot-ready field grid with geometry-aware defaults and named "
             "component/coordinate views. The current excitation is inherited.");

    m.def("solveForwardReverseSpectrum", &Simulation::forwardReverseSpectrum,
        py::arg("simulation"), py::arg("wavelengths"), py::arg("polarizations"),
        py::arg("angles"), py::arg("phi"), py::arg("workers_per_angle")=0);

    m.def("sourceResponseMatrix",
        [](const Simulation& simulation, py::list sources, Real wavelength, Real offset,
           int quadrature, std::array<Complex, 2> bloch, std::array<int, 2> points, int workers) {
            const auto result = simulation.sourceResponse(sources, wavelength, offset,
                                                           quadrature, bloch, points, workers);
            py::array_t<Complex> out({static_cast<py::ssize_t>(result.rows()),
                                      static_cast<py::ssize_t>(result.cols())});
            std::copy(result.data().begin(), result.data().end(), out.mutable_data());
            return out;
        }, py::arg("simulation"), py::arg("sources"), py::kw_only(),
        py::arg("wavelength"), py::arg("plane_offset"), py::arg("quadrature")=16,
        py::arg("bloch")=std::array<Complex, 2>{},
        py::arg("bloch_points")=std::array<int, 2>{}, py::arg("workers")=1);

    py::enum_<rcwa::PerfectBoundary>(m, "PerfectBoundary")
        .value("PEC", rcwa::PerfectBoundary::PEC)
        .value("PMC", rcwa::PerfectBoundary::PMC)
        .export_values();

    m.def(
        "new",
        &newSimulation,
        py::arg("Lattice") = py::float_(1.0),
        py::arg("Orders") = py::none(),
        "Create the single simulation interface. Add every finite layer with "
        "addLayer. A layer remains uniform when it has no regions and becomes "
        "patterned when setRegion... is called. Orders=(Nx, Ny) always uses "
        "the RETICOLO rectangular harmonic basis and ordered-Li formulation.");

    m.def(
        "materialModelTensors",
        &materialModelTensors,
        py::arg("Model"),
        py::arg("Wavelength_um"),
        py::arg("Parameters") = py::none(),
        "Evaluate a built-in material model at one wavelength and return epsilon/mu tensors.");

    m.def(
        "materialModelTensorsBatch",
        &materialModelTensorsBatch,
        py::arg("Model"),
        py::arg("Wavelengths_um"),
        py::arg("Parameters") = py::none(),
        "Evaluate a built-in material model for a wavelength array in one native call.");

    m.def("materialTensorComponentRatio", &materialTensorComponentRatio,
          py::arg("Model"), py::arg("Wavelengths_um"), py::arg("Parameters") = py::none(),
          py::arg("Numerator") = std::array<int, 2>{0, 2},
          py::arg("Denominator") = std::array<int, 2>{0, 0},
          "Evaluate a built-in material tensor component ratio in one native batch.");

    m.def("wavelengthGrid", &wavelengthGrid, py::arg("start_um"), py::arg("stop_um"), py::arg("points"));
}
