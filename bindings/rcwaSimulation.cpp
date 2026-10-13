#include "rcwa/computation.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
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

namespace py = pybind11;

namespace {

using rcwa::Complex;
using rcwa::DirectionalThermalChannelResult;
using rcwa::FieldComponent;
using rcwa::FieldGridResult;
using rcwa::FieldPlane;
using rcwa::FieldPlaneBounds;
using rcwa::FieldPlaneRequest;
using rcwa::FieldPlaneResult;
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

py::list diffractionJonesList(const std::vector<rcwa::DiffractionJonesResult>& values) {
    const auto array = [](const auto& values, int rows) {
        py::array_t<Complex> out({rows, 2});
        std::copy(values.begin(), values.end(), out.mutable_data());
        return out;
    };
    py::list out;
    for (const auto& r : values) {
        py::dict row;
        row["order"] = py::make_tuple(r.order.m, r.order.n);
        row["from_bottom"] = r.fromBottom;
        row["port"] = (r.reflected == r.fromBottom) ? "bottom" : "top";
        row["side"] = r.reflected ? "reflection" : "transmission";
        row["k"] = py::cast(r.kNormalized);
        row["Jones"] = array(r.jones, 2);
        row["power_Jones"] = array(r.powerJones, 2);
        row["E"] = array(r.electric, 3);
        row["H"] = array(r.magnetic, 3);
        row["efficiency"] = py::cast(r.efficiency);
        py::array_t<Real> power({2, 2});
        std::copy(r.polarizationEfficiency.begin(), r.polarizationEfficiency.end(), power.mutable_data());
        row["polarization_efficiency"] = std::move(power);
        row["efficiency_TE"] = py::make_tuple(r.polarizationEfficiency[0], r.polarizationEfficiency[1]);
        row["efficiency_TM"] = py::make_tuple(r.polarizationEfficiency[2], r.polarizationEfficiency[3]);
        row["propagating"] = r.propagating;
        row["theta_deg"] = r.thetaDeg;
        row["phi_deg"] = r.phiDeg;
        out.append(std::move(row));
    }
    return out;
}

py::array_t<std::complex<double>> tensorToArray(const rcwa::Tensor3& tensor);

// One coordinate layout for material and power-density grids.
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

template <typename T>
void writeUnaligned(char* row, std::size_t offset, const T& value) {
    std::memcpy(row + offset, &value, sizeof(T));
}

void writeNumpyText(char* row, std::size_t offset, std::string_view text, std::size_t width) {
    for (std::size_t i = 0; i < width; ++i) {
        const std::uint32_t codepoint =
            i < text.size() ? static_cast<std::uint8_t>(text[i]) : 0;
        writeUnaligned(row, offset + i * sizeof(std::uint32_t), codepoint);
    }
}

std::vector<Real> realVectorFromObject(
    py::handle values,
    const char* label,
    bool requirePositiveValues = false) {
    py::array_t<Real, py::array::c_style | py::array::forcecast> arr(
        py::reinterpret_borrow<py::object>(values));
    const py::buffer_info buffer = arr.request();
    if (buffer.ndim != 1) {
        throw std::invalid_argument(
            std::string(label) + " must be a one-dimensional real array");
    }
    std::vector<Real> out(static_cast<std::size_t>(buffer.shape[0]));
    const auto view = arr.unchecked<1>();
    for (py::ssize_t index = 0; index < arr.size(); ++index) {
        const Real value = view(index);
        if (!std::isfinite(value) ||
            (requirePositiveValues && !(value > Real{0.0}))) {
            throw std::invalid_argument(
                std::string(label) + " must contain only finite" +
                (requirePositiveValues ? " positive" : "") + " values");
        }
        out[static_cast<std::size_t>(index)] = value;
    }
    return out;
}

const char* fourierFormulationName(rcwa::FourierFormulation formulation) {
    switch (formulation) {
    case rcwa::FourierFormulation::Default:
        return "Default";
    case rcwa::FourierFormulation::PolBasisVL:
        return "PolBasisVL";
    case rcwa::FourierFormulation::PolBasisNV:
        return "PolBasisNV";
    case rcwa::FourierFormulation::PolBasisJones:
        return "PolBasisJones";
    case rcwa::FourierFormulation::Kottke:
        return "Kottke";
    }
    return "Default";
}

const char* tensorFactorizationApplicabilityName(
    rcwa::TensorFactorizationApplicability applicability) {
    switch (applicability) {
    case rcwa::TensorFactorizationApplicability::Unknown:
        return "Unknown";
    case rcwa::TensorFactorizationApplicability::NotApplicable:
        return "NotApplicable";
    case rcwa::TensorFactorizationApplicability::CoordinateAligned:
        return "CoordinateAligned";
    case rcwa::TensorFactorizationApplicability::CurvedOrOblique:
        return "CurvedOrOblique";
    }
    return "Unknown";
}

struct Region {
    enum class Shape {
        Circle,
        Rectangle,
        Polygon,
        Native,
    };

    Shape shape{Shape::Circle};
    std::string material;
    Real x{};
    Real y{};
    Real angleDeg{};
    Real radius{};
    Real halfwidthX{};
    Real halfwidthY{};
    int reticoloRectangleCount{10};
    std::vector<rcwa::Vec2> vertices;
    std::optional<rcwa::PatternRegion> native;
};

struct Layer {
    struct Aperture {
        std::string material;
        rcwa::ConductorAperture geometry;
    };
    std::optional<rcwa::PerfectBoundary> conductorBoundary;
    std::vector<Aperture> apertures;
    std::string name;
    Real thicknessUm{};
    std::string background;
    std::vector<Region> regions;
    mutable std::shared_ptr<const rcwa::PrecomputedPeriodicLayer2D> cachedPrecomputed;
    mutable std::shared_ptr<const rcwa::PatternedLayer2DGeometryCache> cachedGeometry;
    mutable std::set<std::string> cachedMaterialDependencies;
    mutable std::mutex cacheMutex;

    Layer() = default;

    Layer(std::string layerName, Real thickness, std::string material)
        : name(std::move(layerName)), thicknessUm(thickness), background(std::move(material)) {}

    Layer(const Layer& other)
        : conductorBoundary(other.conductorBoundary), apertures(other.apertures), name(other.name),
          thicknessUm(other.thicknessUm),
          background(other.background),
          regions(other.regions) {
        std::lock_guard<std::mutex> lock(other.cacheMutex);
        cachedPrecomputed = other.cachedPrecomputed;
        cachedGeometry = other.cachedGeometry;
        cachedMaterialDependencies = other.cachedMaterialDependencies;
    }

    Layer& operator=(const Layer& other) {
        if (this == &other) {
            return *this;
        }
        std::scoped_lock lock(cacheMutex, other.cacheMutex);
        name = other.name;
        conductorBoundary = other.conductorBoundary;
        apertures = other.apertures;
        thicknessUm = other.thicknessUm;
        background = other.background;
        regions = other.regions;
        cachedPrecomputed = other.cachedPrecomputed;
        cachedGeometry = other.cachedGeometry;
        cachedMaterialDependencies = other.cachedMaterialDependencies;
        return *this;
    }

    Layer(Layer&& other) noexcept
        : conductorBoundary(other.conductorBoundary), apertures(std::move(other.apertures)), name(std::move(other.name)),
          thicknessUm(other.thicknessUm),
          background(std::move(other.background)),
          regions(std::move(other.regions)) {
        std::lock_guard<std::mutex> lock(other.cacheMutex);
        cachedPrecomputed = std::move(other.cachedPrecomputed);
        cachedGeometry = std::move(other.cachedGeometry);
        cachedMaterialDependencies = std::move(other.cachedMaterialDependencies);
    }

    Layer& operator=(Layer&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        std::scoped_lock lock(cacheMutex, other.cacheMutex);
        name = std::move(other.name);
        conductorBoundary = other.conductorBoundary;
        apertures = std::move(other.apertures);
        thicknessUm = other.thicknessUm;
        background = std::move(other.background);
        regions = std::move(other.regions);
        cachedPrecomputed = std::move(other.cachedPrecomputed);
        cachedGeometry = std::move(other.cachedGeometry);
        cachedMaterialDependencies = std::move(other.cachedMaterialDependencies);
        return *this;
    }
};

struct PreparedSimulation {
    rcwa::PreparedStackSolver solver;
    std::vector<std::string> layerNames;
    Polarization polarization;
    rcwa::PlaneWaveExcitation excitation;

    void save(const std::filesystem::path& path) const {
        std::ostringstream metadata;
        metadata.imbue(std::locale::classic());
        metadata << std::setprecision(std::numeric_limits<Real>::max_digits10)
                 << "rcwa-python-prepared-1 " << int(polarization) << ' '
                 << excitation.sAmplitude.real() << ' ' << excitation.sAmplitude.imag() << ' '
                 << excitation.pAmplitude.real() << ' ' << excitation.pAmplitude.imag() << ' '
                 << excitation.fromBottom << ' ' << excitation.order.m << ' ' << excitation.order.n << ' '
                 << layerNames.size();
        for (const auto& name:layerNames) metadata << ' ' << std::quoted(name);
        solver.save(path,metadata.str());
    }
    static PreparedSimulation load(const std::filesystem::path& path) {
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
};

class Simulation {
public:
    static void bindPreparedStack(py::module_& m);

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
        if (method == "Fourier") mFieldReconstruction = rcwa::FieldReconstruction::Fourier;
        else if (method == "Continuous") mFieldReconstruction = rcwa::FieldReconstruction::Continuous;
        else throw std::invalid_argument("Field reconstruction must be Fourier or Continuous");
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
        if ((budget && budget<4096) || !block)
            throw std::invalid_argument("BudgetBytes must be zero or >=4096; BlockSize must be positive");
        mComputation.scatteringMemory={budget,block,directory};
    }
    void setFieldMemory(std::size_t budget, const std::filesystem::path& directory, std::size_t block) {
        if ((budget && budget<4096) || !block)
            throw std::invalid_argument("BudgetBytes must be zero or >=4096; BlockSize must be positive");
        mComputation.fieldMemory={budget,block,directory};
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
            rcwa::pmlMaterial(
                requireMaterial(baseMaterial), stretchX, stretchY, stretchZ, name));
    }

    void setMaterialNk(const std::string& name,
                       const std::filesystem::path& path,
                       std::string wavelengthUnit,
                       std::string extrapolation) {
        wavelengthUnit = lowercase(std::move(wavelengthUnit));
        Real wavelengthScaleToUm{};
        if (wavelengthUnit == "um") {
            wavelengthScaleToUm = Real{1};
        } else if (wavelengthUnit == "nm") {
            wavelengthScaleToUm = Real{1e-3};
        } else if (wavelengthUnit == "m") {
            wavelengthScaleToUm = Real{1e6};
        } else {
            throw std::invalid_argument("WavelengthUnit must be 'um', 'nm', or 'm'");
        }

        extrapolation = lowercase(std::move(extrapolation));
        rcwa::MaterialExtrapolation extrapolationMode;
        if (extrapolation == "error") {
            extrapolationMode = rcwa::MaterialExtrapolation::Error;
        } else if (extrapolation == "clamp") {
            extrapolationMode = rcwa::MaterialExtrapolation::Clamp;
        } else {
            throw std::invalid_argument("Extrapolation must be 'error' or 'clamp'");
        }

        assignMaterial(
            name,
            rcwa::Material::fromNkFile(
                name, path, wavelengthScaleToUm, extrapolationMode));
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
            throw std::invalid_argument("AddConductorAperture requires a conductor layer");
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
        invalidateLayerCache(target);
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
        invalidateLayerCache(target);
    }

    void setRegionSegments(const std::string& layer,
                           py::object segments,
                           std::string axis) {
        auto& target = layerByName(layer);
        if (target.conductorBoundary) {
            throw std::invalid_argument(
                "conductor layers use AddConductorAperture, not SetRegionSegments");
        }
        axis = lowercase(std::move(axis));
        const bool alongX = axis == "x";
        if (!alongX && axis != "y") {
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
        invalidateLayerCache(target);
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

    py::dict setRegionFunction(const std::string& layer, const std::string& material,
            std::array<Real, 2> xBounds, py::object lower, py::object upper,
            int samples, std::array<Real, 2> center, Real angle) {
        requireMaterial(material);
        if (layerByName(layer).conductorBoundary)
            throw std::invalid_argument("conductor layers use AddConductorAperture, not SetRegion shapes");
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
        invalidateLayerCache(target);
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
        invalidateLayerCache(target);
    }

    void addNativeRegion(const std::string& layer, const std::string& material,
                         rcwa::PatternRegion pattern) {
        auto& target = layerByName(layer);
        Region region;
        region.shape = Region::Shape::Native;
        region.material = material;
        region.native = std::move(pattern);
        target.regions.push_back(std::move(region));
        invalidateLayerCache(target);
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

    void setRegionTriangle(const std::string& layer,
                           const std::string& material,
                           py::object center,
                           Real angle,
                           Real radius) {
        setRegionRegularPolygon(layer, material, center, angle, 3, radius);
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

    void setRegionStripe(const std::string& layer,
                         const std::string& material,
                         py::object center,
                         Real angle,
                         Real width) {
        rcwa::requirePositive(width, "stripe width");
        setRegionRectangle(
            layer,
            material,
            center,
            angle,
            py::make_tuple(Real{0.5} * std::hypot(mPeriodXUm, mPeriodYUm) + width,
                           Real{0.5} * width));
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

    void setFrequency(Real frequency) {
        if (!(frequency > 0.0)) {
            throw std::invalid_argument("frequency must be positive");
        }
        mWavelengthUm = Real{1.0} / frequency;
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
        const auto evaluate=[snapshot,models,cache,referenceWavelength](Complex k) {
            py::gil_scoped_acquire acquire;
            if (cache->frequency && (models.empty() || *cache->frequency==k)) return;
            cache->frequency.reset();
            for (const auto& item:models) {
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

    rcwa::ModeSolution getBlochModes(std::array<Complex,2> bloch,py::object wavelength,int branch) const {
        const Real w=optionalReal(wavelength,mWavelengthUm);
        auto solver=makeSolverImpl(w,mPolarization,false,true);
        return solver.getBlochModes({mPeriodXUm,mPeriodYUm},bloch[0],bloch[1],branch);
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
                auto mode=solver.getBlochModes({mPeriodXUm,mPeriodYUm},blochs[k][0],blochs[k][1],branch,false);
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
    py::dict groupVelocity(std::array<Complex,2> bloch,py::object wavelength,Real step,Real tolerance) const {
        const Real w=optionalReal(wavelength,mWavelengthUm);auto solver=makeSolverImpl(w,mPolarization,false,true);
        auto center=solver.getBlochModes({mPeriodXUm,mPeriodYUm},bloch[0],bloch[1],0,false,true);
        rcwa::GroupVelocityResult result;
        {
            py::gil_scoped_release release;
            result=rcwa::cellGroupVelocity(solver.state(),{mPeriodXUm,mPeriodYUm},bloch[0],bloch[1],center,{step,tolerance});
        }
        py::dict out;out["dispersion_velocity_over_c"]=matrixToArray(result.dispersionVelocityOverC);out["group_velocity_over_c"]=matrixToArray(result.groupVelocityOverC);out["kz_derivatives"]=matrixToArray(result.kzDerivatives);out["estimated_error"]=result.estimatedError;out["derivative_valid"]=result.derivativeValid;out["propagating"]=result.propagating;out["status"]=result.status;out["effective_indices"]=center.effectiveIndices;out["mode_vectors"]=matrixToArray(result.modeVectors);out["wavelength_um"]=w;out["bloch_vector"]=bloch;return out;
    }
    rcwa::ModeSolution getLayerEigenmodes(const std::string& layer,std::array<Complex,2> bloch,py::object wavelength) const {
        const Real w=optionalReal(wavelength,mWavelengthUm);
        std::size_t index=0;
        while(index<mLayers.size() && mLayers[index].name!=layer) ++index;
        if(index==mLayers.size()) throw std::invalid_argument("unknown layer");
        auto solver=makeSolverImpl(w,mPolarization,false,true);
        return solver.getLayerEigenmodes(index,{mPeriodXUm,mPeriodYUm},bloch[0],bloch[1]);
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
        polarizationBasis = lowercase(std::move(polarizationBasis));
        if (polarizationBasis == "vectorfield" || polarizationBasis == "vl") {
            options.polarizationBasis = rcwa::PolarizationBasis::VectorField;
        } else if (polarizationBasis == "normal" || polarizationBasis == "nv") {
            options.polarizationBasis = rcwa::PolarizationBasis::Normal;
        } else if (polarizationBasis == "jones") {
            options.polarizationBasis = rcwa::PolarizationBasis::Jones;
        } else {
            throw std::invalid_argument(
                "PolarizationBasis must be 'VectorField', 'Normal', or 'Jones'");
        }
        options.subpixelSmoothing = subpixelSmoothing;
        options.lanczosSmoothing = lanczosSmoothing;
        options.lanczosPower = lanczosPower;
        options.lanczosWidth = lanczosWidth;
        options.resolution = resolution;
        options.analyticCircularGeometry = analyticCircularGeometry;
        liOrder = lowercase(std::move(liOrder));
        if (liOrder == "ythenx") options.liOrder = rcwa::LiOrder::YThenX;
        else if (liOrder == "xtheny") options.liOrder = rcwa::LiOrder::XThenY;
        else if (liOrder == "auto") options.liOrder = rcwa::LiOrder::Auto;
        else throw std::invalid_argument("LiOrder must be 'YThenX', 'XThenY' or 'Auto'");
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

    static py::dict excitationDict(const rcwa::PlaneWaveExcitation& excitation) {
        py::dict out;
        out["sAmplitude"]=excitation.sAmplitude;
        out["pAmplitude"]=excitation.pAmplitude;
        out["FromBottom"]=excitation.fromBottom;
        out["Order"]=py::make_tuple(excitation.order.m,excitation.order.n);
        return out;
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

    static py::dict incidentSpectrumDict(const std::vector<SpectrumResult>& results,
        const rcwa::PlaneWaveExcitation& excitation) {
        py::dict out;
        const auto column=[&](const char* name,auto value) {
            py::array_t<Real> data(results.size());
            for (std::size_t i=0;i<results.size();++i) data.mutable_data()[i]=value(results[i]);
            out[name]=std::move(data);
        };
        column("lambda_um",[](const auto& r) {return r.wavelengthUm;});
        column("R0",[](const auto& r) {return r.R0;});
        column("T0",[](const auto& r) {return r.T0;});
        column("R",[](const auto& r) {return r.rTotal;});
        column("T",[](const auto& r) {return r.tTotal;});
        column("A",[](const auto& r) {return 1-r.conservation;});
        out["excitation"]=excitationDict(excitation);
        return out;
    }

    py::array getSpectrum(py::object wavelengths, py::object polarizations, int workers) const {
        const auto wavelengthValues = vectorFromArray(wavelengths);
        const auto pols = polarizationsFromObject(polarizations, mPolarization);
        if (wavelengthValues.empty() || pols.empty()) {
            return spectrumTotalsArray({}, pols);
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

        return spectrumTotalsArray(results, pols);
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
        return spectrumArrayImpl(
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
            return spectrumTotalsArray({}, pols);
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

        return spectrumTotalsArray(results, pols);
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
                spectrumTotalsArray({}, pols),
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
            spectrumTotalsArray(results.spectra, pols),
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
            return spectrumTotalsArray({}, pols);
        }
        auto [requests, requestPolarizations] =
            anglePolarizationRequests(thetaValues, pols, "GetSpectrumForAnglePolarizationPairs");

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
            "GetDiffractionOrdersForAnglePolarizationPairs");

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

    py::array getSParameters(Real wavelengthUm, py::object theta, py::object phi) const {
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

    py::array getSParametersAnalyticContinuationAtGamma(Real wavelengthUm) const {
        auto solver = makeSolver(wavelengthUm, mPolarization);
        solver.setIncidence(0.0, 0.0);
        SParameterResult result;
        {
            py::gil_scoped_release release;
            result = solver.solveSParametersAnalyticContinuationAtGamma();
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

    py::array getFieldPlaneAutomatic(py::object wavelength,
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
        FieldPlaneResult result;
        {
            py::gil_scoped_release release;
            result = solver.solveFieldPlane(solver.makeFieldPlaneRequest(automatic.options),automatic.excitation);
        }
        return fieldPlaneArray(automatic.configuredExcitation?"User":polarizationName(automatic.polarization), result);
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
        if (!layer.is_none()) {
            auto solver=makeAnalysisSolver(mWavelengthUm);
            rcwa::PowerFluxResult flux;
            const int index=analysisLayerIndex(layer);
            { py::gil_scoped_release release;
              flux=solver.solvePowerFlux(index,zOffset,mExcitation); }
            if (!std::isfinite(flux.forward) || !std::isfinite(flux.backward)) {
                throw std::domain_error("directional conductor flux is undefined at exact aperture cutoff; net absorption remains available");
            }
            py::array_t<Real> out(2);
            out.mutable_data()[0]=flux.forward;out.mutable_data()[1]=flux.backward;
            return out;
        }
        if(zOffset!=0) throw std::invalid_argument("zOffset requires an explicit Layer");
        auto solver=makeSolver(mWavelengthUm,mPolarization);
        rcwa::SpectrumResult result;
        { py::gil_scoped_release release; result=solver.solveIncidentSpectrum(mExcitation); }
        py::array_t<Real> out(2);
        auto view = out.mutable_unchecked<1>();
        view(0) = result.rTotal;
        view(1) = result.tTotal;
        return out;
    }

    py::list getDiffractionAmplitudes(py::object wavelength) const {
        auto solver=makeAnalysisSolver(wavelength.is_none()?mWavelengthUm:wavelength.cast<Real>());
        std::vector<rcwa::DiffractionAmplitude> values;
        {py::gil_scoped_release release;values=solver.solveDiffractionAmplitudes(mExcitation);}
        return diffractionAmplitudeList(values);
    }

    static py::list diffractionAmplitudeList(const std::vector<rcwa::DiffractionAmplitude>& values) {
        py::list out;
        for(const auto& r:values) {
            py::dict row;
            row["order"]=py::make_tuple(r.m,r.n);row["side"]=r.reflected?"reflection":"transmission";
            row["k"]=py::cast(r.kNormalized);row["E"]=py::cast(r.electric);row["H"]=py::cast(r.magnetic);
            row["Jones"]=py::cast(r.jones);row["propagating"]=r.propagating;
            row["theta_deg"]=r.thetaDeg;row["phi_deg"]=r.phiDeg;row["efficiency"]=r.efficiency;
            out.append(row);
        }
        return out;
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

    py::list getDiffractionJones(py::object wavelength, bool fromBottom,
                                 std::array<int,2> incidentOrder) const {
        auto solver = makeAnalysisSolver(optionalReal(wavelength, mWavelengthUm));
        std::vector<rcwa::DiffractionJonesResult> values;
        {
            py::gil_scoped_release release;
            values = solver.solveDiffractionJones(fromBottom, {incidentOrder[0], incidentOrder[1]});
        }
        return diffractionJonesList(values);
    }

    py::list getDiffractionResult(py::object wavelength,
                                  std::array<int,2> incidentOrder) const {
        auto solver = makeAnalysisSolver(optionalReal(wavelength, mWavelengthUm));
        std::vector<rcwa::DiffractionJonesResult> values;
        {
            py::gil_scoped_release release;
            values = solver.solveDiffractionJonesBoth({incidentOrder[0], incidentOrder[1]});
        }
        return diffractionJonesList(values);
    }

    py::dict getPowerFluxByOrder(py::object layer,Real zOffset) const {
        auto solver=makeAnalysisSolver(mWavelengthUm);
        const int index=analysisLayerIndex(layer);
        rcwa::PowerFluxResult f;
        {py::gil_scoped_release release;f=solver.solvePowerFlux(index,zOffset,mExcitation);}
        if(f.forwardOrders.empty()) throw std::invalid_argument("conductor aperture modes are not diffraction orders; use GetPowerFlux or GetLayerAbsorption");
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

    static rcwa::AbsorptionOptions absorptionOptions(std::array<int,3> quadrature,
        py::object layers, std::array<int,3> subdivisions, bool density,
        int maxRefinements = 0, Real absoluteTolerance = 1e-8,
        Real relativeTolerance = 1e-4) {
        rcwa::AbsorptionOptions options;
        options.quadrature={quadrature,subdivisions};options.storeDensity=density;
        options.maxRefinements=maxRefinements;
        options.absoluteTolerance=absoluteTolerance;
        options.relativeTolerance=relativeTolerance;
        if (!layers.is_none()) for (py::handle item:layers) {
            auto q=options.quadrature;
            if (py::isinstance<py::dict>(item)) {
                const auto d=py::cast<py::dict>(item);
                for (const auto& entry:d) {
                    const auto key=py::cast<std::string>(entry.first);
                    if (key!="Orders" && key!="Subdivisions") throw std::invalid_argument("unknown layer quadrature key: "+key);
                }
                if (d.contains("Orders")) q.orders=d["Orders"].cast<std::array<int,3>>();
                if (d.contains("Subdivisions")) q.subdivisions=d["Subdivisions"].cast<std::array<int,3>>();
            } else q.orders=py::cast<std::array<int,3>>(item);
            options.layers.push_back(q);
        }
        return options;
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

    static py::list layerAbsorptionList(const std::vector<rcwa::LayerAbsorption>& values,
        const std::vector<std::string>& names) {
        py::list out;
        for(std::size_t i=0;i<values.size();++i) {
            const auto& v=values[i];py::dict row;
            row["Layer"]=names.at(i);row["top_flux"]=v.topFlux;row["bottom_flux"]=v.bottomFlux;
            row["absorbed"]=v.absorbed;row["fraction"]=v.fraction;row["volume_integral"]=v.volumeIntegral;
            row["source_work"]=v.sourceWork;
            row["integration_residual"]=v.integrationResidual;row["z_um"]=py::cast(v.zUm);
            row["quadrature_error"]=v.quadratureError;
            row["quadrature_refinements"]=v.quadratureRefinements;
            row["quadrature_converged"]=v.quadratureConverged;
            row["lateral_outgoing"]=v.lateralOutgoing;
            py::dict materials;
            for (const auto& material:v.byMaterial) {
                py::dict loss;
                loss["electric"]=material.electric;loss["magnetic"]=material.magnetic;
                loss["volume_integral"]=material.volumeIntegral;loss["fraction"]=material.fraction;
                materials[py::str(material.material)]=std::move(loss);
            }
            row["by_material"]=std::move(materials);
            row["z_weights_um"]=py::cast(v.zWeightsUm);row["loss_by_z"]=py::cast(v.lossByZ);
            row["x_um"]=py::cast(v.xUm);row["y_um"]=py::cast(v.yUm);
            row["x_weights_um"]=py::cast(v.xWeightsUm);row["y_weights_um"]=py::cast(v.yWeightsUm);
            py::array_t<Real> zx({static_cast<py::ssize_t>(v.zUm.size()),static_cast<py::ssize_t>(v.xUm.size())});
            py::array_t<Real> zy({static_cast<py::ssize_t>(v.zUm.size()),static_cast<py::ssize_t>(v.yUm.size())});
            std::copy(v.lossByZX.begin(),v.lossByZX.end(),zx.mutable_data());
            std::copy(v.lossByZY.begin(),v.lossByZY.end(),zy.mutable_data());
            row["loss_by_zx"]=zx;row["loss_by_zy"]=zy;
            if (v.densityStored) {
                py::array_t<Real> volume({static_cast<py::ssize_t>(v.zUm.size()),
                    static_cast<py::ssize_t>(v.yUm.size()),static_cast<py::ssize_t>(v.xUm.size())});
                std::copy(v.lossDensity.begin(),v.lossDensity.end(),volume.mutable_data());
                row["loss_density"]=std::move(volume);
            } else row["loss_density"]=py::none();
            out.append(row);
        }
        return out;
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
                // A shared owner avoids Python refcount operations when native source copies
                // are made with the GIL released. Destruction also reacquires the GIL.
                auto fn=std::shared_ptr<py::object>(new py::object(d["FourierTransform"]),[](py::object* p) {
                    py::gil_scoped_acquire acquire;delete p;
                });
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
        if (!plane.is_none() && lowercase(plane.cast<std::string>()) != "auto") {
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

    static std::vector<Polarization> polarizationsFromObject(py::handle obj,
                                                              Polarization defaultPolarization) {
        if (obj.is_none()) {
            return {defaultPolarization};
        }
        if (py::isinstance<py::str>(obj)) {
            return {parsePolarization(obj.cast<std::string>())};
        }
        std::vector<Polarization> out;
        for (py::handle item : obj) {
            out.push_back(parsePolarization(item.cast<std::string>()));
        }
        return out;
    }

    static std::vector<Polarization> thermalChannelPolarizations(py::handle obj) {
        const std::vector<Polarization> requested = obj.is_none()
            ? std::vector<Polarization>{Polarization::TE, Polarization::TM}
            : polarizationsFromObject(obj, Polarization::TE);
        std::vector<Polarization> channels;
        channels.reserve(requested.size() + 1);
        for (const Polarization polarization : requested) {
            if (polarization == Polarization::Both) {
                channels.push_back(Polarization::TE);
                channels.push_back(Polarization::TM);
            } else {
                channels.push_back(polarization);
            }
        }
        return channels;
    }

    static py::array_t<std::complex<double>> matrixToArray(const rcwa::Matrix& matrix) {
        py::array_t<std::complex<double>> out({
            static_cast<py::ssize_t>(matrix.rows()),
            static_cast<py::ssize_t>(matrix.cols())});
        auto view = out.mutable_unchecked<2>();
        for (std::size_t r = 0; r < matrix.rows(); ++r) {
            for (std::size_t c = 0; c < matrix.cols(); ++c) {
                const Complex value = matrix(r, c);
                view(static_cast<py::ssize_t>(r), static_cast<py::ssize_t>(c)) =
                    std::complex<double>{
                        static_cast<double>(std::real(value)),
                        static_cast<double>(std::imag(value))};
            }
        }
        return out;
    }

    static py::array_t<std::complex<double>> complexVectorToArray(
        const std::vector<Complex>& values) {
        py::array_t<std::complex<double>> out(static_cast<py::ssize_t>(values.size()));
        auto view = out.mutable_unchecked<1>();
        for (std::size_t i = 0; i < values.size(); ++i) {
            view(static_cast<py::ssize_t>(i)) =
                std::complex<double>{
                    static_cast<double>(std::real(values[i])),
                    static_cast<double>(std::imag(values[i]))};
        }
        return out;
    }

    static py::array harmonicBasisArray(const rcwa::HarmonicBasis& basis) {
        py::dtype dtype = makeDtype({
            {"order_index", "i4"},
            {"m", "i4"},
            {"n", "i4"},
        });
        py::array out = makeStructuredArray(dtype, basis.orders.size());
        py::buffer_info buffer = out.request();
        const auto stride = static_cast<std::size_t>(buffer.strides[0]);
        char* data = static_cast<char*>(buffer.ptr);
        for (std::size_t i = 0; i < basis.orders.size(); ++i) {
            char* row = data + i * stride;
            writeUnaligned(row, 0, static_cast<std::int32_t>(i));
            writeUnaligned(row, 4, static_cast<std::int32_t>(basis.orders[i].m));
            writeUnaligned(row, 8, static_cast<std::int32_t>(basis.orders[i].n));
        }
        return out;
    }

    static py::dict tensorMatrixBlocksToDict(
        const std::array<std::array<rcwa::Matrix, 3>, 3>& blocks) {
        py::dict out;
        static constexpr std::array<const char*, 3> names{"x", "y", "z"};
        for (std::size_t r = 0; r < 3; ++r) {
            for (std::size_t c = 0; c < 3; ++c) {
                out[py::str(std::string{names[r]} + names[c])] = matrixToArray(blocks[r][c]);
            }
        }
        return out;
    }

    static py::dict tensorMetadataDict(const rcwa::TensorFourierMatrices::Metadata& metadata) {
        py::dict out;
        out[py::str("valid")] = metadata.valid;
        out[py::str("harmonic_count")] = static_cast<int>(metadata.harmonicCount);
        out[py::str("factorization_complete")] = metadata.factorizationComplete;
        out[py::str("scalar_epsilon_blocks")] = metadata.scalarEpsilonBlocks;
        out[py::str("common_scalar_mu_identity")] = metadata.commonScalarMuIdentity;
        out[py::str("common_scalar_mu")] =
            std::complex<double>{
                static_cast<double>(std::real(metadata.commonScalarMu)),
                static_cast<double>(std::imag(metadata.commonScalarMu))};
        out[py::str("diagonal_epsilon_blocks")] = metadata.diagonalEpsilonBlocks;
        out[py::str("tensor_factorization_applicability")] =
            tensorFactorizationApplicabilityName(
                metadata.tensorFactorizationApplicability);
        out[py::str("analytic_direct_convolution")] = metadata.analyticDirectConvolution;
        out[py::str("factorization_uses_sampled_geometry")] =
            metadata.factorizationUsesSampledGeometry;
        out[py::str("requires_joint_convergence")] =
            metadata.requiresJointConvergence;
        out[py::str("fourier_formulation")] =
            fourierFormulationName(metadata.formulation);
        out[py::str("lanczos_smoothing_applied")] =
            metadata.lanczosSmoothingApplied;
        out[py::str("formulation_resolution")] = metadata.formulationResolution;
        out[py::str("li_order")] = metadata.liOrder == rcwa::LiOrder::Auto ? "Auto" :
            metadata.liOrder == rcwa::LiOrder::YThenX ? "YThenX" : "XThenY";
        out[py::str("li_orders")] = py::none();
        if (metadata.liOperatorOrders) {
            py::list orders;
            for (auto order : *metadata.liOperatorOrders)
                orders.append(order == rcwa::LiOrder::Auto ? 0 : order == rcwa::LiOrder::YThenX ? 1 : -1);
            out[py::str("li_orders")] = std::move(orders);
        }
        return out;
    }

    static const char* layerModeKindName(rcwa::LayerComputationKind kind) {
        switch (kind) {
        case rcwa::LayerComputationKind::UniformTmm:
            return "UniformTMM";
        case rcwa::LayerComputationKind::PatternedRcwa:
            return "PatternedRcwa";
        case rcwa::LayerComputationKind::Conductor:
            return "Conductor";
        }
        return "Unknown";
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

    template <typename SpectrumRow, typename PolarizationAt>
    static py::array spectrumArrayImplWith(const std::vector<SpectrumRow>& results,
                                              PolarizationAt polarizationAt) {
        py::dtype dtype = makeDtype({
            {"lambda_um", "f8"},
            {"pol", "U4"},
            {"theta_deg", "f8"},
            {"phi_deg", "f8"},
            {"harmonics", "i4"},
            {"R0", "f8"},
            {"T0", "f8"},
            {"R", "f8"},
            {"T", "f8"},
            {"A", "f8"},
            {"conservation", "f8"},
        });
        py::array out = makeStructuredArray(dtype, results.size());
        py::buffer_info buffer = out.request();
        const auto stride = static_cast<std::size_t>(buffer.strides[0]);
        char* data = static_cast<char*>(buffer.ptr);
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto& result = results[i];
            const Polarization pol = polarizationAt(i);
            char* row = data + i * stride;
            writeUnaligned(row, 0, static_cast<double>(result.wavelengthUm));
            writeNumpyText(row, 8, rcwa::toString(pol), 4);
            writeUnaligned(row, 24, static_cast<double>(result.thetaDeg));
            writeUnaligned(row, 32, static_cast<double>(result.phiDeg));
            writeUnaligned(row, 40, static_cast<std::int32_t>(result.N));
            writeUnaligned(row, 44, static_cast<double>(result.R0));
            writeUnaligned(row, 52, static_cast<double>(result.T0));
            writeUnaligned(row, 60, static_cast<double>(result.rTotal));
            writeUnaligned(row, 68, static_cast<double>(result.tTotal));
            writeUnaligned(row, 76, static_cast<double>(
                1.0 - result.rTotal - result.tTotal));
            writeUnaligned(row, 84, static_cast<double>(result.conservation));
        }
        return out;
    }

    template <typename SpectrumRow>
    static py::array spectrumArrayImpl(const std::vector<SpectrumRow>& results,
                                         const std::vector<Polarization>& polarizations) {
        const std::size_t polCount = polarizations.empty() ? std::size_t{1} : polarizations.size();
        return spectrumArrayImplWith(results, [&](std::size_t i) {
            return polarizations.empty() ? Polarization::TE : polarizations[i % polCount];
        });
    }

    static py::array spectrumTotalsArray(
        const std::vector<rcwa::SpectrumTotalsResult>& results,
        const std::vector<Polarization>& polarizations) {
        return spectrumArrayImpl(results, polarizations);
    }

    static py::array spectrumTotalsArrayForAnglePolarizations(
        const std::vector<rcwa::SpectrumTotalsResult>& results,
        const std::vector<Polarization>& requestPolarizations,
        std::size_t wavelengthCount) {
        if (results.empty()) {
            return spectrumArrayImplWith(results, [](std::size_t) {
                return Polarization::TE;
            });
        }
        if (wavelengthCount == 0 ||
            results.size() != requestPolarizations.size() * wavelengthCount) {
            throw std::invalid_argument("angle/polarization spectrum result shape is inconsistent");
        }
        return spectrumArrayImplWith(results, [&](std::size_t i) {
            return requestPolarizations[i / wavelengthCount];
        });
    }

    template <typename PolarizationAt>
    static py::array diffractionOrdersArrayWith(
        const std::vector<SpectrumResult>& results,
        const std::vector<rcwa::HarmonicIndex>& orders,
        PolarizationAt polarizationAt) {
        std::size_t rowCount = 0;
        for (const auto& result : results) {
            if (result.rOrders.size() != result.tOrders.size()) {
                throw std::invalid_argument(
                    "diffraction-order R/T result sizes are inconsistent");
            }
            if (result.rOrders.size() != orders.size()) {
                throw std::invalid_argument(
                    "diffraction-order result size does not match harmonic basis");
            }
            rowCount += result.rOrders.size();
        }

        py::dtype dtype = makeDtype({
            {"lambda_um", "f8"},
            {"pol", "U4"},
            {"theta_deg", "f8"},
            {"phi_deg", "f8"},
            {"harmonics", "i4"},
            {"order_index", "i4"},
            {"m", "i4"},
            {"n", "i4"},
            {"R", "f8"},
            {"T", "f8"},
        });
        py::array out = makeStructuredArray(dtype, rowCount);
        py::buffer_info buffer = out.request();
        const auto stride = static_cast<std::size_t>(buffer.strides[0]);
        char* data = static_cast<char*>(buffer.ptr);

        std::size_t row = 0;
        for (std::size_t resultIndex = 0; resultIndex < results.size(); ++resultIndex) {
            const auto& result = results[resultIndex];
            const Polarization pol = polarizationAt(resultIndex);
            for (std::size_t orderIndex = 0; orderIndex < result.rOrders.size();
                 ++orderIndex) {
                const rcwa::HarmonicIndex order = orders[orderIndex];
                char* dst = data + row++ * stride;
                writeUnaligned(dst, 0, static_cast<double>(result.wavelengthUm));
                writeNumpyText(dst, 8, rcwa::toString(pol), 4);
                writeUnaligned(dst, 24, static_cast<double>(result.thetaDeg));
                writeUnaligned(dst, 32, static_cast<double>(result.phiDeg));
                writeUnaligned(dst, 40, static_cast<std::int32_t>(result.N));
                writeUnaligned(dst, 44, static_cast<std::int32_t>(orderIndex));
                writeUnaligned(dst, 48, static_cast<std::int32_t>(order.m));
                writeUnaligned(dst, 52, static_cast<std::int32_t>(order.n));
                writeUnaligned(dst, 56, static_cast<double>(result.rOrders[orderIndex]));
                writeUnaligned(dst, 64, static_cast<double>(result.tOrders[orderIndex]));
            }
        }
        return out;
    }

    static py::array diffractionOrdersArray(
        const std::vector<SpectrumResult>& results,
        const std::vector<Polarization>& polarizations,
        const std::vector<rcwa::HarmonicIndex>& orders) {
        const std::size_t polCount = polarizations.empty() ? std::size_t{1} : polarizations.size();
        return diffractionOrdersArrayWith(results, orders, [&](std::size_t i) {
            return polarizations.empty() ? Polarization::TE : polarizations[i % polCount];
        });
    }

    static py::array diffractionOrdersArrayForAnglePolarizations(
        const std::vector<SpectrumResult>& results,
        const std::vector<Polarization>& requestPolarizations,
        std::size_t wavelengthCount,
        const std::vector<rcwa::HarmonicIndex>& orders) {
        if (results.empty()) {
            return diffractionOrdersArrayWith(results, orders, [](std::size_t) {
                return Polarization::TE;
            });
        }
        if (wavelengthCount == 0 ||
            results.size() != requestPolarizations.size() * wavelengthCount) {
            throw std::invalid_argument(
                "angle/polarization diffraction-order result shape is inconsistent");
        }
        return diffractionOrdersArrayWith(results, orders, [&](std::size_t i) {
            return requestPolarizations[i / wavelengthCount];
        });
    }

    static const rcwa::Matrix& zeroOrderBlock(const ZeroOrderAmplitudeResult& result,
                                                int block) {
        switch (block) {
        case 0:
            return result.R;
        case 1:
            return result.T;
        }
        throw std::invalid_argument("unsupported zero-order amplitude block");
    }

    static const char* zeroOrderBlockName(int block) {
        switch (block) {
        case 0:
            return "R";
        case 1:
            return "T";
        }
        throw std::invalid_argument("unsupported zero-order amplitude block");
    }

    static py::array zeroOrderAmplitudeArray(
        const std::vector<ZeroOrderAmplitudeResult>& results) {
        py::dtype dtype = makeDtype({
            {"lambda_um", "f8"},
            {"theta_deg", "f8"},
            {"phi_deg", "f8"},
            {"harmonics", "i4"},
            {"block", "U1"},
            {"out_pol", "U2"},
            {"in_pol", "U2"},
            {"value_re", "f8"},
            {"value_im", "f8"},
            {"magnitude", "f8"},
            {"phase_rad", "f8"},
        });
        py::array out = makeStructuredArray(
            dtype,
            checkedProduct(results.size(), std::size_t{8}, "zero-order amplitude row"));
        py::buffer_info buffer = out.request();
        const auto stride = static_cast<std::size_t>(buffer.strides[0]);
        char* data = static_cast<char*>(buffer.ptr);
        const std::array<Polarization, 2> pols{Polarization::TE, Polarization::TM};

        std::size_t row = 0;
        for (const auto& result : results) {
            for (int block = 0; block < 2; ++block) {
                const rcwa::Matrix& matrix = zeroOrderBlock(result, block);
                if (matrix.rows() != 2 || matrix.cols() != 2) {
                    throw std::invalid_argument("zero-order amplitude blocks must be 2x2");
                }
                for (std::size_t outPol = 0; outPol < pols.size(); ++outPol) {
                    for (std::size_t inPol = 0; inPol < pols.size(); ++inPol) {
                        const Complex value = matrix(outPol, inPol);
                        char* dst = data + row++ * stride;
                        writeUnaligned(dst, 0, static_cast<double>(result.wavelengthUm));
                        writeUnaligned(dst, 8, static_cast<double>(result.thetaDeg));
                        writeUnaligned(dst, 16, static_cast<double>(result.phiDeg));
                        writeUnaligned(dst, 24, static_cast<std::int32_t>(result.N));
                        writeNumpyText(dst, 28, zeroOrderBlockName(block), 1);
                        writeNumpyText(dst, 32, polarizationName(pols[outPol]), 2);
                        writeNumpyText(dst, 40, polarizationName(pols[inPol]), 2);
                        writeUnaligned(dst, 48, static_cast<double>(std::real(value)));
                        writeUnaligned(dst, 56, static_cast<double>(std::imag(value)));
                        writeUnaligned(dst, 64, static_cast<double>(std::abs(value)));
                        writeUnaligned(dst, 72, static_cast<double>(std::arg(value)));
                    }
                }
            }
        }
        return out;
    }

    static py::array directionalThermalChannelArray(
        const std::vector<DirectionalThermalChannelResult>& results,
        const std::vector<Polarization>& polarizations) {
        py::dtype dtype = makeDtype({
            {"lambda_um", "f8"},
            {"pol", "U4"},
            {"theta_deg", "f8"},
            {"phi_deg", "f8"},
            {"harmonics", "i4"},
            {"absorptivity", "f8"},
            {"emissivity", "f8"},
            {"incident_scattering", "f8"},
            {"outgoing_scattering", "f8"},
        });
        py::array out = makeStructuredArray(
            dtype,
            checkedProduct(results.size(), polarizations.size(),
                           "directional thermal-channel row"));
        py::buffer_info buffer = out.request();
        const auto stride = static_cast<std::size_t>(buffer.strides[0]);
        char* data = static_cast<char*>(buffer.ptr);

        std::size_t row = 0;
        for (const auto& result : results) {
            for (const Polarization polarization : polarizations) {
                Real absorptivity{};
                Real emissivity{};
                Real incidentScattering{};
                Real outgoingScattering{};
                switch (polarization) {
                case Polarization::TE:
                    absorptivity = result.teAbsorptivity;
                    emissivity = result.teEmissivity;
                    incidentScattering = result.teIncidentScattering;
                    outgoingScattering = result.teOutgoingScattering;
                    break;
                case Polarization::TM:
                    absorptivity = result.tmAbsorptivity;
                    emissivity = result.tmEmissivity;
                    incidentScattering = result.tmIncidentScattering;
                    outgoingScattering = result.tmOutgoingScattering;
                    break;
                case Polarization::LCP:
                    absorptivity = result.lcpAbsorptivity;
                    emissivity = result.lcpEmissivity;
                    incidentScattering = result.lcpIncidentScattering;
                    outgoingScattering = result.lcpOutgoingScattering;
                    break;
                case Polarization::RCP:
                    absorptivity = result.rcpAbsorptivity;
                    emissivity = result.rcpEmissivity;
                    incidentScattering = result.rcpIncidentScattering;
                    outgoingScattering = result.rcpOutgoingScattering;
                    break;
                case Polarization::Both:
                    throw std::logic_error("Both must be expanded before thermal shaping");
                }
                char* dst = data + row++ * stride;
                writeUnaligned(dst, 0, static_cast<double>(result.wavelengthUm));
                writeNumpyText(dst, 8, rcwa::toString(polarization), 4);
                writeUnaligned(dst, 24, static_cast<double>(result.thetaDeg));
                writeUnaligned(dst, 32, static_cast<double>(result.phiDeg));
                writeUnaligned(dst, 40, static_cast<std::int32_t>(result.N));
                writeUnaligned(dst, 44, static_cast<double>(absorptivity));
                writeUnaligned(dst, 52, static_cast<double>(emissivity));
                writeUnaligned(dst, 60, static_cast<double>(incidentScattering));
                writeUnaligned(dst, 68, static_cast<double>(outgoingScattering));
            }
        }
        return out;
    }

    static const rcwa::Matrix& sparameterBlock(const SParameterResult& result, int block) {
        switch (block) {
        case 0:
            return result.S11;
        case 1:
            return result.S12;
        case 2:
            return result.S21;
        case 3:
            return result.S22;
        }
        throw std::invalid_argument("unsupported S-parameter block");
    }

    static const char* sparameterBlockName(int block) {
        switch (block) {
        case 0:
            return "S11";
        case 1:
            return "S12";
        case 2:
            return "S21";
        case 3:
            return "S22";
        }
        throw std::invalid_argument("unsupported S-parameter block");
    }

    static int sparameterOutPort(int block) {
        return (block == 0 || block == 1) ? 1 : 2;
    }

    static int sparameterInPort(int block) {
        return (block == 0 || block == 2) ? 1 : 2;
    }

    static py::array sparameterArray(const SParameterResult& result) {
        const std::size_t harmonicCount = result.orders.size();
        const std::size_t channelCount =
            checkedProduct(std::size_t{2}, harmonicCount, "S-parameter channel");
        for (int block = 0; block < 4; ++block) {
            const rcwa::Matrix& matrix = sparameterBlock(result, block);
            if (matrix.rows() != channelCount || matrix.cols() != channelCount) {
                throw std::invalid_argument("S-parameter matrix dimensions do not match basis");
            }
        }

        py::dtype dtype = makeDtype({
            {"lambda_um", "f8"},
            {"theta_deg", "f8"},
            {"phi_deg", "f8"},
            {"harmonics", "i4"},
            {"block", "U3"},
            {"out_port", "i4"},
            {"in_port", "i4"},
            {"out_m", "i4"},
            {"out_n", "i4"},
            {"out_pol", "U2"},
            {"in_m", "i4"},
            {"in_n", "i4"},
            {"in_pol", "U2"},
            {"value_re", "f8"},
            {"value_im", "f8"},
            {"magnitude", "f8"},
            {"phase_rad", "f8"},
        });
        const std::size_t blockRows =
            checkedProduct(channelCount, channelCount, "S-parameter block row");
        py::array out = makeStructuredArray(
            dtype,
            checkedProduct(std::size_t{4}, blockRows, "S-parameter row"));
        py::buffer_info buffer = out.request();
        const auto stride = static_cast<std::size_t>(buffer.strides[0]);
        char* data = static_cast<char*>(buffer.ptr);

        std::size_t row = 0;
        for (int block = 0; block < 4; ++block) {
            const rcwa::Matrix& matrix = sparameterBlock(result, block);
            for (std::size_t outChannel = 0; outChannel < channelCount; ++outChannel) {
                const bool outIsTe = outChannel < harmonicCount;
                const std::size_t outOrderIndex =
                    outIsTe ? outChannel : outChannel - harmonicCount;
                const rcwa::HarmonicIndex outOrder = result.orders[outOrderIndex];
                const Polarization outPol = outIsTe ? Polarization::TE : Polarization::TM;

                for (std::size_t inChannel = 0; inChannel < channelCount; ++inChannel) {
                    const bool inIsTe = inChannel < harmonicCount;
                    const std::size_t inOrderIndex =
                        inIsTe ? inChannel : inChannel - harmonicCount;
                    const rcwa::HarmonicIndex inOrder = result.orders[inOrderIndex];
                    const Polarization inPol = inIsTe ? Polarization::TE : Polarization::TM;
                    const Complex value = matrix(outChannel, inChannel);
                    char* dst = data + row++ * stride;
                    writeUnaligned(dst, 0, static_cast<double>(result.wavelengthUm));
                    writeUnaligned(dst, 8, static_cast<double>(result.thetaDeg));
                    writeUnaligned(dst, 16, static_cast<double>(result.phiDeg));
                    writeUnaligned(dst, 24, static_cast<std::int32_t>(result.N));
                    writeNumpyText(dst, 28, sparameterBlockName(block), 3);
                    writeUnaligned(dst, 40, static_cast<std::int32_t>(sparameterOutPort(block)));
                    writeUnaligned(dst, 44, static_cast<std::int32_t>(sparameterInPort(block)));
                    writeUnaligned(dst, 48, static_cast<std::int32_t>(outOrder.m));
                    writeUnaligned(dst, 52, static_cast<std::int32_t>(outOrder.n));
                    writeNumpyText(dst, 56, polarizationName(outPol), 2);
                    writeUnaligned(dst, 64, static_cast<std::int32_t>(inOrder.m));
                    writeUnaligned(dst, 68, static_cast<std::int32_t>(inOrder.n));
                    writeNumpyText(dst, 72, polarizationName(inPol), 2);
                    writeUnaligned(dst, 80, static_cast<double>(std::real(value)));
                    writeUnaligned(dst, 88, static_cast<double>(std::imag(value)));
                    writeUnaligned(dst, 96, static_cast<double>(std::abs(value)));
                    writeUnaligned(dst, 104, static_cast<double>(std::arg(value)));
                }
            }
        }
        return out;
    }

    static py::array fieldPlaneArray(const std::string& pol, const FieldPlaneResult& result) {
        py::dtype dtype = makeDtype({
            {"lambda_um", "f8"},
            {"pol", "U4"},
            {"theta_deg", "f8"},
            {"phi_deg", "f8"},
            {"plane", "U2"},
            {"component", "U4"},
            {"iu", "i4"},
            {"iv", "i4"},
            {"layer_index", "i4"},
            {"x_um", "f8"},
            {"y_um", "f8"},
            {"z_um", "f8"},
            {"z_local_um", "f8"},
            {"value_re", "f8"},
            {"value_im", "f8"},
            {"magnitude", "f8"},
        });
        py::array out = makeStructuredArray(dtype, result.samples.size());
        py::buffer_info buffer = out.request();
        const auto stride = static_cast<std::size_t>(buffer.strides[0]);
        char* data = static_cast<char*>(buffer.ptr);
        for (std::size_t i = 0; i < result.samples.size(); ++i) {
            const auto& sample = result.samples[i];
            char* row = data + i * stride;
            writeUnaligned(row, 0, static_cast<double>(result.wavelengthUm));
            writeNumpyText(row, 8, pol, 4);
            writeUnaligned(row, 24, static_cast<double>(result.thetaDeg));
            writeUnaligned(row, 32, static_cast<double>(result.phiDeg));
            writeNumpyText(row, 40, rcwa::fieldPlaneName(result.plane), 2);
            writeNumpyText(row, 48, rcwa::fieldComponentName(sample.component), 4);
            writeUnaligned(row, 64, static_cast<std::int32_t>(sample.iu));
            writeUnaligned(row, 68, static_cast<std::int32_t>(sample.iv));
            writeUnaligned(row, 72, static_cast<std::int32_t>(sample.layerIndex));
            writeUnaligned(row, 76, static_cast<double>(sample.xUm));
            writeUnaligned(row, 84, static_cast<double>(sample.yUm));
            writeUnaligned(row, 92, static_cast<double>(sample.zUm));
            writeUnaligned(row, 100, static_cast<double>(sample.zLocalUm));
            writeUnaligned(row, 108, static_cast<double>(std::real(sample.value)));
            writeUnaligned(row, 116, static_cast<double>(std::imag(sample.value)));
            writeUnaligned(row, 124, static_cast<double>(sample.magnitude));
        }
        return out;
    }

    static py::dict fieldGridDict(const std::string& pol, FieldGridResult result) {
        const auto componentCount = static_cast<py::ssize_t>(result.components.size());
        const auto vPoints = static_cast<py::ssize_t>(result.vPoints);
        const auto uPoints = static_cast<py::ssize_t>(result.uPoints);
        auto values = std::make_unique<std::vector<Complex>>(std::move(result.values));
        Complex* valueData = values->data();
        py::capsule valueOwner(values.release(), [](void* pointer) {
            delete static_cast<std::vector<Complex>*>(pointer);
        });
        py::array valueArray(
            py::dtype::of<Complex>(),
            std::vector<py::ssize_t>{componentCount, vPoints, uPoints},
            std::vector<py::ssize_t>{
                vPoints * uPoints * static_cast<py::ssize_t>(sizeof(Complex)),
                uPoints * static_cast<py::ssize_t>(sizeof(Complex)),
                static_cast<py::ssize_t>(sizeof(Complex))},
            valueData,
            valueOwner);

        const auto realArray = [](const std::vector<Real>& values) {
            py::array_t<Real> out(values.size());
            std::copy(values.begin(), values.end(), out.mutable_data());
            return out;
        };
        py::array_t<std::int32_t> layerIndex(result.layerIndexByV.size());
        auto* layerIndexData = layerIndex.mutable_data();
        for (std::size_t i = 0; i < result.layerIndexByV.size(); ++i) {
            layerIndexData[i] = static_cast<std::int32_t>(result.layerIndexByV[i]);
        }
        py::tuple components(result.components.size());
        for (std::size_t i = 0; i < result.components.size(); ++i) {
            components[i] = py::str(rcwa::fieldComponentName(result.components[i]));
        }

        const char* uAxis = "x";
        const char* vAxis = "y";
        const char* fixedAxis = "z";
        if (result.plane == FieldPlane::XZ) {
            vAxis = "z";
            fixedAxis = "y";
        } else if (result.plane == FieldPlane::YZ) {
            uAxis = "y";
            vAxis = "z";
            fixedAxis = "x";
        }

        py::dict out;
        out[py::str("values")] = std::move(valueArray);
        out[py::str("u_um")] = realArray(result.uUm);
        out[py::str("v_um")] = realArray(result.vUm);
        out[py::str("layer_index")] = std::move(layerIndex);
        out[py::str("z_local_um")] = realArray(result.zLocalUmByV);
        out[py::str("components")] = std::move(components);
        out[py::str("u_axis")] = uAxis;
        out[py::str("v_axis")] = vAxis;
        out[py::str("fixed_axis")] = fixedAxis;
        out[py::str("fixed_um")] = result.fixedUm;
        out[py::str("plane")] = rcwa::fieldPlaneName(result.plane);
        out[py::str("wavelength_um")] = result.wavelengthUm;
        out[py::str("polarization")] = pol;
        out[py::str("theta_deg")] = result.thetaDeg;
        out[py::str("phi_deg")] = result.phiDeg;
        out[py::str("harmonics")] = result.N;

        // Named axis/component views make the common one-component plotting
        // path independent of the compact storage dimension order.
        out[py::str(std::string(uAxis) + "_um")] = out[py::str("u_um")];
        out[py::str(std::string(vAxis) + "_um")] = out[py::str("v_um")];
        out[py::str(std::string(fixedAxis) + "_um")] = result.fixedUm;
        py::object allValues = out[py::str("values")];
        for (std::size_t i = 0; i < result.components.size(); ++i) {
            const char* name = rcwa::fieldComponentName(result.components[i]);
            out[py::str(name)] = allValues.attr("__getitem__")(py::int_(i));
        }
        if (result.components.size() == 1) {
            const char* name = rcwa::fieldComponentName(result.components.front());
            out[py::str("magnitude")] = py::module_::import("numpy").attr("abs")(
                out[py::str(name)]);
        }
        return out;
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
            invalidateLayerCache(layer);
        }
    }

    static void invalidateLayerCache(Layer& layer) {
        std::lock_guard<std::mutex> lock(layer.cacheMutex);
        invalidateLayerCacheUnlocked(layer);
    }

    static void invalidateLayerCacheUnlocked(Layer& layer) noexcept {
        layer.cachedPrecomputed.reset();
        layer.cachedGeometry.reset();
        layer.cachedMaterialDependencies.clear();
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
            std::lock_guard<std::mutex> lock(layer.cacheMutex);
            if (layer.cachedPrecomputed &&
                layer.cachedMaterialDependencies.find(material) ==
                    layer.cachedMaterialDependencies.end()) {
                continue;
            }
            if (layer.background == material) {
                invalidateLayerCacheUnlocked(layer);
                continue;
            }
            for (const auto& region : layer.regions) {
                if (region.material == material) {
                    invalidateLayerCacheUnlocked(layer);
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
                throw std::invalid_argument("conductor layers use AddConductorAperture, not SetRegion shapes");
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
        std::lock_guard<std::mutex> lock(layer.cacheMutex);
        py::dict out;
        out[py::str("layer")] = layer.name;
        out[py::str("kind")] = layer.conductorBoundary ? "Conductor" : (layer.regions.empty() ? "Uniform" : "Patterned");
        out[py::str("aperture_count")] = layer.apertures.size();
        out[py::str("region_count")] = static_cast<int>(layer.regions.size());
        out[py::str("has_precomputed_tensor_cache")] =
            static_cast<bool>(layer.cachedPrecomputed);
        out[py::str("has_geometry_cache")] = static_cast<bool>(layer.cachedGeometry);
        out[py::str("sample_count_x")] = layer.cachedGeometry
            ? layer.cachedGeometry->sampleCountX
            : 0;
        out[py::str("sample_count_y")] = layer.cachedGeometry
            ? layer.cachedGeometry->sampleCountY
            : 0;
        out[py::str("material_slot_count")] = layer.cachedGeometry
            ? static_cast<int>(layer.cachedGeometry->materialSlotCount)
            : 0;
        out[py::str("cached_material_dependencies")] =
            py::cast(std::vector<std::string>(
                layer.cachedMaterialDependencies.begin(),
                layer.cachedMaterialDependencies.end()));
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
            // Resolve by name so SetMaterial and dispersive updates remain live.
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
        std::lock_guard<std::mutex> lock(layer.cacheMutex);
        if (!layer.cachedGeometry) {
            layer.cachedGeometry =
                std::make_shared<const rcwa::PatternedLayer2DGeometryCache>(
                    rcwa::precomputePatternedLayer2dGeometry(
                        patterned,
                        harmonicBasis()));
        }
        return layer.cachedGeometry;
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
            std::lock_guard<std::mutex> lock(layer.cacheMutex);
            if (!layer.cachedPrecomputed) {
                layer.cachedPrecomputed = std::make_shared<const rcwa::PrecomputedPeriodicLayer2D>(
                    rcwa::precomputePatternedLayer2d(
                        patternedLayer(layer, false, wavelengthUm),
                        harmonicBasis(),
                        wavelengthUm));
                layer.cachedMaterialDependencies.clear();
                layer.cachedMaterialDependencies.insert(layer.background);
                for (const auto& region : layer.regions) {
                    layer.cachedMaterialDependencies.insert(region.material);
                }
            }
            return layer.cachedPrecomputed;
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

void Simulation::bindPreparedStack(py::module_& m) {
    const auto heights = [](const PreparedSimulation& self, py::object values) {
        return values.is_none() ? self.solver.thicknesses()
            : realVectorFromObject(values, "Thicknesses");
    };
    const auto textureIndex=[](const PreparedSimulation& self,py::handle value) {
        if (!py::isinstance<py::str>(value)) {
            const auto index=py::cast<std::size_t>(value);
            if (index>=self.layerNames.size()+2) throw std::out_of_range("texture index out of range");
            return index;
        }
        const auto name=py::cast<std::string>(value);
        std::optional<std::size_t> found;
        for (std::size_t i=0;i<self.layerNames.size()+2;++i) {
            const auto candidate=i<self.layerNames.size()?self.layerNames[i]:
                i==self.layerNames.size()?"Superstrate":"Substrate";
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
        .def_property_readonly("layer_names", [](const PreparedSimulation& self) { return self.layerNames; })
        .def_property_readonly("thicknesses_um", [](const PreparedSimulation& self) { return self.solver.thicknesses(); })
        .def_property_readonly("modal_basis_builds", [](const PreparedSimulation& self) { return self.solver.modalBasisBuilds(); })
        .def_property_readonly("texture_names", [](const PreparedSimulation& self) {
            auto names=self.layerNames;names.push_back("Superstrate");names.push_back("Substrate");return names;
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
                if (i<self.layerNames.size()) names.push_back(self.layerNames[i]);
                else if (i==self.layerNames.size()) names.push_back("Superstrate");
                else if (i==self.layerNames.size()+1) names.push_back("Substrate");
                else throw std::out_of_range("profile texture index out of range");
            }
            py::gil_scoped_release release;
            return PreparedSimulation{self.solver.withProfile(textures, thicknesses,top,bottom,shifts), std::move(names), self.polarization, self.excitation};
        }, py::arg("Textures"), py::arg("Thicknesses"),py::kw_only(),
           py::arg("SuperstrateTexture")=py::none(),py::arg("SubstrateTexture")=py::none(),
           py::arg("Shifts")=py::none())
        .def("withModules", [modulesFromObject](const PreparedSimulation& self, py::iterable values) {
            const auto modules = modulesFromObject(self,values);
            py::gil_scoped_release release;
            auto solver = self.solver.withModules(modules);
            std::vector<std::string> names;
            for (const auto& module : modules) {
                if (module.textures.empty()) continue;
                const auto count=rcwa::checkedProduct(module.textures.size(),module.repetitions,"expanded profile names");
                if (count>names.max_size()-names.size()) throw std::length_error("expanded profile names too large");
                for (std::uint64_t r=0;r<module.repetitions;++r)
                    for (const auto i : module.textures) names.push_back(self.layerNames.at(i));
            }
            return PreparedSimulation{std::move(solver), std::move(names), self.polarization, self.excitation};
        }, py::arg("Modules"))
        .def("moduleSParameters", [modulesFromObject](const PreparedSimulation& self, py::iterable values) {
            const auto modules = modulesFromObject(self,values);
            SParameterResult result;
            { py::gil_scoped_release release; result = self.solver.solveModules(modules); }
            return sparameterArray(result);
        }, py::arg("Modules"))
        .def("fieldGrid", [heights](const PreparedSimulation& self, py::object values,
                const std::string& plane, const std::array<std::array<Real,2>,2>& bounds,
                const std::array<int,2>& points, Real fixed, py::object components,
                py::object polarization, int workers) {
            const auto thicknesses = heights(self, values);
            const auto pols = polarizationsFromObject(polarization, self.polarization);
            if (pols.size() != 1) throw std::invalid_argument("prepared field requires one polarization");
            auto excitation = self.excitation;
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
              result = self.solver.solveFieldGrid(thicknesses, request, excitation); }
            auto out = fieldGridDict(polarization.is_none() ? "Coherent" : polarizationName(pols[0]), std::move(result));
            out["excitation"] = excitationDict(excitation);
            out["layer_names"] = self.layerNames; out["layer_thickness_um"] = thicknesses;
            return out;
        }, py::arg("Thicknesses") = py::none(), py::kw_only(), py::arg("Plane"), py::arg("Bounds"),
           py::arg("Points"), py::arg("fixed_um"), py::arg("Components") = py::str("E"),
           py::arg("Polarization") = py::none(), py::arg("Workers") = 1)
        .def("incidentSpectrum", [heights](const PreparedSimulation& self, py::object values) {
            const auto thicknesses=heights(self,values);
            SpectrumResult result;
            { py::gil_scoped_release release;
              result=self.solver.solveIncidentSpectrum(thicknesses,self.excitation); }
            return incidentSpectrumDict({result},self.excitation);
        }, py::arg("Thicknesses")=py::none())
        .def("diffractionAmplitudes", [heights](const PreparedSimulation& self, py::object values) {
            const auto thicknesses=heights(self,values);
            std::vector<rcwa::DiffractionAmplitude> result;
            { py::gil_scoped_release release;
              result=self.solver.solveDiffractionAmplitudes(thicknesses,self.excitation); }
            return diffractionAmplitudeList(result);
        }, py::arg("Thicknesses")=py::none())
        .def("directionalThermalChannels", [heights](const PreparedSimulation& self,
                py::object values, py::object polarizations) {
            const auto thicknesses=heights(self,values);
            const auto channels=thermalChannelPolarizations(polarizations);
            DirectionalThermalChannelResult result;
            { py::gil_scoped_release release;
              result=self.solver.solveDirectionalThermalChannels(thicknesses); }
            return directionalThermalChannelArray({result},channels);
        }, py::arg("Thicknesses")=py::none(), py::arg("Polarizations")=py::none())
        .def("observables", [heights](const PreparedSimulation& self,
                py::object values, py::object polarizations) {
            const auto thicknesses=heights(self,values);
            const auto channels=thermalChannelPolarizations(polarizations);
            rcwa::PreparedObservables result;
            { py::gil_scoped_release release;
              result=self.solver.solveObservables(thicknesses,self.excitation); }
            return py::make_tuple(incidentSpectrumDict({result.spectrum},self.excitation),
                                 directionalThermalChannelArray({result.thermal},channels));
        }, py::arg("Thicknesses")=py::none(), py::arg("Polarizations")=py::none())
        .def("observablesBatch", [](const PreparedSimulation& self, py::iterable profiles,
                py::object polarizations, int workers) {
            std::vector<std::vector<Real>> thicknesses;
            for (py::handle values:profiles) thicknesses.push_back(realVectorFromObject(values,"Thicknesses"));
            const auto channels=thermalChannelPolarizations(polarizations);
            std::vector<rcwa::PreparedObservables> results;
            { py::gil_scoped_release release;
              results=self.solver.solveObservablesBatch(thicknesses,self.excitation,workers); }
            std::vector<SpectrumResult> spectra;
            std::vector<DirectionalThermalChannelResult> thermal;
            spectra.reserve(results.size());thermal.reserve(results.size());
            for (auto& result:results) {
                spectra.push_back(std::move(result.spectrum));thermal.push_back(std::move(result.thermal));
            }
            return py::make_tuple(incidentSpectrumDict(spectra,self.excitation),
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
              result = self.solver.solveLayerAbsorption(thicknesses,
                  options, self.excitation); }
            return layerAbsorptionList(result, self.layerNames);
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
              result = self.solver.solvePowerDensity(thicknesses, {{point[0],point[1],point[2]}}, self.excitation); }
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
                const auto found = std::find(self.layerNames.begin(), self.layerNames.end(), name);
                if (found != self.layerNames.end()) index = static_cast<int>(found - self.layerNames.begin());
                else if (name == "Superstrate") index = -1;
                else if (name == "Substrate") index = static_cast<int>(self.layerNames.size());
                else throw std::invalid_argument("unknown prepared layer name");
            }
            rcwa::PowerFluxResult result;
            { py::gil_scoped_release release;
              result = self.solver.solvePowerFlux(thicknesses, index, z, self.excitation); }
            if (!std::isfinite(result.forward) || !std::isfinite(result.backward))
                throw std::domain_error("directional conductor flux is undefined at exact aperture cutoff; net absorption remains available");
            py::array_t<Real> out(2);
            out.mutable_data()[0] = result.forward; out.mutable_data()[1] = result.backward;
            return out;
        }, py::arg("Layer"), py::arg("zOffset") = 0., py::arg("Thicknesses") = py::none())
        .def("spectrum", [heights](const PreparedSimulation& self, py::object values, py::object polarizations) {
            const auto thicknesses = heights(self, values);
            const auto pols = polarizationsFromObject(polarizations, self.polarization);
            std::vector<SpectrumResult> results;
            { py::gil_scoped_release release; results = self.solver.solveSpectrum(thicknesses, pols); }
            return spectrumArrayImpl(results, pols);
        }, py::arg("Thicknesses") = py::none(), py::arg("Polarizations") = py::none())
        .def("diffractionOrders", [heights](const PreparedSimulation& self, py::object values, py::object polarizations) {
            const auto thicknesses = heights(self, values);
            const auto pols = polarizationsFromObject(polarizations, self.polarization);
            std::vector<SpectrumResult> results;
            { py::gil_scoped_release release; results = self.solver.solveSpectrum(thicknesses, pols); }
            return diffractionOrdersArrayWith(results, self.solver.geometry().basis.orders,
                [&](std::size_t i) { return pols.at(i); });
        }, py::arg("Thicknesses") = py::none(), py::arg("Polarizations") = py::none())
        .def("diffractionJones", [heights](const PreparedSimulation& self, py::object values,
                bool fromBottom, std::array<int,2> incidentOrder) {
            const auto thicknesses = heights(self, values);
            std::vector<rcwa::DiffractionJonesResult> rows;
            { py::gil_scoped_release release;
              rows = self.solver.solveDiffractionJones(
                  thicknesses, fromBottom, {incidentOrder[0], incidentOrder[1]}); }
            return diffractionJonesList(rows);
        }, py::arg("Thicknesses") = py::none(), py::arg("FromBottom") = false,
           py::arg("IncidentOrder") = std::array<int,2>{0,0})
        .def("diffractionResult", [heights](const PreparedSimulation& self, py::object values,
                std::array<int,2> incidentOrder) {
            const auto thicknesses = heights(self, values);
            std::vector<rcwa::DiffractionJonesResult> rows;
            { py::gil_scoped_release release;
              rows = self.solver.solveDiffractionJonesBoth(
                  thicknesses, {incidentOrder[0], incidentOrder[1]}); }
            return diffractionJonesList(rows);
        }, py::arg("Thicknesses") = py::none(),
           py::arg("IncidentOrder") = std::array<int,2>{0,0})
        .def("sParameters", [heights](const PreparedSimulation& self, py::object values) {
            const auto thicknesses = heights(self, values);
            SParameterResult result;
            { py::gil_scoped_release release; result = self.solver.solveSParameters(thicknesses); }
            return sparameterArray(result);
        }, py::arg("Thicknesses") = py::none())
        .def("sParametersComplexThickness", [](const PreparedSimulation& self, const std::vector<Complex>& values) {
            SParameterResult result;
            { py::gil_scoped_release release; result = self.solver.solveComplexThickness(values); }
            return sparameterArray(result);
        }, py::arg("Thicknesses"))
        .def("scattering", [heights](const PreparedSimulation& self, py::object values, Real cutoff,
                py::object topIn, py::object bottomIn, py::object topOut, py::object bottomOut) {
            const auto thicknesses=heights(self,values);
            const auto indices=[&](py::object ids) {
                if(!ids.is_none()) return ids.cast<std::vector<std::size_t>>();
                std::vector<std::size_t> all(2*self.solver.geometry().totalHarmonics);
                std::iota(all.begin(),all.end(),0);return all;
            };
            const auto ti=indices(topIn),bi=indices(bottomIn),to=indices(topOut),bo=indices(bottomOut);
            rcwa::TruncatedScattering result;
            { py::gil_scoped_release release;
              result=self.solver.solveTruncated(thicknesses,cutoff);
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
            const auto pols = polarizationsFromObject(polarizations, self.polarization);
            std::vector<SpectrumResult> results;
            { py::gil_scoped_release release; results = self.solver.solveSpectrumBatch(thicknesses, pols, workers); }
            return spectrumArrayImpl(results, pols);
        }, py::arg("ThicknessProfiles"), py::arg("Polarizations") = py::none(), py::arg("Workers") = 1);
}

Simulation newSimulation(py::object lattice, py::object orders) {
    return Simulation(std::move(lattice), std::move(orders));
}

} // namespace

void bindRcwaCpp(py::module_& m) {
    bindRcwaSparse(m);
    bindRcwaModes(m);
    bindRcwaAnalysis(m);
    Simulation::bindPreparedStack(m);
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
        .def("setRegionTriangle",
             &Simulation::setRegionTriangle,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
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
        .def("setRegionStripe",
             &Simulation::setRegionStripe,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("Width"))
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
        .def("setFrequency", &Simulation::setFrequency, py::arg("Frequency"))
        .def("setWavelength", &Simulation::setWavelength, py::arg("Wavelength"))
        .def("prepareResonance", &Simulation::prepareResonance,
             py::arg("ReferenceWavelength")=py::none(),py::kw_only(),
             py::arg("MaterialModels")=py::dict(),py::arg("Subdivisions")=1)
        .def("resonanceBands", [](const Simulation& self,py::object seeds,py::kwargs options) {
            return py::module_::import("sRCWA.modes").attr("resonanceBands")(
                py::cast(&self,py::return_value_policy::reference),seeds,**options);
        },py::arg("Seeds"))
        .def("blochModes", &Simulation::getBlochModes, py::arg("BlochVector")=std::array<Complex,2>{}, py::arg("Wavelength")=py::none(), py::arg("Branch")=0)
        .def("layerEigenmodes", &Simulation::getLayerEigenmodes, py::arg("Layer"), py::arg("BlochVector")=std::array<Complex,2>{}, py::arg("Wavelength")=py::none())
        .def("bandStructure", &Simulation::trackBands, py::arg("Wavelengths"), py::arg("BlochVectors"), py::arg("Branch")=0, py::arg("Track")=true, py::arg("Unwrap")=true, py::arg("DegeneracyTolerance")=1e-7, py::arg("MinimumOverlap")=.5, py::arg("TrackingAxis")="Wavelength")
        .def("groupVelocity", &Simulation::groupVelocity, py::arg("BlochVector")=std::array<Complex,2>{}, py::arg("Wavelength")=py::none(), py::arg("RelativeStep")=1e-4, py::arg("Tolerance")=1e-4)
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
             py::arg("Layer") = py::none(),
             py::arg("zOffset") = 0.0,
             "With Layer: signed forward/backward cell-averaged flux at zOffset. Without Layer: legacy [R,T].")
        .def("powerFluxByOrder",&Simulation::getPowerFluxByOrder,py::arg("Layer"),py::arg("zOffset")=0.0)
        .def("diffractionAmplitudes",&Simulation::getDiffractionAmplitudes,py::arg("Wavelength")=py::none())
        .def("diffractionJones",&Simulation::getDiffractionJones,
             py::arg("Wavelength")=py::none(), py::arg("FromBottom")=false,
             py::arg("IncidentOrder")=std::array<int,2>{0,0},
             "Return the complete 2x2 (output s/p, input TE/TM) Jones matrix "
             "for every reflected and transmitted diffraction order.")
        .def("diffractionResult", &Simulation::getDiffractionResult,
             py::arg("Wavelength")=py::none(),
             py::arg("IncidentOrder")=std::array<int,2>{0,0},
             "Return Reticolo res2-style rows for both top and bottom incidence, "
             "including TE/TM order efficiencies and Jones matrices.")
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
        .def("spectrumAndDirectionalThermalChannelsForAngles",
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
        .def("spectrumForAnglePolarizationPairs",
             &Simulation::getSpectrumForAnglePolarizationPairs,
             py::arg("Wavelengths"),
             py::arg("Angles"),
             py::arg("Polarizations"),
             py::arg("Phi") = 0.0,
             py::arg("Workers") = 1)
        .def("diffractionOrdersForAnglePolarizationPairs",
             &Simulation::getDiffractionOrdersForAnglePolarizationPairs,
             py::arg("Wavelengths"),
             py::arg("Angles"),
             py::arg("Polarizations"),
             py::arg("Phi") = 0.0,
             py::arg("Workers") = 1)
        .def("sParameters",
             &Simulation::getSParameters,
             py::arg("Wavelength"),
             py::arg("Theta") = py::none(),
             py::arg("Phi") = py::none())
        .def("sParametersWithPerfectBoundary",
             &Simulation::getSParametersWithPerfectBoundary,
             py::arg("Wavelength"),
             py::arg("Boundary"),
             py::arg("Theta") = py::none(),
             py::arg("Phi") = py::none())
        .def("sParametersAnalyticContinuationAtGamma",
             &Simulation::getSParametersAnalyticContinuationAtGamma,
             py::arg("Wavelength"),
             "Return the complete amplitude S matrix at Gamma without real-power "
             "normalization. This is intended for complex-frequency analytic "
             "continuation represented through complex-scaled epsilon and mu.")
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
         .def("fieldPlane",
             &Simulation::getFieldPlaneAutomatic,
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
             "Sample near fields with geometry-aware defaults. Components may be "
             "one name or a sequence. The current excitation is inherited; the "
             "default cross section spans one periodic cell and the finite stack.")
         .def("excitedFieldGrid", &Simulation::getExcitedFieldGrid,
             py::arg("Excitation"), py::arg("Wavelength")=py::none(),
             py::arg("Components")=py::str("E"), py::kw_only(),
             py::arg("Plane")=py::str("auto"), py::arg("Bounds")=py::none(),
             py::arg("Points")=py::none(), py::arg("fixed_um")=py::none(), py::arg("Workers")=0,
             py::arg("SamplePoints")=py::none())
         .def("excitedFields", [](const Simulation& self, py::dict excitation, py::object points,
                                     py::object wavelength, int workers) {
             const auto components=py::make_tuple("Ex","Ey","Ez","Hx","Hy","Hz");
             auto out=self.getExcitedFieldGrid(excitation,wavelength,components,py::str("xz"),py::none(),
                 py::none(),py::none(),workers,points);
             return out["values"].attr("reshape")(6,-1).attr("T").attr("copy")();
         },py::arg("Excitation"),py::arg("Points"),py::arg("Wavelength")=py::none(),py::arg("Workers")=0)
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
        "AddLayer; a layer remains uniform when it has no regions and becomes "
        "patterned when SetRegion... is called. Orders=(Nx, Ny) always uses "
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
