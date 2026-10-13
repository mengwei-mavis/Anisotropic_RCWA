#include "rcwa/computation.hpp"
#include "rcwa/prepared.hpp"

#include <algorithm>
#include <exception>
#include <mutex>
#include <map>
#include <stdexcept>
#include <utility>
#include <chrono>
#include <cstring>
#include <fstream>
#include <sstream>
#include <type_traits>
#include <tuple>
#include <iterator>

#include "rcwa/solver.hpp"
#include "rcwa/symmetry.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace rcwa {

namespace {
// Archive fields are explicit: no native struct padding, pointers, callbacks,
// mutexes or process-local cache paths enter the persistent representation.
template<class A, class T> void archive(A& a, T& value);
struct ArchiveWriter {
    static constexpr bool reading = false;
    std::ostream& stream;
    std::uint32_t version{3};
    template<class... T> void operator()(const T&... value) { (archive(*this, value), ...); }
    void bytes(const void* data, std::size_t size) {
        stream.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
        if (!stream) throw std::runtime_error("prepared archive write failed");
    }
};
struct ArchiveReader {
    static constexpr bool reading = true;
    std::istream& stream;
    std::uint64_t remaining;
    std::uint32_t version{3};
    template<class... T> void operator()(T&... value) { (archive(*this, value), ...); }
    void bytes(void* data, std::size_t size) {
        if (size > remaining) throw std::runtime_error("truncated prepared archive");
        stream.read(static_cast<char*>(data), static_cast<std::streamsize>(size));
        if (!stream) throw std::runtime_error("prepared archive read failed");
        remaining -= size;
    }
    std::size_t count() {
        std::uint64_t n{}; (*this)(n);
        // Every sequence entry occupies at least one byte; check before allocating.
        if (n > remaining || n > std::numeric_limits<std::size_t>::max())
            throw std::runtime_error("invalid prepared archive count");
        return static_cast<std::size_t>(n);
    }
};
template<class T> struct Sequence : std::false_type {};
template<class T, class Alloc> struct Sequence<std::vector<T, Alloc>> : std::true_type {};
template<class T> struct Optional : std::false_type {};
template<class T> struct Optional<std::optional<T>> : std::true_type {};
template<class T> struct Shared : std::false_type {};
template<class T> struct Shared<std::shared_ptr<T>> : std::true_type {};
template<class T> struct Array : std::false_type {};
template<class T, std::size_t N> struct Array<std::array<T,N>> : std::true_type {};
template<class A,class T> void archiveValues(A& a,T* values,std::size_t count) {
    using U=std::remove_cv_t<T>;
    static_assert(std::is_trivially_copyable_v<U>);
    static_assert(!std::is_same_v<U,Complex> || sizeof(Complex)==2*sizeof(Real));
    a.bytes(values,checkedProduct(count,sizeof(U),"prepared values"));
    if constexpr (A::reading && (std::is_same_v<U,Complex> || std::is_floating_point_v<U>)) {
        for (std::size_t i=0;i<count;++i) {
            if constexpr (std::is_same_v<U,Complex>) requireFinite(values[i],"prepared archive value");
            else if (std::isnan(values[i])) throw std::runtime_error("NaN in prepared archive");
        }
    }
}

template<class A, class T> void archive(A& a, T& v) {
    using U = std::remove_cv_t<T>;
    if constexpr (std::is_same_v<U,bool>) {
        std::uint8_t flag = v ? 1 : 0; a(flag);
        if constexpr (A::reading) {
            if (flag > 1) throw std::runtime_error("invalid prepared archive flag");
            v = flag != 0;
        }
    } else if constexpr (std::is_enum_v<U>) {
        std::int32_t value = static_cast<std::int32_t>(v); a(value);
        if constexpr (A::reading) {
            constexpr int maximum=[] {
                if constexpr (std::is_same_v<U,Polarization>) return int(Polarization::RCP);
                else if constexpr (std::is_same_v<U,LatticeTruncation>) return int(LatticeTruncation::Parallelogramic);
                else if constexpr (std::is_same_v<U,FieldReconstruction>) return int(FieldReconstruction::Continuous);
                else if constexpr (std::is_same_v<U,PolarizationBasis>) return int(PolarizationBasis::Jones);
                else if constexpr (std::is_same_v<U,LiOrder>) return int(LiOrder::Auto);
                else if constexpr (std::is_same_v<U,FourierFormulation>) return int(FourierFormulation::Kottke);
                else if constexpr (std::is_same_v<U,TensorFactorizationApplicability>) return int(TensorFactorizationApplicability::CurvedOrOblique);
                else if constexpr (std::is_same_v<U,PatternRegionShape>) return int(PatternRegionShape::Trapezoid);
                else if constexpr (std::is_same_v<U,PerfectBoundary>) return int(PerfectBoundary::PMC);
                else if constexpr (std::is_same_v<U,LayerComputationKind>) return int(LayerComputationKind::Conductor);
                else { static_assert(sizeof(U)==0,"missing archive enum range"); return 0; }
            }();
            if (value < 0 || value > maximum) throw std::runtime_error("invalid prepared archive enum");
            v = static_cast<U>(value);
        }
    } else if constexpr (std::is_arithmetic_v<U>) {
        a.bytes(&v, sizeof(v));
        if constexpr (A::reading && std::is_floating_point_v<U>) {
            if (std::isnan(v)) throw std::runtime_error("NaN in prepared archive");
        }
    } else if constexpr (std::is_same_v<U,Complex>) {
        Real re=v.real(), im=v.imag(); a(re,im);
        if constexpr (A::reading) {
            v={re,im}; requireFinite(v,"prepared archive complex value");
        }
    } else if constexpr (std::is_same_v<U,std::string>) {
        if constexpr (A::reading) v.resize(a.count());
        else a(std::uint64_t(v.size()));
        a.bytes(v.data(),v.size());
    } else if constexpr (Sequence<U>::value) {
        using V=typename U::value_type;
        constexpr bool numeric=(std::is_arithmetic_v<V> && !std::is_same_v<V,bool>) || std::is_same_v<V,Complex>;
        if constexpr (A::reading && numeric) {
            const auto count=a.count();
            if (count>a.remaining/sizeof(V)) throw std::runtime_error("truncated prepared numeric sequence");
            v.resize(count);
            archiveValues(a,v.data(),v.size());
        } else if constexpr (A::reading) {
            const auto count=a.count();
            v.clear();
            // Do not allocate count*sizeof(T) before its encoded entries have
            // been validated (a corrupted count can otherwise amplify memory).
            for (std::size_t i=0;i<count;++i) { typename U::value_type item{}; a(item); v.push_back(std::move(item)); }
        } else {
            a(std::uint64_t(v.size()));
            if constexpr (numeric) archiveValues(a,v.data(),v.size());
            else for (const auto& item:v) a(item);
        }
    } else if constexpr (Array<U>::value) {
        if constexpr (std::is_same_v<typename U::value_type,Complex>) archiveValues(a,v.data(),v.size());
        else for (auto& item:v) a(item);
    } else if constexpr (Optional<U>::value) {
        bool present=v.has_value(); a(present);
        if constexpr (A::reading) { if (present) v.emplace(); else v.reset(); }
        if (present) a(*v);
    } else if constexpr (Shared<U>::value) {
        bool present=bool(v); a(present);
        if constexpr (A::reading) {
            if (present) {
                auto item=std::make_shared<std::remove_const_t<typename U::element_type>>();
                a(*item); v=std::move(item);
            } else v.reset();
        } else if (present) a(*v);
    } else if constexpr (std::is_same_v<U,Matrix>) {
        std::uint64_t r=v.rows(), c=v.cols(); a(r,c);
        if constexpr (A::reading) {
            const auto n=checkedProduct(r,c,"prepared archive matrix");
            if (n>a.remaining/sizeof(Complex)) throw std::runtime_error("invalid prepared matrix size");
            v=Matrix(static_cast<std::size_t>(r),static_cast<std::size_t>(c));
        }
        archiveValues(a,v.data().data(),v.size());
    } else if constexpr (std::is_same_v<U,DiagonalOperator>) {
        if constexpr (A::reading) { std::vector<Complex> values; a(values); v=DiagonalOperator(std::move(values)); }
        else a(v.values());
    } else if constexpr (std::is_same_v<U,Vec2>) a(v.x,v.y);
    else if constexpr (std::is_same_v<U,HarmonicIndex>) a(v.m,v.n);
    else if constexpr (std::is_same_v<U,HarmonicRanges>) a(v.minX,v.maxX,v.minY,v.maxY);
    else if constexpr (std::is_same_v<U,HarmonicBasis>) a(v.orders,v.orderX,v.orderY,v.truncation);
    else if constexpr (std::is_same_v<U,StackLattice>) a(v.periodXUm,v.periodYUm,v.hasPeriodicLayer);
    else if constexpr (std::is_same_v<U,Tensor3>) a(v.v);
    else if constexpr (std::is_same_v<U,Material>) {
        if constexpr (A::reading) {
            std::string name; Tensor3 eps,mu; a(name,eps,mu); v=Material::anisotropic(std::move(name),eps,mu);
        } else {
            if (v.isDispersive()) throw std::logic_error("prepared archive material must be frozen");
            const auto [eps,mu]=v.tensors(); a(v.name(),eps,mu);
        }
    } else if constexpr (std::is_same_v<U,FourierConvergenceOptions>) {
        a(v.polarizationDecomposition,v.polarizationBasis,v.subpixelSmoothing,
          v.lanczosSmoothing,v.lanczosPower,v.lanczosWidth,v.resolution,
          v.analyticCircularGeometry,v.liOrder,v.liOperatorOrders);
        if constexpr (A::reading) validateFourierConvergenceOptions(v);
    } else if constexpr (std::is_same_v<U,PiecewiseMaterialGrid>) {
        a(v.x,v.y,v.epsilon,v.mu,v.midpointQuadrature);
        if constexpr (A::reading) { if (a.version>=2) a(v.originFraction); }
        else a(v.originFraction);
        if constexpr (A::reading) {
            if (v.x.size()<2 || v.y.size()<2 ||
                v.epsilon.size()!=checkedProduct(v.x.size()-1,v.y.size()-1,"archive material grid") ||
                v.epsilon.size()!=v.mu.size() ||
                !std::is_sorted(v.x.begin(),v.x.end()) || !std::is_sorted(v.y.begin(),v.y.end()))
                throw std::runtime_error("invalid prepared material grid");
        }
    } else if constexpr (std::is_same_v<U,TensorFourierMatrices>) {
        a(v.fieldGrid,v.eps,v.mu,v.liEpsQ,v.liEpsQZzInverse,v.liMuQ,v.liMuQZzInverse,v.metadata);
    } else if constexpr (std::is_same_v<U,TensorFourierMatrices::Metadata>) {
        a(v.valid,v.harmonicCount,v.factorizationComplete,v.scalarEpsilonBlocks,
          v.commonScalarMuIdentity,v.commonScalarMu,v.diagonalEpsilonBlocks,
          v.sequentialLiFactorization2d,v.liOrder,v.liOperatorOrders,
          v.tensorFactorizationApplicability,v.analyticDirectConvolution,
          v.factorizationUsesSampledGeometry,v.requiresJointConvergence,v.formulation,
          v.lanczosSmoothingApplied,v.formulationResolution,v.fingerprint);
    } else if constexpr (std::is_same_v<U,PatternRegion>) {
        a(v.shape,v.material,v.center,v.angleDeg,v.radiusUm,v.radiusXUm,v.radiusYUm,
          v.innerRadiusUm,v.cornerRadiusUm,v.lengthUm,v.crossArmHalfwidthsUm,
          v.halfwidthXUm,v.halfwidthYUm,v.reticoloRectangleCount,v.boundaryVertices,
          v.verticesPerCorner,v.verticesPerCap,v.vertices);
    } else if constexpr (std::is_same_v<U,UniformLayer>) a(v.material,v.thicknessUm);
    else if constexpr (std::is_same_v<U,GratingLayer>) {
        a(v.materialRidge,v.materialGroove,v.fillFactor,v.periodUm,v.periodYUm,
          v.ridgeOffsetUm,v.thicknessUm,v.fourierOptions);
    } else if constexpr (std::is_same_v<U,PeriodicLayer2D>) {
        a(v.cells,v.sampleCountX,v.sampleCountY,v.periodXUm,v.periodYUm,v.thicknessUm,v.fourierOptions);
        if constexpr (A::reading) { if (a.version>=2) a(v.originUm); }
        else a(v.originUm);
    } else if constexpr (std::is_same_v<U,PatternedLayer2D>) {
        // geometryCache is an optional sampling accelerator, not physical state.
        a(v.background,v.regions,v.periodXUm,v.periodYUm,v.thicknessUm,
          v.sampleCountX,v.sampleCountY,v.preferAnalytic,v.fourierOptions);
    } else if constexpr (std::is_same_v<U,PrecomputedPeriodicLayer2D>) {
        a(v.tensors,v.sourceMaterials,v.periodXUm,v.periodYUm,v.thicknessUm);
    } else if constexpr (std::is_same_v<U,ConductorAperture>) {
        a(v.material,v.center,v.widthsUm,v.modeOrderX,v.modeOrderY);
    } else if constexpr (std::is_same_v<U,ConductorLayer>) {
        a(v.periodXUm,v.periodYUm,v.thicknessUm,v.boundary,v.apertures);
        if constexpr (A::reading) validateConductorLayer(v);
    } else if constexpr (std::is_same_v<U,LayerSpec>) {
        std::uint8_t index=static_cast<std::uint8_t>(v.index()); a(index);
        if constexpr (A::reading) {
            switch(index) {
                case 0: v=UniformLayer{}; break;
                case 1: v=GratingLayer{}; break;
                case 2: v=PeriodicLayer2D{}; break;
                case 3: v=PatternedLayer2D{}; break;
                case 4: v=ConductorLayer{}; break;
                case 5: v=PrecomputedPeriodicLayer2DPtr{}; break;
                default: throw std::runtime_error("invalid prepared layer type");
            }
        }
        std::visit([&](auto& layer){a(layer);},v);
    } else if constexpr (std::is_same_v<U,ComputationOptions>) {
        // Process-local cache locations and counters intentionally start fresh.
        a(v.symmetry.automatic,v.symmetry.xUm,v.symmetry.yUm,v.sparseProducts);
        a(v.scatteringMemory.budgetBytes,v.scatteringMemory.blockSize);
        if (a.version>=3) a(v.fieldMemory.budgetBytes,v.fieldMemory.blockSize);
    } else if constexpr (std::is_same_v<U,SolverState>) {
        a(v.wavelengthUm,v.thetaDeg,v.phiDeg,v.harmonicCount,v.orderX,v.orderY,
          v.harmonicCountMode,v.truncation,v.pol,v.fourierOptions,v.fieldReconstruction,
          v.computation,v.harmonicRanges,v.periodUm,v.superstrate,v.substrate,v.layers);
    } else if constexpr (std::is_same_v<U,UniformModeBlock>) {
        a(v.values,v.inverse,v.inverseReliable);
    } else if constexpr (std::is_same_v<U,MirrorPortData::Sector>) {
        a(v.down,v.up,v.downColumns,v.upColumns);
    } else if constexpr (std::is_same_v<U,MirrorPortData>) {
        a(v.sectors,v.toOriginalDown,v.toOriginalUp);
    } else if constexpr (std::is_same_v<U,SMatrix>) a(v.S11,v.S12,v.S21,v.S22);
    else if constexpr (std::is_same_v<U,ConductorMode>) {
        a(v.aperture,v.te,v.tem,v.mx,v.my,v.kx,v.ky,v.normalization,v.epsilon,v.mu,v.gamma);
    } else if constexpr (std::is_same_v<U,ConductorCoupling>) {
        a(v.overlap,v.dual,v.upOverlap,v.downOverlap,v.admittance,v.plusRhs,v.minusRhs,
          v.wallTop,v.wallBottom,v.portModes);
    } else if constexpr (std::is_same_v<U,ConductorModalData>) {
        a(v.layer,v.wavelengthUm,v.blochKx,v.blochKy,v.basis,v.kx,v.ky,v.modes,
          v.propagationThicknessUm,v.coupling,v.plus,v.minus);
    } else if constexpr (std::is_same_v<U,LayerModes>) {
        a(v.W,v.phase,v.gamma,v.kind,v.usesAnalyticScalarBasis,v.usedYMirrorSymmetrySplit,
          v.uniformBlocks,v.propagationSubsteps,v.scattering,v.conductor,
          v.conductorGroupOffset,v.mirrorPorts);
    } else if constexpr (std::is_same_v<U,PreparedStack>) {
        a(v.Kx,v.Ky,v.media,v.basis,v.totalHarmonics,v.centerIdx,v.lattice,
          v.finiteLayerModalBasisBuilds,v.finiteLayerModalBasisReuses);
    } else static_assert(sizeof(U)==0,"missing prepared archive field codec");
}

constexpr std::uint64_t preparedMagic=UINT64_C(0x5243574150525031);
struct ArchiveHeader {
    std::uint64_t magic{preparedMagic};
    std::uint32_t version{3}, precision{sizeof(Real)}, endian{0x01020304}, sizeType{sizeof(std::size_t)};
    std::uint64_t size{}, hash{};
};
template<class A> void header(A& a, ArchiveHeader& h) {
    a(h.magic,h.version,h.precision,h.endian,h.sizeType,h.size,h.hash);
}
constexpr std::size_t archiveHeaderSize=40;
std::uint64_t archiveHash(std::istream& stream, std::uint64_t size) {
    std::array<char,65536> buffer{};
    std::uint64_t hash=UINT64_C(14695981039346656037);
    while (size) {
        const auto count=static_cast<std::size_t>(std::min<std::uint64_t>(size,buffer.size()));
        if (!stream.read(buffer.data(),count)) throw std::runtime_error("truncated prepared archive");
        for (std::size_t i=0;i<count;++i) { hash^=static_cast<unsigned char>(buffer[i]); hash*=UINT64_C(1099511628211); }
        size-=count;
    }
    return hash;
}

Material freezeMaterial(const Material& material, Real wavelength) {
    const auto [eps, mu] = material.tensors(wavelength);
    return Material::anisotropic(material.name(), eps, mu);
}

SolverState freezeState(SolverState state) {
    const auto freeze = [&](Material& material) { material = freezeMaterial(material, state.wavelengthUm); };
    freeze(state.superstrate); freeze(state.substrate);
    for (auto& spec : state.layers) std::visit([&](auto& layer) {
        using T = std::decay_t<decltype(layer)>;
        if constexpr (std::is_same_v<T, UniformLayer>) freeze(layer.material);
        else if constexpr (std::is_same_v<T, GratingLayer>) { freeze(layer.materialRidge); freeze(layer.materialGroove); }
        else if constexpr (std::is_same_v<T, PatternedLayer2D>) {
            freeze(layer.background);
            for (auto& region : layer.regions) freeze(region.material);
        } else if constexpr (std::is_same_v<T, PeriodicLayer2D>) {
            for (auto& material : layer.cells) freeze(material);
        } else if constexpr (std::is_same_v<T, ConductorLayer>) {
            for (auto& aperture : layer.apertures) freeze(aperture.material);
        } else if constexpr (std::is_same_v<T, PrecomputedPeriodicLayer2DPtr>) {
            if (layer && std::any_of(layer->sourceMaterials.begin(), layer->sourceMaterials.end(),
                    [](const auto& material) { return material.isDispersive(); })) {
                auto frozen = std::make_shared<PrecomputedPeriodicLayer2D>(*layer);
                for (auto& material : frozen->sourceMaterials) freeze(material);
                layer = std::move(frozen);
            }
        }
    }, spec);
    return state;
}

void validateModules(const std::vector<ProfileModule>& modules, std::size_t textureCount) {
    for (const auto& module : modules) {
        if (module.textures.size() != module.thicknessesUm.size())
            throw std::invalid_argument("module counts must match");
        if (!std::isfinite(module.shiftUm.x) || !std::isfinite(module.shiftUm.y))
            throw std::invalid_argument("module shift must be finite");
        for (std::size_t i = 0; i < module.textures.size(); ++i) {
            if (module.textures[i] >= textureCount)
                throw std::out_of_range("module texture out of range");
            if (!std::isfinite(module.thicknessesUm[i]) || module.thicknessesUm[i] < 0)
                throw std::invalid_argument("invalid module thickness");
        }
    }
}

bool moduleIsShifted(const ProfileModule& module, const StackLattice& lattice) {
    return std::remainder(module.shiftUm.x, lattice.periodXUm) != 0 ||
        std::remainder(module.shiftUm.y, lattice.periodYUm) != 0;
}
}

struct PreparedStackSolver::Data {
    Real wavelengthUm, thetaDeg, phiDeg;
    ComputationOptions computation;
    StackGeometry geometry;
    std::vector<Real> thicknesses;
    std::size_t modalBasisBuilds;
    ThicknessScatteringPlan plan;
    std::vector<LayerModes> media;
    SolverState state;
    DiagonalOperator kx, ky;
    PeriodicTensorCache cache;
    PreparedStack ports;
    mutable std::once_flag thermalValidation;
    mutable std::exception_ptr thermalError;

    Data(SolverState source, PreparedStack stack, PeriodicTensorCache tensors)
        : wavelengthUm(source.wavelengthUm), thetaDeg(source.thetaDeg), phiDeg(source.phiDeg),
          computation(source.computation),
          geometry{std::move(stack.basis), stack.lattice, stack.totalHarmonics, stack.centerIdx},
          thicknesses(finiteLayerThicknesses(source.layers)),
          modalBasisBuilds(stack.finiteLayerModalBasisBuilds),
          plan(stack.media, wavelengthUm), media(std::move(stack.media)), state(std::move(source)),
          kx(std::move(stack.Kx)), ky(std::move(stack.Ky)), cache(std::move(tensors)) {
        state.periodUm=Vec2{geometry.lattice.periodXUm,geometry.lattice.periodYUm};
        // Far-field postprocessing needs only exterior bases, never updated
        // interior eigenvectors or a second conductor face-matching solve.
        ports.Kx = kx; ports.Ky = ky;
        ports.basis = geometry.basis; ports.lattice = geometry.lattice;
        ports.totalHarmonics = geometry.totalHarmonics;
        ports.centerIdx = geometry.centerIdx;
        ports.media = {media.front(), media.back()};
    }

    void validateThermal() const {
        std::call_once(thermalValidation, [&] {
            try {
                const StackBuilder builder = makeStackBuilder(state);
                builder.validateThermalPassivity(wavelengthUm, state.superstrate, state.substrate);
            } catch (...) {
                thermalError = std::current_exception();
            }
        });
        if (thermalError) std::rethrow_exception(thermalError);
    }

    DirectionalThermalChannelResult thermal(const SMatrix& scattering) const {
        const auto channels = computeTopDirectionalThermalChannels(ports.media, scattering);
        return makeDirectionalThermalChannelResult(
            projectThermalChannels(channels, geometry.totalHarmonics, geometry.centerIdx),
            ports, wavelengthUm, thetaDeg, phiDeg);
    }

    SolverState stateFor(const std::vector<Real>& heights) const {
        if (heights.size() != thicknesses.size()) throw std::invalid_argument("profile thickness count mismatch");
        auto result = state;
        for (std::size_t i = 0; i < heights.size(); ++i)
            result.layers[i] = layerWithThickness(std::move(result.layers[i]), heights[i]);
        return result;
    }

    PreparedStack stackFor(const std::vector<Real>& heights) const {
        if (heights.size() != thicknesses.size()) throw std::invalid_argument("profile thickness count mismatch");
        PreparedStack stack;
        stack.Kx = kx; stack.Ky = ky; stack.basis = geometry.basis;
        stack.lattice = geometry.lattice; stack.totalHarmonics = geometry.totalHarmonics;
        stack.centerIdx = geometry.centerIdx; stack.media = media;
        for (std::size_t i = 0; i < heights.size(); ++i)
            updateLayerPropagation(stack.media[i+1], heights[i], wavelengthUm);
        connectConductorLayers(stack.media);
        return stack;
    }
};

PreparedStackSolver::PreparedStackSolver(const SolverState& state) {
    const ComputationScope scope(state.computation);
    auto frozen = freezeState(state);
    const StackBuilder builder = makeStackBuilder(frozen);
    auto cache = builder.makePeriodicTensorCache(frozen.wavelengthUm);
    auto stack = builder.prepare(frozen.wavelengthUm, frozen.thetaDeg, frozen.phiDeg,
        frozen.superstrate, frozen.substrate, &cache);
    mData = std::make_shared<Data>(std::move(frozen), std::move(stack), std::move(cache));
}

void PreparedStackSolver::save(const std::filesystem::path& path, const std::string& metadata) const {
    if (path.empty()) throw std::invalid_argument("prepared archive path is empty");
    const auto& data=*mData;
    static std::atomic<std::uint64_t> sequence{};
    auto temporary=path;
    temporary += ".tmp-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+
                 "-"+std::to_string(sequence++);
    try {
        // Stream directly to disk; never duplicate all resident modal matrices.
        std::fstream stream(temporary,std::ios::in|std::ios::out|std::ios::binary|std::ios::trunc);
        if (!stream) throw std::runtime_error("cannot create prepared archive");
        ArchiveWriter writer{stream};
        ArchiveHeader h;
        // Preserve the existing format when no field workspace policy is set.
        if (!data.state.computation.fieldMemory.budgetBytes && data.state.computation.fieldMemory.blockSize==128)
            h.version=2;
        writer.version=h.version;
        header(writer,h);
        writer(metadata,data.state,data.kx,data.ky,data.media,data.geometry.basis,
               data.geometry.totalHarmonics,data.geometry.centerIdx,data.geometry.lattice,
               data.modalBasisBuilds,std::size_t{0},data.cache);
        const auto end=stream.tellp();
        if (end<static_cast<std::streamoff>(archiveHeaderSize)) throw std::runtime_error("prepared archive write failed");
        h.size=static_cast<std::uint64_t>(end)-archiveHeaderSize;
        stream.flush();
        stream.seekg(archiveHeaderSize);
        h.hash=archiveHash(stream,h.size);
        stream.seekp(0); header(writer,h);
        stream.close();
        if (!stream) throw std::runtime_error("prepared archive close failed");
#ifdef _WIN32
        if (!MoveFileExW(temporary.c_str(),path.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
            throw std::runtime_error("prepared archive publication failed");
#else
        std::filesystem::rename(temporary,path);
#endif
    } catch (...) {
        std::error_code ignored; std::filesystem::remove(temporary,ignored);
        throw;
    }
}

PreparedStackSolver PreparedStackSolver::load(const std::filesystem::path& path, std::string* metadata) {
    std::ifstream stream(path,std::ios::binary|std::ios::ate);
    if (!stream) throw std::runtime_error("cannot open prepared archive");
    const auto size=stream.tellg();
    if (size<static_cast<std::streamoff>(archiveHeaderSize)) throw std::runtime_error("truncated prepared archive header");
    stream.seekg(0);
    ArchiveReader reader{stream,static_cast<std::uint64_t>(size)};
    ArchiveHeader h; header(reader,h);
    if (h.magic!=preparedMagic || (h.version<1 || h.version>3) || h.precision!=sizeof(Real) ||
        h.endian!=0x01020304 || h.sizeType!=sizeof(std::size_t))
        throw std::runtime_error("incompatible prepared archive version, precision or platform");
    if (h.size!=reader.remaining) throw std::runtime_error("prepared archive length mismatch");
    reader.version=h.version;
    if (archiveHash(stream,h.size)!=h.hash) throw std::runtime_error("prepared archive checksum mismatch");
    stream.seekg(archiveHeaderSize);
    SolverState state;
    PreparedStack stack;
    PeriodicTensorCache cache;
    std::string extra;
    reader(extra,state,stack,cache);
    if (reader.remaining) throw std::runtime_error("trailing prepared archive data");
    requirePositive(state.wavelengthUm,"prepared wavelength");
    requireFinite(state.thetaDeg,"prepared theta"); requireFinite(state.phiDeg,"prepared phi");
    if ((state.computation.scatteringMemory.budgetBytes &&
         state.computation.scatteringMemory.budgetBytes<4096) ||
        !state.computation.scatteringMemory.blockSize)
        throw std::runtime_error("invalid prepared scattering memory policy");
    if ((state.computation.fieldMemory.budgetBytes && state.computation.fieldMemory.budgetBytes<4096) ||
        !state.computation.fieldMemory.blockSize)
        throw std::runtime_error("invalid prepared field memory policy");
    const auto count=stack.basis.size();
    if (!count || count>static_cast<std::size_t>(std::numeric_limits<int>::max()/4) ||
        stack.totalHarmonics!=static_cast<int>(count) || stack.centerIdx!=stack.basis.centerIndex() ||
        stack.Kx.size()!=count || stack.Ky.size()!=count ||
        stack.media.size()!=state.layers.size()+2 || cache.size()!=state.layers.size())
        throw std::runtime_error("inconsistent prepared archive dimensions");
    for (const auto& layer:stack.media) {
        const bool compact=!layer.uniformBlocks.empty();
        if (layer.gamma.size()!=4*count || layer.phase.size()!=4*count ||
            !layer.propagationSubsteps || (compact && layer.uniformBlocks.size()!=count) ||
            (!compact && (layer.W.rows()!=4*count || layer.W.cols()!=4*count)))
            throw std::runtime_error("invalid prepared modal dimensions");
    }
    // Validate geometry without rebuilding Fourier matrices or eigenvectors.
    const ComputationScope scope(state.computation);
    const auto builder=makeStackBuilder(state);
    const auto& expected=builder.geometry().basis.orders;
    if (expected.size()!=count || !std::equal(expected.begin(),expected.end(),stack.basis.orders.begin(),
        [](const auto& x,const auto& y){return x.m==y.m && x.n==y.n;}))
        throw std::runtime_error("prepared harmonic geometry mismatch");
    auto result=PreparedStackSolver(std::make_shared<Data>(std::move(state),std::move(stack),std::move(cache)));
    if (metadata) *metadata=std::move(extra);
    return result;
}

const std::vector<Real>& PreparedStackSolver::thicknesses() const noexcept {
    return mData->thicknesses;
}

const StackGeometry& PreparedStackSolver::geometry() const noexcept {
    return mData->geometry;
}

std::size_t PreparedStackSolver::modalBasisBuilds() const noexcept {
    return mData->modalBasisBuilds;
}

PreparedStackSolver PreparedStackSolver::withProfile(const std::vector<std::size_t>& textures,
    const std::vector<Real>& heights, std::optional<std::size_t> topTexture,
    std::optional<std::size_t> bottomTexture, const std::vector<Vec2>& shifts) const {
    if (textures.size() != heights.size()) throw std::invalid_argument("texture and thickness counts must match");
    if (!shifts.empty() && shifts.size()!=textures.size())
        throw std::invalid_argument("Shifts must contain one (dx,dy) per profile layer");
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    const auto count=data.thicknesses.size();
    const LayerSpec topSpec = UniformLayer{data.state.superstrate, 0};
    const LayerSpec bottomSpec = UniformLayer{data.state.substrate, 0};
    const auto spec=[&](std::size_t index)->const LayerSpec& {
        if (index<count) return data.state.layers[index];
        if (index==count) return topSpec;
        if (index==count+1) return bottomSpec;
        throw std::out_of_range("profile texture index out of range");
    };
    const auto modes=[&](std::size_t index)->const LayerModes& {
        if (index<count) return data.media[index+1];
        if (index==count) return data.media.front();
        if (index==count+1) return data.media.back();
        throw std::out_of_range("profile texture index out of range");
    };
    const auto exterior=[&](std::size_t index) {
        const auto& layer=spec(index);
        if (const auto* uniform=std::get_if<UniformLayer>(&layer)) return uniform->material;
        throw std::invalid_argument("exterior texture must be homogeneous");
    };
    auto state = data.state; state.layers.clear();
    const auto top=topTexture.value_or(count),bottom=bottomTexture.value_or(count+1);
    state.superstrate=exterior(top);state.substrate=exterior(bottom);
    // Prepared textures share a fixed transverse Bloch vector, not a fixed
    // incidence angle when the incident refractive index changes.
    if (top!=count) {
        const auto [eps,mu]=state.superstrate.tensors(data.wavelengthUm);
        bool scalar=true;
        for (std::size_t r=0;r<3;++r) for (std::size_t c=0;c<3;++c)
            scalar=scalar && eps(r,c)==(r==c?eps(0,0):Complex{}) && mu(r,c)==(r==c?mu(0,0):Complex{});
        const auto kx=data.kx[data.geometry.centerIdx],ky=data.ky[data.geometry.centerIdx];
        const auto indexSquared=eps(0,0)*mu(0,0);
        if (scalar && indexSquared.imag()==0 && indexSquared.real()>0 && kx.imag()==0 && ky.imag()==0) {
            const Real transverse=std::hypot(kx.real(),ky.real()),index=std::sqrt(indexSquared.real());
            if (transverse<=index) {
                state.thetaDeg=std::asin(transverse/index)*180/pi;
                if (transverse>0) state.phiDeg=std::atan2(ky.real(),kx.real())*180/pi;
            }
        }
    }
    PreparedStack stack;
    stack.Kx = data.kx; stack.Ky = data.ky; stack.basis = data.geometry.basis;
    stack.lattice = data.geometry.lattice; stack.totalHarmonics = data.geometry.totalHarmonics;
    stack.centerIdx = data.geometry.centerIdx;
    PeriodicTensorCache cache;
    state.layers.reserve(textures.size());
    stack.media.reserve(textures.size() + 2);
    cache.reserve(textures.size());
    stack.media.push_back(layerModesWithThickness(modes(top),0,data.wavelengthUm));
    bool translated=false;
    // Only this profile owns the lookup. Repetitions share immutable Fourier
    // blocks and reuse translated modes, with propagation updated per height.
    std::map<std::tuple<std::size_t, Real, Real>, std::size_t> shiftedTextures;
    for (std::size_t i = 0; i < textures.size(); ++i) {
        const auto texture = textures[i];
        Vec2 shift{};
        if (!shifts.empty()) {
            requireFinite(shifts[i].x, "profile shift x");
            requireFinite(shifts[i].y, "profile shift y");
            shift = {std::remainder(shifts[i].x, stack.lattice.periodXUm),
                     std::remainder(shifts[i].y, stack.lattice.periodYUm)};
        }
        if (shift.x == 0 && shift.y == 0) {
            state.layers.push_back(layerWithThickness(spec(texture), heights[i]));
            cache.push_back(texture < count ? data.cache.at(texture) : nullptr);
            stack.media.push_back(layerModesWithThickness(modes(texture), heights[i], data.wavelengthUm));
            continue;
        }
        translated = true;
        const auto [entry, inserted] = shiftedTextures.emplace(std::make_tuple(texture, shift.x, shift.y), i);
        if (!inserted) {
            const auto previous = entry->second;
            state.layers.push_back(layerWithThickness(state.layers[previous], heights[i]));
            cache.push_back(cache[previous]);
            stack.media.push_back(layerModesWithThickness(stack.media[previous + 1], heights[i], data.wavelengthUm));
            continue;
        }
        state.layers.push_back(layerWithThickness(spec(texture), heights[i]));
        cache.push_back(texture < count ? data.cache.at(texture) : nullptr);
        const Vec2 fraction{shift.x / stack.lattice.periodXUm, shift.y / stack.lattice.periodYUm};
        state.layers.back() = translateLayer(std::move(state.layers.back()), shift, stack.basis);
        if (cache.back()) cache.back() = std::make_shared<TensorFourierMatrices>(
            translateTensorFourierMatrices(*cache.back(), stack.basis, fraction));
        if (modes(texture).conductor) {
            // Analytic waveguide overlaps depend on aperture placement. Rebuild
            // their face constraints, never an ordinary-material eigensystem.
            stack.media.push_back(computeConductorModes(std::get<ConductorLayer>(state.layers.back()),
                stack.basis, stack.Kx, stack.Ky, data.wavelengthUm));
            continue;
        }
        stack.media.push_back(layerModesWithThickness(modes(texture), heights[i], data.wavelengthUm));
        auto& layer = stack.media.back();
        if (!hasCompactUniformModes(layer)) {
            const auto n = stack.basis.size();
            const auto columns = layer.W.cols();
            for (std::size_t h = 0; h < n; ++h) {
                const auto order = stack.basis.orders[h];
                const auto phase = std::exp(-iu * twoPi * (order.m * fraction.x + order.n * fraction.y));
                for (std::size_t component = 0; component < 4; ++component) {
                    auto* row = layer.W.data().data() + (component * n + h) * columns;
                    for (std::size_t c = 0; c < columns; ++c) row[c] *= phase;
                }
            }
        }
    }
    stack.media.push_back(layerModesWithThickness(modes(bottom),0,data.wavelengthUm));
    if (translated) {
        // Different layer displacements generally destroy the original common
        // mirror planes; keeping those parity ports would solve another stack.
        for (auto& layer:stack.media) layer.mirrorPorts.reset();
        state.computation.symmetry={false,{},{}};
    }
    connectConductorLayers(stack.media);
    return PreparedStackSolver(std::make_shared<Data>(std::move(state), std::move(stack), std::move(cache)));
}

PreparedStackSolver PreparedStackSolver::withModules(const std::vector<ProfileModule>& modules) const {
    validateModules(modules, mData->thicknesses.size());
    std::vector<std::size_t> textures;
    std::vector<Real> heights;
    std::vector<Vec2> shifts;
    std::size_t total = 0;
    for (const auto& module : modules) {
        if (module.repetitions == 0 || module.textures.empty()) continue;
        const auto count = checkedProduct(module.textures.size(), module.repetitions, "expanded profile");
        if (count > std::min({textures.max_size(), heights.max_size(), shifts.max_size()}) - total)
            throw std::length_error("expanded profile too large");
        total += count;
    }
    textures.reserve(total);
    heights.reserve(total);
    shifts.reserve(total);
    for (const auto& module : modules) {
        if (module.textures.empty()) continue;
        for (std::uint64_t r = 0; r < module.repetitions; ++r) {
            textures.insert(textures.end(), module.textures.begin(), module.textures.end());
            heights.insert(heights.end(), module.thicknessesUm.begin(), module.thicknessesUm.end());
            shifts.insert(shifts.end(),module.textures.size(),module.shiftUm);
        }
    }
    return withProfile(textures, heights,{},{},shifts);
}

SParameterResult PreparedStackSolver::solveModules(const std::vector<ProfileModule>& modules) const {
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    validateModules(modules, data.thicknesses.size());
    // A conductor/conductor seam must retain both aperture constraints on
    // one Fourier field. Cascading two cells across an artificial ordinary
    // port can lose this constraint; expand only when such seams are present.
    bool previousConductor = false;
    const auto conductor = [&](std::size_t texture) { return bool(data.media[texture+1].conductor); };
    for (const auto& module : modules) {
        if (module.repetitions == 0 || module.textures.empty()) continue;
        const bool firstConductor = conductor(module.textures.front());
        const bool lastConductor = conductor(module.textures.back());
        if (firstConductor && (previousConductor || (module.repetitions > 1 && lastConductor))) {
            const auto expanded = withModules(modules);
            return expanded.solveSParameters(expanded.thicknesses());
        }
        previousConductor = lastConductor;
    }
    // Start at the physical substrate boundary and prepend modules. This also
    // handles an empty profile without constructing or cascading an identity S.
    auto result = ThicknessScatteringPlan({data.media.front(), data.media.back()}, data.wavelengthUm).evaluate({});
    for (auto it = modules.rbegin(); it != modules.rend(); ++it) {
        const auto& module = *it;
        if (module.repetitions == 0 || module.textures.empty()) continue;
        std::vector<LayerModes> media;
        media.reserve(module.textures.size() + 2);
        media.push_back(data.media.front());
        for (const auto index : module.textures) media.push_back(data.media[index+1]);
        media.push_back(data.media.front());
        auto cell = ThicknessScatteringPlan(media, data.wavelengthUm).evaluate(module.thicknessesUm);
        if (moduleIsShifted(module, data.geometry.lattice))
            cell = translateSMatrix(std::move(cell), data.geometry.basis.orders, module.shiftUm,
                {data.geometry.lattice.periodXUm, data.geometry.lattice.periodYUm});
        result = cascadeSMatrix(repeatSMatrix(std::move(cell), module.repetitions), result);
    }
    return makeSParameterResult(std::move(result), data.geometry,
                                data.wavelengthUm, data.thetaDeg, data.phiDeg);
}

FieldGridResult PreparedStackSolver::solveFieldGrid(const std::vector<Real>& heights,
    const FieldPlaneRequest& request, const PlaneWaveExcitation& excitation) const {
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    const auto stack = data.stackFor(heights);
    const auto state = data.stateFor(heights);
    return samplePreparedFieldGrid(state, stack, data.cache, request, excitation);
}

PowerFluxResult PreparedStackSolver::solvePowerFlux(const std::vector<Real>& heights,
    int layer, Real z, const PlaneWaveExcitation& excitation) const {
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    const auto state = data.stateFor(heights);
    const auto stack = data.stackFor(heights);
    return samplePreparedPowerFlux(state, stack, data.cache, layer, z, excitation);
}

std::vector<PowerDensity> PreparedStackSolver::solvePowerDensity(const std::vector<Real>& heights,
    const std::vector<Vec3>& points, const PlaneWaveExcitation& excitation) const {
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    const auto state = data.stateFor(heights);
    const auto stack = data.stackFor(heights);
    return samplePreparedPowerDensity(state, stack, data.cache, points, excitation);
}

std::vector<LayerAbsorption> PreparedStackSolver::solveLayerAbsorption(const std::vector<Real>& heights,
    int gx, int gy, int gz, const PlaneWaveExcitation& excitation) const {
    return solveLayerAbsorption(heights, AbsorptionOptions{{{gx,gy,gz}}}, excitation);
}

std::vector<LayerAbsorption> PreparedStackSolver::solveLayerAbsorption(const std::vector<Real>& heights,
    const AbsorptionOptions& options, const PlaneWaveExcitation& excitation) const {
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    const auto state = data.stateFor(heights);
    const auto stack = data.stackFor(heights);
    return samplePreparedLayerAbsorption(state, stack, data.cache, options, excitation);
}

SParameterResult PreparedStackSolver::solveSParameters(const std::vector<Real>& thicknessesUm) const {
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    return makeSParameterResult(data.plan.evaluate(thicknessesUm), data.geometry,
                                data.wavelengthUm, data.thetaDeg, data.phiDeg);
}

std::vector<DiffractionAmplitude> PreparedStackSolver::solveDiffractionAmplitudes(
    const std::vector<Real>& heights, const PlaneWaveExcitation& excitation) const {
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    return samplePreparedDiffraction(data.state, data.ports, data.plan.evaluate(heights), excitation);
}

std::vector<DiffractionJonesResult> PreparedStackSolver::solveDiffractionJones(
    const std::vector<Real>& heights, bool fromBottom, HarmonicIndex incidentOrder) const {
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    return samplePreparedDiffractionJones(data.state, data.ports, data.plan.evaluate(heights),
                                          fromBottom, incidentOrder);
}

std::vector<DiffractionJonesResult> PreparedStackSolver::solveDiffractionJonesBoth(
    const std::vector<Real>& heights, HarmonicIndex incidentOrder) const {
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    const auto scattering = data.plan.evaluate(heights);
    auto top = samplePreparedDiffractionJones(data.state, data.ports, scattering, false, incidentOrder);
    auto bottom = samplePreparedDiffractionJones(data.state, data.ports, scattering, true, incidentOrder);
    top.reserve(top.size() + bottom.size());
    top.insert(top.end(), std::make_move_iterator(bottom.begin()),
               std::make_move_iterator(bottom.end()));
    return top;
}

SpectrumResult PreparedStackSolver::solveIncidentSpectrum(const std::vector<Real>& heights,
    const PlaneWaveExcitation& excitation) const {
    return incidentSpectrumFromDiffraction(mData->state, solveDiffractionAmplitudes(heights, excitation));
}

DirectionalThermalChannelResult PreparedStackSolver::solveDirectionalThermalChannels(
    const std::vector<Real>& heights) const {
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    data.validateThermal();
    return data.thermal(data.plan.evaluate(heights));
}

PreparedObservables PreparedStackSolver::solveObservables(const std::vector<Real>& heights,
    const PlaneWaveExcitation& excitation) const {
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    data.validateThermal();
    const auto scattering = data.plan.evaluate(heights);
    return {incidentSpectrumFromDiffraction(data.state,
                samplePreparedDiffraction(data.state, data.ports, scattering, excitation)),
            data.thermal(scattering)};
}

std::vector<PreparedObservables> PreparedStackSolver::solveObservablesBatch(
    const std::vector<std::vector<Real>>& profiles, const PlaneWaveExcitation& excitation, int workers) const {
    if (workers < 0) throw std::invalid_argument("Workers must be nonnegative");
    std::vector<PreparedObservables> results(profiles.size());
    runIndexedJobs(profiles.size(), workers, [&](std::size_t i) {
        results[i] = solveObservables(profiles[i], excitation);
    });
    return results;
}

SParameterResult PreparedStackSolver::solveComplexThickness(const std::vector<Complex>& heights) const {
    const ComputationScope scope(mData->computation);
    return makeSParameterResult(mData->plan.evaluateComplex(heights), mData->geometry,
                                mData->wavelengthUm, mData->thetaDeg, mData->phiDeg);
}

TruncatedScattering PreparedStackSolver::solveTruncated(const std::vector<Real>& heights, Real cutoff) const {
    const ComputationScope scope(mData->computation);
    return mData->plan.evaluateTruncated(heights, cutoff);
}

std::vector<SpectrumResult> PreparedStackSolver::solveSpectrum(
    const std::vector<Real>& thicknessesUm, const std::vector<Polarization>& polarizations) const {
    const auto& data = *mData;
    const ComputationScope scope(data.computation);
    const auto s = data.plan.evaluate(thicknessesUm);
    // Preserve the existing conditioning fallback. Only that exceptional
    // branch needs a copy of interior eigenvectors with updated phases.
    std::vector<LayerModes> fallback;
    if (requiresStackAmplitudeSolve(s)) {
        fallback = data.stackFor(thicknessesUm).media;
    }
    auto diffraction = computeStackEfficienciesForPolarizations(
        fallback.empty() ? data.media : fallback,
        data.geometry.totalHarmonics, data.geometry.centerIdx, polarizations, s);
    std::vector<SpectrumResult> results;
    results.reserve(diffraction.size());
    for (auto& item : diffraction) {
        results.push_back(makeSpectrumResult(data.geometry, std::move(item),
            data.wavelengthUm, data.thetaDeg, data.phiDeg));
    }
    return results;
}

std::vector<SpectrumResult> PreparedStackSolver::solveSpectrumBatch(
    const std::vector<std::vector<Real>>& thicknessesUm,
    const std::vector<Polarization>& polarizations, int workers) const {
    std::vector<SpectrumResult> results(checkedProduct(
        thicknessesUm.size(), polarizations.size(), "prepared thickness spectrum"));
    runIndexedJobs(thicknessesUm.size(), workers, [&](std::size_t i) {
        auto rows = solveSpectrum(thicknessesUm[i], polarizations);
        std::move(rows.begin(), rows.end(), results.begin() + i * polarizations.size());
    });
    return results;
}

PreparedStackSolver RcwaSolver::prepareStackSolver() const {
    return PreparedStackSolver(mState);
}

} // namespace rcwa
