#include "rcwaSimulationResults.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <pybind11/stl.h>

#include "rcwaBindingUtils.hpp"
#include "rcwa/types.hpp"

namespace py = pybind11;

namespace rcwaPy {

py::list diffractionMuellerList(const std::vector<rcwa::DiffractionMuellerResult>& values) {
    py::list out;
    for (const auto& r:values) {
        py::dict row;
        row["order"]=py::make_tuple(r.order.m,r.order.n);
        row["from_bottom"]=r.fromBottom;
        row["port"]=(r.reflected==r.fromBottom)?"bottom":"top";
        row["side"]=r.reflected?"reflection":"transmission";
        row["k"]=py::cast(r.kNormalized);
        row["propagating"]=r.propagating;
        row["theta_deg"]=r.thetaDeg; row["phi_deg"]=r.phiDeg;
        py::array_t<rcwa::Real> matrix({4,4});
        std::copy(r.mueller.begin(),r.mueller.end(),matrix.mutable_data());
        row["Mueller"]=std::move(matrix);
        out.append(std::move(row));
    }
    return out;
}

using rcwa::Complex;
using rcwa::DirectionalThermalChannelResult;
using rcwa::FieldGridResult;
using rcwa::FieldPlane;
using rcwa::Polarization;
using rcwa::Real;
using rcwa::SParameterResult;
using rcwa::SpectrumResult;
using rcwa::ZeroOrderAmplitudeResult;
using rcwa::checkedProduct;

namespace {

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

} // namespace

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

py::dict excitationDict(const rcwa::PlaneWaveExcitation& excitation) {
    py::dict out;
    out["sAmplitude"]=excitation.sAmplitude;
    out["pAmplitude"]=excitation.pAmplitude;
    out["FromBottom"]=excitation.fromBottom;
    out["Order"]=py::make_tuple(excitation.order.m,excitation.order.n);
    return out;
}

py::dict incidentSpectrumDict(const std::vector<SpectrumResult>& results,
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

py::list diffractionAmplitudeList(const std::vector<rcwa::DiffractionAmplitude>& values) {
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

py::list layerAbsorptionList(const std::vector<rcwa::LayerAbsorption>& values,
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

py::array_t<std::complex<double>> matrixToArray(const rcwa::Matrix& matrix) {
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

py::array_t<std::complex<double>> complexVectorToArray(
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

py::array harmonicBasisArray(const rcwa::HarmonicBasis& basis) {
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

py::dict tensorMatrixBlocksToDict(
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

py::dict tensorMetadataDict(const rcwa::TensorFourierMatrices::Metadata& metadata) {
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

const char* layerModeKindName(rcwa::LayerComputationKind kind) {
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

py::array spectrumArray(
    const std::vector<rcwa::SpectrumTotalsResult>& results,
    const std::vector<Polarization>& polarizations) {
    return spectrumArrayImpl(results, polarizations);
}

py::array spectrumTotalsArrayForAnglePolarizations(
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

py::array diffractionOrdersArray(
    const std::vector<SpectrumResult>& results,
    const std::vector<Polarization>& polarizations,
    const std::vector<rcwa::HarmonicIndex>& orders) {
    const std::size_t polCount = polarizations.empty() ? std::size_t{1} : polarizations.size();
    return diffractionOrdersArrayWith(results, orders, [&](std::size_t i) {
        return polarizations.empty() ? Polarization::TE : polarizations[i % polCount];
    });
}

py::array diffractionOrdersArrayForAnglePolarizations(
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

py::array zeroOrderAmplitudeArray(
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

py::array directionalThermalChannelArray(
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

py::array sparameterArray(const SParameterResult& result) {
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

py::dict fieldGridDict(const std::string& pol, FieldGridResult result) {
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

py::array spectrumArray(
    const std::vector<SpectrumResult>& results,
    const std::vector<Polarization>& polarizations) {
    return spectrumArrayImpl(results, polarizations);
}

} // namespace rcwaPy
