#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "rcwa_binding_utils.hpp"
#include "rcwa_material_models.hpp"
#include "rcwa_simulation.hpp"

#include "rcwa/fourier.hpp"
#include "rcwa/material.hpp"
#include "rcwa/pattern.hpp"
#include "rcwa/rcwa_solver.hpp"
#include "rcwa/types.hpp"

namespace py = pybind11;

namespace {

using rcwa::Complex;
using rcwa::FieldComponent;
using rcwa::FieldPlane;
using rcwa::FieldPlaneRequest;
using rcwa::FieldPlaneResult;
using rcwa::LatticeTruncation;
using rcwa::Polarization;
using rcwa::Real;
using rcwa::SParameterResult;
using rcwa::checked_product;
using rcwa::SpectrumResult;
using rcwa::SpectrumAnglePolarization;
using rcwa::ZeroOrderAmplitudeResult;

using namespace rcwa_py;

template <typename T>
void write_unaligned(char* row, std::size_t offset, const T& value) {
    std::memcpy(row + offset, &value, sizeof(T));
}

void write_numpy_text(char* row, std::size_t offset, std::string_view text, std::size_t width) {
    for (std::size_t i = 0; i < width; ++i) {
        const std::uint32_t codepoint =
            i < text.size() ? static_cast<std::uint8_t>(text[i]) : 0;
        write_unaligned(row, offset + i * sizeof(std::uint32_t), codepoint);
    }
}

struct Region {
    enum class Shape {
        Circle,
        Rectangle,
        Polygon,
    };

    Shape shape{Shape::Circle};
    std::string material;
    Real x{};
    Real y{};
    Real angle_deg{};
    Real radius{};
    Real halfwidth_x{};
    Real halfwidth_y{};
    std::vector<rcwa::Vec2> vertices;
};

struct Layer {
    enum class Kind {
        Patterned,
        Grating,
    };

    Kind kind{Kind::Patterned};
    std::string name;
    Real thickness_um{};
    std::string background;
    std::vector<Region> regions;
    std::string ridge_material;
    Real fill_factor{1.0};
    Real grating_period_um{1.0};
    Real grating_period_y_um{1.0};
    Real grating_ridge_offset_um{0.0};
    int sample_count_x{};
    int sample_count_y{};
    mutable std::shared_ptr<const rcwa::PrecomputedPeriodicLayer2D> cached_precomputed;
    mutable std::set<std::string> cached_material_dependencies;
    mutable std::mutex cache_mutex;

    Layer() = default;

    Layer(std::string layer_name, Real thickness, std::string material)
        : name(std::move(layer_name)), thickness_um(thickness), background(std::move(material)) {}

    static Layer grating(std::string layer_name,
                         Real thickness,
                         std::string ridge,
                         std::string groove,
                         Real fill,
                         Real period,
                         Real period_y,
                         Real ridge_offset) {
        Layer layer;
        layer.kind = Kind::Grating;
        layer.name = std::move(layer_name);
        layer.thickness_um = thickness;
        layer.background = std::move(groove);
        layer.ridge_material = std::move(ridge);
        layer.fill_factor = fill;
        layer.grating_period_um = period;
        layer.grating_period_y_um = period_y;
        layer.grating_ridge_offset_um = ridge_offset;
        return layer;
    }

    Layer(const Layer& other)
        : kind(other.kind),
          name(other.name),
          thickness_um(other.thickness_um),
          background(other.background),
          regions(other.regions),
          ridge_material(other.ridge_material),
          fill_factor(other.fill_factor),
          grating_period_um(other.grating_period_um),
          grating_period_y_um(other.grating_period_y_um),
          grating_ridge_offset_um(other.grating_ridge_offset_um),
          sample_count_x(other.sample_count_x),
          sample_count_y(other.sample_count_y),
          cached_precomputed(other.cached_precomputed),
          cached_material_dependencies(other.cached_material_dependencies) {}

    Layer& operator=(const Layer& other) {
        if (this == &other) {
            return *this;
        }
        std::scoped_lock lock(cache_mutex, other.cache_mutex);
        kind = other.kind;
        name = other.name;
        thickness_um = other.thickness_um;
        background = other.background;
        regions = other.regions;
        ridge_material = other.ridge_material;
        fill_factor = other.fill_factor;
        grating_period_um = other.grating_period_um;
        grating_period_y_um = other.grating_period_y_um;
        grating_ridge_offset_um = other.grating_ridge_offset_um;
        sample_count_x = other.sample_count_x;
        sample_count_y = other.sample_count_y;
        cached_precomputed = other.cached_precomputed;
        cached_material_dependencies = other.cached_material_dependencies;
        return *this;
    }

    Layer(Layer&& other) noexcept
        : kind(other.kind),
          name(std::move(other.name)),
          thickness_um(other.thickness_um),
          background(std::move(other.background)),
          regions(std::move(other.regions)),
          ridge_material(std::move(other.ridge_material)),
          fill_factor(other.fill_factor),
          grating_period_um(other.grating_period_um),
          grating_period_y_um(other.grating_period_y_um),
          grating_ridge_offset_um(other.grating_ridge_offset_um),
          sample_count_x(other.sample_count_x),
          sample_count_y(other.sample_count_y),
          cached_precomputed(std::move(other.cached_precomputed)),
          cached_material_dependencies(std::move(other.cached_material_dependencies)) {}

    Layer& operator=(Layer&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        std::scoped_lock lock(cache_mutex, other.cache_mutex);
        kind = other.kind;
        name = std::move(other.name);
        thickness_um = other.thickness_um;
        background = std::move(other.background);
        regions = std::move(other.regions);
        ridge_material = std::move(other.ridge_material);
        fill_factor = other.fill_factor;
        grating_period_um = other.grating_period_um;
        grating_period_y_um = other.grating_period_y_um;
        grating_ridge_offset_um = other.grating_ridge_offset_um;
        sample_count_x = other.sample_count_x;
        sample_count_y = other.sample_count_y;
        cached_precomputed = std::move(other.cached_precomputed);
        cached_material_dependencies = std::move(other.cached_material_dependencies);
        return *this;
    }
};

void require_positive_finite(Real value, const char* name) {
    if (!(value > Real{0.0}) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be positive and finite");
    }
}

int checked_vertex_count(int count, int multiplier = 1) {
    if (count < 3 || count > 4096) {
        throw std::invalid_argument("polygon approximation vertex count must be in [3, 4096]");
    }
    if (multiplier > 1 && count > 4096 / multiplier) {
        throw std::invalid_argument("polygon approximation has too many vertices");
    }
    return count;
}

int checked_slice_count(int count) {
    if (count < 1 || count > 4096) {
        throw std::invalid_argument("conical frustum slices must be in [1, 4096]");
    }
    return count;
}

std::vector<rcwa::Vec2> regular_ellipse_vertices(Real radius_x,
                                                 Real radius_y,
                                                 int vertices) {
    require_positive_finite(radius_x, "ellipse radius_x");
    require_positive_finite(radius_y, "ellipse radius_y");
    checked_vertex_count(vertices);
    std::vector<rcwa::Vec2> out;
    out.reserve(static_cast<std::size_t>(vertices));
    for (int i = 0; i < vertices; ++i) {
        const Real t = rcwa::two_pi * static_cast<Real>(i) / static_cast<Real>(vertices);
        out.push_back({radius_x * std::cos(t), radius_y * std::sin(t)});
    }
    return out;
}

std::vector<rcwa::Vec2> regular_polygon_vertices(int sides, Real radius) {
    if (sides < 3 || sides > 4096) {
        throw std::invalid_argument("regular polygon sides must be in [3, 4096]");
    }
    require_positive_finite(radius, "regular polygon radius");
    std::vector<rcwa::Vec2> out;
    out.reserve(static_cast<std::size_t>(sides));
    for (int i = 0; i < sides; ++i) {
        const Real t = rcwa::two_pi * static_cast<Real>(i) / static_cast<Real>(sides);
        out.push_back({radius * std::cos(t), radius * std::sin(t)});
    }
    return out;
}

std::vector<rcwa::Vec2> rounded_rectangle_vertices(Real halfwidth_x,
                                                   Real halfwidth_y,
                                                   Real radius,
                                                   int vertices_per_corner) {
    require_positive_finite(halfwidth_x, "rounded rectangle halfwidth_x");
    require_positive_finite(halfwidth_y, "rounded rectangle halfwidth_y");
    if (!(radius >= Real{0.0}) || !std::isfinite(radius)) {
        throw std::invalid_argument("rounded rectangle corner_radius must be finite and non-negative");
    }
    const Real max_radius = std::min(halfwidth_x, halfwidth_y);
    if (radius > max_radius) {
        throw std::invalid_argument("rounded rectangle corner_radius exceeds the smaller halfwidth");
    }
    checked_vertex_count(vertices_per_corner, 4);
    if (radius == Real{0.0}) {
        return {
            {halfwidth_x, halfwidth_y},
            {-halfwidth_x, halfwidth_y},
            {-halfwidth_x, -halfwidth_y},
            {halfwidth_x, -halfwidth_y},
        };
    }

    std::vector<rcwa::Vec2> out;
    out.reserve(static_cast<std::size_t>(4 * vertices_per_corner));
    const std::array<rcwa::Vec2, 4> centers = {{
        {halfwidth_x - radius, halfwidth_y - radius},
        {-halfwidth_x + radius, halfwidth_y - radius},
        {-halfwidth_x + radius, -halfwidth_y + radius},
        {halfwidth_x - radius, -halfwidth_y + radius},
    }};
    const std::array<Real, 4> start_angles = {{
        Real{0.0},
        Real{0.5} * rcwa::pi,
        rcwa::pi,
        Real{1.5} * rcwa::pi,
    }};
    for (std::size_t corner = 0; corner < centers.size(); ++corner) {
        for (int i = 0; i < vertices_per_corner; ++i) {
            const Real t = start_angles[corner] +
                Real{0.5} * rcwa::pi * static_cast<Real>(i) /
                    static_cast<Real>(std::max(vertices_per_corner - 1, 1));
            out.push_back({
                centers[corner].x + radius * std::cos(t),
                centers[corner].y + radius * std::sin(t),
            });
        }
    }
    return out;
}

std::vector<rcwa::Vec2> capsule_vertices(Real length,
                                         Real radius,
                                         int vertices_per_cap) {
    require_positive_finite(length, "capsule length");
    require_positive_finite(radius, "capsule radius");
    if (length < Real{2.0} * radius) {
        throw std::invalid_argument("capsule length must be at least 2 * radius");
    }
    checked_vertex_count(vertices_per_cap, 2);
    const Real center = Real{0.5} * length - radius;
    std::vector<rcwa::Vec2> out;
    out.reserve(static_cast<std::size_t>(2 * vertices_per_cap));
    for (int i = 0; i < vertices_per_cap; ++i) {
        const Real t = -Real{0.5} * rcwa::pi +
            rcwa::pi * static_cast<Real>(i) /
                static_cast<Real>(std::max(vertices_per_cap - 1, 1));
        out.push_back({center + radius * std::cos(t), radius * std::sin(t)});
    }
    for (int i = 0; i < vertices_per_cap; ++i) {
        const Real t = Real{0.5} * rcwa::pi +
            rcwa::pi * static_cast<Real>(i) /
                static_cast<Real>(std::max(vertices_per_cap - 1, 1));
        out.push_back({-center + radius * std::cos(t), radius * std::sin(t)});
    }
    return out;
}

class Simulation {
public:
    Simulation(py::object lattice,
               py::object harmonics,
               py::object orders,
               std::string truncation)
        : truncation_(parse_truncation(truncation)) {
        set_lattice(lattice);
        configure_harmonics(std::move(harmonics), std::move(orders));
    }

    void SetMaterial(const std::string& name, py::handle epsilon, py::object mu) {
        rcwa::Material material;
        if (!mu.is_none()) {
            const bool eps_tensor = py::isinstance<py::array>(epsilon);
            const bool mu_tensor = py::isinstance<py::array>(mu);
            if (eps_tensor || mu_tensor) {
                const rcwa::Tensor3 eps = eps_tensor
                    ? tensor_from_array(epsilon)
                    : rcwa::Tensor3::isotropic(epsilon.cast<Complex>());
                const rcwa::Tensor3 muv = mu_tensor
                    ? tensor_from_array(mu)
                    : rcwa::Tensor3::isotropic(mu.cast<Complex>());
                material = rcwa::Material::anisotropic(name, eps, muv);
            } else {
                material =
                    rcwa::Material::constant(name, epsilon.cast<Complex>(), mu.cast<Complex>());
            }
            assign_material(name, std::move(material));
            return;
        }
        assign_material(name, material_from_object(epsilon, name));
    }

    void SetMaterialModel(const std::string& name,
                          const std::string& model,
                          py::handle parameters) {
        assign_material(name, builtin_material_model_from_object(name, model, parameters));
    }

    void SetSuperstrate(const std::string& material) {
        require_material(material);
        superstrate_name_ = material;
    }

    void SetSubstrate(const std::string& material) {
        require_material(material);
        substrate_name_ = material;
    }

    void AddLayer(const std::string& name, Real thickness_um, const std::string& material) {
        require_material(material);
        layers_.emplace_back(name, thickness_um, material);
    }

    void AddGratingLayer(const std::string& name,
                         Real thickness_um,
                         const std::string& ridge_material,
                         const std::string& groove_material,
                         Real fill_factor,
                         py::object period,
                         py::object period_y,
                         Real ridge_offset_um) {
        require_material(ridge_material);
        require_material(groove_material);
        require_positive_finite(thickness_um, "grating layer thickness");
        if (fill_factor < Real{0.0} || fill_factor > Real{1.0} ||
            !std::isfinite(fill_factor)) {
            throw std::invalid_argument("grating fill factor must be finite and in [0, 1]");
        }
        if (!std::isfinite(ridge_offset_um)) {
            throw std::invalid_argument("grating ridge offset must be finite");
        }
        const Real period_x_um = period.is_none() ? period_x_um_ : period.cast<Real>();
        const Real period_y_um = period_y.is_none() ? period_y_um_ : period_y.cast<Real>();
        require_positive_finite(period_x_um, "grating period");
        require_positive_finite(period_y_um, "grating period_y");
        layers_.push_back(Layer::grating(
            name,
            thickness_um,
            ridge_material,
            groove_material,
            fill_factor,
            period_x_um,
            period_y_um,
            ridge_offset_um));
    }

    void AddAdaptiveTaperedGratingLayer(const std::string& name,
                                        Real thickness_um,
                                        const std::string& ridge_material,
                                        const std::string& groove_material,
                                        Real top_fill_factor,
                                        Real bottom_fill_factor,
                                        py::object period,
                                        py::object period_y,
                                        Real fill_step_tolerance,
                                        int min_slices,
                                        int max_slices,
                                        Real ridge_offset_um) {
        require_material(ridge_material);
        require_material(groove_material);
        require_positive_finite(thickness_um, "adaptive tapered grating thickness");
        if (!std::isfinite(ridge_offset_um)) {
            throw std::invalid_argument("adaptive tapered grating ridge offset must be finite");
        }
        const Real period_x_um = period.is_none() ? period_x_um_ : period.cast<Real>();
        const Real period_y_um = period_y.is_none() ? period_y_um_ : period_y.cast<Real>();
        require_positive_finite(period_x_um, "adaptive tapered grating period");
        require_positive_finite(period_y_um, "adaptive tapered grating period_y");

        rcwa::AdaptiveTaperedGratingLayer tapered;
        tapered.material_ridge = require_material(ridge_material);
        tapered.material_groove = require_material(groove_material);
        tapered.top_fill_factor = top_fill_factor;
        tapered.bottom_fill_factor = bottom_fill_factor;
        tapered.period_um = period_x_um;
        tapered.period_y_um = period_y_um;
        tapered.ridge_offset_um = ridge_offset_um;
        tapered.thickness_um = thickness_um;
        tapered.fill_step_tolerance = fill_step_tolerance;
        tapered.min_slices = min_slices;
        tapered.max_slices = max_slices;

        const auto slices = rcwa::expand_adaptive_tapered_grating_layer(tapered);
        for (std::size_t i = 0; i < slices.size(); ++i) {
            const auto& slice = slices[i];
            layers_.push_back(Layer::grating(
                name + "_" + std::to_string(i),
                slice.thickness_um,
                ridge_material,
                groove_material,
                slice.fill_factor,
                slice.period_um,
                slice.period_y_um,
                slice.ridge_offset_um));
        }
    }

    void AddAdaptiveProfiledGratingLayer(const std::string& name,
                                         Real thickness_um,
                                         const std::string& ridge_material,
                                         const std::string& groove_material,
                                         py::object fill_profile,
                                         py::object period,
                                         py::object period_y,
                                         Real fill_step_tolerance,
                                         int min_slices,
                                         int max_slices,
                                         Real ridge_offset_um) {
        require_material(ridge_material);
        require_material(groove_material);
        require_positive_finite(thickness_um, "adaptive profiled grating thickness");
        if (!std::isfinite(ridge_offset_um)) {
            throw std::invalid_argument("adaptive profiled grating ridge offset must be finite");
        }
        const Real period_x_um = period.is_none() ? period_x_um_ : period.cast<Real>();
        const Real period_y_um = period_y.is_none() ? period_y_um_ : period_y.cast<Real>();
        require_positive_finite(period_x_um, "adaptive profiled grating period");
        require_positive_finite(period_y_um, "adaptive profiled grating period_y");

        rcwa::AdaptiveProfiledGratingLayer profiled;
        profiled.material_ridge = require_material(ridge_material);
        profiled.material_groove = require_material(groove_material);
        profiled.fill_profile = fill_profile_from_object(std::move(fill_profile));
        profiled.period_um = period_x_um;
        profiled.period_y_um = period_y_um;
        profiled.ridge_offset_um = ridge_offset_um;
        profiled.thickness_um = thickness_um;
        profiled.fill_step_tolerance = fill_step_tolerance;
        profiled.min_slices = min_slices;
        profiled.max_slices = max_slices;

        const auto slices = rcwa::expand_adaptive_profiled_grating_layer(profiled);
        for (std::size_t i = 0; i < slices.size(); ++i) {
            const auto& slice = slices[i];
            layers_.push_back(Layer::grating(
                name + "_" + std::to_string(i),
                slice.thickness_um,
                ridge_material,
                groove_material,
                slice.fill_factor,
                slice.period_um,
                slice.period_y_um,
                slice.ridge_offset_um));
        }
    }

    void SetLayer(const std::string& name, Real thickness_um, const std::string& material) {
        AddLayer(name, thickness_um, material);
    }

    void SetLayerSampleGrid(const std::string& layer, int sample_count_x, int sample_count_y) {
        if (sample_count_x <= 0 || sample_count_y <= 0) {
            throw std::invalid_argument("layer sample counts must be positive");
        }
        auto& target = layer_by_name(layer);
        target.sample_count_x = sample_count_x;
        target.sample_count_y = sample_count_y;
        target.cached_precomputed.reset();
        target.cached_material_dependencies.clear();
    }

    void SetGratingLayerOffset(const std::string& layer, Real ridge_offset_um) {
        if (!std::isfinite(ridge_offset_um)) {
            throw std::invalid_argument("grating ridge offset must be finite");
        }
        bool updated = false;
        bool matched_non_grating = false;
        for (auto& target : layers_) {
            if (target.name == layer || generated_slice_name_matches(target.name, layer)) {
                if (target.kind != Layer::Kind::Grating) {
                    matched_non_grating = true;
                    continue;
                }
                target.grating_ridge_offset_um = ridge_offset_um;
                updated = true;
                if (target.name == layer) {
                    break;
                }
            }
        }
        if (!updated) {
            if (matched_non_grating) {
                throw std::invalid_argument("SetGratingLayerOffset requires grating layer slices");
            }
            throw std::invalid_argument("unknown layer: " + layer);
        }
    }

    void AddConicalFrustum(const std::string& name,
                           Real thickness_um,
                           const std::string& background,
                           const std::string& material,
                           py::object center,
                           Real bottom_radius,
                           Real top_radius,
                           int slices = 32) {
        require_material(background);
        require_material(material);
        require_positive_finite(thickness_um, "conical frustum thickness");
        if (!(bottom_radius >= Real{0.0}) || !std::isfinite(bottom_radius)) {
            throw std::invalid_argument(
                "conical frustum bottom_radius must be finite and non-negative");
        }
        if (!(top_radius >= Real{0.0}) || !std::isfinite(top_radius)) {
            throw std::invalid_argument(
                "conical frustum top_radius must be finite and non-negative");
        }
        const int layer_count = checked_slice_count(slices);
        if (bottom_radius == Real{0.0} && top_radius == Real{0.0}) {
            throw std::invalid_argument("conical frustum requires at least one positive radius");
        }

        const auto c = pair_from_object(center, "Center");
        const Real slice_thickness = thickness_um / static_cast<Real>(layer_count);
        for (int i = 0; i < layer_count; ++i) {
            const Real z_fraction =
                (static_cast<Real>(i) + Real{0.5}) / static_cast<Real>(layer_count);
            const Real radius =
                top_radius + (bottom_radius - top_radius) * z_fraction;
            const std::string layer_name = name + "_" + std::to_string(i);
            Layer layer(layer_name, slice_thickness, background);
            if (radius > Real{0.0}) {
                Region region;
                region.shape = Region::Shape::Circle;
                region.material = material;
                region.x = c.first;
                region.y = c.second;
                region.radius = radius;
                layer.regions.push_back(std::move(region));
            }
            layers_.push_back(std::move(layer));
        }
    }

    void AddCone(const std::string& name,
                 Real thickness_um,
                 const std::string& background,
                 const std::string& material,
                 py::object center,
                 Real base_radius,
                 int slices = 32,
                 bool apex_on_top = true) {
        require_positive_finite(base_radius, "cone base_radius");
        const Real bottom_radius = apex_on_top ? base_radius : Real{0.0};
        const Real top_radius = apex_on_top ? Real{0.0} : base_radius;
        AddConicalFrustum(
            name,
            thickness_um,
            background,
            material,
            std::move(center),
            bottom_radius,
            top_radius,
            slices);
    }

    void SetRegionCircle(const std::string& layer,
                         const std::string& material,
                         py::object center,
                         Real radius) {
        require_material(material);
        auto& target = layer_by_name(layer);
        const auto c = pair_from_object(center, "Center");
        Region region;
        region.shape = Region::Shape::Circle;
        region.material = material;
        region.x = c.first;
        region.y = c.second;
        region.radius = radius;
        target.regions.push_back(std::move(region));
        target.cached_precomputed.reset();
        target.cached_material_dependencies.clear();
    }

    void SetRegionRectangle(const std::string& layer,
                            const std::string& material,
                            py::object center,
                            Real angle,
                            py::object halfwidths) {
        require_material(material);
        auto& target = layer_by_name(layer);
        const auto c = pair_from_object(center, "Center");
        const auto hw = pair_from_object(halfwidths, "Halfwidths");
        Region region;
        region.shape = Region::Shape::Rectangle;
        region.material = material;
        region.x = c.first;
        region.y = c.second;
        region.angle_deg = angle;
        region.halfwidth_x = hw.first;
        region.halfwidth_y = hw.second;
        target.regions.push_back(std::move(region));
        target.cached_precomputed.reset();
        target.cached_material_dependencies.clear();
    }

    void SetRegionPolygon(const std::string& layer,
                          const std::string& material,
                          py::object center,
                          Real angle,
                          py::object vertices) {
        require_material(material);
        auto& target = layer_by_name(layer);
        const auto c = pair_from_object(center, "Center");
        const Real theta = angle * rcwa::pi / 180.0;
        Region region;
        region.shape = Region::Shape::Polygon;
        region.material = material;
        for (py::handle item : vertices) {
            const auto v = pair_from_object(py::reinterpret_borrow<py::object>(item), "Vertex");
            const Real xr = v.first * std::cos(theta) - v.second * std::sin(theta);
            const Real yr = v.first * std::sin(theta) + v.second * std::cos(theta);
            region.vertices.push_back({c.first + xr, c.second + yr});
        }
        target.regions.push_back(std::move(region));
        target.cached_precomputed.reset();
        target.cached_material_dependencies.clear();
    }

    void add_polygon_region(const std::string& layer,
                            const std::string& material,
                            const std::vector<rcwa::Vec2>& vertices) {
        require_material(material);
        if (vertices.size() < 3) {
            throw std::invalid_argument("polygon region must contain at least three vertices");
        }
        auto& target = layer_by_name(layer);
        Region region;
        region.shape = Region::Shape::Polygon;
        region.material = material;
        region.vertices = vertices;
        target.regions.push_back(std::move(region));
        target.cached_precomputed.reset();
        target.cached_material_dependencies.clear();
    }

    void rotate_last_region_about(const std::string& layer,
                                  Real center_x,
                                  Real center_y,
                                  Real angle_deg) {
        auto& target = layer_by_name(layer);
        if (target.regions.empty()) {
            throw std::logic_error("cannot transform an empty region list");
        }
        Region& region = target.regions.back();
        if (region.shape != Region::Shape::Polygon) {
            throw std::logic_error("last region is not a polygon");
        }
        const Real theta = angle_deg * rcwa::pi / Real{180.0};
        for (auto& vertex : region.vertices) {
            const Real xr = vertex.x * std::cos(theta) - vertex.y * std::sin(theta);
            const Real yr = vertex.x * std::sin(theta) + vertex.y * std::cos(theta);
            vertex.x = center_x + xr;
            vertex.y = center_y + yr;
        }
    }

    void SetRegionEllipse(const std::string& layer,
                          const std::string& material,
                          py::object center,
                          Real angle,
                          py::object radii,
                          int vertices = 96) {
        const auto c = pair_from_object(center, "Center");
        const auto r = pair_from_object(radii, "Radii");
        add_polygon_region(
            layer,
            material,
            regular_ellipse_vertices(r.first, r.second, checked_vertex_count(vertices)));
        rotate_last_region_about(layer, c.first, c.second, angle);
    }

    void SetRegionRegularPolygon(const std::string& layer,
                                 const std::string& material,
                                 py::object center,
                                 Real angle,
                                 int sides,
                                 Real radius) {
        const auto c = pair_from_object(center, "Center");
        add_polygon_region(
            layer,
            material,
            regular_polygon_vertices(sides, radius));
        rotate_last_region_about(layer, c.first, c.second, angle);
    }

    void SetRegionTriangle(const std::string& layer,
                           const std::string& material,
                           py::object center,
                           Real angle,
                           Real radius) {
        SetRegionRegularPolygon(layer, material, center, angle, 3, radius);
    }

    void SetRegionCross(const std::string& layer,
                        const std::string& material,
                        py::object center,
                        Real angle,
                        Real arm_length,
                        Real arm_width) {
        require_positive_finite(arm_length, "cross arm_length");
        require_positive_finite(arm_width, "cross arm_width");
        if (arm_width > arm_length) {
            throw std::invalid_argument("cross arm_width must be <= arm_length");
        }
        const Real h = Real{0.5} * arm_length;
        const Real w = Real{0.5} * arm_width;
        const std::vector<rcwa::Vec2> vertices = {
            {-w, -h}, {w, -h}, {w, -w}, {h, -w},
            {h, w}, {w, w}, {w, h}, {-w, h},
            {-w, w}, {-h, w}, {-h, -w}, {-w, -w},
        };
        const auto c = pair_from_object(center, "Center");
        add_polygon_region(layer, material, vertices);
        rotate_last_region_about(layer, c.first, c.second, angle);
    }

    void SetRegionRing(const std::string& layer,
                       const std::string& material,
                       const std::string& hole_material,
                       py::object center,
                       Real outer_radius,
                       Real inner_radius) {
        require_material(hole_material);
        if (!(outer_radius > inner_radius) || !(inner_radius >= Real{0.0})) {
            throw std::invalid_argument("ring requires outer_radius > inner_radius >= 0");
        }
        SetRegionCircle(layer, material, center, outer_radius);
        SetRegionCircle(layer, hole_material, center, inner_radius);
    }

    void SetRegionRoundedRectangle(const std::string& layer,
                                   const std::string& material,
                                   py::object center,
                                   Real angle,
                                   py::object halfwidths,
                                   Real corner_radius,
                                   int vertices_per_corner = 16) {
        const auto c = pair_from_object(center, "Center");
        const auto hw = pair_from_object(halfwidths, "Halfwidths");
        add_polygon_region(
            layer,
            material,
            rounded_rectangle_vertices(
                hw.first,
                hw.second,
                corner_radius,
                checked_vertex_count(vertices_per_corner, 4)));
        rotate_last_region_about(layer, c.first, c.second, angle);
    }

    void SetRegionCapsule(const std::string& layer,
                          const std::string& material,
                          py::object center,
                          Real angle,
                          Real length,
                          Real radius,
                          int vertices_per_cap = 32) {
        const auto c = pair_from_object(center, "Center");
        add_polygon_region(
            layer,
            material,
            capsule_vertices(length, radius, checked_vertex_count(vertices_per_cap, 2)));
        rotate_last_region_about(layer, c.first, c.second, angle);
    }

    void SetRegionStripe(const std::string& layer,
                         const std::string& material,
                         py::object center,
                         Real angle,
                         Real width) {
        require_positive_finite(width, "stripe width");
        SetRegionRectangle(
            layer,
            material,
            center,
            angle,
            py::make_tuple(Real{0.5} * std::hypot(period_x_um_, period_y_um_) + width,
                           Real{0.5} * width));
    }

    void SetExcitationPlanewave(py::object angles,
                                Complex s_amplitude,
                                Complex p_amplitude,
                                int order) {
        if (order != 0) {
            throw std::invalid_argument("only zero-order incident planewaves are supported");
        }
        const auto pair = pair_from_object(angles, "Angles");
        theta_deg_ = pair.first;
        phi_deg_ = pair.second;
        if (is_circular_amplitude_pair(s_amplitude, p_amplitude, {0.0, 1.0})) {
            polarization_ = Polarization::LCP;
        } else if (is_circular_amplitude_pair(s_amplitude, p_amplitude, {0.0, -1.0})) {
            polarization_ = Polarization::RCP;
        } else if (std::abs(s_amplitude) > 0.0 && std::abs(p_amplitude) > 0.0) {
            polarization_ = Polarization::Both;
        } else if (std::abs(p_amplitude) > 0.0) {
            polarization_ = Polarization::TM;
        } else {
            polarization_ = Polarization::TE;
        }
    }

    void SetFrequency(Real frequency) {
        if (!(frequency > 0.0)) {
            throw std::invalid_argument("frequency must be positive");
        }
        wavelength_um_ = Real{1.0} / frequency;
    }

    void SetWavelength(Real wavelength_um) {
        if (!(wavelength_um > 0.0)) {
            throw std::invalid_argument("wavelength must be positive");
        }
        wavelength_um_ = wavelength_um;
    }

    void SetLatticeTruncation(const std::string& truncation) {
        truncation_ = parse_truncation(truncation);
        clear_cached_layers();
    }

    void SetHarmonics(int harmonic_count) {
        harmonic_count_ = harmonic_count;
        harmonic_count_mode_ = true;
        order_x_ = 0;
        order_y_ = 0;
        clear_cached_layers();
    }

    void SetHarmonicOrders(int order_x, int order_y) {
        harmonic_count_ = 0;
        harmonic_count_mode_ = false;
        order_x_ = order_x;
        order_y_ = order_y;
        clear_cached_layers();
    }

    py::array GetPowerFlux(py::object layer_name, Real z_offset) const {
        (void)layer_name;
        (void)z_offset;
        const auto result = solve_one(polarization_);
        py::array_t<Real> out({2});
        auto view = out.mutable_unchecked<1>();
        view(0) = result.R_total;
        view(1) = result.T_total;
        return out;
    }

    py::array GetSpectrum(py::object wavelengths, py::object polarizations, int workers) const {
        const auto wavelength_values = vector_from_array(wavelengths);
        const auto pols = polarizations_from_object(polarizations, polarization_);
        if (wavelength_values.empty() || pols.empty()) {
            return spectrum_totals_array({}, pols);
        }
        const int worker_count = normalized_worker_count(workers, wavelength_values.size());
        std::vector<rcwa::SpectrumTotalsResult> results;

        {
            py::gil_scoped_release release;
            auto solver = make_batch_solver(wavelength_values.front(), polarization_);
            results = solver.solve_spectrum_batch_totals_only(
                wavelength_values,
                pols,
                worker_count);
        }

        return spectrum_totals_array(results, pols);
    }

    py::array GetDiffractionOrders(py::object wavelengths,
                                   py::object polarizations,
                                   int workers) const {
        const auto wavelength_values = vector_from_array(wavelengths);
        const auto pols = polarizations_from_object(polarizations, polarization_);
        if (wavelength_values.empty() || pols.empty()) {
            return diffraction_orders_array({}, pols, {});
        }
        const int worker_count = normalized_worker_count(workers, wavelength_values.size());
        std::vector<SpectrumResult> results;

        {
            py::gil_scoped_release release;
            auto solver = make_batch_solver(wavelength_values.front(), polarization_);
            results = solver.solve_spectrum_batch_only(
                wavelength_values,
                pols,
                worker_count);
        }

        return diffraction_orders_array(results, pols, harmonic_basis().orders);
    }

    py::array GetSpectrumForAngles(py::object wavelengths,
                                   py::object angles,
                                   py::object polarizations,
                                   Real phi_deg,
                                   int workers) const {
        const auto wavelength_values = vector_from_array(wavelengths);
        const auto theta_values = vector_from_array(angles);
        const auto pols = polarizations_from_object(polarizations, polarization_);
        if (wavelength_values.empty() || theta_values.empty() || pols.empty()) {
            return spectrum_totals_array({}, pols);
        }
        const std::size_t job_count = checked_product(
            wavelength_values.size(),
            theta_values.size(),
            "angle spectrum job");
        const int worker_count = normalized_worker_count(workers, job_count);
        std::vector<rcwa::SpectrumTotalsResult> results;

        {
            py::gil_scoped_release release;
            const Real reference_wavelength = wavelength_values.front();
            auto solver = make_batch_solver(reference_wavelength, polarization_);
            results = solver.solve_spectrum_batch_totals_for_angles(
                theta_values,
                phi_deg,
                wavelength_values,
                pols,
                worker_count);
        }

        return spectrum_totals_array(results, pols);
    }

    py::array GetDiffractionOrdersForAngles(py::object wavelengths,
                                            py::object angles,
                                            py::object polarizations,
                                            Real phi_deg,
                                            int workers) const {
        const auto wavelength_values = vector_from_array(wavelengths);
        const auto theta_values = vector_from_array(angles);
        const auto pols = polarizations_from_object(polarizations, polarization_);
        if (wavelength_values.empty() || theta_values.empty() || pols.empty()) {
            return diffraction_orders_array({}, pols, {});
        }
        const std::size_t job_count = checked_product(
            wavelength_values.size(),
            theta_values.size(),
            "angle diffraction-order job");
        const int worker_count = normalized_worker_count(workers, job_count);
        std::vector<SpectrumResult> results;

        {
            py::gil_scoped_release release;
            auto solver = make_batch_solver(wavelength_values.front(), polarization_);
            results = solver.solve_spectrum_batch_for_angles(
                theta_values,
                phi_deg,
                wavelength_values,
                pols,
                worker_count);
        }

        return diffraction_orders_array(results, pols, harmonic_basis().orders);
    }

    py::array GetSpectrumForAnglePolarizationPairs(py::object wavelengths,
                                                   py::object angles,
                                                   py::object polarizations,
                                                   Real phi_deg,
                                                   int workers) const {
        const auto wavelength_values = vector_from_array(wavelengths);
        const auto theta_values = vector_from_array(angles);
        const auto pols = polarizations_from_object(polarizations, polarization_);
        if (wavelength_values.empty() || theta_values.empty() || pols.empty()) {
            return spectrum_totals_array({}, pols);
        }
        auto [requests, request_polarizations] =
            angle_polarization_requests(theta_values, pols, "GetSpectrumForAnglePolarizationPairs");

        const std::size_t job_count = checked_product(
            wavelength_values.size(),
            theta_values.size(),
            "angle/polarization spectrum job");
        const int worker_count = normalized_worker_count(workers, job_count);
        std::vector<rcwa::SpectrumTotalsResult> results;

        {
            py::gil_scoped_release release;
            auto solver = make_batch_solver(wavelength_values.front(), polarization_);
            results = solver.solve_spectrum_batch_totals_for_angle_polarizations(
                requests,
                phi_deg,
                wavelength_values,
                worker_count);
        }

        return spectrum_totals_array_for_angle_polarizations(
            results,
            request_polarizations,
            wavelength_values.size());
    }

    py::array GetDiffractionOrdersForAnglePolarizationPairs(py::object wavelengths,
                                                            py::object angles,
                                                            py::object polarizations,
                                                            Real phi_deg,
                                                            int workers) const {
        const auto wavelength_values = vector_from_array(wavelengths);
        const auto theta_values = vector_from_array(angles);
        const auto pols = polarizations_from_object(polarizations, polarization_);
        if (wavelength_values.empty() || theta_values.empty() || pols.empty()) {
            return diffraction_orders_array({}, pols, {});
        }
        auto [requests, request_polarizations] = angle_polarization_requests(
            theta_values,
            pols,
            "GetDiffractionOrdersForAnglePolarizationPairs");

        const std::size_t job_count = checked_product(
            wavelength_values.size(),
            theta_values.size(),
            "angle/polarization diffraction-order job");
        const int worker_count = normalized_worker_count(workers, job_count);
        std::vector<SpectrumResult> results;

        {
            py::gil_scoped_release release;
            auto solver = make_batch_solver(wavelength_values.front(), polarization_);
            results = solver.solve_spectrum_batch_for_angle_polarizations(
                requests,
                phi_deg,
                wavelength_values,
                worker_count);
        }

        return diffraction_orders_array_for_angle_polarizations(
            results,
            request_polarizations,
            wavelength_values.size(),
            harmonic_basis().orders);
    }

    py::array GetSParameters(Real wavelength_um, py::object theta, py::object phi) const {
        const Real theta_deg = theta.is_none() ? theta_deg_ : theta.cast<Real>();
        const Real phi_deg = phi.is_none() ? phi_deg_ : phi.cast<Real>();
        auto solver = make_solver(wavelength_um, polarization_);
        solver.set_incidence(theta_deg, phi_deg);
        SParameterResult result;
        {
            py::gil_scoped_release release;
            result = solver.solve_s_parameters();
        }
        return sparameter_array(result);
    }

    py::array GetZeroOrderAmplitudes(py::object wavelengths,
                                     py::object theta,
                                     py::object phi,
                                     int workers) const {
        const auto wavelength_values = vector_from_array(wavelengths);
        if (wavelength_values.empty()) {
            return zero_order_amplitude_array({});
        }
        const Real theta_deg = theta.is_none() ? theta_deg_ : theta.cast<Real>();
        const Real phi_deg = phi.is_none() ? phi_deg_ : phi.cast<Real>();
        const int worker_count = normalized_worker_count(workers, wavelength_values.size());
        std::vector<ZeroOrderAmplitudeResult> results;
        {
            py::gil_scoped_release release;
            auto solver = make_batch_solver(wavelength_values.front(), polarization_);
            solver.set_incidence(theta_deg, phi_deg);
            results = solver.solve_zero_order_amplitudes_batch_only(
                wavelength_values,
                worker_count);
        }
        return zero_order_amplitude_array(results);
    }

    py::array GetFieldPlane(Real wavelength_um,
                            const std::string& polarization,
                            Real theta_deg,
                            Real phi_deg,
                            py::object components,
                            const std::string& plane,
                            Real u_min_um,
                            Real u_max_um,
                            int u_points,
                            Real v_min_um,
                            Real v_max_um,
                            int v_points,
                            Real fixed_um,
                            int workers) const {
        auto solver = make_solver(wavelength_um, parse_polarization(polarization));
        solver.set_incidence(theta_deg, phi_deg);
        FieldPlaneRequest request;
        request.plane = parse_field_plane(plane);
        request.u_min_um = u_min_um;
        request.u_max_um = u_max_um;
        request.u_points = u_points;
        request.v_min_um = v_min_um;
        request.v_max_um = v_max_um;
        request.v_points = v_points;
        request.fixed_um = fixed_um;
        request.workers = normalized_worker_count(
            workers,
            checked_product(
                static_cast<std::size_t>(std::max(u_points, 1)),
                static_cast<std::size_t>(std::max(v_points, 1)),
                "field plane point"));
        request.components.clear();
        for (py::handle component : components) {
            request.components.push_back(parse_field_component(component.cast<std::string>()));
        }
        FieldPlaneResult result;
        {
            py::gil_scoped_release release;
            result = solver.solve_field_plane(request);
        }
        return field_plane_array(polarization, result);
    }

private:
    void set_lattice(py::object lattice) {
        if (py::isinstance<py::float_>(lattice) || py::isinstance<py::int_>(lattice)) {
            period_x_um_ = lattice.cast<Real>();
            period_y_um_ = period_x_um_;
            return;
        }
        const auto pair = pair_from_object(lattice, "Lattice");
        period_x_um_ = pair.first;
        period_y_um_ = pair.second;
    }

    void configure_harmonics(py::object harmonics, py::object orders) {
        if (!orders.is_none()) {
            const auto pair = pair_from_object(std::move(orders), "Orders");
            SetHarmonicOrders(static_cast<int>(pair.first), static_cast<int>(pair.second));
            return;
        }
        if (harmonics.is_none()) {
            SetHarmonics(1);
            return;
        }
        SetHarmonics(harmonics.cast<int>());
    }

    rcwa::HarmonicBasis harmonic_basis() const {
        return harmonic_count_mode_
            ? rcwa::make_harmonic_basis_count(harmonic_count_, truncation_)
            : rcwa::make_harmonic_basis_orders(order_x_, order_y_, truncation_);
    }

    static std::pair<Real, Real> pair_from_object(py::object obj, const char* name) {
        py::sequence seq = py::reinterpret_borrow<py::sequence>(obj);
        if (seq.size() != 2) {
            throw std::invalid_argument(std::string(name) + " must contain two values");
        }
        return {seq[0].cast<Real>(), seq[1].cast<Real>()};
    }

    static std::vector<rcwa::FillFactorProfilePoint> fill_profile_from_object(py::object obj) {
        py::sequence seq = py::reinterpret_borrow<py::sequence>(obj);
        std::vector<rcwa::FillFactorProfilePoint> out;
        out.reserve(static_cast<std::size_t>(seq.size()));
        for (py::handle item : seq) {
            const auto point = pair_from_object(
                py::reinterpret_borrow<py::object>(item),
                "FillProfile point");
            out.push_back(rcwa::FillFactorProfilePoint{point.first, point.second});
        }
        return out;
    }

    static std::vector<Real> vector_from_array(py::handle values) {
        py::array_t<Real, py::array::c_style | py::array::forcecast> arr(
            py::reinterpret_borrow<py::object>(values));
        const py::buffer_info buffer = arr.request();
        if (buffer.ndim != 1) {
            throw std::invalid_argument("expected a one-dimensional real array");
        }
        std::vector<Real> out(static_cast<std::size_t>(buffer.shape[0]));
        if (!out.empty()) {
            std::memcpy(
                out.data(),
                buffer.ptr,
                out.size() * sizeof(Real));
        }
        return out;
    }

    static std::vector<Polarization> polarizations_from_object(py::handle obj,
                                                              Polarization default_polarization) {
        if (obj.is_none()) {
            return {default_polarization};
        }
        if (py::isinstance<py::str>(obj)) {
            return {parse_polarization(obj.cast<std::string>())};
        }
        std::vector<Polarization> out;
        for (py::handle item : obj) {
            out.push_back(parse_polarization(item.cast<std::string>()));
        }
        return out;
    }

    static std::pair<std::vector<SpectrumAnglePolarization>, std::vector<Polarization>>
    angle_polarization_requests(const std::vector<Real>& theta_values,
                                const std::vector<Polarization>& polarizations,
                                const char* method_name) {
        if (polarizations.size() != 1 && polarizations.size() != theta_values.size()) {
            throw std::invalid_argument(
                std::string(method_name) +
                " expects one polarization or one polarization per angle");
        }

        std::vector<SpectrumAnglePolarization> requests;
        std::vector<Polarization> request_polarizations;
        requests.reserve(theta_values.size());
        request_polarizations.reserve(theta_values.size());
        for (std::size_t i = 0; i < theta_values.size(); ++i) {
            const Polarization pol =
                polarizations.size() == 1 ? polarizations.front() : polarizations[i];
            requests.push_back({theta_values[i], pol});
            request_polarizations.push_back(pol);
        }
        return {std::move(requests), std::move(request_polarizations)};
    }

    static bool real_close(Real a, Real b) {
        const Real scale = std::max({Real{1.0}, std::abs(a), std::abs(b)});
        return std::abs(a - b) <= Real{1e-10} * scale;
    }

    static bool complex_close(Complex a, Complex b) {
        const Real scale = std::max({Real{1.0}, std::abs(a), std::abs(b)});
        return std::abs(a - b) <= Real{1e-10} * scale;
    }

    static bool is_circular_amplitude_pair(Complex s_amplitude,
                                           Complex p_amplitude,
                                           Complex handed_phase) {
        const Real s_abs = std::abs(s_amplitude);
        const Real p_abs = std::abs(p_amplitude);
        if (s_abs == Real{0.0} || p_abs == Real{0.0} || !real_close(s_abs, p_abs)) {
            return false;
        }
        return complex_close(p_amplitude / s_amplitude, handed_phase);
    }

    template <typename SpectrumRow, typename PolarizationAt>
    static py::array spectrum_array_impl_with(const std::vector<SpectrumRow>& results,
                                              PolarizationAt polarization_at) {
        py::dtype dtype = make_dtype({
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
        py::array out = make_structured_array(dtype, results.size());
        py::buffer_info buffer = out.request();
        const auto stride = static_cast<std::size_t>(buffer.strides[0]);
        char* data = static_cast<char*>(buffer.ptr);
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto& result = results[i];
            const Polarization pol = polarization_at(i);
            char* row = data + i * stride;
            write_unaligned(row, 0, static_cast<double>(result.wavelength_um));
            write_numpy_text(row, 8, rcwa::to_string(pol), 4);
            write_unaligned(row, 24, static_cast<double>(result.theta_deg));
            write_unaligned(row, 32, static_cast<double>(result.phi_deg));
            write_unaligned(row, 40, static_cast<std::int32_t>(result.N));
            write_unaligned(row, 44, static_cast<double>(result.R0));
            write_unaligned(row, 52, static_cast<double>(result.T0));
            write_unaligned(row, 60, static_cast<double>(result.R_total));
            write_unaligned(row, 68, static_cast<double>(result.T_total));
            write_unaligned(row, 76, static_cast<double>(
                1.0 - result.R_total - result.T_total));
            write_unaligned(row, 84, static_cast<double>(result.conservation));
        }
        return out;
    }

    template <typename SpectrumRow>
    static py::array spectrum_array_impl(const std::vector<SpectrumRow>& results,
                                         const std::vector<Polarization>& polarizations) {
        const std::size_t pol_count = polarizations.empty() ? std::size_t{1} : polarizations.size();
        return spectrum_array_impl_with(results, [&](std::size_t i) {
            return polarizations.empty() ? Polarization::TE : polarizations[i % pol_count];
        });
    }

    static py::array spectrum_totals_array(
        const std::vector<rcwa::SpectrumTotalsResult>& results,
        const std::vector<Polarization>& polarizations) {
        return spectrum_array_impl(results, polarizations);
    }

    static py::array spectrum_totals_array_for_angle_polarizations(
        const std::vector<rcwa::SpectrumTotalsResult>& results,
        const std::vector<Polarization>& request_polarizations,
        std::size_t wavelength_count) {
        if (results.empty()) {
            return spectrum_array_impl_with(results, [](std::size_t) {
                return Polarization::TE;
            });
        }
        if (wavelength_count == 0 ||
            results.size() != request_polarizations.size() * wavelength_count) {
            throw std::invalid_argument("angle/polarization spectrum result shape is inconsistent");
        }
        return spectrum_array_impl_with(results, [&](std::size_t i) {
            return request_polarizations[i / wavelength_count];
        });
    }

    template <typename PolarizationAt>
    static py::array diffraction_orders_array_with(
        const std::vector<SpectrumResult>& results,
        const std::vector<rcwa::HarmonicIndex>& orders,
        PolarizationAt polarization_at) {
        std::size_t row_count = 0;
        for (const auto& result : results) {
            if (result.R_orders.size() != result.T_orders.size()) {
                throw std::invalid_argument(
                    "diffraction-order R/T result sizes are inconsistent");
            }
            if (result.R_orders.size() != orders.size()) {
                throw std::invalid_argument(
                    "diffraction-order result size does not match harmonic basis");
            }
            row_count += result.R_orders.size();
        }

        py::dtype dtype = make_dtype({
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
        py::array out = make_structured_array(dtype, row_count);
        py::buffer_info buffer = out.request();
        const auto stride = static_cast<std::size_t>(buffer.strides[0]);
        char* data = static_cast<char*>(buffer.ptr);

        std::size_t row = 0;
        for (std::size_t result_index = 0; result_index < results.size(); ++result_index) {
            const auto& result = results[result_index];
            const Polarization pol = polarization_at(result_index);
            for (std::size_t order_index = 0; order_index < result.R_orders.size();
                 ++order_index) {
                const rcwa::HarmonicIndex order = orders[order_index];
                char* dst = data + row++ * stride;
                write_unaligned(dst, 0, static_cast<double>(result.wavelength_um));
                write_numpy_text(dst, 8, rcwa::to_string(pol), 4);
                write_unaligned(dst, 24, static_cast<double>(result.theta_deg));
                write_unaligned(dst, 32, static_cast<double>(result.phi_deg));
                write_unaligned(dst, 40, static_cast<std::int32_t>(result.N));
                write_unaligned(dst, 44, static_cast<std::int32_t>(order_index));
                write_unaligned(dst, 48, static_cast<std::int32_t>(order.m));
                write_unaligned(dst, 52, static_cast<std::int32_t>(order.n));
                write_unaligned(dst, 56, static_cast<double>(result.R_orders[order_index]));
                write_unaligned(dst, 64, static_cast<double>(result.T_orders[order_index]));
            }
        }
        return out;
    }

    static py::array diffraction_orders_array(
        const std::vector<SpectrumResult>& results,
        const std::vector<Polarization>& polarizations,
        const std::vector<rcwa::HarmonicIndex>& orders) {
        const std::size_t pol_count = polarizations.empty() ? std::size_t{1} : polarizations.size();
        return diffraction_orders_array_with(results, orders, [&](std::size_t i) {
            return polarizations.empty() ? Polarization::TE : polarizations[i % pol_count];
        });
    }

    static py::array diffraction_orders_array_for_angle_polarizations(
        const std::vector<SpectrumResult>& results,
        const std::vector<Polarization>& request_polarizations,
        std::size_t wavelength_count,
        const std::vector<rcwa::HarmonicIndex>& orders) {
        if (results.empty()) {
            return diffraction_orders_array_with(results, orders, [](std::size_t) {
                return Polarization::TE;
            });
        }
        if (wavelength_count == 0 ||
            results.size() != request_polarizations.size() * wavelength_count) {
            throw std::invalid_argument(
                "angle/polarization diffraction-order result shape is inconsistent");
        }
        return diffraction_orders_array_with(results, orders, [&](std::size_t i) {
            return request_polarizations[i / wavelength_count];
        });
    }

    static const rcwa::Matrix& zero_order_block(const ZeroOrderAmplitudeResult& result,
                                                int block) {
        switch (block) {
        case 0:
            return result.R;
        case 1:
            return result.T;
        }
        throw std::invalid_argument("unsupported zero-order amplitude block");
    }

    static const char* zero_order_block_name(int block) {
        switch (block) {
        case 0:
            return "R";
        case 1:
            return "T";
        }
        throw std::invalid_argument("unsupported zero-order amplitude block");
    }

    static py::array zero_order_amplitude_array(
        const std::vector<ZeroOrderAmplitudeResult>& results) {
        py::dtype dtype = make_dtype({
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
        py::array out = make_structured_array(
            dtype,
            checked_product(results.size(), std::size_t{8}, "zero-order amplitude row"));
        py::buffer_info buffer = out.request();
        const auto stride = static_cast<std::size_t>(buffer.strides[0]);
        char* data = static_cast<char*>(buffer.ptr);
        const std::array<Polarization, 2> pols{Polarization::TE, Polarization::TM};

        std::size_t row = 0;
        for (const auto& result : results) {
            for (int block = 0; block < 2; ++block) {
                const rcwa::Matrix& matrix = zero_order_block(result, block);
                if (matrix.rows() != 2 || matrix.cols() != 2) {
                    throw std::invalid_argument("zero-order amplitude blocks must be 2x2");
                }
                for (std::size_t out_pol = 0; out_pol < pols.size(); ++out_pol) {
                    for (std::size_t in_pol = 0; in_pol < pols.size(); ++in_pol) {
                        const Complex value = matrix(out_pol, in_pol);
                        char* dst = data + row++ * stride;
                        write_unaligned(dst, 0, static_cast<double>(result.wavelength_um));
                        write_unaligned(dst, 8, static_cast<double>(result.theta_deg));
                        write_unaligned(dst, 16, static_cast<double>(result.phi_deg));
                        write_unaligned(dst, 24, static_cast<std::int32_t>(result.N));
                        write_numpy_text(dst, 28, zero_order_block_name(block), 1);
                        write_numpy_text(dst, 32, polarization_name(pols[out_pol]), 2);
                        write_numpy_text(dst, 40, polarization_name(pols[in_pol]), 2);
                        write_unaligned(dst, 48, static_cast<double>(std::real(value)));
                        write_unaligned(dst, 56, static_cast<double>(std::imag(value)));
                        write_unaligned(dst, 64, static_cast<double>(std::abs(value)));
                        write_unaligned(dst, 72, static_cast<double>(std::arg(value)));
                    }
                }
            }
        }
        return out;
    }

    static const rcwa::Matrix& sparameter_block(const SParameterResult& result, int block) {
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

    static const char* sparameter_block_name(int block) {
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

    static int sparameter_out_port(int block) {
        return (block == 0 || block == 1) ? 1 : 2;
    }

    static int sparameter_in_port(int block) {
        return (block == 0 || block == 2) ? 1 : 2;
    }

    static py::array sparameter_array(const SParameterResult& result) {
        const std::size_t harmonic_count = result.orders.size();
        const std::size_t channel_count =
            checked_product(std::size_t{2}, harmonic_count, "S-parameter channel");
        for (int block = 0; block < 4; ++block) {
            const rcwa::Matrix& matrix = sparameter_block(result, block);
            if (matrix.rows() != channel_count || matrix.cols() != channel_count) {
                throw std::invalid_argument("S-parameter matrix dimensions do not match basis");
            }
        }

        py::dtype dtype = make_dtype({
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
        const std::size_t block_rows =
            checked_product(channel_count, channel_count, "S-parameter block row");
        py::array out = make_structured_array(
            dtype,
            checked_product(std::size_t{4}, block_rows, "S-parameter row"));
        py::buffer_info buffer = out.request();
        const auto stride = static_cast<std::size_t>(buffer.strides[0]);
        char* data = static_cast<char*>(buffer.ptr);

        std::size_t row = 0;
        for (int block = 0; block < 4; ++block) {
            const rcwa::Matrix& matrix = sparameter_block(result, block);
            for (std::size_t out_channel = 0; out_channel < channel_count; ++out_channel) {
                const bool out_is_te = out_channel < harmonic_count;
                const std::size_t out_order_index =
                    out_is_te ? out_channel : out_channel - harmonic_count;
                const rcwa::HarmonicIndex out_order = result.orders[out_order_index];
                const Polarization out_pol = out_is_te ? Polarization::TE : Polarization::TM;

                for (std::size_t in_channel = 0; in_channel < channel_count; ++in_channel) {
                    const bool in_is_te = in_channel < harmonic_count;
                    const std::size_t in_order_index =
                        in_is_te ? in_channel : in_channel - harmonic_count;
                    const rcwa::HarmonicIndex in_order = result.orders[in_order_index];
                    const Polarization in_pol = in_is_te ? Polarization::TE : Polarization::TM;
                    const Complex value = matrix(out_channel, in_channel);
                    char* dst = data + row++ * stride;
                    write_unaligned(dst, 0, static_cast<double>(result.wavelength_um));
                    write_unaligned(dst, 8, static_cast<double>(result.theta_deg));
                    write_unaligned(dst, 16, static_cast<double>(result.phi_deg));
                    write_unaligned(dst, 24, static_cast<std::int32_t>(result.N));
                    write_numpy_text(dst, 28, sparameter_block_name(block), 3);
                    write_unaligned(dst, 40, static_cast<std::int32_t>(sparameter_out_port(block)));
                    write_unaligned(dst, 44, static_cast<std::int32_t>(sparameter_in_port(block)));
                    write_unaligned(dst, 48, static_cast<std::int32_t>(out_order.m));
                    write_unaligned(dst, 52, static_cast<std::int32_t>(out_order.n));
                    write_numpy_text(dst, 56, polarization_name(out_pol), 2);
                    write_unaligned(dst, 64, static_cast<std::int32_t>(in_order.m));
                    write_unaligned(dst, 68, static_cast<std::int32_t>(in_order.n));
                    write_numpy_text(dst, 72, polarization_name(in_pol), 2);
                    write_unaligned(dst, 80, static_cast<double>(std::real(value)));
                    write_unaligned(dst, 88, static_cast<double>(std::imag(value)));
                    write_unaligned(dst, 96, static_cast<double>(std::abs(value)));
                    write_unaligned(dst, 104, static_cast<double>(std::arg(value)));
                }
            }
        }
        return out;
    }

    static py::array field_plane_array(const std::string& pol, const FieldPlaneResult& result) {
        py::dtype dtype = make_dtype({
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
        py::array out = make_structured_array(dtype, result.samples.size());
        py::buffer_info buffer = out.request();
        const auto stride = static_cast<std::size_t>(buffer.strides[0]);
        char* data = static_cast<char*>(buffer.ptr);
        for (std::size_t i = 0; i < result.samples.size(); ++i) {
            const auto& sample = result.samples[i];
            char* row = data + i * stride;
            write_unaligned(row, 0, static_cast<double>(result.wavelength_um));
            write_numpy_text(row, 8, pol, 4);
            write_unaligned(row, 24, static_cast<double>(result.theta_deg));
            write_unaligned(row, 32, static_cast<double>(result.phi_deg));
            write_numpy_text(row, 40, rcwa::field_plane_name(result.plane), 2);
            write_numpy_text(row, 48, rcwa::field_component_name(sample.component), 4);
            write_unaligned(row, 64, static_cast<std::int32_t>(sample.iu));
            write_unaligned(row, 68, static_cast<std::int32_t>(sample.iv));
            write_unaligned(row, 72, static_cast<std::int32_t>(sample.layer_index));
            write_unaligned(row, 76, static_cast<double>(sample.x_um));
            write_unaligned(row, 84, static_cast<double>(sample.y_um));
            write_unaligned(row, 92, static_cast<double>(sample.z_um));
            write_unaligned(row, 100, static_cast<double>(sample.z_local_um));
            write_unaligned(row, 108, static_cast<double>(std::real(sample.value)));
            write_unaligned(row, 116, static_cast<double>(std::imag(sample.value)));
            write_unaligned(row, 124, static_cast<double>(sample.magnitude));
        }
        return out;
    }

    const rcwa::Material& require_material(const std::string& name) const {
        const auto it = materials_.find(name);
        if (it == materials_.end()) {
            throw std::invalid_argument("unknown material: " + name);
        }
        return it->second;
    }

    Layer& layer_by_name(const std::string& name) {
        for (auto& layer : layers_) {
            if (layer.name == name) {
                return layer;
            }
        }
        throw std::invalid_argument("unknown layer: " + name);
    }

    static bool generated_slice_name_matches(const std::string& name,
                                             const std::string& base) {
        if (name.size() <= base.size() + 1 ||
            name.compare(0, base.size(), base) != 0 ||
            name[base.size()] != '_') {
            return false;
        }
        for (std::size_t i = base.size() + 1; i < name.size(); ++i) {
            if (name[i] < '0' || name[i] > '9') {
                return false;
            }
        }
        return true;
    }

    void clear_cached_layers() {
        for (auto& layer : layers_) {
            layer.cached_precomputed.reset();
            layer.cached_material_dependencies.clear();
        }
    }

    bool material_is_dispersive(const std::string& name) const {
        return require_material(name).is_dispersive();
    }

    bool layer_depends_on_dispersive_material(const Layer& layer) const {
        if (layer.kind == Layer::Kind::Grating) {
            return material_is_dispersive(layer.background) ||
                   material_is_dispersive(layer.ridge_material);
        }
        if (material_is_dispersive(layer.background)) {
            return true;
        }
        for (const auto& region : layer.regions) {
            if (material_is_dispersive(region.material)) {
                return true;
            }
        }
        return false;
    }

    void assign_material(const std::string& name, rcwa::Material material) {
        const auto old = materials_.find(name);
        if (old != materials_.end() &&
            old->second.is_dispersive() == material.is_dispersive() &&
            materials_identical_at_reference_wavelength(old->second, material)) {
            old->second = std::move(material);
            return;
        }
        materials_[name] = std::move(material);
        invalidate_layers_using_material(name);
    }

    void invalidate_layers_using_material(const std::string& material) {
        for (auto& layer : layers_) {
            if (layer.cached_precomputed &&
                layer.cached_material_dependencies.find(material) ==
                    layer.cached_material_dependencies.end()) {
                continue;
            }
            if (layer.background == material) {
                layer.cached_precomputed.reset();
                layer.cached_material_dependencies.clear();
                continue;
            }
            if (layer.ridge_material == material) {
                layer.cached_precomputed.reset();
                layer.cached_material_dependencies.clear();
                continue;
            }
            for (const auto& region : layer.regions) {
                if (region.material == material) {
                    layer.cached_precomputed.reset();
                    layer.cached_material_dependencies.clear();
                    break;
                }
            }
        }
    }

    rcwa::PatternRegion pattern_region_from_region(const Region& region) const {
        switch (region.shape) {
        case Region::Shape::Circle:
            return rcwa::PatternRegion::circle(
                require_material(region.material),
                {region.x, region.y},
                region.radius);
        case Region::Shape::Rectangle:
            return rcwa::PatternRegion::rectangle(
                require_material(region.material),
                {region.x, region.y},
                region.angle_deg,
                {region.halfwidth_x, region.halfwidth_y});
        case Region::Shape::Polygon: {
            rcwa::PatternRegion out;
            out.shape = rcwa::PatternRegionShape::Polygon;
            out.material = require_material(region.material);
            out.center = {0.0, 0.0};
            out.vertices = region.vertices;
            return out;
        }
        }
        throw std::invalid_argument("unsupported pattern region shape");
    }

    rcwa::GratingLayer grating_layer(const Layer& layer) const {
        rcwa::GratingLayer out;
        out.material_ridge = require_material(layer.ridge_material);
        out.material_groove = require_material(layer.background);
        out.fill_factor = layer.fill_factor;
        out.period_um = layer.grating_period_um;
        out.period_y_um = layer.grating_period_y_um;
        out.ridge_offset_um = layer.grating_ridge_offset_um;
        out.thickness_um = layer.thickness_um;
        return out;
    }

    rcwa::PatternedLayer2D patterned_layer(const Layer& layer) const {
        rcwa::PatternedLayer2D out;
        out.background = require_material(layer.background);
        out.period_x_um = period_x_um_;
        out.period_y_um = period_y_um_;
        out.thickness_um = layer.thickness_um;
        const int default_sample_count =
            (layer.sample_count_x > 0 && layer.sample_count_y > 0) ? 0 : sample_count_for_basis();
        out.sample_count_x = layer.sample_count_x > 0 ? layer.sample_count_x :
            default_sample_count;
        out.sample_count_y = layer.sample_count_y > 0 ? layer.sample_count_y :
            default_sample_count;
        out.prefer_analytic = true;
        out.regions.reserve(layer.regions.size());
        for (const auto& region : layer.regions) {
            out.regions.push_back(pattern_region_from_region(region));
        }
        return out;
    }

    std::shared_ptr<const rcwa::PrecomputedPeriodicLayer2D> precompute_layer(
        const Layer& layer,
        Real wavelength_um) const {
        const bool wavelength_independent = !layer_depends_on_dispersive_material(layer);
        if (wavelength_independent) {
            std::lock_guard<std::mutex> lock(layer.cache_mutex);
            if (!layer.cached_precomputed) {
                layer.cached_precomputed = std::make_shared<const rcwa::PrecomputedPeriodicLayer2D>(
                    rcwa::precompute_patterned_layer_2d(
                        patterned_layer(layer),
                        harmonic_basis(),
                        wavelength_um));
                layer.cached_material_dependencies.clear();
                layer.cached_material_dependencies.insert(layer.background);
                for (const auto& region : layer.regions) {
                    layer.cached_material_dependencies.insert(region.material);
                }
            }
            return layer.cached_precomputed;
        }

        return std::make_shared<const rcwa::PrecomputedPeriodicLayer2D>(
            rcwa::precompute_patterned_layer_2d(
                patterned_layer(layer),
                harmonic_basis(),
                wavelength_um));
    }

    int sample_count_for_basis() const {
        const auto basis = harmonic_basis();
        const int required_x = 4 * basis.order_x + 1;
        const int required_y = 4 * basis.order_y + 1;
        // Curved 2D boundaries such as circular holes need substantially denser
        // spatial sampling than the strict convolution-aliasing lower bound.
        // Use a conservative grid tied to the retained basis span so patterned
        // examples converge more like reference RCWA setups.
        const int recommended_x = 8 * basis.order_x + 1;
        const int recommended_y = 8 * basis.order_y + 1;
        return std::max({required_x, required_y, recommended_x, recommended_y, 65});
    }

    rcwa::RcwaSolver make_solver(Real wavelength_um, Polarization pol) const {
        return make_solver_impl(wavelength_um, pol, false);
    }

    rcwa::RcwaSolver make_batch_solver(Real reference_wavelength_um, Polarization pol) const {
        return make_solver_impl(reference_wavelength_um, pol, true);
    }

    rcwa::RcwaSolver make_solver_impl(
        Real wavelength_um,
        Polarization pol,
        bool defer_dispersive_patterned_layers) const {
        rcwa::RcwaSolver solver;
        solver.set_wavelength(wavelength_um);
        solver.set_incidence(theta_deg_, phi_deg_);
        if (harmonic_count_mode_) {
            solver.set_harmonic_count(harmonic_count_, truncation_);
        } else {
            solver.set_harmonic_orders(order_x_, order_y_, truncation_);
        }
        solver.set_polarization(pol);
        solver.set_superstrate(require_material(superstrate_name_));
        solver.set_substrate(require_material(substrate_name_));
        for (const auto& layer : layers_) {
            if (layer.kind == Layer::Kind::Grating) {
                if (layer.fill_factor <= Real{0.0}) {
                    solver.add_uniform_layer(require_material(layer.background), layer.thickness_um);
                } else if (layer.fill_factor >= Real{1.0} ||
                           layer.ridge_material == layer.background) {
                    solver.add_uniform_layer(
                        require_material(layer.ridge_material), layer.thickness_um);
                } else {
                    solver.add_grating_layer(grating_layer(layer));
                }
            } else if (layer.regions.empty()) {
                solver.add_uniform_layer(require_material(layer.background), layer.thickness_um);
            } else if (defer_dispersive_patterned_layers &&
                       layer_depends_on_dispersive_material(layer)) {
                solver.add_patterned_layer_2d(patterned_layer(layer));
            } else {
                solver.add_precomputed_periodic_layer_2d(precompute_layer(layer, wavelength_um));
            }
        }
        return solver;
    }

    rcwa::SpectrumResult solve_one(Polarization pol) const {
        auto solver = make_solver(wavelength_um_, pol);
        return solver.solve_spectrum_only();
    }

    Real period_x_um_{1.0};
    Real period_y_um_{1.0};
    int harmonic_count_{1};
    int order_x_{0};
    int order_y_{0};
    bool harmonic_count_mode_{true};
    LatticeTruncation truncation_{LatticeTruncation::Circular};
    Real wavelength_um_{1.0};
    Real theta_deg_{0.0};
    Real phi_deg_{0.0};
    Polarization polarization_{Polarization::TE};
    std::map<std::string, rcwa::Material> materials_{
        {"Air", rcwa::Material::air()},
        {"Vacuum", rcwa::Material::vacuum()},
    };
    std::string superstrate_name_{"Air"};
    std::string substrate_name_{"Air"};
    std::vector<Layer> layers_;
};

py::array wavelength_grid(Real start_um, Real stop_um, int points) {
    if (points <= 0) {
        throw std::invalid_argument("points must be positive");
    }
    py::array_t<Real> out(static_cast<py::ssize_t>(points));
    auto view = out.mutable_unchecked<1>();
    if (points == 1) {
        view(0) = start_um;
        return out;
    }
    for (int i = 0; i < points; ++i) {
        const Real t = static_cast<Real>(i) / static_cast<Real>(points - 1);
        view(i) = start_um + (stop_um - start_um) * t;
    }
    return out;
}

Simulation New(py::object lattice,
               py::object harmonics,
               py::object orders,
               const std::string& truncation) {
    return Simulation(std::move(lattice), std::move(harmonics), std::move(orders), truncation);
}

} // namespace

void bind_rcwa_cpp(py::module_& m) {
    py::class_<Simulation>(m, "Simulation")
        .def("SetMaterial",
             &Simulation::SetMaterial,
             py::arg("Name"),
             py::arg("Epsilon"),
             py::arg("Mu") = py::none())
        .def("SetMaterialModel",
             [](Simulation& self,
                const std::string& name,
                const std::string& model,
                py::object parameters) {
                 self.SetMaterialModel(name, model, parameters);
             },
             py::arg("Name"),
             py::arg("Model"),
             py::arg("Parameters") = py::none())
        .def("SetSuperstrate", &Simulation::SetSuperstrate, py::arg("Material"))
        .def("SetSubstrate", &Simulation::SetSubstrate, py::arg("Material"))
        .def("AddLayer",
             &Simulation::AddLayer,
             py::arg("Name"),
             py::arg("Thickness"),
             py::arg("Material"))
        .def("AddGratingLayer",
             &Simulation::AddGratingLayer,
             py::arg("Name"),
             py::arg("Thickness"),
             py::arg("RidgeMaterial"),
             py::arg("GrooveMaterial"),
             py::arg("FillFactor"),
             py::arg("Period") = py::none(),
             py::arg("PeriodY") = py::none(),
             py::arg("RidgeOffset") = Real{0.0})
        .def("AddAdaptiveTaperedGratingLayer",
             &Simulation::AddAdaptiveTaperedGratingLayer,
             py::arg("Name"),
             py::arg("Thickness"),
             py::arg("RidgeMaterial"),
             py::arg("GrooveMaterial"),
             py::arg("TopFillFactor"),
             py::arg("BottomFillFactor"),
             py::arg("Period") = py::none(),
             py::arg("PeriodY") = py::none(),
             py::arg("FillStepTolerance") = Real{0.02},
             py::arg("MinSlices") = 1,
             py::arg("MaxSlices") = 256,
             py::arg("RidgeOffset") = Real{0.0})
        .def("AddAdaptiveProfiledGratingLayer",
             &Simulation::AddAdaptiveProfiledGratingLayer,
             py::arg("Name"),
             py::arg("Thickness"),
             py::arg("RidgeMaterial"),
             py::arg("GrooveMaterial"),
             py::arg("FillProfile"),
             py::arg("Period") = py::none(),
             py::arg("PeriodY") = py::none(),
             py::arg("FillStepTolerance") = Real{0.02},
             py::arg("MinSlices") = 1,
             py::arg("MaxSlices") = 256,
             py::arg("RidgeOffset") = Real{0.0})
        .def("SetLayer",
             &Simulation::SetLayer,
             py::arg("Name"),
             py::arg("Thickness"),
             py::arg("Material"))
        .def("SetLayerSampleGrid",
             &Simulation::SetLayerSampleGrid,
             py::arg("Layer"),
             py::arg("SampleCountX"),
             py::arg("SampleCountY"))
        .def("SetGratingLayerOffset",
             &Simulation::SetGratingLayerOffset,
             py::arg("Layer"),
             py::arg("RidgeOffset"))
        .def("AddConicalFrustum",
             &Simulation::AddConicalFrustum,
             py::arg("Name"),
             py::arg("Thickness"),
             py::arg("Background"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("BottomRadius"),
             py::arg("TopRadius"),
             py::arg("Slices") = 32)
        .def("AddCone",
             &Simulation::AddCone,
             py::arg("Name"),
             py::arg("Thickness"),
             py::arg("Background"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("BaseRadius"),
             py::arg("Slices") = 32,
             py::arg("ApexOnTop") = true)
        .def("SetRegionCircle",
             &Simulation::SetRegionCircle,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Radius"))
        .def("SetRegionRectangle",
             &Simulation::SetRegionRectangle,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("Halfwidths"))
        .def("SetRegionPolygon",
             &Simulation::SetRegionPolygon,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("Vertices"))
        .def("SetRegionEllipse",
             &Simulation::SetRegionEllipse,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("Radii"),
             py::arg("Vertices") = 96)
        .def("SetRegionRegularPolygon",
             &Simulation::SetRegionRegularPolygon,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("Sides"),
             py::arg("Radius"))
        .def("SetRegionTriangle",
             &Simulation::SetRegionTriangle,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("Radius"))
        .def("SetRegionCross",
             &Simulation::SetRegionCross,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("ArmLength"),
             py::arg("ArmWidth"))
        .def("SetRegionRing",
             &Simulation::SetRegionRing,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("HoleMaterial"),
             py::arg("Center"),
             py::arg("OuterRadius"),
             py::arg("InnerRadius"))
        .def("SetRegionRoundedRectangle",
             &Simulation::SetRegionRoundedRectangle,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("Halfwidths"),
             py::arg("CornerRadius"),
             py::arg("VerticesPerCorner") = 16)
        .def("SetRegionCapsule",
             &Simulation::SetRegionCapsule,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("Length"),
             py::arg("Radius"),
             py::arg("VerticesPerCap") = 32)
        .def("SetRegionStripe",
             &Simulation::SetRegionStripe,
             py::arg("Layer"),
             py::arg("Material"),
             py::arg("Center"),
             py::arg("Angle"),
             py::arg("Width"))
        .def("SetExcitationPlanewave",
             &Simulation::SetExcitationPlanewave,
             py::arg("Angles"),
             py::arg("sAmplitude") = Complex{1.0, 0.0},
             py::arg("pAmplitude") = Complex{0.0, 0.0},
             py::arg("Order") = 0)
        .def("SetFrequency", &Simulation::SetFrequency, py::arg("Frequency"))
        .def("SetWavelength", &Simulation::SetWavelength, py::arg("Wavelength"))
        .def("SetLatticeTruncation",
             &Simulation::SetLatticeTruncation,
             py::arg("LatticeTruncation"))
        .def("SetHarmonics", &Simulation::SetHarmonics, py::arg("Harmonics"))
        .def("SetHarmonicOrders",
             &Simulation::SetHarmonicOrders,
             py::arg("OrderX"),
             py::arg("OrderY"))
        .def("GetPowerFlux",
             &Simulation::GetPowerFlux,
             py::arg("Layer") = py::none(),
             py::arg("zOffset") = 0.0)
        .def("GetSpectrum",
             &Simulation::GetSpectrum,
             py::arg("Wavelengths"),
             py::arg("Polarizations") = py::none(),
             py::arg("Workers") = 1)
        .def("GetDiffractionOrders",
             &Simulation::GetDiffractionOrders,
             py::arg("Wavelengths"),
             py::arg("Polarizations") = py::none(),
             py::arg("Workers") = 1)
        .def("GetSpectrumForAngles",
             &Simulation::GetSpectrumForAngles,
             py::arg("Wavelengths"),
             py::arg("Angles"),
             py::arg("Polarizations") = py::none(),
             py::arg("Phi") = 0.0,
             py::arg("Workers") = 1)
        .def("GetDiffractionOrdersForAngles",
             &Simulation::GetDiffractionOrdersForAngles,
             py::arg("Wavelengths"),
             py::arg("Angles"),
             py::arg("Polarizations") = py::none(),
             py::arg("Phi") = 0.0,
             py::arg("Workers") = 1)
        .def("GetSpectrumForAnglePolarizationPairs",
             &Simulation::GetSpectrumForAnglePolarizationPairs,
             py::arg("Wavelengths"),
             py::arg("Angles"),
             py::arg("Polarizations"),
             py::arg("Phi") = 0.0,
             py::arg("Workers") = 1)
        .def("GetDiffractionOrdersForAnglePolarizationPairs",
             &Simulation::GetDiffractionOrdersForAnglePolarizationPairs,
             py::arg("Wavelengths"),
             py::arg("Angles"),
             py::arg("Polarizations"),
             py::arg("Phi") = 0.0,
             py::arg("Workers") = 1)
        .def("GetSParameters",
             &Simulation::GetSParameters,
             py::arg("Wavelength"),
             py::arg("Theta") = py::none(),
             py::arg("Phi") = py::none())
        .def("GetZeroOrderAmplitudes",
             &Simulation::GetZeroOrderAmplitudes,
             py::arg("Wavelengths"),
             py::arg("Theta") = py::none(),
             py::arg("Phi") = py::none(),
             py::arg("Workers") = 1)
        .def("GetFieldPlane",
             &Simulation::GetFieldPlane,
             py::arg("Wavelength"),
             py::arg("Polarization"),
             py::arg("Theta"),
             py::arg("Phi"),
             py::arg("Components"),
             py::arg("Plane"),
             py::arg("u_min_um"),
             py::arg("u_max_um"),
             py::arg("u_points"),
             py::arg("v_min_um"),
             py::arg("v_max_um"),
             py::arg("v_points"),
             py::arg("fixed_um"),
             py::arg("Workers") = 1);

    m.def(
        "New",
        &New,
        py::arg("Lattice"),
        py::arg("Harmonics") = py::int_(1),
        py::arg("Orders") = py::none(),
        py::arg("LatticeTruncation") = "Circular",
        "Create an S4-style RCWA simulation. Use Harmonics=100 or Orders=(8, 8); "
        "circular truncation is the default.");

    m.def("wavelength_grid", &wavelength_grid, py::arg("start_um"), py::arg("stop_um"), py::arg("points"));
}
