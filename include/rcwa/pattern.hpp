#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "rcwa/fourier.hpp"
#include "rcwa/material.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

struct PeriodicLayer2D {
    std::vector<Material> cells;
    int sample_count_x{};
    int sample_count_y{};
    Real period_x_um{1.0};
    Real period_y_um{1.0};
    Real thickness_um{0.3};
};

struct PrecomputedPeriodicLayer2D {
    TensorFourierMatrices tensors;
    Real period_x_um{1.0};
    Real period_y_um{1.0};
    Real thickness_um{0.3};
};

struct PatternedLayer2DGeometryCache {
    std::vector<std::size_t> sample_material_indices;
    std::vector<std::vector<Complex>> material_indicator_coeffs;
    std::size_t material_slot_count{};
    int sample_count_x{};
    int sample_count_y{};
    int coeff_count_x{};
    int coeff_count_y{};
    std::uint64_t geometry_fingerprint{};
};

enum class PatternRegionShape {
    Circle,
    Rectangle,
    Polygon,
};

struct PatternRegion {
    PatternRegionShape shape{PatternRegionShape::Circle};
    Material material;
    Vec2 center{};
    Real angle_deg{};
    Real radius_um{};
    Real halfwidth_x_um{};
    Real halfwidth_y_um{};
    std::vector<Vec2> vertices;

    [[nodiscard]] static PatternRegion circle(Material material, Vec2 center, Real radius_um);
    [[nodiscard]] static PatternRegion rectangle(Material material,
                                                 Vec2 center,
                                                 Real angle_deg,
                                                 Vec2 halfwidths_um);
    [[nodiscard]] static PatternRegion polygon(Material material,
                                               Vec2 center,
                                               Real angle_deg,
                                               std::vector<Vec2> vertices);
};

struct PatternedLayer2D {
    Material background;
    std::vector<PatternRegion> regions;
    Real period_x_um{1.0};
    Real period_y_um{1.0};
    Real thickness_um{0.3};

    // If left non-positive, a conservative sample grid is chosen from the
    // retained harmonic basis. With prefer_analytic enabled, analytic Fourier
    // indicators are tried first; sampling is only the fallback for arbitrary
    // compositions that do not have a safe analytic route.
    int sample_count_x{};
    int sample_count_y{};
    bool prefer_analytic{true};
    std::shared_ptr<const PatternedLayer2DGeometryCache> geometry_cache;
};

using PrecomputedPeriodicLayer2DPtr = std::shared_ptr<const PrecomputedPeriodicLayer2D>;
using PatternedLayer2DGeometryCachePtr = std::shared_ptr<const PatternedLayer2DGeometryCache>;

[[nodiscard]] std::vector<Vec2> regular_ellipse_vertices(Real radius_x_um,
                                                         Real radius_y_um,
                                                         int vertices);
[[nodiscard]] std::vector<Vec2> regular_polygon_vertices(int sides, Real radius_um);
[[nodiscard]] std::vector<Vec2> rounded_rectangle_vertices(Real halfwidth_x_um,
                                                           Real halfwidth_y_um,
                                                           Real corner_radius_um,
                                                           int vertices_per_corner);
[[nodiscard]] std::vector<Vec2> capsule_vertices(Real length_um,
                                                 Real radius_um,
                                                 int vertices_per_cap);
[[nodiscard]] bool point_inside_region(const PatternRegion& region, Real x_um, Real y_um);
[[nodiscard]] int recommended_pattern_sample_count(const HarmonicBasis& basis);
[[nodiscard]] int recommended_pattern_sample_count(const PatternedLayer2D& layer,
                                                   const HarmonicBasis& basis,
                                                   Real wavelength_um);
[[nodiscard]] PeriodicLayer2D sample_patterned_layer_2d(const PatternedLayer2D& layer,
                                                        const HarmonicBasis& basis);
[[nodiscard]] PeriodicLayer2D sample_patterned_layer_2d(const PatternedLayer2D& layer,
                                                        const HarmonicBasis& basis,
                                                        Real wavelength_um);
[[nodiscard]] TensorFourierMatrices tensor_fourier_matrices_patterned_layer_2d(
    const PatternedLayer2D& layer,
    const HarmonicBasis& basis,
    Real wavelength_um);
[[nodiscard]] PatternedLayer2DGeometryCache precompute_patterned_layer_2d_geometry(
    const PatternedLayer2D& layer,
    const HarmonicBasis& basis,
    Real wavelength_um);
[[nodiscard]] PrecomputedPeriodicLayer2D precompute_patterned_layer_2d(
    const PatternedLayer2D& layer,
    const HarmonicBasis& basis,
    Real wavelength_um);

} // namespace rcwa
