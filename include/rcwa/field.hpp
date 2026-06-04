#pragma once

#include <vector>

#include "rcwa/types.hpp"

namespace rcwa {

enum class FieldComponent {
    Ex,
    Ey,
    Ez,
    E,
    Hx,
    Hy,
    Hz,
    H,
};

enum class FieldPlane {
    XY,
    XZ,
    YZ,
};

struct FieldValue {
    Complex Ex{};
    Complex Ey{};
    Complex Ez{};
    Complex Hx{};
    Complex Hy{};
    Complex Hz{};
};

[[nodiscard]] Complex field_component_value(const FieldValue& value, FieldComponent component);
[[nodiscard]] Real field_component_magnitude(const FieldValue& value, FieldComponent component);

struct FieldPlaneRequest {
    FieldPlane plane{FieldPlane::XY};
    Real u_min_um{};
    Real u_max_um{};
    int u_points{1};
    Real v_min_um{};
    Real v_max_um{};
    int v_points{1};
    // Fixed coordinate: z for XY, y for XZ, x for YZ.
    Real fixed_um{};
    std::vector<FieldComponent> components{FieldComponent::E};
    int workers{1};
};

struct FieldPlaneSample {
    int iu{};
    int iv{};
    int layer_index{};
    Real x_um{};
    Real y_um{};
    Real z_um{};
    Real z_local_um{};
    FieldComponent component{FieldComponent::E};
    Complex value{};
    Real magnitude{};
};

struct FieldPlaneResult {
    std::vector<FieldPlaneSample> samples;
    FieldPlane plane{FieldPlane::XY};
    Real wavelength_um{};
    Real theta_deg{};
    Real phi_deg{};
    int N{};
    int u_points{};
    int v_points{};
};

[[nodiscard]] const char* field_component_name(FieldComponent component);
[[nodiscard]] const char* field_plane_name(FieldPlane plane);

} // namespace rcwa
