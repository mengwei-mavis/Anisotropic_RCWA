from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))




matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle, Wedge


gallery_path = project_root / "images" / "builtin_pattern_gallery.png"

cell_limit = 2.0
bg_color = "#f3f6fb"
mat_color = "#2f6fbd"
hole_color = bg_color
edge_color = "#1f2937"
grid_color = "#c7d0df"


@dataclass(frozen=True)
class Demo:
    title: str
    subtitle: str
    draw: Callable[[plt.Axes], None]


def main() -> None:
    demos = [
        Demo("AddGratingLayer", "1D binary grating", draw_grating),
        Demo("SetRegionCircle", "Center, Radius", draw_circle),
        Demo("SetRegionRectangle", "Center, Angle, Halfwidths", draw_rectangle),
        Demo("SetRegionPolygon", "Center, Angle, Vertices", draw_polygon),
        Demo("SetRegionEllipse", "Center, Angle, Radii", draw_ellipse),
        Demo("SetRegionRegularPolygon", "Sides, Radius", draw_regular_polygon),
        Demo("SetRegionTriangle", "Radius, Angle", draw_triangle),
        Demo("SetRegionCross", "ArmLength, ArmWidth", draw_cross),
        Demo("SetRegionRing", "OuterRadius, InnerRadius", draw_ring),
        Demo("SetRegionRoundedRectangle", "Halfwidths, CornerRadius", draw_rounded_rectangle),
        Demo("SetRegionCapsule", "Length, Radius", draw_capsule),
        Demo("SetRegionStripe", "Angle, Width", draw_stripe),
        Demo("AddConicalFrustum", "z-sliced frustum", draw_frustum),
        Demo("AddCone", "z-sliced cone", draw_cone),
    ]

    rows = 4
    cols = 4
    fig, axes = plt.subplots(rows, cols, figsize=(14.2, 13.2), constrained_layout=True)
    for ax, demo in zip(axes.ravel(), demos):
        demo.draw(ax)
        ax.set_title(f"{demo.title}\n{demo.subtitle}", fontsize=10)
    for ax in axes.ravel()[len(demos):]:
        ax.axis("off")
    fig.suptitle("Built-in RCWA Pattern Structures", fontsize=16)
    gallery_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(gallery_path, dpi=220)
    print(gallery_path)
    plt.close(fig)


def setup_cell(ax: plt.Axes) -> None:
    ax.set_aspect("equal")
    ax.set_xlim(-2.25, 2.25)
    ax.set_ylim(-2.25, 2.25)
    ax.add_patch(
        Rectangle(
            (-cell_limit, -cell_limit),
            2 * cell_limit,
            2 * cell_limit,
            facecolor=bg_color,
            edgecolor=edge_color,
            linewidth=1.0,
        )
    )
    ax.axhline(0.0, color=grid_color, linewidth=0.7, linestyle=":")
    ax.axvline(0.0, color=grid_color, linewidth=0.7, linestyle=":")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def setup_stack(ax: plt.Axes) -> None:
    ax.set_aspect("equal")
    ax.set_xlim(-2.25, 2.25)
    ax.set_ylim(2.25, -0.25)
    ax.add_patch(
        Rectangle(
            (-cell_limit, 0.0),
            2 * cell_limit,
            2.0,
            facecolor=bg_color,
            edgecolor=edge_color,
            linewidth=1.0,
        )
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylabel("z", fontsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)


def rotate_translate(points: list[tuple[float, float]],
                     angle_deg: float,
                     center: tuple[float, float] = (0.0, 0.0)) -> list[tuple[float, float]]:
    theta = math.radians(angle_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    cx, cy = center
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in points]


def rectangle_vertices(half_x: float, half_y: float) -> list[tuple[float, float]]:
    return [
        (-half_x, -half_y),
        (half_x, -half_y),
        (half_x, half_y),
        (-half_x, half_y),
    ]


def regular_polygon_vertices(sides: int,
                             radius: float,
                             angle_deg: float = 0.0) -> list[tuple[float, float]]:
    return [
        (
            radius * math.cos(math.radians(angle_deg) + 2.0 * math.pi * i / sides),
            radius * math.sin(math.radians(angle_deg) + 2.0 * math.pi * i / sides),
        )
        for i in range(sides)
    ]


def rounded_rectangle_vertices(half_x: float,
                               half_y: float,
                               radius: float,
                               vertices_per_corner: int = 10) -> list[tuple[float, float]]:
    centers = [
        (half_x - radius, half_y - radius),
        (-half_x + radius, half_y - radius),
        (-half_x + radius, -half_y + radius),
        (half_x - radius, -half_y + radius),
    ]
    starts = [0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi]
    points: list[tuple[float, float]] = []
    for (cx, cy), start in zip(centers, starts):
        for i in range(vertices_per_corner):
            t = start + 0.5 * math.pi * i / max(vertices_per_corner - 1, 1)
            points.append((cx + radius * math.cos(t), cy + radius * math.sin(t)))
    return points


def capsule_vertices(length: float,
                     radius: float,
                     vertices_per_cap: int = 18) -> list[tuple[float, float]]:
    center = 0.5 * length - radius
    points: list[tuple[float, float]] = []
    for i in range(vertices_per_cap):
        t = -0.5 * math.pi + math.pi * i / max(vertices_per_cap - 1, 1)
        points.append((center + radius * math.cos(t), radius * math.sin(t)))
    for i in range(vertices_per_cap):
        t = 0.5 * math.pi + math.pi * i / max(vertices_per_cap - 1, 1)
        points.append((-center + radius * math.cos(t), radius * math.sin(t)))
    return points


def cross_vertices(arm_length: float, arm_width: float) -> list[tuple[float, float]]:
    h = 0.5 * arm_length
    w = 0.5 * arm_width
    return [
        (-w, -h),
        (w, -h),
        (w, -w),
        (h, -w),
        (h, w),
        (w, w),
        (w, h),
        (-w, h),
        (-w, w),
        (-h, w),
        (-h, -w),
        (-w, -w),
    ]


def add_poly(ax: plt.Axes,
             points: list[tuple[float, float]],
             *,
             facecolor: str = mat_color,
             edgecolor: str = edge_color,
             linewidth: float = 1.2) -> None:
    ax.add_patch(
        Polygon(
            points,
            closed=True,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
        )
    )


def draw_grating(ax: plt.Axes) -> None:
    setup_cell(ax)
    period = 1.05
    ridge = 0.42 * period
    for center_x in [-2.1, -1.05, 0.0, 1.05, 2.1]:
        ax.add_patch(
            Rectangle(
                (center_x - 0.5 * ridge, -cell_limit),
                ridge,
                2 * cell_limit,
                facecolor=mat_color,
                edgecolor=edge_color,
                linewidth=0.7,
            )
        )


def draw_circle(ax: plt.Axes) -> None:
    setup_cell(ax)
    ax.add_patch(Circle((0.0, 0.0), 1.05, facecolor=mat_color, edgecolor=edge_color, linewidth=1.2))


def draw_rectangle(ax: plt.Axes) -> None:
    setup_cell(ax)
    add_poly(ax, rotate_translate(rectangle_vertices(1.35, 0.55), 28.0))


def draw_polygon(ax: plt.Axes) -> None:
    setup_cell(ax)
    points = [(-1.25, -0.8), (0.75, -0.95), (1.35, 0.25), (0.1, 1.2), (-1.05, 0.55)]
    add_poly(ax, rotate_translate(points, 12.0))


def draw_ellipse(ax: plt.Axes) -> None:
    setup_cell(ax)
    ax.add_patch(
        Ellipse(
            (0.0, 0.0),
            2.65,
            1.15,
            angle=28.0,
            facecolor=mat_color,
            edgecolor=edge_color,
            linewidth=1.2,
        )
    )


def draw_regular_polygon(ax: plt.Axes) -> None:
    setup_cell(ax)
    add_poly(ax, regular_polygon_vertices(6, 1.22, 30.0))


def draw_triangle(ax: plt.Axes) -> None:
    setup_cell(ax)
    add_poly(ax, regular_polygon_vertices(3, 1.25, 90.0))


def draw_cross(ax: plt.Axes) -> None:
    setup_cell(ax)
    add_poly(ax, rotate_translate(cross_vertices(2.75, 0.78), 0.0))


def draw_ring(ax: plt.Axes) -> None:
    setup_cell(ax)
    ax.add_patch(
        Wedge(
            (0.0, 0.0),
            1.32,
            0.0,
            360.0,
            width=0.58,
            facecolor=mat_color,
            edgecolor=edge_color,
            linewidth=1.2,
        )
    )
    ax.add_patch(Circle((0.0, 0.0), 0.74, facecolor=hole_color, edgecolor=edge_color, linewidth=0.9))


def draw_rounded_rectangle(ax: plt.Axes) -> None:
    setup_cell(ax)
    points = rounded_rectangle_vertices(1.35, 0.75, 0.28, vertices_per_corner=12)
    add_poly(ax, rotate_translate(points, 20.0))


def draw_capsule(ax: plt.Axes) -> None:
    setup_cell(ax)
    points = capsule_vertices(3.05, 0.46, vertices_per_cap=20)
    add_poly(ax, rotate_translate(points, -24.0))


def draw_stripe(ax: plt.Axes) -> None:
    setup_cell(ax)
    points = rotate_translate(rectangle_vertices(3.1, 0.33), 35.0)
    add_poly(ax, points)


def draw_frustum(ax: plt.Axes) -> None:
    setup_stack(ax)
    top_radius = 0.42
    bottom_radius = 1.25
    height = 2.0
    add_poly(
        ax,
        [(-top_radius, 0.0), (top_radius, 0.0), (bottom_radius, height), (-bottom_radius, height)],
    )
    for i in range(1, 7):
        z = height * i / 7.0
        radius = top_radius + (bottom_radius - top_radius) * z / height
        ax.plot([-radius, radius], [z, z], color=grid_color, linewidth=0.7)


def draw_cone(ax: plt.Axes) -> None:
    setup_stack(ax)
    base_radius = 1.25
    height = 2.0
    add_poly(ax, [(0.0, 0.0), (base_radius, height), (-base_radius, height)])
    for i in range(1, 7):
        z = height * i / 7.0
        radius = base_radius * z / height
        ax.plot([-radius, radius], [z, z], color=grid_color, linewidth=0.7)


if __name__ == "__main__":
    main()
