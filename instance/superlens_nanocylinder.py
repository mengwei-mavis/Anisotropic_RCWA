"""Simple superlens nanocylinder calculation with the local RCWA backend."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import asyrcwa


output_dir = Path(__file__).resolve().parent

period = 0.35
height = 1.30
wavelength = 0.66
order = 4
x_points = 181
z_points = 241
xy_points = 161
xy_distance = 0.30

epsilon_cylinder = 4.1616
epsilon_incident = 2.12074
epsilon_emitting = 1.0


def build(radius):
    simulation = asyrcwa.New(
        Lattice=(period, period),
        Orders=(order, order),
    )
    simulation.SetMaterial("incident", epsilon_incident + 0.0j)
    simulation.SetMaterial("emitting", epsilon_emitting + 0.0j)
    simulation.SetMaterial("cylinder", epsilon_cylinder + 0.0j)
    simulation.SetSuperstrate("incident")
    simulation.SetSubstrate("emitting")
    simulation.AddLayer("nanocylinder", height, "emitting")
    simulation.SetRegionCircle(
        "nanocylinder",
        "cylinder",
        Center=(0.0, 0.0),
        Radius=radius,
    )
    simulation.SetExcitationPlanewave(
        (0.0, 0.0),
        sAmplitude=0.0j,
        pAmplitude=1.0 + 0.0j,
    )
    return simulation


def field_intensity(field):
    return sum(np.abs(field[name]) ** 2 for name in ("Ex", "Ey", "Ez"))


def solve(radius):
    simulation = build(radius)
    spectrum = simulation.GetSpectrum(
        np.array([wavelength]),
        ("TM",),
        Workers=1,
    )[0]

    xz = simulation.GetFieldGrid(
        wavelength,
        ("Ex", "Ey", "Ez"),
        Plane="xz",
        Bounds=((-period / 2, period / 2), (-0.20, height + 0.30)),
        Points=(x_points, z_points),
        Polarization="TM",
        Theta=0.0,
        Phi=0.0,
        Workers=1,
    )
    xy = simulation.GetFieldGrid(
        wavelength,
        ("Ex", "Ey", "Ez"),
        Plane="xy",
        Bounds=((-period / 2, period / 2), (-period / 2, period / 2)),
        Points=(xy_points, xy_points),
        fixed_um=height + xy_distance,
        Polarization="TM",
        Theta=0.0,
        Phi=0.0,
        Workers=1,
    )

    power = (float(spectrum["R"]), float(spectrum["T"]), float(spectrum["A"]))
    error = abs(sum(power) - 1.0)
    if error > 2.0e-8 or not all(np.isfinite(power)):
        raise RuntimeError(f"invalid spectrum for radius={radius:g} um")

    return {
        "radius": radius,
        "power": power,
        "real_ex": np.real(xz["Ex"]),
        "intensity_xz": field_intensity(xz),
        "intensity_xy": field_intensity(xy),
    }


def epsilon_image(radius):
    axis = np.linspace(-period / 2, period / 2, 196)
    x, y = np.meshgrid(axis, axis)
    return np.where(x * x + y * y <= radius * radius, epsilon_cylinder, epsilon_emitting)


def main():
    results = {
        "r50": solve(0.05),
        "r100": solve(0.10),
    }

    for name, result in results.items():
        reflection, transmission, absorption = result["power"]
        print(
            f"{name}: R={reflection:.9f}, T={transmission:.9f}, "
            f"A={absorption:.3e}, "
            f"max(|E|^2) xz={np.max(result['intensity_xz']):.9f}, "
            f"xy={np.max(result['intensity_xy']):.9f}"
        )

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

    image = axes[0, 0].imshow(
        epsilon_image(0.05),
        origin="lower",
        extent=(-period / 2, period / 2, -period / 2, period / 2),
        cmap="viridis",
        aspect="equal",
    )
    axes[0, 0].set_title("unit-cell epsilon, radius=50 nm")
    axes[0, 0].set_xlabel("x (um)")
    axes[0, 0].set_ylabel("y (um)")
    figure.colorbar(image, ax=axes[0, 0], label="epsilon")

    limit = max(
        np.max(np.abs(results["r50"]["real_ex"])),
        np.max(np.abs(results["r100"]["real_ex"])),
    )
    for axis, name in zip(axes.flat[1:3], ("r50", "r100")):
        image = axis.imshow(
            results[name]["real_ex"],
            origin="lower",
            extent=(-period / 2, period / 2, -0.20, height + 0.30),
            cmap="RdBu_r",
            aspect="auto",
            vmin=-limit,
            vmax=limit,
        )
        axis.axhline(0.0, color="k", linewidth=0.6, alpha=0.5)
        axis.axhline(height, color="k", linewidth=0.6, alpha=0.5)
        axis.set_title(f"real(Ex), radius={name[1:]} nm")
        axis.set_xlabel("x (um)")
        axis.set_ylabel("z (um)")
        figure.colorbar(image, ax=axis, label="real(Ex)")

    image = axes[1, 1].imshow(
        results["r50"]["intensity_xy"],
        origin="lower",
        extent=(-period / 2, period / 2, -period / 2, period / 2),
        cmap="turbo",
        aspect="equal",
    )
    axes[1, 1].set_title(f"|E|^2, xy at z=height+{xy_distance:.2f} um")
    axes[1, 1].set_xlabel("x (um)")
    axes[1, 1].set_ylabel("y (um)")
    figure.colorbar(image, ax=axes[1, 1], label="|E|^2")

    output = output_dir / "superlens_nanocylinder_show.png"
    figure.savefig(output, dpi=180)
    plt.close(figure)
    print(f"figure: {output}")


if __name__ == "__main__":
    main()




