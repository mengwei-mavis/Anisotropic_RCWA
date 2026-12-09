"""Temperature-dependent planar optics, thermal relaxation and local heating."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import sRCWA


def system_at(temperatures):
    upper = sRCWA.new()
    upper.setMaterial("solid", 2.5+.025*(temperatures[0]-300)+.2j)
    upper.setSuperstrate("solid")
    lower = sRCWA.new()
    lower.setMaterial("solid", 3.+.5j)
    lower.setSubstrate("solid")
    return sRCWA.ThermalSystem([upper, lower], [.1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=sRCWA.configPath("rcwa_images_dir")/"thermal_feedback.png")
    args = parser.parse_args()
    omega, weights = sRCWA.thermal.thermalFrequencyGrid([1e13, 1e14, 3e14], Order=3)
    wavelengths = 2*np.pi*299792458e6/omega

    def spectrum(temperatures):
        return system_at(temperatures).spectrum(wavelengths,
            lambda wavelength: sRCWA.thermal.ThermalQuadrature.radial(
                wavelength, KMax=8., RadialOrder=4, AzimuthPoints=1))

    model = sRCWA.ThermalModel(spectrum, OmegaWeights=weights,
        Conductance=[[0., 2.], [2., 0.]], HeatCapacity=[2., 1.], ExternalPower=[100., 0.])
    steady = model.equilibrium([310., 300.], Fixed=[1])
    history = model.evolve([310., 300.], np.linspace(0., 1., 11), Fixed=[1],
                          AbsoluteTolerance=.02, RelativeTolerance=1e-5, MaxStep=.1)
    depth = np.linspace(.01, 1., 100)
    points = np.column_stack((np.zeros_like(depth), np.zeros_like(depth), depth))
    local = system_at(steady["temperatures_K"]).prepare(10., [1., 0.]).bodyExcess(
        Gaps=[.1], Body=1, Points=points, Temperatures=steady["temperatures_K"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].plot(history["times_s"], history["temperatures_K"][:, 0], "o-", label="upper body")
    axes[0].axhline(steady["temperatures_K"][0], color="0.5", linestyle="--", label="steady state")
    axes[0].set(xlabel="Time (s)", ylabel="Temperature (K)")
    axes[0].legend()
    axes[1].plot(depth, local["net_loss_integrand_W_m3"])
    axes[1].set(xlabel="Depth in lower body (µm)", ylabel="Net heating kernel (W/m³ per spectral measure)",
                title="λ = 10 µm, kx = 1 µm⁻¹")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    np.savez(args.output.with_suffix(".npz"), times_s=history["times_s"],
        temperatures_K=history["temperatures_K"], steady_temperatures_K=steady["temperatures_K"],
        depth_um=depth, net_loss_integrand_W_m3=local["net_loss_integrand_W_m3"])
    print("Steady temperatures (K):", steady["temperatures_K"])
    print("Free-node power residual (W/m²):", steady["residual_W_m2"][0])
    print("Figure:", args.output)
    print("Illustrative optical model and coarse finite quadrature; refine before using physical predictions.")


if __name__ == "__main__":
    main()
