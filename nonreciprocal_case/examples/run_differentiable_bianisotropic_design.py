"""Optimize polarization conversion using the native full-constitutive VJP.

CPU C++ computes all Maxwell, scattering and reverse-mode operations. Python
only constructs material parameters, contracts gradients and updates two real
design variables. The Hermitian 6x6 material has independent anisotropic,
gyrotropic and magnetoelectric entries; it is lossless and nonreciprocal.
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA


def material(kappa):
    c = np.zeros((6, 6), complex)
    c[:3, :3] = [[2.4, 0.08 + 0.12j, 0.04],
                 [0.08 - 0.12j, 2.6, 0.03j], [0.04, -0.03j, 2.5]]
    c[3:, 3:] = [[1.2, 0.02j, 0.015], [-0.02j, 1.3, 0.025], [0.015, 0.025, 1.25]]
    c[:3, 3:] = np.array([[0.02, 0.03, 0.01j], [-0.01, 0.01, 0.02], [0.015j, 0.02, -0.01]])
    c[:3, 3:] += 1j * kappa * np.eye(3)
    c[3:, :3] = c[:3, 3:].conj().T
    return c


def evaluate(parameters, gradient=True):
    thickness, kappa = parameters
    result = sRCWA.DifferentiableRCWA(
        [{"constitutive": material(kappa), "thickness_um": thickness}],
        Wavelength=1.55, Orders=(0, 0),
    )
    s = result.S["S21"]
    value = abs(s[1, 0])**2  # Unit s incidence -> p transmission, equal exterior indices.
    if not gradient:
        return value
    seed = np.zeros((2, 2), complex)
    seed[1, 0] = 2 * s[1, 0]
    derivatives = result.vjp({"S21": seed})
    gc = derivatives["layers"][0]["constitutive"][0, 0]
    dkappa = np.trace(gc[:3, 3:]).imag - np.trace(gc[3:, :3]).imag
    return value, np.array([derivatives["thickness_um"][0], dkappa]), result.power()


def main():
    parameters = np.array([0.35, 0.10])
    first, first_gradient, _ = evaluate(parameters)
    step = 2e-6
    finite = np.array([(evaluate(parameters + step * e, False) - evaluate(parameters - step * e, False))
                       / (2 * step) for e in np.eye(2)])
    np.testing.assert_allclose(first_gradient, finite, rtol=1e-5, atol=1e-8)
    moment = np.zeros(2)
    variance = np.zeros(2)
    history = []
    best = (first, parameters.copy())
    for iteration in range(100):
        value, derivative, power = evaluate(parameters)
        history.append([iteration, *parameters, value, power["R"], power["T"], power["A"]])
        if value > best[0]:
            best = (value, parameters.copy())
        moment = 0.9 * moment + 0.1 * derivative
        variance = 0.999 * variance + 0.001 * derivative**2
        update = (moment / (1 - 0.9**(iteration + 1))) / (np.sqrt(variance / (1 - 0.999**(iteration + 1))) + 1e-8)
        parameters = np.clip(parameters + np.array([0.025, 0.012]) * update, [0.1, 0.01], [1.5, 0.5])
    history = np.asarray(history)
    assert best[0] > first + 0.1
    assert np.max(abs(history[:, 6])) < 1e-10
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot(history[:, 0], history[:, 3], label="s to p transmittance")
    axes[0].plot(history[:, 0], history[:, 4], label="total reflectance", ls="--")
    axes[0].set(xlabel="Iteration", ylabel="Power fraction", ylim=(-0.02, 1.02))
    axes[0].legend(frameon=False)
    axes[1].plot(history[:, 0], history[:, 1], label="thickness (um)")
    axes[1].plot(history[:, 0], history[:, 2], label="kappa")
    axes[1].set(xlabel="Iteration", ylabel="Design variable")
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.suptitle("Native C++ reverse-mode design: full magnetoelectric tensors")
    output = root / "nonreciprocal_case/images/differentiable_bianisotropic_design.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"Initial conversion={first:.8f}; best={best[0]:.8f}; thickness,kappa={best[1]}")
    print(f"Gradient max absolute error={max(abs(first_gradient-finite)):.3e}")
    print(f"Max |R+T-1|={max(abs(history[:,6])):.3e}")
    print(output)


if __name__ == "__main__":
    main()
