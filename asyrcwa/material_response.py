from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


TensorIndex = tuple[int, int]


def material_tensor_component_ratio(
    rcwa: object,
    model: str,
    wavelengths_um: Sequence[float] | np.ndarray,
    parameters: Mapping[str, float],
    numerator: TensorIndex = (0, 2),
    denominator: TensorIndex = (0, 0),
) -> np.ndarray:
    """Return |epsilon[numerator]|/|epsilon[denominator]| from a built-in model."""
    wavelengths = np.asarray(wavelengths_um, dtype=float)
    ratio = np.empty_like(wavelengths, dtype=float)
    for i, wavelength_um in enumerate(wavelengths):
        tensors = rcwa.MaterialModelTensors(model, float(wavelength_um), dict(parameters))
        epsilon = np.asarray(tensors["epsilon"], dtype=np.complex128)
        ratio[i] = abs(epsilon[numerator]) / abs(epsilon[denominator])
    return ratio


def wsm_gamma(
    rcwa: object,
    wavelengths_um: Sequence[float] | np.ndarray,
    parameters: Mapping[str, float],
) -> np.ndarray:
    return material_tensor_component_ratio(rcwa, "WSM", wavelengths_um, parameters)


def inas_magneto_gamma(
    rcwa: object,
    wavelengths_um: Sequence[float] | np.ndarray,
    parameters: Mapping[str, float],
) -> np.ndarray:
    return material_tensor_component_ratio(rcwa, "InAsMagneto", wavelengths_um, parameters)
