from __future__ import annotations

from ._runtime import (
    apply_runtime_environment,
    build_directory,
    load_rcwa_cpp,
    module_directory,
    timed_step,
)

_backend = load_rcwa_cpp()

Simulation = _backend.Simulation
Multilayer = _backend.Multilayer
Grating = _backend.Grating
Metasurface = _backend.Metasurface
New = _backend.New
NewMultilayer = _backend.NewMultilayer
NewGrating = _backend.NewGrating
NewMetasurface = _backend.NewMetasurface
MaterialModelTensors = _backend.MaterialModelTensors
wavelength_grid = _backend.wavelength_grid

__all__ = [
    "Grating",
    "MaterialModelTensors",
    "Metasurface",
    "Multilayer",
    "New",
    "NewGrating",
    "NewMetasurface",
    "NewMultilayer",
    "Simulation",
    "apply_runtime_environment",
    "build_directory",
    "load_rcwa_cpp",
    "module_directory",
    "timed_step",
    "wavelength_grid",
]


def __getattr__(name: str):
    return getattr(_backend, name)
