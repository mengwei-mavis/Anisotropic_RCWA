"""Model entry points loaded on demand; specialized tools stay in their modules."""
from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING

from . import runtime
from .runtime import CONFIG_FILE, configPath, configPaths, configValue
from .runtime import setupEnv, buildDir, loadBackend, extDir, timer

__version__ = "0.6.0"

_MODULES = ("analysis", "catalog", "gds", "modes", "pwem", "spectrum", "thermal", "unit_cell", "workflow")
_NATIVE = (
    "Simulation", "new", "PreparedStack", "PerfectBoundary",
    "wavelengthGrid", "DifferentiableRCWA",
)
_ENTRY_POINTS = {
    "PWEM": "pwem",
    "UnitCell2D": "unit_cell",
    "UnitCell3D": "unit_cell",
    "GuidedSlabBands": "modes",
    "guidedSlabBands": "modes",
    "bandPath": "modes",
    "metasurfaceBands": "modes",
    "ThermalSystem": "thermal",
    "ThermalModel": "thermal",
}

if _TYPE_CHECKING:
    from . import analysis, catalog, gds, modes, pwem, spectrum, thermal, unit_cell, workflow
    from rcwa_cpp import (
        Simulation, new, PreparedStack, PerfectBoundary, wavelengthGrid,
        DifferentiableRCWA,
    )
    from .pwem import PWEM
    from .unit_cell import UnitCell2D, UnitCell3D
    from .modes import GuidedSlabBands, bandPath, guidedSlabBands, metasurfaceBands
    from .thermal import ThermalSystem, ThermalModel

__all__ = ["__version__", "runtime", *_NATIVE, *_ENTRY_POINTS, *_MODULES, *runtime.__all__]


def __getattr__(name):
    if name in _NATIVE:
        backend = loadBackend()
        globals().update({key: getattr(backend, key) for key in _NATIVE})
        return globals()[name]
    if name in _MODULES:
        value = _import_module(f".{name}", __name__)
    elif name in _ENTRY_POINTS:
        value = getattr(_import_module(f".{_ENTRY_POINTS[name]}", __name__), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
