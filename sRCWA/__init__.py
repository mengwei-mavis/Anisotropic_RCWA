"""Model entry points loaded on demand; specialized tools stay in their modules."""
from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING

from ._version import __version__
from . import runtime
from .runtime import CONFIG_FILE, configPath, configPaths, configValue
from .runtime import setupEnv, buildDir, loadBackend, extDir, timer

_MODULES = (
    "analysis", "catalog", "gds", "guided_bands", "modes", "pwem", "simulation", "spectrum",
    "thermal", "unit_cell", "workflow",
)
_ENTRY_POINTS = {
    "new": "simulation",
    "Simulation": "simulation",
    "PerfectBoundary": "simulation",
    "PEC": "simulation",
    "PMC": "simulation",
    "DifferentiableRCWA": "simulation",
    "PWEM": "pwem",
    "UnitCell2D": "unit_cell",
    "UnitCell3D": "unit_cell",
    "GuidedSlabBands": "guided_bands",
    "guidedSlabBands": "guided_bands",
    "metasurfaceBands": "modes",
    "ThermalSystem": "thermal",
    "ThermalModel": "thermal",
}

if _TYPE_CHECKING:
    from . import analysis, catalog, gds, guided_bands, modes, pwem, simulation, spectrum, thermal, unit_cell, workflow
    from .simulation import Simulation, new, PerfectBoundary, PEC, PMC, DifferentiableRCWA
    from .pwem import PWEM
    from .unit_cell import UnitCell2D, UnitCell3D
    from .guided_bands import GuidedSlabBands, guidedSlabBands
    from .modes import metasurfaceBands
    from .thermal import ThermalSystem, ThermalModel

__all__ = ["__version__", "runtime", *_ENTRY_POINTS, *_MODULES, *runtime.__all__]


def __getattr__(name):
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
