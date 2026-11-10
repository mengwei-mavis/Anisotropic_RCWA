"""Concise public Python API backed by the native RCWA library."""
from ._version import __version__
from .runtime import CONFIG_FILE, configPath, configPaths, configValue
from .runtime import setupEnv, buildDir, loadBackend, extDir, timer

_backend = loadBackend()

Simulation = _backend.Simulation
new = _backend.new
PreparedStack = _backend.PreparedStack
ModeSolution = _backend.ModeSolution
SparseMatrix = _backend.SparseMatrix
PerfectBoundary = _backend.PerfectBoundary
PEC = _backend.PEC
PMC = _backend.PMC
wavelengthGrid = _backend.wavelengthGrid

from .analysis import (
    projModes, projField, overlap, srcResponse, feedback,
    RootResult, root, zerosPoles, winding, qFactor, qThickness, surfacePlasmon,
)
tensors = _backend.materialModelTensors
tensorsBatch = _backend.materialModelTensorsBatch
epsRatio = _backend.materialTensorComponentRatio
bigEps = _backend.bismuthIronGarnetEpsilonTensor
mappedBalance = _backend.mappedBalance
ResonanceProblem = _backend.ResonanceProblem
ResonanceMode = _backend.ResonanceMode
uniformFourier = _backend.uniformFourier
DifferentiableRCWA = _backend.DifferentiableRCWA
jonesToMueller = _backend.jonesToMueller
from .catalog import CatalogMaterial, TabulatedCatalogMaterial, materialCatalog, catalogMaterial
from .modes import ResonanceBands, resonanceBands, CoordinateMap, conv1D, invOp, invS, cascade, sToG, gToS, cascadeG, translateS, translateG, mapK, maxwell, MappedModes, mapModes, MappedStack, MappedFieldSolution
from .spectrum import solveFr, combineFr, summarizeFr, plotFr, converge, PeakMetrics, peak
from .workflow import fileHash, fingerprint, interpS, MaterialProvenance, ScanCheckpoint, DiskMatrix, DiskWorkspace
from .pwem import (
    BandResult, BerryResult, PathGap, PWEM, reciprocal_path, sample_1d_layers,
)
from .unit_cell import UnitCell2D, UnitCell3D
from .gds import GDSPolygon, GDSLayout, readGDS
from .thermal import (
    ThermalSystem, ThermalSpectrum, ThermalQuadrature, ThermalModel,
    planckEnergy, planckTemperatureDerivative, thermalFrequencyGrid,
)

__all__ = [
    "DifferentiableRCWA",
    "ThermalSystem", "ThermalSpectrum", "ThermalQuadrature", "ThermalModel", "planckEnergy", "planckTemperatureDerivative", "thermalFrequencyGrid",
    "__version__", "new", "Simulation", "PreparedStack", "ModeSolution",
    "SparseMatrix", "PerfectBoundary", "PEC", "PMC", "wavelengthGrid",
    "setupEnv", "buildDir", "loadBackend", "extDir", "timer", "converge",
    "CONFIG_FILE", "configPath", "configPaths", "configValue",
    "tensors", "tensorsBatch", "epsRatio", "bigEps",
    "solveFr", "combineFr", "summarizeFr", "plotFr", "PeakMetrics", "peak",
    "projModes", "projField", "overlap", "srcResponse", "feedback", "surfacePlasmon",
    "RootResult", "root", "zerosPoles", "winding", "qFactor", "qThickness",
    "CoordinateMap", "conv1D", "invOp", "invS", "cascade", "sToG", "gToS", "cascadeG", "translateS", "translateG", "mapK", "maxwell",
    "MappedModes", "mapModes", "MappedStack", "MappedFieldSolution", "fileHash", "fingerprint", "interpS",
    "mappedBalance", "jonesToMueller",
    "ResonanceBands", "resonanceBands", "ResonanceProblem", "ResonanceMode", "uniformFourier", "CatalogMaterial", "materialCatalog", "catalogMaterial",
    "TabulatedCatalogMaterial",
    "MaterialProvenance", "ScanCheckpoint", "DiskMatrix", "DiskWorkspace",
    "BandResult", "BerryResult", "PathGap", "PWEM", "UnitCell2D", "UnitCell3D", "reciprocal_path", "sample_1d_layers",
    "GDSPolygon", "GDSLayout", "readGDS",
]
