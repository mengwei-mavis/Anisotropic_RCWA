"""Calls to the public native field-projection and resonance algorithms."""
from . import _backend

__all__ = [
    "projModes", "projField", "overlap", "srcResponse", "feedback",
    "RootResult", "root", "zerosPoles", "winding", "qFactor", "qThickness",
    "PeakMetrics", "peak", "surfacePlasmon",
]

projModes = _backend.projectModes
projField = _backend.projectFieldSamples
overlap = _backend.fieldOverlap
srcResponse = _backend.sourceResponseMatrix
feedback = _backend.solveSourceFeedback
RootResult = _backend.RootResult
root = _backend.findComplexRoot
zerosPoles = _backend.findZerosPoles
winding = _backend.contourCount
qFactor = _backend.qualityFactor
qThickness = _backend.qualityFromThicknessPoles
PeakMetrics = _backend.PeakMetrics
peak = _backend.measurePeak
surfacePlasmon = _backend.planarSurfacePlasmon
