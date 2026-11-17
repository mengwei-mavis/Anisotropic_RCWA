"""Layered RCWA models and prepared stacks backed directly by C++.

PerfectBoundary selects ideal PEC (electric) or PMC (magnetic) conductors.
PML is a coordinate-stretched material registered by setPMLMaterial, then
assigned to explicit layers or regions; it is not a PerfectBoundary value.
"""
from .runtime import loadBackend as _load_backend

_backend = _load_backend()

Simulation = _backend.Simulation
new = _backend.new
PreparedStack = _backend.PreparedStack
PerfectBoundary = _backend.PerfectBoundary
PEC = _backend.PEC
PMC = _backend.PMC
wavelengthGrid = _backend.wavelengthGrid
DifferentiableRCWA = _backend.DifferentiableRCWA

__all__ = [
    "Simulation", "new", "PreparedStack", "PerfectBoundary", "PEC", "PMC",
    "wavelengthGrid", "DifferentiableRCWA",
]
