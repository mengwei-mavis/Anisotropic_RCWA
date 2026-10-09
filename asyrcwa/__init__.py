"""Concise public Python API backed by the native RCWA library."""
from ._version import __version__
from .runtime import setup_env, build_dir, load_backend, ext_dir, timer

_backend = load_backend()

Simulation = _backend.Simulation
New = _backend.New
PreparedStack = _backend.PreparedStack
ModeSolution = _backend.ModeSolution
SparseMatrix = _backend.SparseMatrix
PerfectBoundary = _backend.PerfectBoundary
PEC = _backend.PEC
PMC = _backend.PMC
wl_grid = _backend.wavelength_grid

from .analysis import (
    proj_modes, proj_field, overlap, src_response, feedback,
    RootResult, root, zeros_poles, winding, qfactor, q_thickness, PeakMetrics, peak,
)
from .material_response import tensors, tensors_batch, eps_ratio, wsm_gamma, inas_gamma, big_eps
from .modes import CoordinateMap, conv1d, inv_op, inv_s, cascade, map_k, maxwell, MappedModes, map_modes, MappedStack
from .spectrum import solve_fr, combine_fr, summarize_fr, plot_fr
from .workflow import file_hash, fingerprint, interp_s, MaterialProvenance, ScanCheckpoint, DiskMatrix, DiskWorkspace

__all__ = [
    "__version__", "New", "Simulation", "PreparedStack", "ModeSolution",
    "SparseMatrix", "PerfectBoundary", "PEC", "PMC", "wl_grid",
    "setup_env", "build_dir", "load_backend", "ext_dir", "timer",
    "tensors", "tensors_batch", "eps_ratio", "wsm_gamma", "inas_gamma", "big_eps",
    "solve_fr", "combine_fr", "summarize_fr", "plot_fr", "PeakMetrics", "peak",
    "proj_modes", "proj_field", "overlap", "src_response", "feedback",
    "RootResult", "root", "zeros_poles", "winding", "qfactor", "q_thickness",
    "CoordinateMap", "conv1d", "inv_op", "inv_s", "cascade", "map_k", "maxwell",
    "MappedModes", "map_modes", "MappedStack", "file_hash", "fingerprint", "interp_s",
    "MaterialProvenance", "ScanCheckpoint", "DiskMatrix", "DiskWorkspace",
]
