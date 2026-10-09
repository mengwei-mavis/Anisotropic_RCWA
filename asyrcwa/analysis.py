"""Calls to the public native field-projection and resonance algorithms."""
from . import _backend

__all__ = [
    "proj_modes", "proj_field", "overlap", "src_response", "feedback",
    "RootResult", "root", "zeros_poles", "winding", "qfactor", "q_thickness",
    "PeakMetrics", "peak",
]

proj_modes = _backend.project_modes
proj_field = _backend.project_field_samples
overlap = _backend.FieldOverlap
src_response = _backend.source_response_matrix
feedback = _backend.SolveSourceFeedback
RootResult = _backend.RootResult
root = _backend.find_complex_root
zeros_poles = _backend.find_zeros_poles
winding = _backend.contour_count
qfactor = _backend.quality_factor
q_thickness = _backend.quality_from_thickness_poles
PeakMetrics = _backend.PeakMetrics
peak = _backend.measure_peak
