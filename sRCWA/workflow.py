"""Scan checkpoints, material provenance, S interpolation and disk/sparse matrices."""
from dataclasses import asdict, dataclass
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from .runtime import loadBackend as _load_backend

_backend = _load_backend()

__all__ = [
    "fileHash", "MaterialProvenance", "interpS",
    "fingerprint", "ScanCheckpoint", "DiskMatrix", "DiskWorkspace", "SparseMatrix",
]


fileHash = _backend.fileSha256


@dataclass(frozen=True)
class MaterialProvenance:
    """Explicit source metadata. Valid range is supplied from the source data."""
    name: str
    path: str
    sha256: str
    citation: str
    wavelength_unit: str
    valid_range_um: tuple
    extrapolation: str = "error"

    @classmethod
    def capture(cls, name, path, *, citation, valid_range_um, wavelength_unit="um", extrapolation="error"):
        path = Path(path).resolve()
        low, high = map(float,valid_range_um)
        if not (np.isfinite([low,high]).all() and 0 < low < high):
            raise ValueError("valid_range_um must contain two increasing positive wavelengths")
        if not citation or not name:
            raise ValueError("material name and citation are required")
        if wavelength_unit not in ("um","nm","m") or extrapolation not in ("error","clamp"):
            raise ValueError("unsupported wavelength unit or extrapolation")
        return cls(name,str(path),fileHash(path),citation,wavelength_unit,(low,high),extrapolation)

    def validate(self, wavelengths=None):
        _backend.validateMaterialProvenance(
            self.path, self.sha256, self.valid_range_um,
            [] if wavelengths is None else wavelengths, self.extrapolation == "clamp")

    def install(self, simulation, *, wavelengths=None):
        self.validate(wavelengths)
        simulation.setMaterialNK(self.name,self.path,WavelengthUnit=self.wavelength_unit,Extrapolation=self.extrapolation)

    def metadata(self):
        return asdict(self)


def fingerprint():
    """Fingerprint the loaded native binary and Python numerical helpers."""
    files = [Path(_backend.__file__)] + sorted(Path(__file__).parent.glob("*.py"))
    return _backend.solverFingerprint(files)


class ScanCheckpoint:
    """Native immutable checkpoint records; Python only serializes JSON/NPY.

    path is a directory, with atomic per-point publication and SHA-256 checks.
    Previous SQLite checkpoint files are not supported.
    """
    def __init__(self, path, configuration, *, solver_id=None):
        self.configuration = self._key(configuration)
        self._store = _backend.ScanStore(
            path, self.configuration,
            fingerprint() if solver_id is None else solver_id)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._store.close()

    @staticmethod
    def _key(point):
        return json.dumps(point, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def get(self, point):
        payload = self._store.get(self._key(point))
        return None if payload is None else np.load(BytesIO(payload), allow_pickle=False)

    def put(self, point, result):
        stream = BytesIO()
        np.save(stream, np.asarray(result), allow_pickle=False)
        self._store.put(self._key(point), stream.getvalue())

    def run(self, points, evaluate):
        for point in points:
            result = self.get(point)
            if result is None:
                result = np.asarray(evaluate(point))
                self.put(point, result)
            yield point, result


DiskMatrix = _backend.DiskMatrix
DiskWorkspace = _backend.DiskWorkspace
SparseMatrix = _backend.SparseMatrix
interpS = _backend.interpolateScattering
