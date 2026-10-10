"""Catalog names, provenance and installation adapters; models run in C++."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import _backend


# Provenance of the sampled nodes; evaluation does not depend on the source program.
_SOURCE = "RETICOLO V10 V10_2025 reticolo_allege_v10/retindice.m"
_TABLES = {
    "Ag-Johnson": "ARGENT P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059",
    "Au-Johnson": "OR P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059",
    "Cu-Johnson": "Cu P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059",
    "Cr-Johnson": "Chrome P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059",
    "Fe-Johnson": "Fer P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059",
    "Co-Johnson": "Cobalt P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059",
    "Ni-Johnson": "Nickel P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059",
    "Pd-Johnson": "Palladium P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059",
    "Ti-Johnson": "Titane P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059",
    "Al-Freesnell": "ALUMINIUM Savannah.",
}


def _table_path(name):
    filename = name.replace("-", "_") + ".txt"
    package = Path(__file__).resolve().with_name("materials") / filename
    source = Path(__file__).resolve().parents[1] / "materials" / filename
    if package.is_file():
        return package
    if source.is_file():
        return source
    raise FileNotFoundError(f"catalog material table is missing: {filename}")


@dataclass(frozen=True)
class CatalogMaterial:
    _native: object

    def __getattr__(self, key):
        return getattr(self._native, key)

    def _evaluate(self, name, values, *, complex_input=False):
        array = np.asarray(values)
        if not complex_input and np.iscomplexobj(array):
            if isinstance(self, TabulatedCatalogMaterial) or np.any(array.imag != 0):
                raise ValueError("real wavelength required; use epsilonK0 for complex frequency")
            array = array.real
        array = np.asarray(array, dtype=complex if complex_input else float)
        if array.ndim == 0:
            return getattr(self._native, name)(array.item())
        return getattr(self._native, name + "Batch")(array.ravel()).reshape(array.shape)

    def index(self, wavelength_um):
        return self._evaluate("index", wavelength_um)

    def epsilon(self, wavelength_um):
        return self._evaluate("epsilon", wavelength_um)

    def epsilonK0(self, k0):
        return self._evaluate("epsilonK0", k0, complex_input=True)

    def metadata(self):
        native = self._native
        return dict(name=native.name, citation=native.citation,
                    valid_range_um=tuple(native.valid_range_um),
                    strengths=tuple(native.strengths), poles_squared=tuple(native.poles_squared),
                    alloy_parameters=tuple(native.alloy_parameters or ()),
                    temperature_k=native.temperature_k, composition=native.composition,
                    version=native.version)

    def install(self, simulation, name=None, *, wavelengths):
        waves = np.asarray(wavelengths, dtype=float)
        if waves.ndim != 1 or waves.size < 2 or not np.isfinite(waves).all() or np.any(np.diff(waves) <= 0):
            raise ValueError("installation requires at least two increasing finite wavelengths")
        index = self.index(waves)
        simulation.setMaterial(name or self.name, dict(kind="tabulated_index", wavelength_um=waves,
                                                       n=index.real, k=index.imag, extrapolation="error"))


@dataclass(frozen=True)
class TabulatedCatalogMaterial(CatalogMaterial):
    _path: Path

    def metadata(self):
        native = self._native
        return dict(name=native.name, citation=native.citation,
                    valid_range_um=tuple(native.valid_range_um),
                    source_file=native.source_file, source_sha256=native.source_sha256,
                    table_file=str(self._path),
                    version=native.version, interpolation="linear_nk", samples=len(native.n))

    def install(self, simulation, name=None, *, wavelengths=None):
        if wavelengths is None:
            simulation.setMaterialNK(name or self.name, str(self._path),
                                     WavelengthUnit="um", Extrapolation="error")
        else:
            super().install(simulation, name, wavelengths=wavelengths)


def materialCatalog():
    """Names of the analytic models and ten tabulated optical materials."""
    return tuple(_backend._analyticMaterialCatalog()) + tuple(_TABLES)


def catalogMaterial(name, *, temperature_k=None, composition=None):
    """Look up a cited model or a tabulated optical material."""
    if name in _TABLES:
        if temperature_k is not None or composition is not None:
            raise ValueError("tabulated data provides no temperature/composition model")
        path = _table_path(name)
        citation = _TABLES[name]
        native = _backend._tabulatedCatalogMaterial(
            name, path, citation, _SOURCE, _backend.fileSha256(str(path)))
        return TabulatedCatalogMaterial(native, path)
    return CatalogMaterial(_backend._catalogMaterial(name, temperature_k, composition))
