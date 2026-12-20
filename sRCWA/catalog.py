"""Catalog names, provenance and installation adapters; models run in C++."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .runtime import configPath, loadBackend as _load_backend

_backend = _load_backend()

tensors = _backend.materialModelTensors
tensorsBatch = _backend.materialModelTensorsBatch
epsRatio = _backend.materialTensorComponentRatio
bigEps = _backend.bismuthIronGarnetEpsilonTensor
grapheneConductivity = _backend.grapheneConductivity

__all__ = ["CatalogMaterial", "TabulatedCatalogMaterial", "materialCatalog", "catalogMaterial",
           "tensors", "tensorsBatch", "epsRatio", "bigEps", "grapheneConductivity"]


# Provenance of the sampled nodes; evaluation does not depend on the source program.
_SOURCE = "local material catalog tables"
_TABLES = {
    "Ag-Johnson": ("Ag_Johnson.txt", "ARGENT P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059"),
    "Au-Johnson": ("Au_Johnson.txt", "OR P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059"),
    "Au-Johnson-Christy": ("Au_Johnson-Christy.txt", "Au, Johnson and Christy"),
    "Cu-Johnson": ("Cu_Johnson.txt", "Cu P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059"),
    "Cr-Johnson": ("Cr_Johnson.txt", "Chrome P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059"),
    "Fe-Johnson": ("Fe_Johnson.txt", "Fer P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059"),
    "Co-Johnson": ("Co_Johnson.txt", "Cobalt P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059"),
    "Ni-Johnson": ("Ni_Johnson.txt", "Nickel P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059"),
    "Pd-Johnson": ("Pd_Johnson.txt", "Palladium P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059"),
    "Ti-Johnson": ("Ti_Johnson.txt", "Titane P.B. Johnson. R.W. Christy. Phys. Rev. B6. 4370  et  5059"),
    "V-Johnson": ("V_Johnson.txt", "V, Johnson and Christy"),
    "Mn-Johnson": ("Mn_Johnson.txt", "Mn, Johnson and Christy"),
    "Al-Freesnell": ("Al_Freesnell.txt", "ALUMINIUM Savannah."),
    "Ag-HOC": ("Ag_HOC.txt", "Electronic Handbook of Optical Constants of Solids 1.0; 10 um endpoint extrapolated"),
    "Au-Palik-HOC": ("Au_Palik_HOC.txt", "Palik and Electronic Handbook of Optical Constants of Solids 1.0"),
    "W-Palik": ("W_Palik.txt", "W, Palik optical constants"),
    "SiO2-Palik": ("SiO2_Palik.txt", "SiO2, Palik optical constants"),
    "SiO2-Malitson-NK": ("SiO2_malitson.txt", "SiO2, Malitson local NK table"),
    "BaF2-Querry": ("BaF2_Querry.txt", "BaF2, Querry optical constants"),
    "a-Si-Shen2013": ("a-Si_Shen2013_digitized.txt", "amorphous silicon, Shen 2013"),
    "GST-A": ("GST_A.txt", "GST phase A local optical constants"),
    "GST-C": ("GST_C.txt", "GST phase C local optical constants"),
    "IST-A": ("IST_A.txt", "IST phase A local optical constants"),
    "IST-C": ("IST_C.txt", "IST phase C local optical constants"),
    "Sapphire-o-Palik": ("Sapphire_o_Palik.txt", "Sapphire ordinary axis, Palik"),
    "Sapphire-e-Palik": ("Sapphire_e_Palik.txt", "Sapphire extraordinary axis, Palik"),
    "MgO-Palik": ("MgO_Palik.txt", "MgO, Palik optical constants"),
    "SiC-Drude": ("SiC_Drude.txt", "J. Le Gall, M. Olivier, J.-J. Greffet, Phys. Rev. B 55 (1997); sampled oscillator model, not measured NK"),
    "water-OSLO": ("water_OSLO.txt", "OSLO LT 6.1 Misc glass database Laurent series; sampled 0.4-0.7 um, k=0; empirical validity unspecified"),
    "resin-constant": ("resin_constant.txt", "Idealized resin: n=1.5, k=0; sampling interval 0.2-100 um, not a measured validity range"),
}


def _table_path(name):
    filename = _TABLES[name][0]
    path = configPath("rcwa_materials") / filename
    if path.is_file():
        return path
    raise FileNotFoundError(f"catalog material table is missing: {path}")


@dataclass(frozen=True)
class CatalogMaterial:
    _native: object

    def __getattr__(self, key):
        value = getattr(self._native, key)
        if callable(value):
            raise AttributeError(f"{type(self).__name__} has no attribute {key!r}")
        return value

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
    """Names of the analytic models and local tabulated optical materials."""
    return tuple(_backend._analyticMaterialCatalog()) + tuple(_TABLES)


def catalogMaterial(name, *, temperature_k=None, composition=None):
    """Look up a cited model or a tabulated optical material."""
    if name in _TABLES:
        if temperature_k is not None or composition is not None:
            raise ValueError("tabulated data provides no temperature/composition model")
        path = _table_path(name)
        citation = _TABLES[name][1]
        native = _backend._tabulatedCatalogMaterial(
            name, path, citation, _SOURCE, _backend.fileSha256(str(path)))
        return TabulatedCatalogMaterial(native, path)
    return CatalogMaterial(_backend._catalogMaterial(name, temperature_k, composition))
