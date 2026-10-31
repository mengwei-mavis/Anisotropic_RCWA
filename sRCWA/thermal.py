"""Thermal reservoirs and quadrature around the existing native Maxwell solver.

Bodies retain their global +z orientation; no implicit mirroring of tensors.
Material optical states are frozen when the system is constructed. Rebuild it
when temperature, bias, phase or geometry changes the constitutive response.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable

import numpy as np

from . import _backend

__all__ = ["ThermalSystem", "ThermalSpectrum", "ThermalQuadrature", "ThermalModel", "planckEnergy",
           "planckTemperatureDerivative", "thermalFrequencyGrid"]

planckEnergy = _backend.planckEnergy
planckTemperatureDerivative = _backend.planckTemperatureDerivative
_c = 299_792_458.0
_hbar = 1.054571817e-34


def _poynting(correlation):
    c = correlation
    return .5*np.real(np.column_stack((c[:, 1, 5]-c[:, 2, 4],
                                      c[:, 2, 3]-c[:, 0, 5], c[:, 0, 4]-c[:, 1, 3])))


def _gauss(edges, order):
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
        raise ValueError("quadrature edges must be finite and strictly increasing")
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("quadrature order must be a positive integer")
    x, w = np.polynomial.legendre.leggauss(order)
    half = np.diff(edges) / 2
    return ((edges[:-1, None] + half[:, None] * (x + 1)).ravel(),
            (half[:, None] * w).ravel())


def thermalFrequencyGrid(OmegaEdges, Order=16):
    """Composite Gauss nodes/weights for dω (rad/s), no 1/(2π) factor."""
    if np.min(OmegaEdges) < 0:
        raise ValueError("frequency edges must be nonnegative")
    return _gauss(OmegaEdges, Order)


@dataclass(frozen=True)
class ThermalQuadrature:
    """Physical k nodes (um^-1), dkx*dky weights (um^-2), no (2π)^-2."""

    points: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        points = np.array(self.points, dtype=float, copy=True)
        weights = np.array(self.weights, dtype=float, copy=True)
        if points.ndim != 2 or points.shape[1] != 2 or weights.shape != (len(points),) or not len(points):
            raise ValueError("quadrature needs (N,2) points and (N,) weights")
        if not np.all(np.isfinite(points)) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("quadrature points must be finite and weights nonnegative")
        points.setflags(write=False)
        weights.setflags(write=False)
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "weights", weights)

    @classmethod
    def radial(cls, Wavelength, KMax, RadialOrder=32, AzimuthPoints=32, Breaks=()):
        """Full polar integral, split at the light line and optional resonances.

        AzimuthPoints=1 is valid ONLY for a rotationally invariant thermal
        exchange problem. KMax and Breaks use um^-1. Tail convergence is the
        caller's responsibility; compare larger cutoffs with sRCWA.converge.
        """
        if not np.isfinite(Wavelength) or Wavelength <= 0 or not np.isfinite(KMax) or KMax <= 0:
            raise ValueError("Wavelength and KMax must be positive and finite")
        if not isinstance(AzimuthPoints, (int, np.integer)) or AzimuthPoints < 1:
            raise ValueError("AzimuthPoints must be a positive integer")
        edges = np.unique([0., KMax, *[x for x in (2*np.pi/Wavelength, *Breaks) if 0 < x < KMax]])
        radius, weights = _gauss(edges, RadialOrder)
        angle = (np.arange(AzimuthPoints) + .5) * 2*np.pi/AzimuthPoints
        points = np.stack((radius[:, None]*np.cos(angle), radius[:, None]*np.sin(angle)), axis=-1)
        weights = np.broadcast_to((weights*radius)[:, None] * 2*np.pi/AzimuthPoints, points.shape[:2])
        return cls(points.reshape(-1, 2), weights.ravel())

    @classmethod
    def cartesian(cls, KxEdges, KyEdges, Order=16):
        """Product integration: use a BZ along each periodic direction only.

        For a 1D grating, the other direction remains an unbounded integral
        requiring an explicitly converged finite cutoff. For 2D use both BZs.
        """
        x, wx = _gauss(KxEdges, Order)
        y, wy = _gauss(KyEdges, Order)
        xx, yy = np.meshgrid(x, y, indexing="ij")
        return cls(np.column_stack((xx.ravel(), yy.ravel())), (wx[:, None]*wy).ravel())


@dataclass
class ThermalSpectrum:
    """K[frequency,source,receiver] in m^-2; fixed optical material states."""

    wavelengths_um: np.ndarray
    kernel_per_m2: np.ndarray
    reservoirs: tuple[str, ...]
    balance_residual_per_m2: np.ndarray

    def __post_init__(self):
        self.wavelengths_um = np.array(self.wavelengths_um, dtype=float, copy=True)
        self.kernel_per_m2 = np.array(self.kernel_per_m2, dtype=float, copy=True)
        self.reservoirs = tuple(self.reservoirs)
        count = len(self.reservoirs)
        if (self.wavelengths_um.ndim != 1 or not len(self.wavelengths_um)
                or np.any(self.wavelengths_um <= 0) or not np.all(np.isfinite(self.wavelengths_um))
                or self.kernel_per_m2.shape != (len(self.wavelengths_um), count, count)
                or not np.all(np.isfinite(self.kernel_per_m2))):
            raise ValueError("invalid thermal spectrum dimensions or nonfinite values")

    @property
    def omega_rad_s(self):
        return 2*np.pi*_c/(np.asarray(self.wavelengths_um)*1e-6)

    def spectralFlux(self, Temperatures):
        """Directed/net spectra per rad/s and per um, with SI photon spectra."""
        temperatures = np.asarray(Temperatures, dtype=float)
        if temperatures.shape != (len(self.reservoirs),):
            raise ValueError("one temperature is required for every body and environment reservoir")
        energy = np.array([[planckEnergy(w, t) for t in temperatures] for w in self.omega_rad_s])
        directed = energy[:, :, None] * self.kernel_per_m2 / (2*np.pi)
        # Native integration of single frequency nodes also handles small ΔT
        # without subtracting nearly equal large unidirectional powers.
        net = np.array([
            _backend.integrateThermalExchange([w], [1.], k[None], temperatures)["net_W_m2"]
            for w, k in zip(self.omega_rad_s, self.kernel_per_m2)
        ])
        jacobian = self.omega_rad_s / np.asarray(self.wavelengths_um)
        return {
            "directed_per_rad_s": directed,
            "net_per_rad_s": net,
            "net_per_um": net * jacobian[:, None],
            "net_photons_per_rad_s": net / (_hbar*self.omega_rad_s[:, None]),
        }

    def integrate(self, Temperatures, OmegaWeights=None):
        """Integrate over the sampled band; no unmeasured tails are invented.

        Explicit OmegaWeights integrate dω without 1/(2π). Otherwise use
        trapezoidal weights on the sorted frequency samples. The returned
        conductance is the frozen-optics derivative, not dε/dT feedback.
        """
        omega = self.omega_rad_s
        if OmegaWeights is None:
            if len(omega) < 2:
                raise ValueError("a single frequency requires an explicit integration weight")
            order = np.argsort(omega)
            delta = np.diff(omega[order])
            if np.any(delta <= 0):
                raise ValueError("frequency samples must be distinct")
            weights = np.zeros(len(omega))
            weights[order[:-1]] += delta/2
            weights[order[1:]] += delta/2
        else:
            weights = np.asarray(OmegaWeights, dtype=float)
        result = _backend.integrateThermalExchange(omega, weights, self.kernel_per_m2, Temperatures)
        result["reservoirs"] = self.reservoirs
        result["frequency_range_rad_s"] = (float(omega.min()), float(omega.max()))
        result["optical_state_frozen"] = True
        return result

    def equilibrium(self, Temperatures, Fixed, OmegaWeights=None, ExternalPower=None,
                    Tolerance=1e-6, MaxIterations=50):
        """Solve reservoir temperatures with this fixed optical spectrum."""
        model = ThermalModel(self, OmegaWeights=OmegaWeights, ExternalPower=ExternalPower)
        return model.equilibrium(Temperatures, Fixed, Tolerance=Tolerance, MaxIterations=MaxIterations)


class _ThermalPoint:
    def __init__(self, native, wavelength):
        self._native = native
        self.wavelength_um = wavelength

    def transmission(self, GapProfiles):
        return self._native.transmission(GapProfiles)

    def gapCorrelation(self, Gaps, Gap, Points, Temperatures):
        return self._native.gapCorrelation(Gaps, Gap, Points, Temperatures)

    def gapCrossCorrelation(self, Gaps, Gap, Points, OtherGap, OtherPoints, Temperatures):
        """Pairwise <F(r) F(r')†>, including correlations between different gaps."""
        return self._native.gapCrossCorrelation(Gaps, Gap, Points, OtherGap, OtherPoints, Temperatures)

    def bodyExcess(self, Gaps, Body, Points, Temperatures):
        """Interior excess over equilibrium at T_body; coordinates are relative to that body's stack top."""
        result = self._native.bodyExcess(Gaps, Body, Points, Temperatures)
        result["poynting_integrand"] = _poynting(result["correlation"])
        return result

    def gapStatistics(self, Gaps, Gap, Points, Temperatures):
        """Vacuum-gap statistics per dω/(2π) d²k/(2π)², physical SI E/H.

        LDOS integrand is returned only at a positive common temperature;
        integrate over physical k (m^-1) and divide by (2π)^3 to obtain
        density of states per volume and per rad/s. No zero-point term.
        """
        c = self.gapCorrelation(Gaps, Gap, Points, Temperatures)
        poynting = _poynting(c)
        epsilon0, mu0 = 8.8541878128e-12, 1.25663706212e-6
        electric = epsilon0/4*np.trace(c[:, :3, :3], axis1=1, axis2=2).real
        magnetic = mu0/4*np.trace(c[:, 3:, 3:], axis1=1, axis2=2).real
        out = {"correlation": c, "poynting_integrand": poynting,
               "electric_energy_integrand": electric, "magnetic_energy_integrand": magnetic}
        temperatures = np.asarray(Temperatures)
        if np.all(temperatures == temperatures[0]) and temperatures[0] > 0:
            theta = planckEnergy(2*np.pi*_c/(self.wavelength_um*1e-6), temperatures[0])
            if theta > 0:
                out["ldos_integrand"] = (electric+magnetic)/theta
        return out


class ThermalSystem:
    """Static local passive layered/periodic bodies ordered in global +z.

    Interior ports must be vacuum and all bodies must share one ordered
    Fourier basis. A non-vacuum outer halfspace is part of its end body's
    reservoir; each vacuum outer port adds an independent environment.
    """

    def __init__(self, Bodies, Gaps):
        bodies = [body.thermalBody() if hasattr(body, "thermalBody") else body for body in Bodies]
        self._native = _backend.NativeThermalSystem(bodies, Gaps)

    def prepare(self, Wavelength, KParallel):
        return _ThermalPoint(self._native.prepare(Wavelength, KParallel), Wavelength)

    def transmission(self, Wavelengths, KParallel, GapProfiles=(), Workers=1):
        return self._native.transmission(Wavelengths, KParallel, GapProfiles, Workers)

    def spectrum(self, Wavelengths, Quadrature: ThermalQuadrature | Callable,
                 Workers=1) -> ThermalSpectrum:
        """Integrate k using explicit weights or a wavelength-dependent rule."""
        wavelengths = np.asarray(Wavelengths, dtype=float)
        if isinstance(Quadrature, ThermalQuadrature):
            scan = self.transmission(wavelengths, Quadrature.points, Workers=Workers)
            kernels = scan.integrateWavevectors(Quadrature.weights)[0]
            labels = tuple(scan.reservoirs)
        else:
            kernels = []
            labels = None
            for wavelength in wavelengths:
                rule = Quadrature(float(wavelength))
                if not isinstance(rule, ThermalQuadrature):
                    raise TypeError("Quadrature must return ThermalQuadrature")
                scan = self.transmission([wavelength], rule.points, Workers=Workers)
                kernels.append(scan.integrateWavevectors(rule.weights)[0, 0])
                if labels is not None and labels != tuple(scan.reservoirs):
                    raise ValueError("reservoir topology changed across frequencies")
                labels = tuple(scan.reservoirs)
            kernels = np.asarray(kernels)
        if not len(wavelengths):
            raise ValueError("Wavelengths must not be empty")
        balance = np.max(np.abs(kernels.sum(axis=1)-kernels.sum(axis=2)), axis=1)
        return ThermalSpectrum(wavelengths.copy(), kernels, labels, balance)

    def heatFlux(self, Wavelengths, Quadrature, Temperatures, OmegaWeights=None, Workers=1):
        return self.spectrum(Wavelengths, Quadrature, Workers).integrate(Temperatures, OmegaWeights)

    def adaptiveHeatFlux(self, Temperatures, OmegaEdges, KMax, *, KBreaks=(),
                         AzimuthPoints=32, AbsoluteTolerance=1e-3, RelativeTolerance=1e-3,
                         MaxIntervals=128, Workers=1):
        """Adaptive frequency/radial integration for planar bodies over an explicit finite domain.

        Error estimates cover quadrature within this domain. Independently
        increase KMax, frequency bounds and AzimuthPoints to check truncation.
        """
        if not self._native.planar:
            raise ValueError("adaptiveHeatFlux requires uniform planar bodies with one harmonic")
        edges = np.asarray(OmegaEdges, dtype=float)
        temperatures = np.asarray(Temperatures, dtype=float)
        if (edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges))
                or np.any(edges < 0) or np.any(np.diff(edges) <= 0)):
            raise ValueError("OmegaEdges must be finite, nonnegative and strictly increasing")
        if (temperatures.ndim != 1 or not len(temperatures) or np.any(temperatures < 0)
                or not np.all(np.isfinite(temperatures))):
            raise ValueError("Temperatures must be a nonempty finite nonnegative vector")
        if not np.isfinite(KMax) or KMax <= 0:
            raise ValueError("KMax must be finite and positive")
        breaks = np.asarray(KBreaks, dtype=float)
        if breaks.ndim != 1 or not np.all(np.isfinite(breaks)) or np.any((breaks <= 0) | (breaks >= KMax)):
            raise ValueError("KBreaks must lie strictly between zero and KMax")
        if not isinstance(AzimuthPoints, (int, np.integer)) or AzimuthPoints < 1:
            raise ValueError("AzimuthPoints must be a positive integer")
        if (not np.isfinite(AbsoluteTolerance) or AbsoluteTolerance <= 0
                or not np.isfinite(RelativeTolerance) or RelativeTolerance < 0):
            raise ValueError("invalid heat flux tolerances")
        angles = (np.arange(AzimuthPoints)+.5)*2*np.pi/AzimuthPoints
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        count = len(temperatures)
        size = count*count+count
        labels = None
        radial_ok = True
        evaluations = 0

        def frequency(omega):
            nonlocal labels, radial_ok, evaluations
            wavelength = 2*np.pi*_c*1e6/omega
            light_line = 2*np.pi/wavelength
            intervals = np.unique([0., KMax, *breaks, *([light_line] if light_line < KMax else [])])

            def radial(radius):
                nonlocal labels, evaluations
                scan = self.transmission([wavelength], radius*directions, Workers=Workers)
                current = tuple(scan.reservoirs)
                if len(current) != count or (labels is not None and current != labels):
                    raise ValueError("thermal reservoir topology must remain fixed")
                labels = current
                evaluations += AzimuthPoints
                kernel = scan.total[0, 0].sum(axis=0)*radius*1e12/(2*np.pi*AzimuthPoints)
                heat = _backend.integrateThermalExchange([omega], [1.], kernel[None], temperatures)
                return np.r_[heat["directed_W_m2"].ravel(), heat["net_W_m2"]]

            integral = _backend.integrateThermalAdaptive(
                radial, intervals, AbsoluteTolerance/(edges[-1]-edges[0])/4,
                RelativeTolerance/4, MaxIntervals)
            radial_ok = radial_ok and integral["converged"]
            return np.r_[integral["value"], integral["error"]]

        integral = _backend.integrateThermalAdaptive(
            frequency, edges, AbsoluteTolerance/2, RelativeTolerance/2, MaxIntervals)
        values = integral["value"][:size]
        errors = integral["error"][:size]+integral["value"][size:]+integral["error"][size:]
        return {
            "directed_W_m2": values[:count*count].reshape(count, count),
            "net_W_m2": values[count*count:],
            "directed_error_W_m2": errors[:count*count].reshape(count, count),
            "net_error_W_m2": errors[count*count:],
            "converged": bool(radial_ok and integral["converged"] and np.all(
                errors <= AbsoluteTolerance+RelativeTolerance*np.abs(values))),
            "reservoirs": labels, "evaluations": evaluations,
            "frequency_range_rad_s": (float(edges[0]), float(edges[-1])),
            "k_max_um_inv": float(KMax), "azimuth_points": int(AzimuthPoints),
        }


class ThermalModel:
    """Radiation, conductance links and heat capacity on one reservoir network.

    Spectrum is a ThermalSpectrum or a callable Spectrum(temperatures_K) which
    rebuilds the optical model. Other callbacks take (time_s, temperatures_K).
    """

    def __init__(self, Spectrum, *, OmegaWeights=None, Conductance=None,
                 HeatCapacity=None, ExternalPower=None):
        if not isinstance(Spectrum, ThermalSpectrum) and not callable(Spectrum):
            raise TypeError("Spectrum must be a ThermalSpectrum or a temperature-dependent builder")
        self._spectrum = Spectrum
        self._weights = None if OmegaWeights is None else np.array(OmegaWeights, dtype=float, copy=True)
        self._conductance = Conductance
        self._capacity = HeatCapacity
        self._external = ExternalPower
        self._reservoirs = None

    @staticmethod
    def _value(value, time, temperatures, shape, default):
        data = value(time, temperatures.copy()) if callable(value) else value
        if data is None:
            return np.full(shape, default, dtype=float)
        data = np.asarray(data, dtype=float)
        if data.shape != shape or not np.all(np.isfinite(data)):
            raise ValueError(f"thermal property must be finite with shape {shape}")
        return data

    def power(self, Temperatures, Time=0.):
        temperatures = np.array(Temperatures, dtype=float, copy=True)
        if (temperatures.ndim != 1 or not len(temperatures) or np.any(temperatures < 0)
                or not np.all(np.isfinite(temperatures)) or not np.isfinite(Time)):
            raise ValueError("temperatures must be finite and nonnegative; time must be finite")
        spectrum = self._spectrum(temperatures.copy()) if callable(self._spectrum) else self._spectrum
        if not isinstance(spectrum, ThermalSpectrum):
            raise TypeError("Spectrum builder must return ThermalSpectrum")
        if self._reservoirs is not None and spectrum.reservoirs != self._reservoirs:
            raise ValueError("reservoir names and ordering must remain fixed during thermal solves")
        self._reservoirs = spectrum.reservoirs
        radiation = spectrum.integrate(temperatures, self._weights)
        count = len(temperatures)
        links = self._value(self._conductance, Time, temperatures, (count, count), 0.)
        if (np.any(links < 0) or np.any(np.diag(links) != 0)
                or not np.allclose(links, links.T, rtol=1e-12, atol=0)):
            raise ValueError("Conductance must be symmetric, nonnegative and have a zero diagonal")
        conduction = np.sum(links*(temperatures[None, :]-temperatures[:, None]), axis=1)
        external = self._value(self._external, Time, temperatures, (count,), 0.)
        return {
            "net_W_m2": radiation["net_W_m2"]+conduction+external,
            "radiative_W_m2": radiation["net_W_m2"],
            "conductive_W_m2": conduction, "external_W_m2": external,
            "reservoirs": spectrum.reservoirs,
        }

    def equilibrium(self, Temperatures, Fixed=(), *, Time=0., Tolerance=1e-6, MaxIterations=40):
        """Solve net power=0 on free reservoirs, including optical temperature derivatives."""
        fixed = list(Fixed)
        result = _backend.solveThermalBalance(
            lambda time, temperatures: self.power(temperatures, time)["net_W_m2"],
            Temperatures, fixed, Time, Tolerance, MaxIterations)
        heat = self.power(result["temperatures_K"], Time)
        result.update(heat)
        thermostat = np.zeros(len(result["temperatures_K"]))
        thermostat[fixed] = -result["net_W_m2"][fixed]
        result["thermostat_W_m2"] = thermostat
        return result

    def evolve(self, Temperatures, Times, Fixed=(), *, AbsoluteTolerance=1e-3,
               RelativeTolerance=1e-5, MaxStep=0., MaxSteps=10000):
        """Adaptive implicit Euler with step doubling; heat capacity uses J/(m² K)."""
        if self._capacity is None:
            raise ValueError("HeatCapacity is required for transient temperatures")
        fixed = list(Fixed)

        def rate(time, temperatures):
            temperatures = np.asarray(temperatures, dtype=float)
            capacity = self._value(self._capacity, time, temperatures, temperatures.shape, 0.)
            if np.any(capacity <= 0):
                raise ValueError("HeatCapacity must be strictly positive for every reservoir")
            return self.power(temperatures, time)["net_W_m2"]/capacity

        result = _backend.evolveThermalTemperatures(
            rate, Temperatures, fixed, Times, AbsoluteTolerance, RelativeTolerance, MaxStep, MaxSteps)
        samples = [self.power(t, time) for time, t in zip(result["times_s"], result["temperatures_K"])]
        for key in ("net_W_m2", "radiative_W_m2", "conductive_W_m2", "external_W_m2"):
            result[key] = np.array([sample[key] for sample in samples])
        result["reservoirs"] = self._reservoirs
        thermostat = np.zeros_like(result["net_W_m2"])
        thermostat[:, fixed] = -result["net_W_m2"][:, fixed]
        result["thermostat_W_m2"] = thermostat
        return result
