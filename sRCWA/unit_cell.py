"""Declarative 2-D/3-D periodic dielectric geometry for the native PWEM solver.

Coordinates, radii and rectangle sizes use the same physical length unit as
the lattice. Later regions overwrite earlier ones only inside their shape.
"""

from dataclasses import dataclass
from pathlib import Path
import operator
from itertools import product

import numpy as np


def _real(value, name):
    if np.ndim(value) != 0 or np.iscomplexobj(value):
        raise ValueError(f"{name} must be a real scalar")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _positive(value, name):
    value = _real(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _material(value, name="epsilon"):
    """Copy a positive scalar or a real symmetric positive definite tensor."""
    if np.ndim(value) == 0:
        return _positive(value, name)
    value = np.asarray(value)
    if (value.shape != (3, 3) or np.iscomplexobj(value)
            or not np.isfinite(value).all()):
        raise ValueError(f"{name} must be a positive scalar or real SPD 3x3 tensor")
    value = np.array(value, dtype=float, copy=True)
    scale = np.max(np.abs(value))
    if not np.allclose(value, value.T, rtol=0, atol=128*np.finfo(float).eps*scale):
        raise ValueError(f"{name} tensor must be symmetric")
    value = value/2 + value.T/2
    try:
        np.linalg.cholesky(value)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"{name} tensor must be positive definite") from error
    return value


def _tensor(value):
    return float(value)*np.eye(3) if np.ndim(value) == 0 else value


def _scalar_profile(value):
    return value if callable(value) else _positive(value, "epsilon")


def _paint_profile(result, mask, epsilon, x, y):
    if not callable(epsilon):
        result[mask] = epsilon
        return
    if not np.any(mask):
        return
    x, y = np.broadcast_arrays(x, y)
    values = np.asarray(epsilon(x[mask], y[mask]))
    if np.iscomplexobj(values) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("epsilon(x,y) must return finite positive real values")
    try:
        result[mask] = np.broadcast_to(values, (np.count_nonzero(mask),))
    except ValueError as error:
        raise ValueError("epsilon(x,y) must return a scalar or an array matching x.shape") from error


def _pair(value, name):
    value = np.asarray(value)
    if value.shape != (2,) or np.iscomplexobj(value) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite real (x, y) pair")
    return tuple(float(v) for v in value)


@dataclass(frozen=True)
class _Region:
    kind: str
    epsilon: object
    center: tuple
    size: tuple
    angle: float = 0.0
    direction: tuple = (0.0, 0.0, 1.0)


class _UnitCell:
    def __init__(self, lattice_vectors, resolution, background, dimension):
        lattice = np.asarray(lattice_vectors)
        if (lattice.shape != (dimension, dimension) or np.iscomplexobj(lattice)
                or not np.isfinite(lattice).all()):
            raise ValueError(f"lattice_vectors must be a finite real {dimension}x{dimension} matrix")
        lattice = np.array(lattice, dtype=float, copy=True)
        lengths = np.hypot.reduce(lattice, axis=1)
        if not np.isfinite(lengths).all() or np.any(lengths <= 0):
            raise ValueError("lattice vectors must have positive finite lengths")
        if abs(np.linalg.det(lattice / lengths[:, None])) <= 128 * np.finfo(float).eps:
            raise ValueError("lattice vectors must be linearly independent")
        self._lattice = lattice
        self._inverse = np.linalg.inv(lattice)
        if not np.isfinite(self._inverse).all():
            raise ValueError("inverse lattice must be finite")
        sizes = (resolution,) * dimension if np.isscalar(resolution) else tuple(resolution)
        if len(sizes) != dimension:
            raise ValueError(f"resolution must be an integer or {dimension} integers")
        self._resolution = tuple(operator.index(v) for v in sizes)
        if min(self._resolution) < 1:
            raise ValueError("resolution must be positive")
        self._background = background
        self._regions = []

    @property
    def lattice_vectors(self):
        """Independent copy of the Cartesian lattice vectors, stored as rows."""
        return self._lattice.copy()

    @property
    def resolution(self):
        return self._resolution

    def pwem(self, *, orders=3, normalization_length=None):
        """Sample once and prepare the native PWEM solver.

        Later cell edits do not change this snapshot. Reuse it for polarizations/paths.
        """
        from .pwem import PWEM
        return PWEM(self.sample(), lattice_vectors=self._lattice,
                    orders=orders, normalization_length=normalization_length)


class UnitCell2D(_UnitCell):
    """A centered periodic cell with real positive scalar relative epsilon.

    Parameters
    ----------
    lattice_vectors : (2, 2) array_like
        Rows a1, a2 are real-space lattice vectors in Cartesian coordinates.
    background : float
        Background relative permittivity, including unpainted hole interiors.
    resolution : int or (int, int)
        Number of samples along a1 and a2, independent of Fourier orders.
    sampling : {"center", "node"}
        Fractional samples are (i+0.5)/N-0.5 or i/N-0.5. Use "node" to
        reproduce the legacy Zao circle benchmark's sampling exactly.

    Build with square(), rectangular() or triangular() for common lattices.
    add_* methods return this cell. sample() returns float64 epsilon[N1,N2];
    pwem() returns PWEM; plot() returns a matplotlib Axes. No eigensolver
    is implemented here: pwem() prepares the existing native C++ solver.
    """

    def __init__(self, lattice_vectors, *, background=1.0, resolution=256,
                 sampling="center"):
        super().__init__(lattice_vectors, resolution, _positive(background, "background epsilon"), 2)
        if sampling not in ("center", "node"):
            raise ValueError("sampling must be center or node")
        self._sampling = sampling

    @classmethod
    def square(cls, period, **kwargs):
        """Square lattice a1=(a,0), a2=(0,a); returns UnitCell2D."""
        a = _positive(period, "period")
        return cls(((a, 0), (0, a)), **kwargs)

    @classmethod
    def rectangular(cls, periods, **kwargs):
        """Orthogonal lattice with physical periods (Px,Py)."""
        px, py = _pair(periods, "periods")
        return cls(((_positive(px, "Px"), 0), (0, _positive(py, "Py"))), **kwargs)

    @classmethod
    def triangular(cls, period, **kwargs):
        """Triangular lattice a1=(a,0), a2=(a/2,sqrt(3)*a/2)."""
        a = _positive(period, "period")
        return cls(((a, 0), (a / 2, np.sqrt(3) * a / 2)), **kwargs)

    def add_circle(self, *, radius, epsilon, center=(0.0, 0.0)):
        """Paint a periodic disk; radius and Cartesian center use physical units.

        Returns this UnitCell2D. Set epsilon=1 to cut air holes in a dielectric.
        epsilon may also be a callable epsilon(x,y); x,y are 1-D arrays of
        physical Cartesian offsets from each periodic image's center.
        """
        return self.add_ring(inner_radius=0, outer_radius=radius,
                             epsilon=epsilon, center=center)

    def add_ring(self, *, inner_radius, outer_radius, epsilon, center=(0.0, 0.0)):
        """Paint inner_radius <= distance < outer_radius; return this cell.

        The interior hole keeps the material already there. Periodic copies
        are combined as a union, including rings that cross cell boundaries.
        epsilon accepts a positive constant or epsilon(x,y) in local physical
        coordinates. It is evaluated only inside the region at sample time.
        """
        inner = _real(inner_radius, "inner_radius")
        outer = _positive(outer_radius, "outer_radius")
        if not 0 <= inner < outer:
            raise ValueError("radii must satisfy 0 <= inner_radius < outer_radius")
        self._regions.append(_Region("ring", _scalar_profile(epsilon),
                                     _pair(center, "center"), (inner, outer)))
        return self

    def add_rectangle(self, *, size, epsilon, center=(0.0, 0.0), angle=0.0):
        """Paint a rectangle; size=(full width,full height), angle in degrees CCW.

        Center and size use physical units. Rotation is about the rectangle
        center. The negative edges are included, positive edges excluded.
        epsilon may be epsilon(x,y), evaluated in the rectangle's rotated
        local Cartesian frame. Return a scalar or an array matching x.shape.
        Returns this UnitCell2D.
        """
        width, height = _pair(size, "size")
        width, height = _positive(width, "width"), _positive(height, "height")
        angle = _real(angle, "angle")
        self._regions.append(_Region("rectangle", _scalar_profile(epsilon),
                                     _pair(center, "center"), (width, height), angle % 360))
        return self

    def add_triangle(self, *, side, epsilon, corner_radius=0.0, center=(0.0, 0.0), angle=0.0):
        """Paint an equilateral triangle with optional inward circular fillets.

        side is the edge length BEFORE rounding; corner_radius is between
        zero and the inradius side/(2*sqrt(3)), inclusive. At angle=0 one
        vertex points along +y; angle rotates CCW in degrees about center.
        epsilon is a positive constant or a profile in rotated local (x,y).
        Periodic images are handled automatically. Returns this cell.
        """
        side = _positive(side, "side")
        radius = _real(corner_radius, "corner_radius")
        if not 0 <= radius <= side/(2*np.sqrt(3)):
            raise ValueError("corner_radius must lie between zero and the triangle inradius")
        self._regions.append(_Region("triangle", _scalar_profile(epsilon),
                                     _pair(center, "center"), (side, radius),
                                     _real(angle, "angle") % 360))
        return self

    def sample(self):
        """Return a fresh C-contiguous float64 epsilon array of shape (N1,N2).

        Axis 0 follows a1, axis 1 follows a2. Samples cover one centered
        half-open primitive cell. Later additions overwrite earlier regions.
        Sampling does not prepare or invoke the eigensolver.
        """
        offset = 0.5 if self._sampling == "center" else 0.0
        axes = [(np.arange(n) + offset) / n - 0.5 for n in self._resolution]
        u, v = axes[0][:, None], axes[1][None, :]
        result = np.full(self._resolution, self._background, dtype=float)
        lower = np.array([a[0] for a in axes])
        upper = np.array([a[-1] for a in axes])
        for region in self._regions:
            center = np.asarray(region.center) @ self._inverse
            center -= np.floor(center + 0.5)
            cosine, sine = np.cos(np.deg2rad(region.angle)), np.sin(np.deg2rad(region.angle))
            if region.kind == "ring":
                extent = np.full(2, region.size[1])
            elif region.kind == "triangle":
                side, radius = region.size
                extent = np.full(2, side/np.sqrt(3))
                angles = np.deg2rad([90, 210, 330])
                vertices = (side/np.sqrt(3)-2*radius)*np.c_[np.cos(angles), np.sin(angles)]
            else:
                width, height = np.array(region.size) / 2
                extent = np.array([width * abs(cosine) + height * abs(sine),
                                   width * abs(sine) + height * abs(cosine)])
            # Transform a conservative Cartesian bounding box to fractional
            # coordinates. Enumerate every intersecting image, not just 3x3:
            # large shapes and highly skewed cells may require farther copies.
            reach = extent @ np.abs(self._inverse)
            first = np.ceil(lower - center - reach).astype(int)
            last = np.floor(upper - center + reach).astype(int)
            for i in range(first[0], last[0] + 1):
                for j in range(first[1], last[1] + 1):
                    du, dv = u - center[0] - i, v - center[1] - j
                    x = du * self._lattice[0, 0] + dv * self._lattice[1, 0]
                    y = du * self._lattice[0, 1] + dv * self._lattice[1, 1]
                    if region.kind == "ring":
                        squared = x*x + y*y
                        mask = (squared >= region.size[0]**2) & (squared < region.size[1]**2)
                        local_x, local_y = x, y
                    else:
                        local_x, local_y = cosine*x + sine*y, -sine*x + cosine*y
                        if region.kind == "triangle":
                            # Fillet = eroded triangle + a disk of radius r.
                            # At the maximal fillet radius only the disk remains.
                            if radius == side/(2*np.sqrt(3)):
                                mask = local_x**2 + local_y**2 <= radius**2
                            else:
                                inside = np.ones(self._resolution, dtype=bool)
                                distance = np.full(self._resolution, np.inf)
                                for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
                                    edge = end-start
                                    dx, dy = local_x-start[0], local_y-start[1]
                                    inside &= edge[0]*dy-edge[1]*dx >= 0
                                    t = np.clip((dx*edge[0]+dy*edge[1])/np.dot(edge, edge), 0, 1)
                                    distance = np.minimum(distance, np.hypot(dx-t*edge[0], dy-t*edge[1]))
                                mask = inside | (distance <= radius)
                        else:
                            mask = ((local_x >= -width) & (local_x < width)
                                    & (local_y >= -height) & (local_y < height))
                    _paint_profile(result, mask, region.epsilon, local_x, local_y)
        return result

    def plot(self, ax=None, *, colorbar=True, output=None, figsize=(5.5, 5.0),
             dpi=240, title="Unit-cell permittivity", **kwargs):
        """Preview sampled epsilon in Cartesian coordinates; return Axes.

        output optionally saves the figure (creating parent directories).
        The figure stays open for editing/showing; use plt.close(ax.figure)
        after saving in a batch job. kwargs are passed to pcolormesh.
        """
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=figsize, constrained_layout=True)
        offset = 0.5 if self._sampling == "center" else 0.0
        edges = [(np.arange(n + 1) + offset - 0.5) / n - 0.5 for n in self._resolution]
        u, v = edges[0][:, None], edges[1][None, :]
        x = u * self._lattice[0, 0] + v * self._lattice[1, 0]
        y = u * self._lattice[0, 1] + v * self._lattice[1, 1]
        mesh = ax.pcolormesh(x, y, self.sample(), shading="flat", **kwargs)
        if colorbar:
            ax.figure.colorbar(mesh, ax=ax, label=r"Relative permittivity $\epsilon_r$")
        ax.set(xlabel="x (lattice length unit)", ylabel="y (lattice length unit)",
               title=title)
        ax.set_aspect("equal")
        if output is not None:
            output = Path(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            ax.figure.savefig(output, dpi=dpi)
        return ax


class UnitCell3D(_UnitCell):
    """General periodic 3-D cell built from boxes, spheres and cylinders.

    Lattice vectors are rows of a nonsingular (3,3) matrix. Region coordinates
    and sizes use its physical length unit. Later regions overwrite earlier
    ones, and every region is periodically repeated through all cell faces.
    No structure-specific lattice, geometry or solver is built into this class.
    Materials accept positive scalars or real SPD 3x3 epsilon tensors in fixed
    Cartesian axes. Rotate a material explicitly using R @ epsilon @ R.T.
    """

    def __init__(self, lattice_vectors, *, background=1.0, resolution=64):
        super().__init__(lattice_vectors, resolution, _material(background, "background epsilon"), 3)

    @classmethod
    def orthorhombic(cls, periods, **kwargs):
        """Return an orthogonal cell with Cartesian periods (Px,Py,Pz)."""
        periods = cls._triple(periods, "periods")
        return cls(np.diag([_positive(p, "period") for p in periods]), **kwargs)

    @classmethod
    def cubic(cls, period, **kwargs):
        """Return a cubic cell of physical side length period."""
        a = _positive(period, "period")
        return cls.orthorhombic((a, a, a), **kwargs)

    @staticmethod
    def _triple(values, name):
        values = np.asarray(values)
        if values.shape != (3,) or np.iscomplexobj(values) or not np.isfinite(values).all():
            raise ValueError(f"{name} must be a finite real (x,y,z) triple")
        return tuple(float(v) for v in values)

    def add_box(self, *, size, epsilon, center=(0.0, 0.0, 0.0)):
        """Add an axis-aligned periodic box; size is full (Lx,Ly,Lz).

        Bounds include the negative faces and exclude the positive faces.
        Return this cell. A box spanning a lattice translation forms a rod.
        """
        size = tuple(_positive(v, "box size") for v in self._triple(size, "size"))
        self._regions.append(_Region("box", _material(epsilon),
                                     self._triple(center, "center"), size))
        return self

    def add_sphere(self, *, radius, epsilon, center=(0.0, 0.0, 0.0)):
        """Add a periodically repeated sphere; return this cell."""
        self._regions.append(_Region("sphere", _material(epsilon),
                                     self._triple(center, "center"), (_positive(radius, "radius"),)))
        return self

    def add_cylinder(self, *, radius, length, epsilon, center=(0.0, 0.0, 0.0),
                     direction=(0.0, 0.0, 1.0)):
        """Add a finite circular cylinder, repeated by lattice translations.

        radius and full length use physical units; direction is a nonzero
        Cartesian axis vector, normalized internally. End caps are half-open.
        If length*unit_direction equals a lattice translation, copies join
        into a continuous rod. Geometry rotation does not rotate epsilon.
        Returns this cell.
        """
        direction = np.array(self._triple(direction, "direction"))
        magnitude = _positive(np.linalg.norm(direction), "direction norm")
        direction /= magnitude
        self._regions.append(_Region(
            "cylinder", _material(epsilon), self._triple(center, "center"),
            (_positive(radius, "radius"), _positive(length, "length")),
            direction=tuple(direction)))
        return self

    def sample(self):
        """Return fresh C-contiguous float64 epsilon on the fractional grid.

        Shape is [N1,N2,N3] for all scalar materials, [N1,N2,N3,3,3] if any
        material is a tensor. Scalars then become epsilon*I (zero off-diagonal).
        Axes follow a1,a2,a3; cell-center samples are (i+0.5)/N-0.5.
        Periodic image ranges follow each region's bounds in this lattice,
        including skew cells and regions larger than a single cell.
        """
        axes = [(np.arange(n) + .5) / n - .5 for n in self._resolution]
        coordinates = np.meshgrid(*axes, indexing="ij", sparse=True)
        lower = np.array([a[0] for a in axes])
        upper = np.array([a[-1] for a in axes])
        tensor = (np.ndim(self._background) == 2
                  or any(np.ndim(r.epsilon) == 2 for r in self._regions))
        shape = self._resolution + ((3, 3) if tensor else ())
        result = np.empty(shape, dtype=float)
        result[...] = _tensor(self._background) if tensor else self._background
        for region in self._regions:
            center = np.asarray(region.center) @ self._inverse
            center -= np.floor(center + .5)
            extent = np.array(region.size) / 2 if region.kind == "box" else np.full(3, region.size[0])
            if region.kind == "cylinder":
                direction = np.array(region.direction)
                radius, length = region.size
                extent = length/2*np.abs(direction) + radius*np.sqrt(np.maximum(0, 1-direction**2))
            reach = extent @ np.abs(self._inverse)
            first = np.ceil(lower - center - reach).astype(int)
            last = np.floor(upper - center + reach).astype(int)
            for shift in product(*(range(a, b + 1) for a, b in zip(first, last))):
                delta = [u - c - s for u, c, s in zip(coordinates, center, shift)]
                physical = [sum(delta[i] * self._lattice[i, j] for i in range(3)
                                if self._lattice[i, j] != 0) for j in range(3)]
                if region.kind == "sphere":
                    mask = sum(v*v for v in physical) < region.size[0]**2
                elif region.kind == "cylinder":
                    axial = sum(v*d for v, d in zip(physical, direction))
                    radial_squared = sum((v-axial*d)**2 for v, d in zip(physical, direction))
                    tolerance = 32*np.finfo(float).eps*(length+np.sum(np.abs(self._lattice)))
                    mask = ((radial_squared < radius**2) & (axial >= -length/2-tolerance)
                            & (axial < length/2-tolerance))
                else:
                    mask = np.ones(self._resolution, dtype=bool)
                    for axis, (v, half) in enumerate(zip(physical, extent)):
                        # A sample exactly on a face must get the same half-open
                        # assignment through every equivalent periodic image.
                        tolerance = 32 * np.finfo(float).eps * (
                            half + np.sum(np.abs(self._lattice[:, axis])))
                        mask &= (v >= -half - tolerance) & (v < half - tolerance)
                result[mask] = _tensor(region.epsilon) if tensor else region.epsilon
        return result

    def plot(self, ax=None, *, resolution=24, output=None, figsize=(7, 5.5), dpi=180,
             title="Periodic dielectric cell", color="#d95f35", **kwargs):
        """Return Axes3D with a voxel preview of non-background regions.

        Preview sampling is separate from solve resolution. Sizes/coordinates
        are Cartesian, including for oblique cells. output saves the figure;
        kwargs go to Axes3D.voxels. The figure remains open for editing.
        """
        import matplotlib.pyplot as plt
        preview = UnitCell3D(self._lattice, background=self._background, resolution=resolution)
        preview._regions = self._regions.copy()
        samples = preview.sample()
        if samples.ndim == 5:
            filled = np.any(samples != _tensor(self._background), axis=(-2, -1))
        else:
            filled = samples != self._background
        axes = [np.arange(n + 1) / n - .5 for n in preview.resolution]
        fractions = np.meshgrid(*axes, indexing="ij", sparse=True)
        coordinates = [sum(fractions[i] * self._lattice[i, j] for i in range(3)) for j in range(3)]
        if ax is None:
            figure = plt.figure(figsize=figsize, constrained_layout=True)
            ax = figure.add_subplot(projection="3d")
        ax.voxels(*coordinates, filled, facecolors=color, **kwargs)
        extents = [np.ptp(v) for v in coordinates]
        ax.set_box_aspect(extents)
        ax.set(xlabel="x", ylabel="y", zlabel="z", title=title)
        if output is not None:
            output = Path(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            ax.figure.savefig(output, dpi=dpi)
        return ax


__all__ = ["UnitCell2D", "UnitCell3D"]
