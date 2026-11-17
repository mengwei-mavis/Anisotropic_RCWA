"""GDSII geometry import; native gdstk handles file geometry, sRCWA solves it.

Coordinates returned here are micrometers. No material, thickness, or RCWA
period is inferred from a layout. The optional dependency is sRCWA[gds].
"""

from dataclasses import dataclass
from pathlib import Path
import operator
import struct
import tempfile
import warnings
from typing import Optional

import numpy as np


def _backend():
    try:
        import gdstk
    except ImportError as error:
        raise ImportError("GDSII import requires gdstk; install with python -m pip install 'sRCWA[gds]'") from error
    return gdstk


def _positive(value, name):
    if np.ndim(value) != 0 or np.iscomplexobj(value):
        raise ValueError(f"{name} must be a positive real scalar")
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _point(value, name):
    array = np.asarray(value)
    if array.shape != (2,) or np.iscomplexobj(array):
        raise ValueError(f"{name} must be a finite real (x,y) pair")
    array = np.asarray(array, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _spec(value):
    if len(value) != 2:
        raise ValueError("GDS layer specifications must be (layer, datatype) pairs")
    result = tuple(operator.index(x) for x in value)
    if any(x < 0 or x > 65535 for x in result):
        raise ValueError("GDS layer and datatype must be in [0,65535]")
    return result


def _real8(data):
    mantissa = int.from_bytes(data[1:], "big")
    return (-1 if data[0] & 128 else 1) * mantissa * 16.**((data[0] & 127)-64) / 2.**56


_RECORD_SIZES = {0:(2,2), 1:(2,24), 3:(5,16), 4:(0,0), 5:(2,24),
         7:(0,0), 8:(0,0), 9:(0,0), 10:(0,0), 11:(0,0), 12:(0,0),
         13:(2,2), 14:(2,2), 15:(3,4), 17:(0,0), 19:(2,4),
         22:(2,2), 23:(1,2), 26:(1,2), 27:(5,8), 28:(5,8),
         33:(2,2), 38:(1,2), 43:(2,2), 45:(0,0), 46:(2,2),
         47:(3,4), 48:(3,4), 49:(3,4)}
_STRING_RECORDS = {2,6,18,25,44}
# Benign library/element metadata not used to create optical geometry.
_METADATA_RECORDS = {31,32,34,35,36,50,51,54,55,56,57,58,59}


def _record(data, position):
    if position + 4 > len(data):
        raise ValueError("truncated GDS record header")
    size, kind, dtype = struct.unpack_from(">HBB", data, position)
    if size < 4 or size % 2 or position+size > len(data):
        raise ValueError(f"invalid or truncated GDS record at byte {position}")
    payload = bytes(data[position+4:position+size])
    if kind in _RECORD_SIZES and (dtype, len(payload)) != _RECORD_SIZES[kind]:
        raise ValueError(f"invalid GDS record 0x{kind:02x} at byte {position}")
    if kind in _STRING_RECORDS and dtype != 6:
        raise ValueError("invalid GDS string data type")
    if kind not in _RECORD_SIZES and kind not in _STRING_RECORDS and kind not in _METADATA_RECORDS and kind != 16:
        raise ValueError(f"unsupported GDS record 0x{kind:02x} at byte {position}")
    if position == 0 and kind != 0:
        raise ValueError("not a GDSII stream (HEADER missing)")
    return size, kind, dtype, payload


class _GDSInspector:
    """Structural state for one checked stream; geometry is decoded by gdstk."""

    def __init__(self):
        self.cell = self.element = self.units = None
        self.flags = {}
        self.names = []
        self.ended = self.library = self.library_name = False
        self.element_fields = set()
        self.references = set()
        self.absolute = self.path_width = 0

    def consume(self, kind, dtype, payload, data, position):
        if kind in (1, 2, 3, 4):
            self._library_record(kind, payload)
        elif kind in (5, 6, 7):
            self._cell_record(kind, payload)
        elif kind in (8, 9, 10, 11, 12, 45):
            self._start_element(kind)
        elif kind == 17:
            self._end_element()
        else:
            self._geometry_record(kind, dtype, payload, data, position)
        if self.element is not None and kind not in (8, 9, 10, 11, 12, 45):
            if kind in self.element_fields and kind not in (43, 44):
                raise ValueError(f"duplicate GDS element record 0x{kind:02x}")
            self.element_fields.add(kind)

    def finish(self):
        if not self.ended:
            raise ValueError("truncated GDS stream (ENDLIB missing)")
        if not self.references <= set(self.names):
            raise ValueError(f"unresolved GDS cell references: {sorted(self.references-set(self.names))}")
        return self.units, self.flags, tuple(self.names)

    def _library_record(self, kind, payload):
        if kind == 1:
            if self.library:
                raise ValueError("duplicate GDS BGNLIB")
            self.library = True
        elif kind == 2:
            if not self.library or self.library_name or self.cell is not None:
                raise ValueError("misplaced or duplicate GDS LIBNAME")
            self.library_name = True
        elif kind == 3:
            if not self.library_name or self.cell is not None or self.units is not None:
                raise ValueError("misplaced or duplicate GDS UNITS")
            db_user, db_m = _real8(payload[:8]), _real8(payload[8:])
            _positive(db_user, "database/user unit ratio")
            _positive(db_m, "database unit in meters")
            self.units = (db_m/db_user, db_m)
            _positive(self.units[0], "user unit in meters")
        elif kind == 4:
            if not self.library or self.cell is not None or self.element is not None or self.units is None:
                raise ValueError("incomplete GDS library")
            self.ended = True

    def _cell_record(self, kind, payload):
        if kind == 5:
            if self.units is None:
                raise ValueError("GDS UNITS must precede all structures")
            if self.cell is not None or self.element is not None:
                raise ValueError("nested GDS structure")
            self.cell = ""
        elif kind == 6:
            if self.cell != "":
                raise ValueError("misplaced GDS STRNAME")
            self.cell = payload.rstrip(b"\0").decode("ascii")
            if not self.cell or self.cell in self.flags:
                raise ValueError("empty or duplicate GDS cell name")
            self.names.append(self.cell)
            self.flags[self.cell] = {"references":[], "labels":[]}
        elif kind == 7:
            if not self.cell or self.element is not None:
                raise ValueError("invalid GDS ENDSTR")
            self.cell = None

    def _start_element(self, kind):
        if not self.cell or self.element is not None:
            raise ValueError("misplaced GDS element")
        self.element = kind
        self.element_fields = set()
        self.absolute = 0
        self.path_width = 0

    def _geometry_record(self, kind, dtype, payload, data, position):
        if kind == 26:
            if self.element not in (10,11,12):
                raise ValueError("misplaced GDS STRANS")
            bits = int.from_bytes(payload,"big")
            self.absolute = bits & 6
            struct.pack_into(">H", data, position+4, bits & ~6)
        elif kind == 16:
            self._xy(dtype, payload)
        elif kind == 15:
            if self.element != 9:
                raise ValueError("GDS WIDTH is only valid on PATH")
            self.path_width = struct.unpack(">i", payload)[0]
        elif kind == 18:
            if self.element not in (10,11):
                raise ValueError("misplaced GDS SNAME")
            self.references.add(payload.rstrip(b"\0").decode("ascii"))
        elif kind == 19:
            if self.element != 11 or min(struct.unpack(">HH",payload)) == 0:
                raise ValueError("GDS AREF requires positive column/row counts")
        elif kind == 33:
            if self.element != 9 or struct.unpack(">h",payload)[0] not in (0,1,2,4):
                raise ValueError("unsupported GDS PATHTYPE; expected 0,1,2,4")
        elif kind in (27,28):
            if self.element not in (10,11,12):
                raise ValueError("misplaced GDS MAG/ANGLE")
            if kind == 27:
                _positive(_real8(payload), "GDS magnification")

    def _xy(self, dtype, payload):
        if self.element is None or dtype != 3 or len(payload)%8:
            raise ValueError("invalid GDS XY record")
        n = len(payload)//8
        expected = {10:1,11:3,12:1,45:5}.get(self.element)
        if (expected is not None and n != expected) or (self.element==8 and n<4) or (self.element==9 and n<2):
            raise ValueError("invalid number of GDS XY points")
        if self.element in (8,45) and payload[:8] != payload[-8:]:
            raise ValueError("GDS BOUNDARY/BOX must be closed")

    def _end_element(self):
        required = {8:{13,14,16},9:{13,14,16},10:{18,16},
                    11:{18,19,16},12:{13,22,25,16},45:{13,46,16}}
        if self.element is None or not required[self.element] <= self.element_fields:
            raise ValueError("incomplete GDS element")
        if self.element == 9 and self.path_width == 0:
            raise ValueError("zero-width GDS PATH has no area; assign a nonzero WIDTH before optical import")
        if self.element in (10,11):
            self.flags[self.cell]["references"].append(self.absolute)
        if self.element == 12:
            self.flags[self.cell]["labels"].append(self.absolute)
        self.element = None


def _inspect(data):
    """Validate records and retain absolute STRANS flags before private decoding."""
    state = _GDSInspector()
    position = 0
    ignored, checked_records = set(), []
    while position < len(data):
        if state.ended:
            if any(data[position:]):
                raise ValueError("nonzero data after GDS ENDLIB")
            break
        size, kind, dtype, payload = _record(data, position)
        state.consume(kind, dtype, payload, data, position)
        if kind in _METADATA_RECORDS:
            ignored.add(kind)
        else:
            checked_records.append(bytes(data[position:position+size]))
        position += size
    units, flags, names = state.finish()
    data[:] = b"".join(checked_records)
    return units, flags, names, tuple(sorted(ignored))


def _linear(scale, angle, reflected):
    c, s = np.cos(angle), np.sin(angle)
    return scale*np.array([[c, -s], [s, c]]) @ np.diag([1, -1 if reflected else 1])


def _clipper_range(points, precision):
    # gdstk's boolean backend uses signed integer coordinates. Bound before
    # crossing into the native library; excessive offsets otherwise overflow.
    if not np.isfinite(points).all() or np.max(np.abs(points))/precision > 2.**60:
        raise ValueError("GDS coordinates exceed the boolean precision range; recenter the layout or use coarser database units")


def _material_mapping(mapping, specs):
    normalized = {}
    for key, value in mapping.items():
        if (not isinstance(value, (tuple, list)) or len(value) != 2
                or any(not isinstance(name, str) or not name for name in value)):
            raise ValueError("Mapping values must be (RCWA layer name, material name)")
        normalized[_spec(key)] = tuple(value)
    if set(normalized) != set(specs):
        raise ValueError(f"Mapping must cover exactly the selected GDS specs {specs}; use Layers to filter")
    return normalized


@dataclass(frozen=True)
class GDSPolygon:
    layer: int
    datatype: int
    vertices: tuple

    @property
    def points(self):
        """Independent (N,2) float64 array in micrometers."""
        return np.array(self.vertices, dtype=float)


@dataclass(frozen=True)
class GDSLayout:
    """Flattened geometry snapshot. Text labels are metadata, never material."""
    path: str
    cell: str
    cells: tuple
    top_cells: tuple
    unit_m: float
    precision_m: float
    precision_um: float
    tolerance_um: float
    polygons: tuple
    labels: tuple
    ignored_records: tuple

    @property
    def specs(self):
        return tuple(sorted({(p.layer,p.datatype) for p in self.polygons}))

    @property
    def bounds_um(self):
        if not self.polygons: return None
        low = np.min([p.points.min(axis=0) for p in self.polygons],axis=0)
        high = np.max([p.points.max(axis=0) for p in self.polygons],axis=0)
        return tuple(low), tuple(high)

    def _mapped_regions(self, gd, mapping):
        grouped = {spec: [] for spec in mapping}
        for polygon in self.polygons:
            grouped[polygon.layer, polygon.datatype].append(polygon)
        regions = []
        counts = {}
        for spec, target in mapping.items():
            polygons = []
            for polygon in grouped[spec]:
                _clipper_range(polygon.points, self.precision_um)
                polygons.append(gd.Polygon(polygon.vertices))
            # Preserve union and holes; do not infer holes from winding alone.
            polygons = gd.boolean(polygons, [], "or", precision=self.precision_um)
            if not polygons: raise ValueError(f"GDS spec {spec} has no finite area at database precision")
            for polygon in polygons:
                regions.append({"Layer":target[0], "Material":target[1], "Vertices":polygon.points})
            counts[spec] = len(polygons)
        if not regions: raise ValueError("cannot import an empty GDS selection")
        return regions, counts

    def applyTo(self, simulation, Mapping, *, Replace=False):
        """Atomically map every selected (layer,datatype) to (RCWA layer,material).

        Mapping order sets overlap precedence (later mappings win). Multiple
        GDS specs can map to the same material/layer. Replace clears existing
        regions in touched layers, retaining their background and thickness.
        """
        gd = _backend()
        mapping = _material_mapping(Mapping, self.specs)
        regions, counts = self._mapped_regions(gd, mapping)
        simulation.setRegionPolygons(regions, Replace=Replace)
        return {"cell":self.cell, "polygons":len(regions), "by_spec":counts,
                "bounds_um":self.bounds_um, "labels":len(self.labels),
                "ignored_records":self.ignored_records}

    def plot(self, *, ax=None, **kwargs):
        """Preview the selected polygons; returns a matplotlib Axes."""
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection
        if ax is None: _, ax = plt.subplots()
        collection = PolyCollection([p.points for p in self.polygons], **kwargs)
        ax.add_collection(collection)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set(xlabel="x (um)", ylabel="y (um)", title=self.cell)
        return ax


@dataclass(frozen=True)
class _ImportOptions:
    scale: float
    tolerance: float
    matrix: np.ndarray
    offset: np.ndarray
    window: Optional[np.ndarray]
    center: np.ndarray
    selected: Optional[set[tuple[int, int]]]

    @classmethod
    def parse(cls, scale, tolerance, angle, offset, window, center, layers):
        scale = _positive(scale, "Scale")
        tolerance = _positive(tolerance, "Tolerance")
        angle = float(angle)
        if not np.isfinite(angle):
            raise ValueError("Angle must be finite")
        angle = np.deg2rad(angle % 360)
        offset = _point(offset, "Offset")
        if window is not None:
            window = np.asarray(window)
            if window.shape != (4,) or np.iscomplexobj(window):
                raise ValueError("Window must be (xmin,ymin,xmax,ymax)")
            window = np.asarray(window, dtype=float)
            if not np.isfinite(window).all() or np.any(window[2:] <= window[:2]):
                raise ValueError("Window must have positive finite extents")
        if isinstance(center, str):
            if center != "window" or window is None:
                raise ValueError("Center='window' requires Window")
            center = window[:2]/2+window[2:]/2
        else:
            center = np.zeros(2) if center is None else _point(center, "Center")
        selected = None if layers is None else {_spec(x) for x in layers}
        if selected is not None and not selected:
            raise ValueError("Layers must be nonempty")
        return cls(scale, tolerance, _linear(scale, angle, False), offset, window, center, selected)


def _read_snapshot(path, max_bytes):
    with path.open("rb") as file:
        data = bytearray(file.read(max_bytes + 1))
    if len(data) > max_bytes:
        raise ValueError("GDS file exceeds MaxFileBytes")
    units, flags, names, ignored = _inspect(data)
    return data, units, flags, names, ignored


def _decode_library(gd, data, tolerance):
    # Always read a private checked snapshot, avoiding file changes between
    # preflight and decoding. Original bytes and user file are never modified.
    with tempfile.TemporaryDirectory(prefix="srcwa-gds-") as temporary:
        checked = Path(temporary)/"input.gds"
        checked.write_bytes(data)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            try:
                library = gd.read_gds(checked, unit=1e-6, tolerance=tolerance)
            except RuntimeWarning as error:
                raise ValueError(f"GDSII decoding cannot preserve this file: {error}") from error
    return library


def _select_cell(gd, library, names, flags, selected_cell):
    cells = {cell.name: cell for cell in library.cells}
    if tuple(cells) != names:
        raise ValueError("GDS cell decoding does not match stream metadata")
    referenced = set()
    for name, cell in cells.items():
        if (len(cell.references) != len(flags[name]["references"])
                or len(cell.labels) != len(flags[name]["labels"])):
            raise ValueError("GDS reference/label decoding mismatch")
        for ref in cell.references:
            if not isinstance(ref.cell, gd.Cell) or ref.cell.name not in cells:
                raise ValueError("unresolved GDS cell reference")
            referenced.add(ref.cell.name)
    tops = tuple(name for name in names if name not in referenced)
    if selected_cell is None:
        if len(tops) != 1:
            raise ValueError(f"select Cell explicitly; top-level cells are {tops}")
        selected_cell = tops[0]
    if selected_cell not in cells:
        raise ValueError(f"unknown GDS Cell {selected_cell!r}; available: {names}")
    return cells, tops, selected_cell


def _instances(cells, flags, cell, max_instances):
    """Traverse in source order, honoring absolute STRANS and expansion limits."""
    stack = [(cell, 1., 0., False, np.zeros(2), ())]
    visits = 0
    while stack:
        name, mag, rotation, reflected, origin, ancestry = stack.pop()
        visits += 1
        if visits > max_instances:
            raise ValueError("GDS hierarchy exceeds MaxInstances")
        if name in ancestry:
            raise ValueError("cyclic GDS cell reference: " + " -> ".join((*ancestry, name)))
        if len(ancestry) >= 256:
            raise ValueError("GDS reference hierarchy exceeds 256 levels")
        current = cells[name]
        transform = _linear(mag, rotation, reflected)
        if not np.isfinite(transform).all() or not np.isfinite(origin).all():
            raise ValueError("nonfinite GDS hierarchy transform")
        yield current, mag, rotation, reflected, origin, transform
        for ref, absolute in reversed(list(zip(current.references, flags[name]["references"]))):
            count = max(1, ref.repetition.size)
            if count + len(stack) + visits > max_instances:
                raise ValueError("GDS array exceeds MaxInstances")
            offsets = ref.repetition.get_offsets() if ref.repetition.size else np.zeros((1, 2))
            child_mag = float(ref.magnification) if absolute & 4 else mag*float(ref.magnification)
            _positive(child_mag, "reference magnification")
            child_rotation = (float(ref.rotation) if absolute & 2
                              else rotation + (-1 if reflected else 1)*float(ref.rotation))
            for shift in reversed(offsets):
                child_origin = origin + transform@(np.asarray(ref.origin) + shift)
                stack.append((ref.cell.name, child_mag, child_rotation, reflected ^ ref.x_reflection,
                              child_origin, (*ancestry, name)))


def _path_polygons(source, mag, reflected, rotation, origin, tolerance, remaining_vertices):
    p = source.copy()
    p.tolerance = _positive(tolerance, "path tolerance in source um")
    p.scale(mag)
    if reflected:
        p.mirror((0, 0), (1, 0))
    p.rotate(rotation).translate(*origin)
    # Bound rounded-cap tessellation before allocating native arrays.
    # Straight GDS paths have at most 2 vertices per spine point plus
    # joins; a full-circle bound covers the two round caps.
    width = float(np.max(p.widths()))
    cap_ratio = width/p.tolerance
    if not np.isfinite(cap_ratio):
        raise ValueError("GDS path exceeds MaxVertices at this Tolerance")
    arc_points = np.ceil(4*np.pi*np.sqrt(max(1., cap_ratio))) if "round" in p.ends else 0
    if 4*p.size*p.num_paths + arc_points*p.num_paths > remaining_vertices:
        raise ValueError("GDS path exceeds MaxVertices at this Tolerance")
    return p.to_polygons()


class _GeometryOutput:
    """Clip and collect one import while enforcing output size and precision."""

    def __init__(self, gd, units, options, limits):
        self.gd, self.limits = gd, limits
        self.scale, self.selected = options.scale, options.selected
        self.global_matrix, self.center, self.offset = options.matrix, options.center, options.offset
        self.window = options.window
        self.polygons, self.labels = [], []
        self.vertices = 0
        self.precision = _positive(units[1]*1e6, "GDS precision in um")
        _positive(self.precision*self.scale, "scaled GDS precision")
        if self.window is not None:
            _clipper_range(self.window, self.precision)
        self.clip = None if self.window is None else gd.rectangle(self.window[:2], self.window[2:])
        self.output_precision = self.precision

    def emit(self, poly, local_precision):
        if self.selected is not None and (poly.layer, poly.datatype) not in self.selected:
            return
        # Magnified-down references legitimately create sub-database features.
        # Keep their transformed grid when clipping and unioning later.
        local_precision = _positive(min(self.precision, local_precision), "transformed GDS precision")
        self.output_precision = min(self.output_precision, local_precision)
        if self.clip is not None:
            _clipper_range(poly.points, local_precision)
            _clipper_range(self.window, local_precision)
        pieces = [poly] if self.clip is None else self.gd.boolean(
            poly, self.clip, "and", precision=local_precision, layer=poly.layer, datatype=poly.datatype)
        for p in pieces:
            points = (p.points-self.center) @ self.global_matrix.T + self.offset
            if not np.isfinite(points).all():
                raise ValueError("GDS transform produced nonfinite coordinates")
            if len(self.polygons) >= self.limits[0] or self.vertices + len(points) > self.limits[2]:
                raise ValueError("flattened GDS exceeds MaxPolygons/MaxVertices")
            self.vertices += len(points)
            self.polygons.append(GDSPolygon(int(p.layer), int(p.datatype), tuple(map(tuple, points))))

    def label(self, label, transform, origin):
        if len(self.labels) >= self.limits[0]:
            raise ValueError("GDS text count exceeds MaxPolygons")
        xy = (transform@np.asarray(label.origin)+origin-self.center)@self.global_matrix.T+self.offset
        self.labels.append((label.text, int(label.layer), int(label.texttype), tuple(xy)))

    def finish(self):
        found = {(p.layer, p.datatype) for p in self.polygons}
        if self.selected is not None and not self.selected <= found:
            raise ValueError(f"selected GDS specs absent or empty after clipping: {sorted(self.selected-found)}")
        if not self.polygons:
            raise ValueError("GDS selection contains no area geometry")
        return tuple(self.polygons), tuple(self.labels), self.output_precision*self.scale


def _flatten(gd, cells, flags, cell, units, options, limits):
    output = _GeometryOutput(gd, units, options, limits)
    for c, mag, rotation, reflected, origin, transform in _instances(cells, flags, cell, limits[1]):
        for p in c.polygons:
            if options.selected is not None and (p.layer, p.datatype) not in options.selected:
                continue
            output.emit(p.copy().transform(mag, reflected, rotation, origin), output.precision*mag)
        for source in c.paths:
            if options.selected is not None and not options.selected.intersection(zip(source.layers, source.datatypes)):
                continue
            pieces = _path_polygons(source, mag, reflected, rotation, origin,
                                    options.tolerance/options.scale, limits[2]-output.vertices)
            for polygon in pieces:
                output.emit(polygon, output.precision*mag)
        for label in c.labels:
            output.label(label, transform, origin)
    return output.finish()


def readGDS(Filename, *, Cell=None, Layers=None, Window=None, Center=None,
            Offset=(0.,0.), Angle=0., Scale=1., Tolerance=1e-3,
            MaxPolygons=100000, MaxInstances=100000, MaxVertices=10000000,
            MaxFileBytes=536870912):
    """Read/flatten GDSII into an immutable micrometer geometry snapshot.

    Window=(xmin,ymin,xmax,ymax) clips in source micrometers before transform.
    Coordinates become Scale*R(Angle)*(xy-Center)+Offset; Angle is degrees.
    Center=None preserves the file origin; Center='window' centers Window.
    Tolerance is the maximum requested path polygonization error in output um.
    Cell is mandatory when the library has multiple top-level cells.
    """
    gd = _backend()
    limits = [operator.index(x) for x in (MaxPolygons, MaxInstances, MaxVertices, MaxFileBytes)]
    if min(limits) < 1:
        raise ValueError("GDS resource limits must be positive integers")
    path = Path(Filename).expanduser().resolve()
    data, units, flags, names, ignored = _read_snapshot(path, limits[3])
    options = _ImportOptions.parse(Scale, Tolerance, Angle, Offset, Window, Center, Layers)
    library = _decode_library(gd, data, options.tolerance/options.scale)
    cells, tops, cell = _select_cell(gd, library, names, flags, Cell)
    polygons, labels, precision = _flatten(gd, cells, flags, cell, units, options, limits)
    return GDSLayout(str(path), cell, names, tops, units[0], units[1], precision,
                     options.tolerance, polygons, labels, ignored)


__all__ = ["GDSPolygon", "GDSLayout", "readGDS"]
