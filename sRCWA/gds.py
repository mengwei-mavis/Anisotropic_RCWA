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


def _inspect(data):
    """Check stream framing and retain STRANS absolute flags gdstk omits.

    Geometry decoding stays in gdstk. Clear only absolute flags in the
    private input copy, then apply their semantics during our traversal.
    Unsupported records fail instead of silently losing geometry.
    """
    sizes = {0:(2,2), 1:(2,24), 3:(5,16), 4:(0,0), 5:(2,24),
             7:(0,0), 8:(0,0), 9:(0,0), 10:(0,0), 11:(0,0), 12:(0,0),
             13:(2,2), 14:(2,2), 15:(3,4), 17:(0,0), 19:(2,4),
             22:(2,2), 23:(1,2), 26:(1,2), 27:(5,8), 28:(5,8),
             33:(2,2), 38:(1,2), 43:(2,2), 45:(0,0), 46:(2,2),
             47:(3,4), 48:(3,4), 49:(3,4)}
    strings = {2,6,18,25,44}
    # Benign library/element metadata not used to create optical geometry.
    metadata = {31,32,34,35,36,50,51,54,55,56,57,58,59}
    position = 0
    cell = None
    element = None
    flags = {}
    names = []
    units = None
    ended = False
    library = False
    library_name = False
    element_fields = set()
    ignored = set()
    checked_records = []
    references = set()
    while position < len(data):
        if ended:
            if any(data[position:]):
                raise ValueError("nonzero data after GDS ENDLIB")
            break
        if position + 4 > len(data):
            raise ValueError("truncated GDS record header")
        size, kind, dtype = struct.unpack_from(">HBB", data, position)
        if size < 4 or size % 2 or position+size > len(data):
            raise ValueError(f"invalid or truncated GDS record at byte {position}")
        payload = bytes(data[position+4:position+size])
        if kind in sizes and (dtype, len(payload)) != sizes[kind]:
            raise ValueError(f"invalid GDS record 0x{kind:02x} at byte {position}")
        if kind in strings and dtype != 6:
            raise ValueError("invalid GDS string data type")
        if kind not in sizes and kind not in strings and kind not in metadata and kind != 16:
            raise ValueError(f"unsupported GDS record 0x{kind:02x} at byte {position}")
        if position == 0 and kind != 0:
            raise ValueError("not a GDSII stream (HEADER missing)")
        if kind == 1:
            if library: raise ValueError("duplicate GDS BGNLIB")
            library = True
        elif kind == 2:
            if not library or library_name or cell is not None:
                raise ValueError("misplaced or duplicate GDS LIBNAME")
            library_name = True
        elif kind == 3:
            if not library_name or cell is not None or units is not None:
                raise ValueError("misplaced or duplicate GDS UNITS")
            db_user, db_m = _real8(payload[:8]), _real8(payload[8:])
            _positive(db_user, "database/user unit ratio")
            _positive(db_m, "database unit in meters")
            units = (db_m/db_user, db_m)
            _positive(units[0], "user unit in meters")
        elif kind == 5:
            if units is None: raise ValueError("GDS UNITS must precede all structures")
            if cell is not None or element is not None: raise ValueError("nested GDS structure")
            cell = ""
        elif kind == 6:
            if cell != "": raise ValueError("misplaced GDS STRNAME")
            cell = payload.rstrip(b"\0").decode("ascii")
            if not cell or cell in flags: raise ValueError("empty or duplicate GDS cell name")
            names.append(cell)
            flags[cell] = {"references":[], "labels":[]}
        elif kind in (8,9,10,11,12,45):
            if not cell or element is not None: raise ValueError("misplaced GDS element")
            element = kind
            element_fields = set()
            absolute = 0
            path_width = 0
        elif kind == 26:
            if element not in (10,11,12): raise ValueError("misplaced GDS STRANS")
            bits = int.from_bytes(payload,"big")
            absolute = bits & 6
            struct.pack_into(">H", data, position+4, bits & ~6)
        elif kind == 16:
            if element is None or dtype != 3 or len(payload)%8:
                raise ValueError("invalid GDS XY record")
            n = len(payload)//8
            expected = {10:1,11:3,12:1,45:5}.get(element)
            if (expected is not None and n != expected) or (element==8 and n<4) or (element==9 and n<2):
                raise ValueError("invalid number of GDS XY points")
            if element in (8,45) and payload[:8] != payload[-8:]:
                raise ValueError("GDS BOUNDARY/BOX must be closed")
        elif kind == 15:
            if element != 9: raise ValueError("GDS WIDTH is only valid on PATH")
            path_width = struct.unpack(">i", payload)[0]
        elif kind == 18:
            if element not in (10,11): raise ValueError("misplaced GDS SNAME")
            references.add(payload.rstrip(b"\0").decode("ascii"))
        elif kind == 19:
            if element != 11 or min(struct.unpack(">HH",payload)) == 0:
                raise ValueError("GDS AREF requires positive column/row counts")
        elif kind == 33:
            if element != 9 or struct.unpack(">h",payload)[0] not in (0,1,2,4):
                raise ValueError("unsupported GDS PATHTYPE; expected 0,1,2,4")
        elif kind in (27,28):
            if element not in (10,11,12): raise ValueError("misplaced GDS MAG/ANGLE")
            if kind == 27: _positive(_real8(payload), "GDS magnification")
        elif kind == 17:
            required = {8:{13,14,16},9:{13,14,16},10:{18,16},
                        11:{18,19,16},12:{13,22,25,16},45:{13,46,16}}
            if element is None or not required[element] <= element_fields:
                raise ValueError("incomplete GDS element")
            if element == 9 and path_width == 0:
                raise ValueError("zero-width GDS PATH has no area; assign a nonzero WIDTH before optical import")
            if element in (10,11): flags[cell]["references"].append(absolute)
            if element == 12: flags[cell]["labels"].append(absolute)
            element = None
        elif kind == 7:
            if not cell or element is not None: raise ValueError("invalid GDS ENDSTR")
            cell = None
        elif kind == 4:
            if not library or cell is not None or element is not None or units is None:
                raise ValueError("incomplete GDS library")
            ended = True
        if kind in metadata: ignored.add(kind)
        else: checked_records.append(bytes(data[position:position+size]))
        if element is not None and kind not in (8,9,10,11,12,45):
            if kind in element_fields and kind not in (43,44):
                raise ValueError(f"duplicate GDS element record 0x{kind:02x}")
            element_fields.add(kind)
        position += size
    if not ended: raise ValueError("truncated GDS stream (ENDLIB missing)")
    if not references <= set(names):
        raise ValueError(f"unresolved GDS cell references: {sorted(references-set(names))}")
    data[:] = b"".join(checked_records)
    return units, flags, tuple(names), tuple(sorted(ignored))


def _linear(scale, angle, reflected):
    c, s = np.cos(angle), np.sin(angle)
    return scale*np.array([[c, -s], [s, c]]) @ np.diag([1, -1 if reflected else 1])


def _clipper_range(points, precision):
    # gdstk's boolean backend uses signed integer coordinates. Bound before
    # crossing into the native library; excessive offsets otherwise overflow.
    if not np.isfinite(points).all() or np.max(np.abs(points))/precision > 2.**60:
        raise ValueError("GDS coordinates exceed the boolean precision range; recenter the layout or use coarser database units")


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

    def applyTo(self, simulation, Mapping, *, Replace=False):
        """Atomically map every selected (layer,datatype) to (RCWA layer,material).

        Mapping order sets overlap precedence (later mappings win). Multiple
        GDS specs can map to the same material/layer. Replace clears existing
        regions in touched layers, retaining their background and thickness.
        """
        gd = _backend()
        mapping = {}
        for key,value in Mapping.items():
            if not isinstance(value,(tuple,list)):
                raise ValueError("Mapping values must be (RCWA layer name, material name)")
            mapping[_spec(key)] = tuple(value)
        if set(mapping) != set(self.specs):
            raise ValueError(f"Mapping must cover exactly the selected GDS specs {self.specs}; use Layers to filter")
        regions = []
        counts = {}
        for spec, target in mapping.items():
            if len(target)!=2 or any(not isinstance(x,str) or not x for x in target):
                raise ValueError("Mapping values must be (RCWA layer name, material name)")
            polygons = []
            for p in self.polygons:
                if (p.layer,p.datatype)!=spec: continue
                _clipper_range(p.points,self.precision_um)
                polygons.append(gd.Polygon(p.vertices))
            # Preserve union and holes; do not infer holes from winding alone.
            polygons = gd.boolean(polygons, [], "or", precision=self.precision_um)
            if not polygons: raise ValueError(f"GDS spec {spec} has no finite area at database precision")
            for polygon in polygons:
                regions.append({"Layer":target[0], "Material":target[1], "Vertices":polygon.points})
            counts[spec] = len(polygons)
        if not regions: raise ValueError("cannot import an empty GDS selection")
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
    limits = [operator.index(x) for x in (MaxPolygons,MaxInstances,MaxVertices,MaxFileBytes)]
    if min(limits)<1: raise ValueError("GDS resource limits must be positive integers")
    path = Path(Filename).expanduser().resolve()
    with path.open("rb") as file:
        data = bytearray(file.read(limits[3]+1))
    if len(data)>limits[3]: raise ValueError("GDS file exceeds MaxFileBytes")
    units, flags, names, ignored = _inspect(data)
    scale = _positive(Scale,"Scale")
    tolerance = _positive(Tolerance,"Tolerance")
    angle = float(Angle)
    if not np.isfinite(angle): raise ValueError("Angle must be finite")
    angle = np.deg2rad(angle % 360)
    offset = _point(Offset,"Offset")
    window = None
    if Window is not None:
        window = np.asarray(Window)
        if window.shape!=(4,) or np.iscomplexobj(window): raise ValueError("Window must be (xmin,ymin,xmax,ymax)")
        window = np.asarray(window,dtype=float)
        if not np.isfinite(window).all() or np.any(window[2:]<=window[:2]): raise ValueError("Window must have positive finite extents")
    if isinstance(Center,str):
        if Center!="window" or window is None: raise ValueError("Center='window' requires Window")
        center = window[:2]/2+window[2:]/2
    else: center = np.zeros(2) if Center is None else _point(Center,"Center")
    selected = None if Layers is None else {_spec(x) for x in Layers}
    if selected is not None and not selected: raise ValueError("Layers must be nonempty")
    # Always read a private checked snapshot, avoiding file changes between
    # preflight and decoding. Original bytes and user file are never modified.
    with tempfile.TemporaryDirectory(prefix="srcwa-gds-") as temporary:
        checked = Path(temporary)/"input.gds"
        checked.write_bytes(data)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            try:
                library = gd.read_gds(checked, unit=1e-6, tolerance=tolerance/scale)
            except RuntimeWarning as error:
                raise ValueError(f"GDSII decoding cannot preserve this file: {error}") from error
    cells = {c.name:c for c in library.cells}
    if tuple(cells)!=names: raise ValueError("GDS cell decoding does not match stream metadata")
    referenced = set()
    for name,c in cells.items():
        if len(c.references)!=len(flags[name]["references"]) or len(c.labels)!=len(flags[name]["labels"]):
            raise ValueError("GDS reference/label decoding mismatch")
        for ref in c.references:
            if not isinstance(ref.cell,gd.Cell) or ref.cell.name not in cells: raise ValueError("unresolved GDS cell reference")
            referenced.add(ref.cell.name)
    tops = tuple(name for name in names if name not in referenced)
    if Cell is None:
        if len(tops)!=1: raise ValueError(f"select Cell explicitly; top-level cells are {tops}")
        Cell = tops[0]
    if Cell not in cells: raise ValueError(f"unknown GDS Cell {Cell!r}; available: {names}")
    # Compose reference transforms explicitly to honor absolute STRANS scale
    # and angle flags unsupported by gdstk's ordinary flatten operation.
    stack = [(Cell,1.,0.,False,np.zeros(2),())]
    polygons, labels = [], []
    visits = vertices = 0
    global_matrix = _linear(scale,angle,False)
    precision = _positive(units[1]*1e6,"GDS precision in um")
    _positive(precision*scale,"scaled GDS precision")
    if window is not None: _clipper_range(window,precision)
    clip = None if window is None else gd.rectangle(window[:2],window[2:])
    output_precision = precision
    def emit(poly, local_precision):
        nonlocal vertices, output_precision
        if selected is not None and (poly.layer,poly.datatype) not in selected: return
        # Magnified-down references legitimately create sub-database features.
        # Keep their transformed grid when clipping and unioning later.
        local_precision = _positive(min(precision,local_precision),"transformed GDS precision")
        output_precision = min(output_precision,local_precision)
        if clip is not None:
            _clipper_range(poly.points,local_precision)
            _clipper_range(window,local_precision)
        pieces = [poly] if clip is None else gd.boolean(poly,clip,"and",precision=local_precision,
                                                       layer=poly.layer,datatype=poly.datatype)
        for p in pieces:
            points = (p.points-center) @ global_matrix.T + offset
            if not np.isfinite(points).all(): raise ValueError("GDS transform produced nonfinite coordinates")
            if len(polygons)>=limits[0] or vertices+len(points)>limits[2]: raise ValueError("flattened GDS exceeds MaxPolygons/MaxVertices")
            vertices += len(points)
            polygons.append(GDSPolygon(int(p.layer),int(p.datatype),tuple(map(tuple,points))))
    while stack:
        name, mag, rotation, reflected, origin, ancestry = stack.pop()
        visits += 1
        if visits>limits[1]: raise ValueError("GDS hierarchy exceeds MaxInstances")
        if name in ancestry: raise ValueError("cyclic GDS cell reference: "+" -> ".join((*ancestry,name)))
        if len(ancestry)>=256: raise ValueError("GDS reference hierarchy exceeds 256 levels")
        c=cells[name]
        transform=_linear(mag,rotation,reflected)
        if not np.isfinite(transform).all() or not np.isfinite(origin).all(): raise ValueError("nonfinite GDS hierarchy transform")
        for p in c.polygons:
            if selected is not None and (p.layer,p.datatype) not in selected: continue
            emit(p.copy().transform(mag,reflected,rotation,origin),precision*mag)
        for source in c.paths:
            if selected is not None and not selected.intersection(zip(source.layers,source.datatypes)): continue
            p=source.copy()
            p.tolerance=_positive(tolerance/scale,"path tolerance in source um")
            p.scale(mag)
            if reflected: p.mirror((0,0),(1,0))
            p.rotate(rotation).translate(*origin)
            # Bound rounded-cap tessellation before allocating native arrays.
            # Straight GDS paths have at most 2 vertices per spine point plus
            # joins; a full-circle bound covers the two round caps.
            width=float(np.max(p.widths()))
            cap_ratio=width/p.tolerance
            if not np.isfinite(cap_ratio): raise ValueError("GDS path exceeds MaxVertices at this Tolerance")
            arc_points=np.ceil(4*np.pi*np.sqrt(max(1.,cap_ratio))) if "round" in p.ends else 0
            if 4*p.size*p.num_paths+arc_points*p.num_paths>limits[2]-vertices:
                raise ValueError("GDS path exceeds MaxVertices at this Tolerance")
            for polygon in p.to_polygons(): emit(polygon,precision*mag)
        for label in c.labels:
            if len(labels)>=limits[0]: raise ValueError("GDS text count exceeds MaxPolygons")
            xy=(transform@np.asarray(label.origin)+origin-center)@global_matrix.T+offset
            labels.append((label.text,int(label.layer),int(label.texttype),tuple(xy)))
        for ref, absolute in reversed(list(zip(c.references,flags[name]["references"]))):
            count=max(1,ref.repetition.size)
            if count+len(stack)+visits>limits[1]: raise ValueError("GDS array exceeds MaxInstances")
            offsets=ref.repetition.get_offsets() if ref.repetition.size else np.zeros((1,2))
            child_mag=float(ref.magnification) if absolute & 4 else mag*float(ref.magnification)
            _positive(child_mag,"reference magnification")
            child_rotation=float(ref.rotation) if absolute & 2 else rotation+(-1 if reflected else 1)*float(ref.rotation)
            for shift in reversed(offsets):
                child_origin=origin+transform@(np.asarray(ref.origin)+shift)
                stack.append((ref.cell.name,child_mag,child_rotation,reflected ^ ref.x_reflection,
                              child_origin,(*ancestry,name)))
    found={(p.layer,p.datatype) for p in polygons}
    if selected is not None and not selected<=found:
        raise ValueError(f"selected GDS specs absent or empty after clipping: {sorted(selected-found)}")
    if not polygons: raise ValueError("GDS selection contains no area geometry")
    return GDSLayout(str(path),Cell,names,tops,units[0],units[1],output_precision*scale,tolerance,
                     tuple(polygons),tuple(labels),ignored)


__all__ = ["GDSPolygon", "GDSLayout", "readGDS"]
