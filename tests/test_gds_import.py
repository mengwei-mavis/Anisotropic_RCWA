"""Generated GDSII streams, independent geometry oracles, and native RCWA tests."""

import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import sRCWA

try:
    import gdstk
except ImportError:
    gdstk = None


def rewrite(path, change):
    data = bytearray(path.read_bytes())
    offset = 0
    cell = None
    while offset < len(data):
        length, kind, dtype = struct.unpack_from(">HBB", data, offset)
        if kind == 6:
            cell = bytes(data[offset+4:offset+length]).rstrip(b"\0").decode()
        change(data, offset, length, kind, cell)
        offset += length
    path.write_bytes(data)


@unittest.skipIf(gdstk is None, "install sRCWA[gds] to run GDS regression")
class GDSImportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name)/"layout.gds"

    def write(self, library):
        library.write_gds(self.path)
        return self.path

    def box(self, *, unit=1e-6):
        lib = gdstk.Library(unit=unit, precision=1e-9)
        top = lib.new_cell("TOP")
        top.add(gdstk.rectangle((0,0),(2,1),layer=7,datatype=3))
        return lib, top

    def test_units_are_meters_to_micrometers_not_user_unit_assumptions(self):
        lib, _ = self.box(unit=1e-3)
        result = sRCWA.readGDS(self.write(lib))
        self.assertEqual(result.cell,"TOP")
        self.assertAlmostEqual(result.unit_m,1e-3)
        self.assertAlmostEqual(result.precision_m,1e-9)
        np.testing.assert_allclose(result.bounds_um,((0,0),(2000,1000)))
        self.assertEqual(result.specs,((7,3),))
        points=result.polygons[0].points
        points[:]=0
        self.assertGreater(result.polygons[0].points.max(),0)

    def test_hierarchy_arrays_reflection_rotation_and_magnification(self):
        lib, leaf = self.box()
        middle=lib.new_cell("MID")
        middle.add(gdstk.Reference(leaf,(3,4),rotation=np.pi/2,magnification=2,x_reflection=True,
                                  columns=2,rows=3,spacing=(5,7)))
        top=lib.new_cell("ROOT")
        top.add(gdstk.Reference(middle,(-1,2),rotation=.37,magnification=.5,x_reflection=True))
        result=sRCWA.readGDS(self.write(lib))
        self.assertEqual(result.cell,"ROOT")
        self.assertEqual(len(result.polygons),6)
        # Derive corners independently by matrix multiplication and array
        # steps (array pitch is in the parent, not multiplied by ref MAG).
        leaf_points=np.array([[0,0],[2,0],[2,1],[0,1]])
        rotation=np.array([[np.cos(.37),-np.sin(.37)],[np.sin(.37),np.cos(.37)]])
        outer=.5*rotation@np.diag([1,-1])
        inner=np.array([[0,2],[2,0]])
        expected=[]
        for column in range(2):
            for row in range(3):
                expected.append((leaf_points@inner.T+[3+7*row,4+5*column])@outer.T+[-1,2])
        actual=np.concatenate([p.points for p in result.polygons])
        wanted=np.concatenate(expected)
        np.testing.assert_allclose(actual[np.lexsort(actual.T)],wanted[np.lexsort(wanted.T)],atol=1e-12)

    def test_absolute_strans_flags_override_inherited_scale_and_angle(self):
        for bits in (2,4,6):
            with self.subTest(bits=bits):
                lib,leaf=self.box()
                mid=lib.new_cell("MID")
                mid.add(gdstk.Reference(leaf,(1,0),rotation=np.pi/2,magnification=3))
                top=lib.new_cell("ROOT")
                top.add(gdstk.Reference(mid,(4,5),rotation=np.pi/2,magnification=2))
                self.write(lib)
                def change(data,offset,length,kind,cell):
                    if cell=="MID" and kind==26:
                        value=struct.unpack_from(">H",data,offset+4)[0]
                        struct.pack_into(">H",data,offset+4,value|bits)
                rewrite(self.path,change)
                original=self.path.read_bytes()
                result=sRCWA.readGDS(self.path)
                mag=3 if bits&4 else 6
                angle=np.pi/2 if bits&2 else np.pi
                mat=mag*np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
                expected=np.array([[0,0],[2,0],[2,1],[0,1]])@mat.T+[4,7]
                np.testing.assert_allclose(result.polygons[0].points,expected,atol=1e-12)
                self.assertEqual(self.path.read_bytes(),original)

    def test_paths_end_styles_absolute_width_and_labels(self):
        for ends, length in (("flush",2.),("extended",2.4),((.3,.5),2.8)):
            for scale_width in (False,True):
                with self.subTest(ends=ends,scale_width=scale_width):
                    lib=gdstk.Library()
                    leaf=lib.new_cell("PATHS")
                    p=gdstk.FlexPath([(0,0),(2,0)],.4,ends=ends,layer=2,datatype=4,simple_path=True)
                    p.scale_width=scale_width
                    leaf.add(p,gdstk.Label("port",(1,0),layer=9,texttype=5))
                    top=lib.new_cell("TOP")
                    top.add(gdstk.Reference(leaf,(1,2),magnification=2))
                    result=sRCWA.readGDS(self.write(lib))
                    self.assertEqual(result.specs,((2,4),))
                    lo,hi=np.asarray(result.bounds_um)
                    self.assertAlmostEqual(hi[1]-lo[1],.8 if scale_width else .4)
                    # Custom extensions scale with the path geometry.
                    self.assertAlmostEqual(hi[0]-lo[0],length*2 if ends!="extended" or scale_width else 4.4)
                    self.assertEqual(result.labels[0][:3],("port",9,5))
                    np.testing.assert_allclose(result.labels[0][3],(3,2))
        lib=gdstk.Library();c=lib.new_cell("TOP")
        c.add(gdstk.FlexPath([(0,0),(2,0)],.4,ends="round",simple_path=True))
        result=sRCWA.readGDS(self.write(lib),Tolerance=1e-5)
        area=sum(gdstk.Polygon(p.vertices).area() for p in result.polygons)
        self.assertAlmostEqual(area,.8+np.pi*.2**2,delta=1e-4)

    def test_box_record_and_high_layer_datatype(self):
        lib,top=self.box()
        top.polygons[0].layer=40000;top.polygons[0].datatype=50000
        self.write(lib)
        def change(data,offset,length,kind,cell):
            if kind==8:data[offset+2]=45
            if kind==14:data[offset+2]=46
        rewrite(self.path,change)
        result=sRCWA.readGDS(self.path)
        self.assertEqual(result.specs,((40000,50000),))
        np.testing.assert_allclose(result.bounds_um,((0,0),(2,1)))

    def test_window_then_global_transform(self):
        lib,_=self.box()
        result=sRCWA.readGDS(self.write(lib),Window=(.5,0,1.5,1),Center="window",
                            Scale=2,Angle=90,Offset=(3,4),Layers=[(7,3)])
        np.testing.assert_allclose(result.bounds_um,((2,3),(4,5)))
        self.assertAlmostEqual(result.precision_m,1e-9)
        self.assertAlmostEqual(result.precision_um,.002)

    def test_multiple_tops_filtering_child_selection_and_empty_windows(self):
        lib,_=self.box();lib.new_cell("OTHER").add(gdstk.rectangle((0,0),(1,1),layer=2))
        self.write(lib)
        with self.assertRaisesRegex(ValueError,"Cell explicitly"):sRCWA.readGDS(self.path)
        self.assertEqual(sRCWA.readGDS(self.path,Cell="TOP").specs,((7,3),))
        for options in ({"Cell":"missing"},{"Cell":"TOP","Layers":[(1,0)]},
                        {"Cell":"TOP","Window":(10,10,11,11)}):
            with self.assertRaises(ValueError):sRCWA.readGDS(self.path,**options)

    def test_magnification_below_database_grid_retains_optical_geometry(self):
        lib=gdstk.Library();leaf=lib.new_cell("LEAF")
        leaf.add(gdstk.rectangle((0,0),(.01,.01),layer=1))
        top=lib.new_cell("TOP");top.add(gdstk.Reference(leaf,magnification=.001))
        layout=sRCWA.readGDS(self.write(lib))
        self.assertAlmostEqual(layout.precision_um,1e-6)
        sim=self.simulation()
        report=layout.applyTo(sim,{(1,0):("slab","ridge")})
        self.assertEqual(report["polygons"],1)
        self.assertEqual(sim.materialAt((.000005,.000005,.1))["material"],"ridge")

    def test_strict_geometry_records_metadata_and_extreme_tolerance(self):
        lib,_=self.box();self.write(lib);original=self.path.read_bytes()
        records=[];offset=0
        while offset<len(original):
            length=int.from_bytes(original[offset:offset+2],"big")
            records.append(original[offset:offset+length]);offset+=length
        units=next(r for r in records if r[2]==3)
        moved=[r for r in records if r[2]!=3]
        moved.insert(-1,units)
        self.path.write_bytes(b"".join(moved))
        with self.assertRaisesRegex(ValueError,"UNITS must precede"):sRCWA.readGDS(self.path)
        # Legal GENERATIONS metadata is explicitly recorded and omitted from
        # geometry decoding, rather than triggering an upstream warning.
        pos=0
        while original[pos+2]!=5:pos+=int.from_bytes(original[pos:pos+2],"big")
        self.path.write_bytes(original[:pos]+struct.pack(">HBBH",6,34,2,3)+original[pos:])
        self.assertIn(34,sRCWA.readGDS(self.path).ignored_records)
        self.path.write_bytes(original)
        def unclose(data,offset,length,kind,cell):
            if kind==16:struct.pack_into(">i",data,offset+length-8,123)
        rewrite(self.path,unclose)
        with self.assertRaisesRegex(ValueError,"closed"):sRCWA.readGDS(self.path)
        lib=gdstk.Library();top=lib.new_cell("TOP")
        top.add(gdstk.FlexPath([(0,0),(1,0)],.2,ends="round",simple_path=True))
        self.write(lib)
        with self.assertRaisesRegex(ValueError,"MaxVertices"):sRCWA.readGDS(self.path,Tolerance=1e-30)
        def zero_width(data,offset,length,kind,cell):
            if kind==15:struct.pack_into(">i",data,offset+4,0)
        rewrite(self.path,zero_width)
        with self.assertRaisesRegex(ValueError,"zero-width"):sRCWA.readGDS(self.path)

    def test_optional_dependency_is_lazy_and_errors_are_actionable(self):
        from sRCWA.gds import _backend
        with patch.dict("sys.modules",{"gdstk":None}):
            with self.assertRaisesRegex(ImportError,r"sRCWA\[gds\]"):_backend()
        lib,_=self.box();layout=sRCWA.readGDS(self.write(lib))
        for options in ({"Center":"window"},{"Scale":-1},{"Offset":(np.nan,0)},
                        {"Window":(1,0,0,1)},{"Layers":[]},{"MaxInstances":0}):
            with self.assertRaises(ValueError):sRCWA.readGDS(self.path,**options)
        with self.assertRaises(ValueError):layout.applyTo(self.simulation(),{(7,3):"ab"})

    def test_malformed_cycles_unresolved_and_expansion_limits(self):
        lib,_=self.box();self.write(lib);original=self.path.read_bytes()
        for data in (b"abc", original[:-3], original+b"garbage", b"\x00\x03\x00\x02"):
            self.path.write_bytes(data)
            with self.assertRaises(ValueError):sRCWA.readGDS(self.path)
        self.path.write_bytes(original)
        with self.assertRaisesRegex(ValueError,"MaxFileBytes"):sRCWA.readGDS(self.path,MaxFileBytes=10)
        lib=gdstk.Library();a=lib.new_cell("A");b=lib.new_cell("B")
        a.add(gdstk.Reference(b));b.add(gdstk.Reference(a));self.write(lib)
        with self.assertRaisesRegex(ValueError,"cyclic"):sRCWA.readGDS(self.path,Cell="A")
        lib=gdstk.Library();a=lib.new_cell("A");a.add(gdstk.Reference("MISSING"));self.write(lib)
        with self.assertRaises((ValueError,RuntimeWarning)):sRCWA.readGDS(self.path,Cell="A")
        lib,leaf=self.box();top=lib.new_cell("ARRAY");top.add(gdstk.Reference(leaf,columns=100,rows=100,spacing=(3,3)))
        self.write(lib)
        with self.assertRaisesRegex(ValueError,"MaxInstances"):sRCWA.readGDS(self.path,MaxInstances=20)
        with self.assertRaisesRegex(ValueError,"MaxPolygons"):sRCWA.readGDS(self.path,MaxPolygons=2)
        with self.assertRaisesRegex(ValueError,"MaxPolygons/MaxVertices"):sRCWA.readGDS(self.path,MaxVertices=5)

    def simulation(self):
        sim=sRCWA.new(Lattice=(1.,1.),Orders=(2,0))
        sim.setMaterial("ridge",4.)
        sim.addLayer("slab",.23,"Air")
        sim.setExcitationPlanewave((19.,0.))
        return sim

    def test_import_matches_hand_built_rcwa_fourier_spectrum_and_prepared(self):
        lib=gdstk.Library();top=lib.new_cell("GRATING")
        top.add(gdstk.rectangle((-.2,-.5),(.2,.5),layer=1,datatype=7))
        imported=self.simulation();manual=self.simulation()
        manual.setRegionRectangle("slab","ridge",Center=(0,0),Angle=0,Halfwidths=(.2,.5))
        report=imported.GDS(self.write(lib),{(1,7):("slab","ridge")})
        self.assertEqual(report["polygons"],1)
        expected=manual.spectrum([.73,.81],("TE","TM"),Workers=1)
        actual=imported.spectrum([.73,.81],("TE","TM"),Workers=1)
        for key in ("R","T"):np.testing.assert_allclose(actual[key],expected[key],atol=3e-12,rtol=0)
        native=imported.layerFourierMatrices("slab",Wavelength=.73)
        reference=manual.layerFourierMatrices("slab",Wavelength=.73)
        for tensor in ("eps","mu","li_eps_q","li_mu_q"):
            for component in native[tensor]:
                np.testing.assert_allclose(native[tensor][component],reference[tensor][component],atol=2e-13,rtol=0)
        self.assertEqual(imported.materialAt((0,0,.1))["material"],"ridge")
        snapshot=imported.prepareStack(Wavelength=.73)
        result=snapshot.spectrum(Polarizations=("TE","TM"))
        baseline=manual.prepareStack(Wavelength=.73).spectrum(Polarizations=("TE","TM"))
        for key in ("R","T"):np.testing.assert_allclose(result[key],baseline[key],atol=3e-12,rtol=0)
        archive=Path(self.temporary.name)/"imported.rcwa"
        snapshot.save(archive)
        restored=sRCWA.PreparedStack.load(archive).spectrum(Polarizations=("TE","TM"))
        for key in ("R","T"):np.testing.assert_allclose(restored[key],baseline[key],atol=3e-12,rtol=0)
        # A successful replacement invalidates the live Fourier cache without
        # mutating the already-prepared geometry snapshot.
        top.polygons[0].scale(.5)
        imported.GDS(self.write(lib),{(1,7):("slab","ridge")},Replace=True)
        changed=imported.spectrum([.73],("TE","TM"),Workers=1)
        self.assertGreater(np.max(abs(changed["R"]-result["R"])),1e-5)
        np.testing.assert_array_equal(snapshot.spectrum(Polarizations=("TE","TM"))["R"],result["R"])

    def test_holes_overlap_precedence_and_replace_are_preserved(self):
        lib=gdstk.Library();top=lib.new_cell("HOLE")
        ring=gdstk.boolean(gdstk.rectangle((-.4,-.4),(.4,.4)),gdstk.rectangle((-.1,-.1),(.1,.1)),"not",layer=1)
        top.add(*ring,gdstk.rectangle((.2,-.05),(.35,.05),layer=2))
        layout=sRCWA.readGDS(self.write(lib))
        sim=self.simulation();sim.setMaterial("other",9.)
        sim.setRegionRectangle("slab","other",Center=(0,0),Angle=0,Halfwidths=(.49,.49))
        layout.applyTo(sim,{(1,0):("slab","ridge"),(2,0):("slab","other")},Replace=True)
        for xy,material in (((0,0),"Air"),((.3,.2),"ridge"),((.3,0),"other"),((.45,0),"Air")):
            self.assertEqual(sim.materialAt((*xy,.1))["material"],material)

    def test_multilayer_application_is_atomic_including_late_native_validation(self):
        sim=self.simulation();sim.addLayer("second",.1,"Air")
        initial=sim.spectrum([.73],("TE",),Workers=1)
        valid={"Layer":"slab","Material":"ridge","Vertices":[(-.2,-.5),(.2,-.5),(.2,.5),(-.2,.5)]}
        for invalid in ({**valid,"Layer":"unknown"},{**valid,"Material":"unknown"},
                        {**valid,"Layer":"second","Vertices":[(0,0),(1,0),(2,0)]}):
            with self.assertRaises(ValueError):sim.setRegionPolygons([valid,invalid],Replace=True)
            result=sim.spectrum([.73],("TE",),Workers=1)
            np.testing.assert_array_equal(result["R"],initial["R"])
        sim.setRegionPolygons([valid,{**valid,"Layer":"second"}],Replace=True)
        self.assertEqual(sim.materialAt((0,0,.25))["material"],"ridge")

    @unittest.skipUnless(importlib.util.find_spec("klayout"),"optional independent KLayout oracle")
    def test_geometry_matches_independent_klayout_reader(self):
        import klayout.db as kdb
        lib=gdstk.Library();leaf=lib.new_cell("LEAF")
        leaf.add(gdstk.rectangle((0,0),(1,2),layer=1))
        leaf.add(gdstk.FlexPath([(2,0),(2,1),(3,1)],.2,layer=1,ends="extended",simple_path=True))
        top=lib.new_cell("TOP");top.add(gdstk.Reference(leaf,(3,4),rotation=np.pi/2,
                                      x_reflection=True,magnification=2,columns=2,rows=2,spacing=(5,7)))
        result=sRCWA.readGDS(self.write(lib),Tolerance=1e-5)
        other=kdb.Layout();other.read(str(self.path))
        expected=kdb.Region(other.top_cell().begin_shapes_rec(other.layer(1,0)))
        actual=kdb.Region()
        for polygon in result.polygons:
            pts=[kdb.Point(round(x/other.dbu),round(y/other.dbu)) for x,y in polygon.vertices]
            actual.insert(kdb.Polygon(pts))
        self.assertTrue((actual^expected).is_empty())


if __name__=="__main__":unittest.main()
