from __future__ import annotations

from . import _backend, extDir


def _snapshot(prepared) -> dict:
    """Small, fixed physical observations shared by the archive regression."""
    import numpy as np

    scattering = prepared.getSParameters()
    incident = prepared.getIncidentSpectrum()
    loss = prepared.getLayerAbsorption(Quadrature=(3, 3, 5))
    return dict(
        names=np.asarray(prepared.layer_names),
        thicknesses=prepared.thicknesses_um,
        scattering=scattering["value_re"] + 1j * scattering["value_im"],
        fields=prepared.getFieldGrid(
            Plane="xz", Bounds=((-0.37, 0.31), (0.03, 0.47)), Points=(4, 7),
            fixed_um=0.03, Components=["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"],
        )["values"],
        spectrum=np.array([incident[key] for key in ("R0", "T0", "R", "T", "A")]),
        excitation=np.array([incident["excitation"][key]
                             for key in ("sAmplitude", "pAmplitude", "FromBottom")]),
        order=np.asarray(incident["excitation"]["Order"]),
        loss=np.array([[row[key] for key in ("absorbed", "volume_integral", "integration_residual")]
                       for row in loss]),
        flux=prepared.getPowerFlux(0, zOffset=0.03),
        density=prepared.getPowerDensity((0.03, 0.02, 0.1))["Poynting"],
    )


def _test_group_velocity() -> None:
    import tempfile
    from pathlib import Path

    import numpy as np

    from . import new

    wavelength, period = 1.37, np.array([1.2, 1.1])
    k0 = 2 * np.pi / wavelength
    omega = k0 * 299792458e6
    wp = 0.6 * omega
    bloch = np.array([.13, -.07])
    for gamma in (0, .015 * omega):
        sim = new(Lattice=period, Orders=(0, 0))
        sim.setMaterialModel("film", "Drude",
                             dict(eps_inf=2.8, wp_rad_s=wp, gamma_rad_s=gamma))
        sim.addLayer("film", .2, "film")
        velocity = sim.getGroupVelocity(BlochVector=bloch, Wavelength=wavelength)
        denominator = omega**2 + 1j * gamma * omega
        epsilon = 2.8 - wp**2 / denominator
        slope = wp**2 * (2 * omega + 1j * gamma) / denominator**2
        wavevectors = np.empty((len(velocity["effective_indices"]), 3), dtype=complex)
        wavevectors[:, :2] = 2 * np.pi * bloch / period
        wavevectors[:, 2] = k0 * np.asarray(velocity["effective_indices"])
        expected = wavevectors / (k0 * (epsilon + .5 * omega * slope))
        assert all(velocity["derivative_valid"])
        assert set(velocity["status"]) == {"ok" if gamma == 0 else "complex_dispersion"}
        np.testing.assert_allclose(velocity["dispersion_velocity_over_c"], expected, atol=2e-7)
        if gamma == 0:
            np.testing.assert_allclose(velocity["group_velocity_over_c"], expected, atol=2e-7)
        else:
            assert np.isnan(velocity["group_velocity_over_c"]).all()

    sim = new(Lattice=(1, 1), Orders=(1, 0))
    sim.setSymmetry(Automatic=False)
    sim.setMaterial("ridge", 2.25)
    sim.addLayer("grating", .2, "Air")
    sim.setRegionRectangle("grating", "ridge", (0, 0), 0, (.2, .5))
    expected = sim.getGroupVelocity(BlochVector=bloch, Wavelength=wavelength)
    with tempfile.TemporaryDirectory(prefix="sRCWA-band-test-") as directory:
        sim.setScatteringMemory(BudgetBytes=4096, Directory=directory, BlockSize=4)
        actual = sim.getGroupVelocity(BlochVector=bloch, Wavelength=wavelength)
        # One central assembly plus twelve perturbed pencils must all spill.
        assert sim.getComputationInfo()["disk_cascades"] >= 13
        assert not list(Path(directory).iterdir())
        np.testing.assert_array_equal(actual["derivative_valid"], expected["derivative_valid"])
        assert all(actual["derivative_valid"])
        np.testing.assert_allclose(actual["dispersion_velocity_over_c"],
                                   expected["dispersion_velocity_over_c"], atol=2e-7)


def _test_mapped_fields() -> None:
    import numpy as np
    from . import new, MappedStack, CoordinateMap, MappedFieldSolution

    sim = new(Lattice=(1, 1), Orders=(0, 0))
    sim.setMaterial("glass", (1.7 + .12j)**2)
    for name, material in (("top", "Air"), ("film", "glass"), ("bottom", "Air")):
        sim.addLayer(name, .23 if name == "film" else 0, material)
    tensors = [sim.getLayerFourierMatrices(name, .81) for name in ("top", "film", "bottom")]
    stack = MappedStack(tensors, period=(1, 1), wavelength=.81)
    top = np.linalg.solve(stack.modes[0].vectors, [1, 0, 0, 1])[:2]
    bottom = np.array([.2 + .1j, -.3 + .05j])
    scattering = stack.scattering([.23])
    solved = stack.solve([.23], top=top, bottom=bottom)
    assert isinstance(solved, MappedFieldSolution)
    np.testing.assert_allclose(solved.reflected[:, 0],
                               scattering["S11"] @ top + scattering["S12"] @ bottom, atol=1e-12)
    np.testing.assert_allclose(solved.transmitted[:, 0],
                               scattering["S21"] @ top + scattering["S22"] @ bottom, atol=1e-12)
    del stack
    points = np.array([[0, 0, -.1], [.1, -.2, .1], [.05, .02, .3]])
    fields = solved.fields(points, physical_coordinates=True)
    assert fields.shape == (3, 6)
    expected = .5 * np.cross(fields[:, :3], fields[:, 3:].conj()).real
    np.testing.assert_allclose(solved.poynting(points), expected, atol=1e-12)
    np.testing.assert_allclose(solved.flux(points, [1, 2, 3], normal=(0, 0, -2)),
                               -np.dot([1, 2, 3], expected[:, 2]), atol=1e-12)
    assert solved.fields([]).shape == (0, 6)
    for action in (lambda: solved.fields([[0, 0, np.nan]]),
                   lambda: solved.flux(points, [1]),
                   lambda: solved.flux(points, [1, 1, 1], normal=(0, 0, 0))):
        with np.testing.assert_raises(ValueError):
            action()
    vacuum = MappedStack([tensors[0]] * 3, period=(1, 1), wavelength=.81)
    currents = np.array([[1, 0, 0, 0]], dtype=complex)
    radiated = vacuum.solve([.23], sheets=[dict(z=.1, currents=currents)])
    currents[:] = 0  # The solved snapshot must own its excitation.
    plane = [[0, 0, .1]]
    below = radiated.fields(plane)
    above = radiated.fields(plane, upper_trace=True)
    np.testing.assert_allclose(below, [[-.5, 0, 0, 0, -.5, 0]], atol=1e-12)
    np.testing.assert_allclose(above, [[-.5, 0, 0, 0, .5, 0]], atol=1e-12)
    np.testing.assert_allclose(radiated.poynting(plane, upper_trace=True), [[0, 0, -.125]], atol=1e-12)
    np.testing.assert_allclose(radiated.flux(plane, [1]) -
                               radiated.flux(plane, [1], upper_trace=True), .25, atol=1e-12)
    incident = vacuum.solve([.23], top=top, bottom=bottom)
    mixed = vacuum.solve([.23], top=top, bottom=bottom,
                         sheets=[dict(z=.1, currents=[[1, 0, 0, 0]])])
    np.testing.assert_allclose(mixed.fields(points), incident.fields(points) + radiated.fields(points), atol=1e-12)
    for sheet in (dict(z=-.1, currents=[[1, 0, 0, 0]]),
                  dict(z=.3, currents=[[1, 0, 0, 0]]),
                  dict(z=np.nan, currents=[[1, 0, 0, 0]]),
                  dict(z=.1, currents=[[1, 0, 0, 0, 0]]),
                  dict(z=.1, currents=[[np.nan, 0, 0, 0]]),
                  dict(z=.1, currents=[1, 0, 0, 0]),
                  dict(z=.1, currents=[[1, 0, 0, 0]], unknown="Air"),
                  dict(z=.1), [1, 0, 0, 0]):
        with np.testing.assert_raises(ValueError):
            vacuum.solve([.23], sheets=[sheet])
    sim.setHarmonicOrders(1, 0)
    tensors = [sim.getLayerFourierMatrices(name, .81) for name in ("top", "film", "bottom")]
    for strength in (0, .6):
        mapping = CoordinateMap(1, .5, .25, strength)
        stack = MappedStack(tensors, period=(1, 1), wavelength=.81, maps=(mapping, None))
        current = np.zeros((3, 4), dtype=complex)
        current[:, 0] = [.1, .2j, -.3]
        solved = stack.solve([.23], top=[1, 0, 0, 0, 0, 0], sheets=[dict(z=.1, currents=current)])
        assert np.isfinite(solved.fields(points)).all()
        if strength == 0:
            transformed = points.copy()
            transformed[:, 0] = mapping.numerical(points[:, 0])
            np.testing.assert_allclose(solved.fields(points, physical_coordinates=True),
                                       solved.fields(transformed), atol=1e-12)
        else:
            with np.testing.assert_raises(ValueError):
                solved.poynting(points)


def _test_native_extensions() -> None:
    """Fixed analytic checks for the native mapped and material workflows."""
    import numpy as np

    from . import (new, MappedStack, mappedBalance, ResonanceProblem,
                   uniformFourier, catalogMaterial, materialCatalog, root,
                   tensors, tensorsBatch, epsRatio)

    sim = new(Lattice=(1, 1), Orders=(0, 0))
    sim.setMaterial("film", 2+.3j, 1.2+.1j)
    for name, height, material in (("top", 0, "Air"), ("film", .3, "film"),
                                   ("bottom", 0, "Air")):
        sim.addLayer(name, height, material)
    fourier = [sim.getLayerFourierMatrices(name, .73) for name in ("top", "film", "bottom")]
    stack = MappedStack(fourier, period=(1, 1), wavelength=.73, reconstruction="Continuous")
    projected = stack.projectIncident([[0, 0]], [[1, 0, 0, 1]])
    assert projected["rank"] == 2 and projected["relative_residual"] < 1e-12
    solved = stack.solve([.3], top=projected["coefficients"][:, 0],
                         sheets=[dict(z=.13, currents=[[.1, 0, 0, .2j]])])
    balance = mappedBalance(solved, ((-.5, .5), (-.5, .5), (0, .3)), order=(2, 2, 20))
    assert balance["electric"] > 0 and balance["magnetic"] > 0
    assert abs(balance["residual"]) < 2e-12 and len(balance["intervals"]) == 2
    with np.testing.assert_raises(ValueError):
        mappedBalance(solved, ((0, 1), (0, 1), (.3, 0)))

    eps = np.diag([4., 4.41, 4.])
    analytic = 2*np.pi-1j*np.log(3)
    modes, problems = [], []
    for subdivisions in (1, 3):
        problem = ResonanceProblem([lambda k: uniformFourier(eps)], [.5],
                                   reference_k0=6., subdivisions=subdivisions)
        mode = problem.solve(analytic+.01)
        np.testing.assert_allclose(mode.k0, analytic, atol=2e-10)
        assert mode.residual < 1e-12
        modes.append(mode)
        problems.append(problem)
    points = [[0, 0, .1], [0, 0, .3]]
    np.testing.assert_allclose(modes[0].qnmFields(points)**2,
                               modes[1].qnmFields(points)**2, atol=2e-9)
    rhs = np.zeros(modes[0].matching_size, dtype=complex)
    rhs[0] = 1
    residue = modes[0].residue(rhs)
    err1 = np.linalg.norm(1e-3*np.linalg.solve(problems[0].matrix(analytic+1e-3), rhs)-residue)
    err2 = np.linalg.norm(1e-4*np.linalg.solve(problems[0].matrix(analytic+1e-4), rhs)-residue)
    assert err2 < err1/5

    def dispersive(k):
        return 4+.5/(9-k*k-.1j*k)
    expected = root(lambda k: 1-((np.sqrt(dispersive(k))-1)/(np.sqrt(dispersive(k))+1))**2*
                    np.exp(1j*np.sqrt(dispersive(k))*k), analytic)
    assert expected.converged
    problem = ResonanceProblem([lambda k: uniformFourier(np.diag([dispersive(k), 4.41, 4.]))],
                               [.5], reference_k0=6., subdivisions=2)
    mode = problem.solve(expected.root+.01)
    np.testing.assert_allclose(mode.k0, expected.root, atol=2e-9)
    assert np.isfinite(mode.qnm_normalization)

    assert len(materialCatalog()) == 19
    silica = catalogMaterial("SiO2-Malitson")
    np.testing.assert_allclose(silica.index(.5876), 1.4584623420532408, atol=1e-12)
    anchors = {"Ag-Johnson": (1.07+1.212j, .24+14.08j),
               "Au-Johnson": (1.28+1.188j, .92+13.78j),
               "Al-Freesnell": (.995+.002j, 98.595+203.701j)}
    for name in materialCatalog()[9:]:
        material = catalogMaterial(name)
        waves = np.asarray(material.wavelength_um)
        expected_index = np.asarray(material.n) + 1j*np.asarray(material.k)
        assert material.metadata()["samples"] == (132 if name == "Al-Freesnell" else 49)
        if name in anchors:
            np.testing.assert_allclose(expected_index[[0, -1]], anchors[name], rtol=0, atol=1e-13)
        np.testing.assert_allclose(material.index(waves), expected_index, rtol=0, atol=1e-14)
        middle = (waves[:-1]+waves[1:])/2
        np.testing.assert_allclose(material.index(middle),
                                   (expected_index[:-1]+expected_index[1:])/2, atol=2e-14)
        with np.testing.assert_raises(ValueError):
            material.index(waves[0]/2)
        with np.testing.assert_raises(ValueError):
            material.epsilonK0(6-.1j)
        installed = new(Lattice=(1, 1), Orders=(0, 0))
        material.install(installed, "metal")
        installed.addLayer("top", 0, "Air")
        installed.addLayer("metal", .03, "metal")
        installed.addLayer("bottom", 0, "Air")
        direct = new(Lattice=(1, 1), Orders=(0, 0))
        direct.setMaterial("metal", material.epsilon(.6))
        direct.addLayer("top", 0, "Air")
        direct.addLayer("metal", .03, "metal")
        direct.addLayer("bottom", 0, "Air")
        installed_s = installed.getSParameters(.6)
        direct_s = direct.getSParameters(.6)
        np.testing.assert_array_equal(installed_s["block"], direct_s["block"])
        np.testing.assert_allclose(installed_s["value_re"]+1j*installed_s["value_im"],
                                   direct_s["value_re"]+1j*direct_s["value_im"], atol=2e-12)
    batch = tensorsBatch("WSM", [.7, .8])
    np.testing.assert_allclose(batch["epsilon"][0], tensors("WSM", .7)["epsilon"])
    np.testing.assert_allclose(epsRatio("WSM", [.7, .8]),
                               abs(batch["epsilon"][:, 0, 2])/abs(batch["epsilon"][:, 0, 0]))


def _self_test() -> None:
    """Exercise public Python workflows; runnable from both source and wheels."""
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    import numpy as np

    from . import new, PreparedStack, converge

    _test_group_velocity()
    _test_mapped_fields()
    _test_native_extensions()

    def build(orders=(1, 1)):
        sim = new(Lattice=(1, 1.2), Orders=orders)
        sim.setMaterial("air", 1)
        sim.setMaterial("fill", 3 + 0.1j)
        sim.setSuperstrate("air")
        sim.setSubstrate("air")
        sim.setFieldReconstruction("Continuous")
        sim.setSymmetry(Automatic=False)
        sim.setExcitationPlanewave((11, 23), 0.8 + 0.2j, 0.3j, FromBottom=True, Order=(1, 0))
        return sim

    def pattern(sim, name, thickness, center=(0, 0)):
        sim.addLayer(name, thickness, "air")
        sim.setRegionRectangle(name, "fill", Center=center, Angle=0, Halfwidths=(0.2, 0.3))

    sim = build()
    pattern(sim, "pattern", 0.2)
    sim.addLayer("gap", 0.08, "air")
    base = sim.prepareStack(Wavelength=0.71)
    shifts = [(0.13, -0.17), (0, 0), (-0.21, 0.11)]
    shifted = base.withProfile(["pattern", "gap", "pattern"], [0.2, 0.08, 0.22], Shifts=shifts)
    modules = [dict(Textures=["pattern", "gap"], Thicknesses=[0.2, 0.08], Shift=shifts[0]),
               dict(Textures=["pattern"], Thicknesses=[0.22], Shift=shifts[2])]
    expanded = base.withModules(modules)
    direct = build()
    pattern(direct, "first", 0.2, shifts[0])
    direct.addLayer("gap", 0.08, "air")
    pattern(direct, "last", 0.22, shifts[2])
    expected = _snapshot(direct.prepareStack(Wavelength=0.71))
    actual = _snapshot(shifted)
    for result in (actual, _snapshot(expanded)):
        for key in expected.keys() - {"names"}:
            np.testing.assert_allclose(result[key], expected[key], rtol=2e-8, atol=2e-9, err_msg=key)
    scattering = base.getModuleSParameters(modules)
    np.testing.assert_allclose(scattering["value_re"] + 1j * scattering["value_im"],
                               actual["scattering"], rtol=2e-8, atol=2e-9)
    assert shifted.modal_basis_builds == expanded.modal_basis_builds == 0
    named = base.withProfile(["gap"], [0.5], SuperstrateTexture="Substrate", SubstrateTexture="Superstrate")
    np.testing.assert_allclose(named.getIncidentSpectrum()["T"], 1, atol=1e-12)

    power_sim = new(Lattice=(1.2, 0.9), Orders=(0, 0))
    power_sim.setMaterial("loss", 2 + 0.15j)
    power_sim.addLayer("film", 1, "loss")
    illumination = dict(Waves=[dict(KParallel=(0, 0), Electric=(1, 0))])
    loss = power_sim.getExcitedLayerAbsorption(illumination, Wavelength=1.37,
                                              Quadrature=(4, 4, 20), ReturnDensity=True)[0]
    np.testing.assert_allclose(loss["absorbed"], loss["volume_integral"], atol=1e-11)
    assert np.isnan(loss["fraction"]) and loss["loss_density"].shape == (20, 4, 4)
    doubled = dict(Waves=illumination["Waves"] * 2)
    stronger = power_sim.getExcitedLayerAbsorption(doubled, Wavelength=1.37, Quadrature=(4, 4, 20))[0]
    np.testing.assert_allclose(stronger["absorbed"], 4 * loss["absorbed"], atol=1e-11)
    power = power_sim.getExcitedPowerDensity(illumination, [(0, 0, 0.3), (0.1, 0.2, 0.7)], Wavelength=1.37)
    assert power["Poynting"].shape == (2, 3) and power["loss"].shape == (2,)
    assert np.all(power["loss"] > 0)

    tensor_sim = new(Lattice=(1, 1), Orders=(1, 1))
    epsilon = np.array([[3 + .12j, .23 + .07j, .21],
                        [.23 - .07j, 2.5 + .1j, -.19], [.21, -.19, 2 + .08j]])
    mu = np.array([[1.3 + .03j, .08 + .02j, -.06],
                   [.08 - .02j, 1.2 + .04j, .05], [-.06, .05, 1.1 + .02j]])
    tensor_sim.setMaterial("tensor", epsilon, mu)
    tensor_sim.addLayer("film", .3, "Vacuum")
    tensor_sim.setRegionRectangle("film", "tensor", (.03, -.02), 0, (.225, .275))
    tensor_sim.setFieldReconstruction("Continuous")
    for truncation in ("Parallelogramic", "Circular", "Parallelogramic"):
        tensor_sim.setHarmonicOrders(1, 1, Truncation=truncation)
        count = len(tensor_sim.getHarmonicBasis())
        assert count == (5 if truncation == "Circular" else 9)
        metadata = tensor_sim.getLayerFourierMatrices("film", Wavelength=.83)["metadata"]
        assert metadata["harmonic_count"] == count
        for sequence in ("YThenX", "XThenY"):
            tensor_sim.setFourierConvergenceOptions(LiOrder=sequence)
            tensor_loss = tensor_sim.getExcitedLayerAbsorption(
                illumination, Wavelength=.83, Quadrature=(8, 8, 12))[0]
            np.testing.assert_allclose(tensor_loss["volume_integral"], tensor_loss["absorbed"], atol=1e-10)
            assert tensor_loss["volume_integral"] > 0

    with tempfile.TemporaryDirectory(prefix="sRCWA-self-test-") as directory:
        archive, reference = Path(directory) / "stack.rcwa", Path(directory) / "reference.npz"
        shifted.save(str(archive))
        np.savez(reference, **actual)
        subprocess.run([sys.executable, "-B", "-c", """
import sys
import numpy as np
from sRCWA import PreparedStack
from sRCWA.__main__ import _snapshot
actual = _snapshot(PreparedStack.load(sys.argv[1]))
with np.load(sys.argv[2], allow_pickle=False) as expected:
    for key in expected.files:
        if key == 'names':
            np.testing.assert_array_equal(actual[key], expected[key])
        else:
            np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=1e-12, err_msg=key)
""", str(archive), str(reference)], check=True, timeout=90)
        corrupted = bytearray(archive.read_bytes())
        corrupted[-1] ^= 1
        archive.write_bytes(corrupted)
        with np.testing.assert_raises((ValueError, RuntimeError)):
            PreparedStack.load(str(archive))

    # Analytic air slab: more retained orders must preserve unit transmission.
    def measure(order):
        uniform = new(Lattice=(1, 1.2), Orders=(order, order))
        uniform.addLayer("air", 0.2, "Air")
        row = uniform.getSpectrum(np.array([0.71]), ["TE"], Workers=1)
        return dict(R=row["R"], T=row["T"])

    report = converge(measure, [0, 1, 2], atol=1e-10, rtol=1e-9)
    assert report["converged"] and len(report["history"]) == 3
    np.testing.assert_allclose(report["values"]["T"], 1, atol=1e-12)
    drift = converge(lambda n: dict(value=0.06 * n), range(5), atol=0.1, rtol=0)
    assert not drift["converged"] and len(drift["history"]) == 5
    buffer = np.zeros(2)

    def reused_buffer(level):
        buffer[:] = level["order"]
        level["order"] = -1
        return dict(field=buffer.astype(complex) + 1j, reused=buffer)

    history = converge(reused_buffer, [dict(order=i) for i in range(3)])["history"]
    np.testing.assert_array_equal(history[0]["values"]["reused"], 0)
    assert history[0]["level"] == dict(order=0)
    for evaluate in (lambda i: {}, lambda i: {"x": []}, lambda i: {"x": np.nan},
                     lambda i: {"x": np.zeros(i + 1)}, lambda i: {str(i): 1},
                     lambda i: {"x": "invalid"}):
        with np.testing.assert_raises(ValueError):
            converge(evaluate, range(3))
    for action in (lambda: base.withProfile(["missing"], [0.1]),
                   lambda: shifted.withProfile(["pattern"], [0.1]),
                   lambda: base.withProfile(["pattern"], [0.1], Shifts=[(np.nan, 0)]),
                   lambda: base.withProfile(["pattern"], [0.1], Shifts=[(0, 0), (0, 0)])):
        with np.testing.assert_raises((ValueError, IndexError)):
            action()
    print("Python regressions passed: shifted profiles/modules, fields/loss, coherent incidence, "
          "cross-process archives, coherent power, coupled 2D continuous fields, "
          "dispersive group velocity, mapped fields/flux, cascade budgets, convergence and validation")


def _convergence():
    """Fixed-sample scientific refinements; no output files are created."""
    import numpy as np
    from . import new, ResonanceProblem, uniformFourier, converge

    def curved(level, exterior_only=False):
        order, grid = level
        sim = new(Lattice=(1, 1.1), Orders=(order, order))
        eps = np.array([[2.1+.06j, .08j, .03], [-.08j, 2.3+.05j, .02j],
                        [.03, -.02j, 2.2+.07j]])
        sim.setMaterial("tensor", eps)
        sim.addLayer("pattern", .17, "Air")
        sim.setRegionEllipse("pattern", "tensor", Center=(.04, -.03), Angle=23, Radii=(.25, .17))
        sim.setGeometrySampling(grid, grid)
        sim.setFieldReconstruction("Continuous")
        sim.setExcitationPlanewave((13., 21.), 1, .3j)
        spectrum = sim.getSpectrum(np.array([1.37]), ["TE"], Workers=1)
        points = ([ [.04, -.03, -.15], [.41, .39, .4] ] if exterior_only else
                  [ [.04, -.03, .08], [.41, .39, .1] ])
        field = sim.getExcitedFields({"Waves": [{"KParallel": (.08, .11), "Electric": (1, .3j)}]},
                                    points, Wavelength=1.37)
        return dict(R=spectrum["R"], T=spectrum["T"], field=field)

    reports = {}
    reports["coupled_rotated_ellipse_geometry"] = converge(curved,
        [(3, n) for n in (40, 64, 96, 144, 216)], atol=3e-3, rtol=1e-2, stop_on_convergence=False)
    reports["coupled_rotated_ellipse_harmonics_exterior"] = converge(
        lambda level: curved(level, exterior_only=True),
        [(n, 216) for n in (2, 3, 4, 5, 6, 7, 8)],
        atol=3e-3, rtol=1e-2, stop_on_convergence=False)

    index, height = 20., .5
    analytic = 2*np.pi-1j*np.log((index+1)/(index-1))/(index*height)
    def pole(segments):
        problem = ResonanceProblem([lambda k: uniformFourier(np.diag([index**2, 19.3**2, index**2]))],
                                   [height], reference_k0=6., subdivisions=segments)
        mode = problem.solve(analytic+.0002)
        np.testing.assert_allclose(mode.k0, analytic, atol=3e-10)
        normalized = mode.qnmFields([[0, 0, .123], [0, 0, .347]])
        # Squared fields eliminate the unavoidable QNM +/- sign.
        return dict(pole=mode.k0, Q=mode.quality_factor, field_squared=normalized**2)
    reports["high_Q_pole_and_normalization"] = converge(pole, [1, 2, 4], atol=2e-8, rtol=2e-7)
    for name, report in reports.items():
        print(name, "converged="+str(report["converged"]),
              "levels="+str([row["level"] for row in report["history"]]))
        print("  final changes:", {key: value for key, value in report["history"][-1].items()
                                   if key not in ("values", "level")})
    return reports


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Show the backend or run public API regressions.")
    parser.add_argument("--self-test", action="store_true", help="run numerical Python regressions")
    parser.add_argument("--convergence", action="store_true", help="run scientific refinement studies without writing files")
    args = parser.parse_args()
    print(f"backend: {getattr(_backend, '__file__', '<unknown>')}")
    print(f"module directory: {extDir()}")
    if args.self_test:
        _self_test()
    if args.convergence:
        reports = _convergence()
        if not all(report["converged"] for report in reports.values()):
            raise SystemExit("scientific refinement did not reach the requested tolerances")


if __name__ == "__main__":
    main()
