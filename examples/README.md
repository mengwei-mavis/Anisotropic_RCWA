# RCWA examples

Every Python example is a self-contained paper reproduction or parameter study.
Geometry, material, solver, wavelength, reference, and plotting parameters stay
as explicit constants near the top of each script.

The common layout is:

1. source/structure docstring;
2. imports and `project_root`;
3. geometry and material constants;
4. incidence, harmonic, wavelength, and worker constants;
5. reference markers and plotting constants;
6. `build_simulation`, analysis helpers, plotting, and `main`.

Plots use a named `figure_size`, `figure_dpi = 240`, `show_plot = False`, and
are written to `images/`. Set `show_plot = True` directly in a script when an
interactive window is wanted.

Run an example from the repository root:

```powershell
python examples/run_shi_2025_ge_hollow_array_inas_ag_fig2.py
```

Paper parameters are deliberately not hidden behind command-line arguments,
environment variables, configuration files, or shared example frameworks.
