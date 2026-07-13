# RCWA / uniform-layer backend algorithm audit

This audit fixes one project-wide convention and separates implementation
correctness from finite Fourier-order convergence.

## Single global convention

- Time dependence: `exp(-i omega t)`.
- The incident superstrate occupies `z < 0`; finite layers are added toward
  `+z`; the substrate follows the last finite layer.
- `kx/k0 = Re(n_inc) sin(theta) cos(phi)` and
  `ky/k0 = Re(n_inc) sin(theta) sin(phi)`.
- A downward evanescent mode has `Im(kz) > 0`.
- The tangential state is `[Ex, Ey, Hx, Hy]^T`, and positive z-directed power
  is proportional to `Re(Ex*conj(Hy) - Ey*conj(Hx))`.
- `magnetic_field_t > 0` means `+B_y` for InAs, CdTe, and InSb. Their xz Hall
  block uses the same orientation: `epsilon_xz = -i*g`,
  `epsilon_zx = +i*g`.

Paper axes are converted once when their parameters are entered. No solver,
material, spectrum, or plotting path is allowed to switch conventions.

## Open-source implementations reviewed

The following upstream snapshots were inspected locally without copying their
licensed source into this MIT project:

| Implementation | Snapshot | Relevant comparison |
| --- | --- | --- |
| [S4](https://github.com/victorliu/S4) | `7fd00a231610bff51f5c7de5f723e3956eab7453` | analytic Fourier coefficients, Li factorization, `PolBasisNV`/`PolBasisVL`, modal flux, stable S-matrix cascade |
| [grcwa](https://github.com/weiliangjinca/grcwa) | `c52f10a138f4b2d5c897b7670967813c36af8d9b` | `exp(-i omega t)`, circular harmonic basis, patterned-layer eigensystem, S-matrix and Poynting flux |
| [meent](https://github.com/kc-ml2/meent) | `dd589d46b01ad7cfe5b563f04150f333023cb302` | Moharam/Lalanne 1D and 2D eigenoperators, square-root branches, transfer/scattering workflow |
| [rcwa-python](https://github.com/edmundsj/rcwa) | `a3ce372784c71554b05d0749c8dd0146e87cf536` | Redheffer product, exterior `kz` branches, diffraction-power normalization |

S4's normal-vector and vector-field polarization bases are different valid
factorizations. `PolBasisNV` normalizes the auxiliary vector at every sample
and assigns `(1,0)` at a zero; `PolBasisVL` scales the complete field by its
maximum magnitude. The local analytic circle/ring route intentionally matches
`PolBasisNV`. Mixing the two normalizations changes finite-order spectra and is
not a valid cleanup.

## Public commercial-solver reference

The implementation was also checked against public Ansys Lumerical RCWA
documentation. This is a specification-level comparison; no proprietary
source code was accessed or copied.

- [RCWA Solver Introduction](https://optics.ansys.com/hc/en-us/articles/4414575008787-RCWA-Solver-Introduction)
  describes the same layerwise Fourier-domain Maxwell solve followed by
  bidirectional propagation into a device S-matrix. It constrains source
  theta to the open non-grazing range, rejects loss in the injection layer,
  and cites the Liu/Fan S4 paper as its implementation reference.
- [RCWA Solver - Simulation Object](https://optics.ansys.com/hc/en-us/articles/12959229278611-RCWA-Solver-Simulation-Object)
  defines grating-order power normalization and power-normalized complex
  S-parameters, including the refractive-index/cosine flux correction.
- [RCWA Resource Configuration](https://optics.ansys.com/hc/en-us/articles/15337068502675-RCWA-Resource-Configuration)
  parallelizes independent frequency/angle solves first and uses spare
  threads for linear algebra. The local backend follows the same hierarchy:
  indexed wavelength/angle jobs are the outer parallel unit and BLAS is kept
  single-threaded by default during Python batch execution to avoid nested
  oversubscription.

The local API permits signed theta for nonreciprocal scans, but enforces
`-90 < theta < 90`; negative theta is equivalent to positive theta with a
180-degree azimuth shift. The incident superstrate is now required to be a
lossless scalar medium with positive real index. Unlike the cited commercial
solver, this backend retains a separately tested flux treatment for a lossy
substrate rather than silently discarding final-half-space loss.

## Routes checked

1. Uniform isotropic layers use compact per-harmonic modes and stable
   scattering/Redheffer cascading. They are not propagated by a long,
   ill-conditioned characteristic-matrix product.
2. Uniform anisotropic layers solve the general 4x4 Maxwell/Berreman
   eigensystem independently for every retained transverse harmonic. This is
   the route used by uniform magnetized InAs in the Peng example.
3. Analytic 1D lamellar layers use the Li inverse rule in the interface-normal
   direction.
4. Analytic scalar 2D shapes retain analytic material Fourier coefficients and
   use the S4-style normal-vector factorization for the auxiliary transverse
   blocks.
5. General sampled tensor patterns retain the full tensor convolution route;
   no unverified scalar normal-vector approximation is applied to them.
6. Down/up modes are selected by decaying branch first and signed Poynting flux
   for propagating modes. Propagation uses bounded decaying exponentials.
7. Reflection and transmission powers include every propagating retained
   diffraction and polarization channel with exterior flux weights.
8. Directional absorptivity/emissivity use column/row deficits of the complete
   power-normalized two-port scattering matrix. Reverse-angle absorptivity is
   not used as a general substitute when channels mix.
9. Joint spectrum/thermal scans prepare the modal stack once per wavelength
   and angle, retain every internal Fourier/Maxwell mode, and perform one
   Redheffer cascade. The cascade solves exactly for the exterior radiative
   incident columns and observable outgoing rows needed by the spectrum and
   two-port thermal deficits. It does not form unused evanescent exterior
   incident columns. This is an exact submatrix projection of the same finite
   RCWA linear system, not a physical or harmonic approximation.

## Confirmed defect and correction

`InAsMagneto` and the shared `CdTeLorentzDrude`/`InSbLorentzDrude` model used
opposite xz Hall signs for the same positive `magnetic_field_t`. This violated
the public meaning of `+B_y` and made examples depend on model-specific sign
workarounds. The Lorentz-Drude off-diagonal entries were changed to the same
orientation as InAs, and regression checks now cover the sign and magnetic
field reversal.

The second audit found and corrected five additional backend defects:

1. A transparent interface between identical exterior media became singular
   when any retained diffraction order lay exactly at a Rayleigh cutoff. At
   that point forward/backward amplitude columns coalesce even though the
   physical limiting interface is transparent. Identical local modal bases
   now bypass that singular representation and return the exact identity
   interface S-matrix. The public Python regression at `lambda = period`
   returns `R=0, T=1` for both TE and TM.
2. `boundedExp` silently replaced every positive real propagation exponent by
   a unit-magnitude phase. That hid branch mistakes and changed moderate-gain
   physics. Representable growth is now evaluated exactly, underflow becomes
   zero, and non-finite or overflowing exponents fail explicitly.
3. Constant/tensor material constructors and dispersive callbacks could admit
   NaN or infinity into FFT/eigensystem paths. Material values, callbacks, and
   evaluation wavelengths are now validated before caching or numerical use.
4. Very large explicit harmonic orders could overflow signed `int`
   expressions while computing grid capacities and squared radii. Candidate
   counts and indices now use checked `size_t`/`int64_t` arithmetic and reject
   bases outside the supported integer index range.
5. Public sampled-Fourier entry points accepted non-finite values and could
   narrow an oversized sample count from `size_t` to the FFTW `int` API; FFTW
   buffer byte multiplication was also implicit. Sample values, integer ranges,
   and allocation sizes are now checked before planning or execution.

## Independent validation already in the test suite

- Vacuum, Fresnel, Airy, lossless conservation, and thick absorbing stacks.
- Uniform anisotropic compact modes versus the full periodic tensor route.
- Closed-form gyrotropic WSM slab and multilayer Maxwell transfer results.
- Thirty deterministic random passive isotropic multilayers compared with an
  independent recursive Fresnel calculation gave maximum absolute reflectance
  error `1.11e-15` in double precision.
- Onsager-Casimir checks under simultaneous angle and bias reversal.
- Independent S4 results for a 21-harmonic lamellar grating (about `2e-12`
  power tolerance), square inclusions/rings/grooves, and a 401-vector circular
  inclusion using the same normal-vector basis.
- Translation covariance of analytic Fourier/NVF patterned layers.
- Full S-matrix directional thermal column/row deficits, including channel
  mixing and lossy half-space handling.
- Projected radiative-port spectrum/thermal results against the complete
  two-port S-matrix for uniform anisotropic stacks, patterned stacks with
  multiple propagating diffraction orders, circular polarization coherence,
  and absorbing substrates (double-precision tolerance up to `3e-11`).

## Backend spectrum performance

For `examples/run_wsm_ag_spectrum.py` (1251 wavelengths, two angles, TE/TM,
69 retained circular-shell harmonics, 14 workers), the fused exact backend
path reduced the measured solve time from the original `19.187 s` to
`5.399 s` on the same local build. The computed peak data printed by the
script remained unchanged. The speedup comes from eliminating repeated stack
solves and unused exterior S-matrix columns, not from reducing the retained
harmonic basis or omitting internal modes.

For the current `Ag-wsm-ge-square-hole.py` workload (1021 wavelengths,
forward/reverse 5-degree channels, TE/TM, circular `(5,5)` orders, 14 workers),
the fused spectrum/thermal solve completed in `6.552 s` and returned 2042
finite paired rows. On a 41-wavelength slice of the same stack, one worker took
`2.303 s` and 14 workers took `0.292 s` (`7.88x`). Every numeric spectrum and
thermal field was bitwise identical between the two worker counts.

## Independent grcwa convergence check

A public `grcwa` snapshot was run independently for a lossless 50%-fill 1D
lamellar layer (`epsilon=4/1`, period `1`, thickness `0.23`, wavelength `1.25`,
theta `17 deg`). At 19 retained x harmonics, TE reflectance differed by only
`1.2e-7`; that residual is consistent with grcwa's sampled 4096-point geometry
versus the local analytic Fourier coefficients.

TM demonstrates why finite-order numbers from different codes must not be
blindly equated. `grcwa`'s default Laurent path and its sampled Pol path use a
different finite-order factorization from the analytic 1D Li inverse rule:

| Retained harmonics | grcwa Laurent R | grcwa Pol R | local analytic Li R |
| ---: | ---: | ---: | ---: |
| 19 | 0.11442909 | 0.11558175 | 0.10865578 |
| 39 | 0.11385160 | 0.11487265 | 0.10858769 |
| 77 | 0.11219343 | 0.11282817 | 0.10857144 |
| 159 | 0.11118774 | 0.11160348 | 0.10856955 |
| 317 | 0.11035779 | - | 0.10856863 |

All rows conserve power to floating-point precision. The local Li sequence is
already stable at the displayed precision while the sampled Laurent/Pol
sequences approach it slowly. The canonical finite-order validation remains
the independent S4 proper-factorization benchmark in the C++ test suite;
this grcwa sweep is an independent convergence-shape check, not a fitted
reference value.

## Exact projected-port derivation

For the retained finite RCWA basis, write the exterior scattering problem as

`b = S a`,  `S = [[S11, S12], [S21, S22]]`.

Let `Win` and `Wout` be diagonal matrices of positive Poynting-flux weights
for the asymptotic propagating channels. The power-normalized radiative
operator is

`Sbar = sqrt(Wout) Pout S Pin^T inv(sqrt(Win))`,

where `Pin` and `Pout` are exact channel-selection matrices. An evanescent
exterior mode has zero asymptotic incident/output power and is not a thermal
photon port; all such modes inside finite layers remain in every interface
inverse and feedback solve.

For a radiative incident channel `j` and outgoing channel `i`, the directional
deficits used by the backend are therefore

`A_j = 1 - sum_i |Sbar_ij|^2`,

`e_i = 1 - sum_j |Sbar_ij|^2`.

The coherent TE/TM off-diagonal terms required for LCP/RCP are evaluated from
the same operator:

`C_A = -sum_i conj(Sbar_i,TE) Sbar_i,TM`,

`C_e = -sum_j Sbar_TE,j conj(Sbar_TM,j)`.

The projected cascade does not approximate `S`. At each interface it applies
the unchanged full internal inverse to the selected right-hand-side columns;
at the terminal boundary it retains only selected result rows. By linearity,
this returns exactly `Pout S Pin^T` without materializing the unused columns
and rows of `S`. The full-S and projected implementations are compared in the
test suite to double-precision tolerance.

## Accuracy boundary

RCWA is a convergent spectral discretization, not a zero-truncation-error
formula. Passing conservation and cross-backend tests establishes correctness
of a retained-order problem; it does not establish convergence of a sharp or
high-Q spectrum. A paper reproduction is accepted only after peak positions,
peak values, and relevant integrated quantities remain stable as the harmonic
basis and any auxiliary sample grid are increased.

Peng et al. do not publish their retained harmonic count or truncation shape.
The current `(8,8)` circular setting is therefore a numerical preview setting,
not a paper parameter, and its narrow first TE resonances are not converged.
No paper reference values may be fitted or hardcoded into the computed curve
to hide that truncation error.
