# Screening a clamped wing for local panel closure

A hollow wing can carry the late aerodynamic bending load and still lose the
gap between its skins during startup. Screen a new binary cut against **all**
saved loads of a completed wing run before another flow solve. The screen
needs NumPy and SciPy. It runs without ASTRA or a new eigensolve.

```sh
python -m tools.panel_audit runs/wing-sharp \
  --design runs/web-harmonic-design/design-001 \
  --pressure-pa 640 --out runs/panel-before.json

python -m tools.panel_audit runs/web-harmonic-design/flow-001 \
  --pressure-pa 640 --out runs/panel-after.json
```

Omit `--design` to screen the source structure itself, including any holes.
Omit `--out` for JSON on stdout. Output files must be new. A negative gap
is a diagnostic result, so a valid report is still written. Check
`positive_clearance` before using it. Malformed archives cause an error.

When the supplied wing design sets [`include_global_peak`](topology.md#keep-a-startup-peak-in-the-design-loads),
the screen also evaluates the simultaneous displacement and equilibrium
force at the global stress peak. It inserts that step into `snapshots`
in chronological order if needed. The `global_peak` record identifies
the event and the source archive. This screen can miss a different
time at which the panels were closer. Check the minimum over all steps
in the subsequent coupled run.

## What the numbers mean

* **Uniform pressure** applies one specified positive gauge pressure to the
  exterior only, including the two end caps. The cavity side gets zero gauge
  pressure. By default the nominal scale is freestream dynamic pressure
  $q=\rho U^2/2$. This default does not bound startup pressure. The load
  contributed to each vertex of an outward triangle $(a,b,c)$ is
  $-p[(b-a)\times(c-a)]/6$. The transpose of the surface transfer maps
  those integrated forces to the FE nodes. A diffuse wing uses its closed FE
  exterior triangulation for this test. Sharp wings use the actual reference
  triangles, including a fitted profile when present.
* **Static** treats each saved accepted force field separately, including
  the ramp and the last step. The code maps nodal newtons by original
  envelope IDs. No interpolation in time, clipping, averaging or refitting
  occurs. A single sparse factorization solves $K_{ff}u_f=f_f$ on all free
  translations of the target. This uses the [linear stiffness](solid.md),
  the clamped root, physical materials, layer directions and the source
  strain formulation. The number of modes in the CFD run has no effect on
  the static basis. It can affect the loads themselves.
* **Source motion** evaluates each archived displacement on its own source
  mesh, even when a different design is being screened. A historical run
  with a nonpositive sampled gap is useful for diagnosing failure. Its
  post-crossing loads have no physical validation value.

For every consecutive pair of retained nodes in a through-thickness column,
let $d=x_{hi}-x_{lo}$. The separation ratio is

$$
 r=1+\frac{(u_{hi}-u_{lo})\cdot d}{d\cdot d}.
$$

The interval can span a void. With a fitted surface, the same test covers
its distinct paired upper and lower vertices after transfer. A ratio of 1
is the rest separation. At 0 the projected gap closes. The report gives the
smallest ratio, its rest length and projected gap in metres. The smallest
ratio and the smallest dimensional gap may occur at different locations.
`lower_ijk` and `node_ids` refer to the original envelope. A `profile` result
uses the zero-based interpolated pair index instead.

Under a unit pressure solve, let $s$ be the smallest change in ratio per Pa.
The linear extrapolation `uniform.closure_Pa` equals $-1/s$ for $s<0$,
otherwise it is null. This extrapolation can greatly exceed the range of
linear elasticity. It is neither a buckling pressure nor a strength limit.

`peak_stress` locates the largest linear von Mises stress at any of the
eight Gauss points of any retained Hex8. Its original cell ID, logical cell
indices and Gauss index are zero-based. It is computed independently of the
minimum gap. For a finite-deformation source, the motion gap still uses the
saved displacement, while these stresses and all predictions are small-strain
diagnostics. Use the original finite solver for Cauchy stress. For layered
materials the scalar stress alone cannot assess failure.

## Reading and reproducing a check

```python
from terra.panel_audit import audit

report = audit("runs/wing-sharp", "runs/web-harmonic-design/design-001", pressure_Pa=640)
print(report["static"]["minimum"], report["static"]["peak_stress"])
for row in report["snapshots"]:
    print(row["step"], row["static"]["ratio"], row["source_motion"]["ratio"])
```

For an in-memory model, `PanelAudit(mesh, surface, solid)` accepts the
clamped elastic wing returned by `terra.wing.build_wing`. Call
`pressure(pressure_Pa)` or `static(force)` for a full-space solve.
`minimum(u)`, `peak_stress(u)` and `response(u)` inspect a supplied nodal
displacement in metres. Array shape is `(nodes, 3)`. `unit_load` contains
the integrated force in N for one pascal.

The archive API requires a completed three-dimensional clamped `wing` and,
when provided, a completed `wing-design`. It checks original IDs and Hex8
connectivity against the same envelope, coordinates, skin and required webs,
face connectivity, material IDs and axes, design supports, recorded wall map,
accepted step schedule, finite fields and the root clamp. The restart
schedule covers the saved segment only. Any force on a non-exterior node
is rejected, including a load on a removed node. The JSON includes input
hashes. `first_nonpositive_step` means the first **saved** sample at or below
zero. Unsaved steps can be more severe. The in-run [wing](wing.md) guard
must remain active.

## Sharp-wall example

The 12 × 20 × 6 clamped wing uses 10 modes. Both hollow designs have a
68% volume budget. The braced version retains chordwise cell indices
7, 9 and 10 as spars and spanwise indices 6 and 13 as ribs. The first cut
predates the in-run guard. Its negative gaps below document a failed model.

The imposed 640 Pa is a round startup sensitivity case. The original run's
upper probe reached 574 Pa and its inlet probe 609 Pa during the 800-step
ramp. For comparison, $q=33.75$ Pa. A transient common pressure loads
the two skins inward even with little net lift. The uniform pressure case
gives a scale for that effect without claiming a uniform CFD pressure field.

| Report and load path | Ratio at 640 Pa | Minimum static ratio | Minimum source motion ratio | Peak static stress (kPa) | Peak source stress (kPa) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Solid on itself](studies/panel/solid.json) | 0.99997 | 0.99989 | 0.99983 | 14.24 | 22.14 |
| [Solid loads on first cut](studies/panel/candidate.json) | −3.48160 | −2.99052 | 0.99983 | 1668.25 | 22.14 |
| [First cut on itself, invalid](studies/panel/recorded.json) | −3.48160 | −2.95112 | −2.98337 | 1658.18 | 1456.58 |
| [Solid loads on braced cut](studies/panel/web-candidate.json) | 0.92432 | 0.93386 | 0.99983 | 127.60 | 22.14 |
| [Braced cut on itself](studies/panel/web-recorded.json) | 0.92432 | 0.93387 | 0.93139 | 126.79 | 109.24 |

The first cut's linear pressure intercept is 142.81 Pa. The static replay
of solid loads first loses sampled clearance at step 400 and reaches its
worst ratio at step 800 above node (10, 11, 1). The initial gap there is
1.0114 mm. Keeping only the 40 samples after step 4000 would give a minimum
static ratio of 0.99982 and miss this failure entirely. The braced pressure
intercept is 8456.51 Pa. Its sampled motion minimum occurs at step 800.
The in-run guard sees a slightly lower 0.93053 at step 749.

### Sensitivity to modal truncation

The braced motion and full-static gaps are close, but the stress peaks differ.
The braced 10-mode trajectory peaks at 109.24 kPa near the nose in cell
(0, 17, 0) at step 800. At that same step the full static estimate is
125.28 kPa. The full-static maximum is 126.79 kPa in cell (0, 15, 0) at
step 700. After step 4000 the largest saved motion stress is 14.50 kPa.
The startup load therefore matters to the stress comparison as well.

One can isolate basis sensitivity by projecting the **same** saved load
onto the dry mass-normalized modes. This example requires the original
run directories and compares the modal and full static responses at step 800.

```python
import json
from pathlib import Path
import numpy as np
from terra.panel_audit import PanelAudit
from terra.wing import WingCase, build_wing

root = Path("runs/web-harmonic-design")
flow = root / "flow-001"
cfg = json.loads((flow / "case.json").read_text())
cfg.pop("kind")
p = PanelAudit(*build_wing(WingCase(**cfg), root / "design-001"))
with np.load(flow / "fields.npz") as data:
    f = data["force"][np.flatnonzero(data["step"] == 800)[0]]
with np.load(flow / "modes.npz") as data:
    omega = 2 * np.pi * data["frequency"]
    phi = data["shapes"].reshape(len(omega), -1)
for count in (7, 8, 10):
    v = phi[:count]
    u = (v.T @ ((v @ f.ravel()) / omega[:count] ** 2)).reshape(f.shape)
    print(count, p.peak_stress(u))
print("full", p.static(f)["peak_stress"])
```

Seven modes give 13.71 kPa, eight give 109.23 kPa and ten give 109.15 kPa.
The eighth dry mode near 1548 Hz contributes substantial panel deformation
under this load. Close agreement between eight and ten modes misses the
remaining local stress error. This comparison freezes the CFD force. It
cannot establish convergence of fully coupled transient stress.

Positive results are a reason to proceed to controlled reanalysis. They do
not guarantee admissibility. The sample screen omits inertia, damping,
fluid feedback, cavity pressure evolution, buckling, nonlinear geometry,
yielding and contact. Column ordering cannot detect arbitrary collisions
between unrelated parts of the structure. Check the actual load envelope,
mesh and modal sensitivity and run the guarded transient on the new geometry.

## Screen each physical cut before a coupled solve

For a clamped three-dimensional wing, pass a minimum projected separation,
a uniform test pressure, or both to `terra evolve`. For example, after the
[three-fluid baseline](enclosed.md) finishes, use

```sh
terra evolve runs/sealed-inputs/volume-impulse-long.json cases/wing-enclosed-design.json \
    --source runs/volume-impulse-long --cycles 2 --out runs/screened-growth \
    --min-separation 0.95 --screen-pressure-pa 2100
```

Terra solves the static problem on the new mesh under **every** saved load
from the preceding physical history. This includes startup samples before
`first_step` and the combined reactions of all wetted surfaces. The uniform
pressure is a separate load applied to the exterior only. The new design
must retain a positive projected gap at least as large as the requested
fraction of the gap at rest in both checks. For example, 0.95 permits 5%
closure. The screen defaults to the dynamic pressure when only a minimum
is specified, and to strictly positive gaps when only a pressure is given.
Omitting both options skips the screen.

The full comparison is saved in `screen-001.json` and so on. The number in
`screen_min_separation_ratio` is the lower of the uniform and sampled static
ratios. The motion of the source structure is shown for context. It is not
part of that minimum. A rejected design and its report remain available.
The next coupled solve does not start. Adjust the material budget, reserve a
web or change the design samples and use a fresh output directory.

This check cannot predict contact, eliminate dynamic overshoot, enforce a
strength limit or bound the load between saved frames. The time integrator
continues to test instantaneous separation on trial motions. The optional
threshold above applies to the preflight static tests only.
