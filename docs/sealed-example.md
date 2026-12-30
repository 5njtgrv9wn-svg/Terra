# Inspect five sealed wings at peak stress

From a Terra source checkout with the Python package installed, run

```sh
python -m tools.sealed_example --out runs/sealed-peaks.html
```

Open `runs/sealed-peaks.html` in a modern browser. The file works offline and includes all five physical meshes, the critical structural states and their charts. Generating it uses the [display archive](studies/sealed-peaks.json) and [coupled results](studies/sealed-feedback.json) shipped with the checkout. It requires neither a fluid build nor the original runs. Choose a new filename for each export.

## Compare the supports

Use **Case** to change wings. A is the initial hollow structure. B has the [automatically selected supports](brace.md). C and D [redistribute solid material](sealed-repair.md) in whole posts or individual layers. All have exterior flow and two independent viscous chambers. E repeats D with exactly the same solid, modeling the air in five additional spaces with independent [linear acoustic models](cavity.md). Those spaces in D exert no pressure.

Each case opens at its own highest accepted von Mises stress. The ring marks the original cell. Use **Find** with an original cell ID to inspect the same location on other wings. A valid parent ID is absent when the design leaves that cell empty. **Peak** returns to the critical cell. The geometry can magnify motion for inspection. The measurements retain physical units.

| Wing | Step | Time (ms) | Cell | Gauss | Stress (kPa) | Tip z (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Original hollow wing | 4,620 | 9.240 | 1092 | 1 | 37.4041 | +0.460936 |
| B · Automatic supports | 4,709 | 9.418 | 1128 | 1 | 74.8326 | +0.536090 |
| C · Whole posts | 4,604 | 9.208 | 266 | 2 | 41.0122 | +0.516684 |
| D · Six forward cells | 4,594 | 9.188 | 266 | 6 | 37.0609 | +0.512733 |
| E · Six cells with trapped air | 4,689 | 9.378 | 1115 | 6 | 34.8367 | +0.528794 |

Step numbers start at one. Cell and Gauss-point indices start at zero. Each run includes 40,000 accepted steps of 2 µs. The signed tip value at the stress peak is the through-thickness average interpolated to the tip quarter chord. The model panel also reports the largest absolute tip displacement and least spacing over the whole run. These can occur at different steps. Spacing is the smallest projected through-thickness interval divided by its original value. This local check cannot detect contact between unrelated columns.

Choose **Bending contribution**, **Torsion contribution** or **Vertical shear contribution** to see where a load crosses the wing. Click a cell at a span cut to read the signed elastic contribution at its inboard face, its layer total and the section total. Moments use the reference quarter chord. Opposing signs cancel. The exterior bending moment in **History** uses a different load and moment arm. See the [section balance](sections.md) for inertia, damping and support conventions.

For example, choose D, select **Vertical shear contribution** and find original cell **266**. At 120 mm from the root it carries −4.299 mN. Its layer carries −11.434 mN and the whole cut carries −15.147 mN. Switch to E and find 266 under **Peak von Mises**. Its stress at E’s critical instant is 31.02 kPa. Cell **1115** now has the highest stress. The maximum drops from 37.06 kPa on D to 34.84 kPa on E, a 6.00% reduction on the same mesh. The peaks are 95 steps apart.

## Follow pressure and work

In **History**, the cursor stays at the peak-stress time. Front and aft values are gauge pressures averaged over active sites. Each ΔW is the signed work during the step ending at the cursor. The final two columns sum all accepted work increments, including startup. Positive work adds energy to the solid.

| Wing | Front (Pa) | Aft (Pa) | Exterior ΔW (nJ) | Interior ΔW (nJ) | Net exterior (µJ) | Net interior (nJ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | +776.6047 | +420.4487 | +5.86751 | +0.177518 | +58.803 | +38.4808 |
| B | +782.1752 | +473.0978 | +3.70639 | +0.523964 | +25.4925 | +37.3037 |
| C | +782.5111 | +470.6052 | +6.45075 | +0.125422 | +31.1473 | +36.2743 |
| D | +782.1214 | +439.7343 | +6.60548 | +0.0796407 | +27.6881 | +36.8783 |
| E | +781.1359 | +439.3102 | +4.66057 | +0.544916 | +28.7433 | +6.37664 |

In E the five extra air volumes supply +90.05 pJ during the critical step and −30.16 nJ net over 80 ms. The front and aft chambers supply +41.23 and −4.69 nJ net, respectively. Large terms cancel. These numbers apply to one time step size and mesh. See the [separate time refinement study](trapped-replay.md) for how much timing can matter under prescribed loads.

**Interior** includes every chamber. For E, **Extra air** isolates the five additional volumes. Each also has a pressure history and a work history. Their mean pressures are volume-weighted on the reference acoustic mesh. Work uses the forces and structural displacement increment of each accepted step. The [viscous chamber diagnostics](enclosed.md) record separate wall-velocity work for checking transfer accuracy. Adding it again would double-count the exchange.

## Read the limits

- **Peak von Mises** shows simultaneous cell stresses, each maximized over the eight integration points. **Peak stress over all steps** and **Step of cell peak** use each cell's own critical time. **Mean energy density over all steps** averages the accepted states. These summaries cannot reconstruct one equilibrated load case. Stress alone does not establish strength or fatigue life.
- The page displays one structural state per run. It includes the critical displacements and loads even when that step falls between fluid snapshots. Use the ordinary [time viewer](viewer.md) on a completed run to inspect the saved flow fields. Mean nodal forces shown on neighboring cells share nodes and cannot be summed as cell resultants.
- The [packer](../tools/sealed_example.py) reads every accepted step. It computes all cumulative work before thinning. Each plot retains its own signed minimum and maximum within 320 consecutive groups plus both endpoints and the stress, absolute tip and minimum-spacing events. Every retained point is a recorded sample on the original clock. The lines connecting them are visual guides. Use full histories for work integration, spectra and damping.

## Rebuild from matching runs

```sh
python -m tools.sealed_example --pack runs \
  --audit docs/studies/sealed-feedback.json \
  --archive runs/my-sealed-peaks.json --out runs/my-sealed-peaks.html
```

The five `folder` fields in the audit identify the expected run directories under the path supplied to `--pack`. Each entry binds SHA-256 digests of `case.json`, `metadata.json`, `summary.json`, `history.csv`, `fields.npz` and `envelope.npz`. A rerun with different bytes needs its own corresponding audit. The loader also checks the display payload, original cell IDs, section sums, peak records, pressure extrema and signed work. Geometry and field arrays use float32 for display. IDs remain integers. Histories use integer step numbers and float64 values in the source units. Keep the original runs for numerical analysis.
