# Terra

Terra solves three-dimensional elastic displacement, stress, vibration and material redistribution. It can run on its own or converge loads and motion with one or more fluid solvers at every physical time step. Use it to inspect a load path, compare candidate internal structures or study low-speed aeroelastic response.

![NACA 0012 wing and wake at the same instant, with magnified deformation](docs/figures/fields.png)

At 268 ms in this [gust calculation](docs/wing.md), the tip moved up 0.553 mm. The left view magnifies displacement 11.7 times. The right view shows the flow at the physical wing position. [Inspect the histories](docs/archive.md) or [compare two wing interiors at their peak stresses](docs/viewer.md#inspect-the-instant-of-maximum-stress) without running a simulation.

| Start with | Then explore |
| --- | --- |
| [Solid mechanics](docs/solid.md) | Virtual work, stress, [section forces](docs/sections.md), reactions, modes and [composite plies](docs/ply.md) |
| [Two fluids and one solid](docs/bore.md) | Internal pressure pulses, outer crossflow and same-step [coupling](docs/coupling.md) |
| [Several fluids on one wing](docs/pockets.md) | Exterior LES, [viscous interior flow](docs/enclosed.md) and [five trapped air spaces after redesign](docs/sealed-feedback.md) |
| [Add and remove material](docs/topology.md) | [Rebuild a wing](docs/measured-design.md), [choose internal supports](docs/brace.md), check [peak stress](docs/replay.md) and repeat the flow simulation |
| [Move the wetted skin](docs/reshape.md) | Redistribute thickness at constant dry mass and check each shape under fresh exterior and chamber loads |
| [Wing vibration](docs/wing.md) | A [steady inlet](docs/steady-inlet.md), a gust, [spring supports](docs/sweep.md), [mechanical excitation](docs/excitation.md) and [wind tunnel data](docs/sodja.md) |
| [Flutter](docs/vortex.md) | [Measured cantilevers](docs/molyneux.md), the [same beam with ASTRA](docs/beam-wing.md) and [moving-wall comparisons](docs/validation.md) |
| [Stability after redesign](docs/design-stability.md) | Recover both physical cuts, keep the same fixture and check static divergence and oscillatory growth |

[All examples](docs/examples.md) · [Input and output](docs/cases.md) · [Material catalog](docs/materials.md) · [Offline viewer](docs/viewer.md)

Read the [comparison plan](docs/protocol.md) and [results](docs/validation.md) for the tested range, resolution limits and remaining uncertainty. Design uses small-strain elasticity. The clamped wing supports linear and [finite-strain dynamics](docs/finite-dynamics.md). Static solids and the steady flag also support [finite-strain elasticity](docs/finite.md). The solver has no plasticity, damage or structural failure model. Use measured properties and a resolution study for your application.

## Run the solid and two-fluid examples

Use Python 3.9 or newer with NumPy and SciPy. From the repository root on macOS or Linux, the commands below create a local environment and run the core examples. Set `PYTHON` to your interpreter for Make targets.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -c constraints-study.txt -e '.[test]'
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
make check PYTHON=python
python -m tools.peak_example --out runs/load-paths.html
python -m tools.sealed_example --out runs/sealed-peaks.html
python -m tools.beam_example --out runs/cantilever-flight.html
terra run cases/cantilever.json --out runs/beam
terra loads runs/beam
terra run cases/tube.json --out runs/tube
terra run cases/bracket.json --out runs/bracket
terra view runs/beam runs/tube runs/bracket --out runs/inspect.html
```

The `terra-fsi` wheel includes the solver, engineering materials, viewer and command line. Run the examples and study scripts from a source checkout to use `cases/` and `tools/`. To reproduce plots, install the optional plotting dependencies as well.

```sh
python -m pip install -c constraints-study.txt -e '.[test,plots]'
```

In a recent browser with `DecompressionStream` support, open `runs/cantilever-flight.html` to [follow a bending and twisting wing](docs/beam-wing.md#play-the-recorded-smaller-pulse) and switch to the wake at the same instant. Open `runs/sealed-peaks.html` to [compare five interiors at peak stress](docs/sealed-example.md), `runs/load-paths.html` for two load paths or `runs/inspect.html` for the newly computed examples. Drag to rotate, scroll to zoom, cut away cells and select a cell to read its value. The [viewer guide](docs/viewer.md) explains how to follow a single element through a cut, a new load and regrowth. The viewer embeds its own fields and histories and makes no network requests. Motion magnification affects only the display. [Cases and output](docs/cases.md) describes the SI inputs, NPZ arrays, CSV time series and ParaView files.

[Study constraints](constraints-study.txt) select the tested numerical packages on Python 3.9–3.12. The package itself accepts a wider range. On the test Mac, NumPy 2.0.2 with Accelerate emitted divide-by-zero, overflow and invalid-value warnings even for `a @ a` with `a = np.ones((24, 24))`, which returned exactly 24 in every entry. NumPy 1.26.4 with OpenBLAS ran without these warnings. Check the active environment if you see one. Never assume that a nonfinite result in your own model has the same cause.

Every solve needs a **new output path**. Check `status.json` before using any result. A failed iteration preserves the last accepted history and does not advance the participants. `complete` indicates normal execution. Validation needs comparison to data or a known solution.

## Find or specify a material

```sh
terra materials aluminum
terra materials 'carbon'
terra materials --show al-6061-t6
terra materials --crystals 'SiC'
```

The [material catalog](docs/materials.md) includes 318 engineering records across 43 families, including 58 with directional properties, and 1,128 optional crystal estimates. It distinguishes engineering data, assumed properties, source conditions and a separate opt-in collection of computed crystal estimates. Inspect the original directions, units and source for each application. A custom SI material can be embedded in an input. For layered or oriented composites supply one material and rotation per volume element. See [virtual work, Hex8 and modal dynamics](docs/solid.md).

## Add ASTRA for physical-time flow

Use a C++20 compiler, Make and the [ASTRA LES extension](https://github.com/5njtgrv9wn-svg/ASTRA/tree/a031e2460022bfcf866af9556c03c6285343062f/les). The flow library is a CPU, isothermal, low-Mach D3Q19 solver with optional Smagorinsky and [WALE](https://github.com/5njtgrv9wn-svg/ASTRA/blob/a031e2460022bfcf866af9556c03c6285343062f/les/WALE.md) subgrid models. Its Cartesian immersed walls and physical-time stepping are separate from ASTRA's steady finite-volume and Metal paths. For the wing, choose a distributed immersed force or a triangulated wall that cuts lattice links. The closure can be disabled for laminar flow. The [experimental stress blend](https://github.com/5njtgrv9wn-svg/ASTRA/blob/a031e2460022bfcf866af9556c03c6285343062f/les/WALE_MODES.md) is off by default. It suppresses a high-frequency drag oscillation on a coarse WALE grid while also changing mean drag. You can keep a uniform lattice or [refine a fixed box](docs/refinement.md) around the moving wing. Use a sibling checkout or set `ASTRA=/path/to/checkout` in Make.

```sh
git clone https://github.com/5njtgrv9wn-svg/ASTRA.git ../ASTRA-LES
git -C ../ASTRA-LES fetch origin refs/pull/1/head
git -C ../ASTRA-LES checkout --detach a031e2460022bfcf866af9556c03c6285343062f
make -C ../ASTRA-LES les
export PYTHONPATH="$(cd ../ASTRA-LES/les && pwd)${PYTHONPATH:+:$PYTHONPATH}"
make check-les PYTHON=python
terra run cases/sandwich.json --out runs/layers
terra run cases/flag.json --out runs/steady-flag
terra estimate cases/wing-small.json
terra run cases/wing-small.json --out runs/pilot
terra view runs/pilot --out runs/pilot.html
```

The small case exercises the interface on a deliberately coarse grid. For a longer calculation first inspect memory, time step, sampling and mesh sensitivity. [Wing experiments](docs/wing.md) explains the reference section, root supports, inlet, Mach limits, force convention, restart and response analysis.

```sh
terra estimate cases/wing.json
terra run cases/wing.json --out runs/gust
terra response runs/gust --out runs/gust-response.json
terra loads runs/gust --first-step 4001 --modes
terra ply runs/gust --out runs/layers.json
terra evolve cases/wing.json cases/wing-design.json --cycles 2 --source runs/gust --out runs/growth
terra view runs/gust runs/growth --out runs/compare.html
```

See [the three-cycle wing redesign](docs/measured-design.md) for the mass, stiffness and response of each rebuilt part. The optimizer preserves every wet skin cell and changes the interior under a volume cap. For mixed materials, [set a dry mass limit](docs/mass-budget.md) to account for each cell’s density and [check the new modes](docs/mass-modes.md) against the excitation frequencies. It [repairs edge and corner contacts](docs/manifold.md) before reassembly. Older comparison studies use explicit audit inputs to keep the original geometry. Each cycle uses multiple stored endpoint loads for the static design, removes cells, builds new structural matrices and repeats the coupled simulation. Without `--source` the command runs the initial wing as well. Compare mass, compliance and motion in `runs/growth/history.csv`. The [sleeve example](cases/sleeve-design.json) reruns both fluids through a complete pressure pulse at **every** design update. See [topology design](docs/topology.md).

To change the outside shape, use `terra reshape cases/wing-shape-flight.json cases/wing-shape.json --cycles 3 --out runs/reshape`. The [thickness study](docs/reshape.md) reruns each candidate with the new inner and outer walls and retains only improvements that satisfy the selected limits. Three coarse-grid updates at the same 2.301 g dry mass reduced computed peak tip motion by 28.4% and peak stress by 34.2%. The final tip spans just 1.70 flow cells at maximum thickness.

## Vibration, stability and validation

```sh
terra screen cases/wing-springs.json --min-speed 1 --max-speed 20 --out runs/screen.json
terra run cases/wing-springs.json --out runs/springs
terra response runs/springs --after 0.30 --out runs/decay.json
terra validate --out runs/core-comparisons
terra validate --agard --astra --strict --out runs/all-comparisons
```

Open `report.md` in either validation directory. The [numerical checks](docs/validation.md#read-the-verification-report) are separate from the measured comparisons. To read the recorded values without recomputing the examples, run `python -m terra.assessment docs/results/verification.json`.

For a set of otherwise matched runs at different speeds, use `terra sweep` on [cantilevers](docs/beam-sweep.md) or [spring-mounted wings](docs/sweep.md) to compare modal estimates and separate disagreement between methods from grid sensitivity. A forced vibration and a flutter boundary require different evidence. `screen` solves small-disturbance strip equations independently of LES. `response` measures signal content and window sensitivity in the direct run. A sign change in a short decay fit by itself cannot establish instability. The [coupling method](docs/coupling.md) explains the motion and force tolerances and the analytical checks.

In the aft-mass [Molyneux test](docs/molyneux.md), the finite-wing vortex model predicts 26.99 m/s against 27.74 m/s measured. The second benchmark, Loring, gives 96.63 m/s against 90.3 m/s. The [3-D ASTRA experiment](docs/beam-wing.md) uses the first model’s structural basis and a NACA 0012 surrogate. On a coarse grid the smaller pulse produces a growing response near 9.44 Hz. At 24.96 m/s the fitted twist decays on a 16-cell chord and grows on a 24-cell chord. [Compare two releases offline](docs/beam-growth.md#compare-two-releases-offline) to inspect tip motion, root loads, work and the growth checks. [Extending two releases to 4.5 s](docs/beam-duration.md) brackets a change in sign between 25.24 and 25.52 m/s on the 16-cell grid. The physical flutter speed remains unresolved. [Mode tracking](docs/beam-tracking.md) compares fitted shapes across speeds. The [prescribed cantilever experiment](docs/orbit-dense.md) finds opposite signs of cycle work with different walls on the same coarse grid. The [work comparison](docs/beam-replay.md) shows strong sensitivity to torsional loads. [Paired prescribed motions](docs/harmonic-orbits.md) show why the moving-wall result needs independent checks before drawing conclusions about aerodynamic damping.

The `terra` package is also an ordinary Python library. Independent fluids implement `trial`, `commit` and `rollback`. `terra.coupling.Coupled` accepts a sequence of regions with one shared elastic state. A new fluid solver does not require changes to the displacement formulation.
