# Directional loads at every step of the prescribed orbit

The [original comparison](orbit-forces.md) estimates force components from 16 intervals per cycle. Repeating the calculations with every directional load recorded makes that sampling error measurable. The [longer records](studies/orbit-dense.json) contain 12 scored cycles per wall at the same 26.99221453 m/s, 7.12053883 Hz and 0.05° tip twist. The path is prescribed throughout.

## What the wing receives

Positive work adds energy to the prescribed motion. Each cell gives the mean [minimum, maximum] in μJ per cycle. Periods 4–7 repeat the original four scored periods. Periods 12–15 are the final four. The extrema of net work are taken after adding all directions within each cycle. The brackets describe observed variation over four periods. They have no statistical confidence interpretation.

| Orbit | Cycles | x torsion | y bending | z bending | z torsion | Net |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| orbit-dense-roma-16 | 4–7 | +0.438 [+0.425, +0.458] | +0.039 [+0.036, +0.042] | +15.562 [+12.659, +18.252] | -7.440 [-8.127, -6.893] | +8.599 [+5.316, +11.828] |
| orbit-dense-roma-16 | 12–15 | +0.440 [+0.429, +0.451] | +0.042 [+0.040, +0.044] | +18.101 [+15.824, +19.747] | -7.499 [-7.898, -7.094] | +11.084 [+9.199, +12.967] |
| orbit-dense-sharp-16 | 4–7 | +0.434 [+0.434, +0.434] | +0.019 [+0.019, +0.019] | +4.946 [+4.946, +4.946] | +2.765 [+2.765, +2.765] | +8.164 [+8.164, +8.164] |
| orbit-dense-sharp-16 | 12–15 | +0.434 [+0.434, +0.434] | +0.019 [+0.019, +0.019] | +4.946 [+4.946, +4.946] | +2.765 [+2.765, +2.765] | +8.164 [+8.164, +8.164] |
| orbit-dense-bao5-16 | 4–7 | +0.233 [+0.192, +0.284] | +0.031 [+0.025, +0.039] | -7.114 [-11.208, -1.098] | -3.515 [-4.806, -1.891] | -10.366 [-14.613, -5.581] |
| orbit-dense-bao5-16 | 12–15 | +0.225 [+0.184, +0.284] | +0.033 [+0.026, +0.037] | -5.488 [-10.989, -2.056] | -3.044 [-4.945, -1.670] | -8.274 [-13.792, -4.321] |

**Similar net work can mask opposite torsional work.** During periods 4–7 the Roma and sharp walls differ in their mean total by 0.435 μJ. Yet the vertical force acting on twist takes 7.440 μJ from the Roma wing and adds 2.765 μJ to the sharp-wall wing. The vertical force acting on bending offsets most of this difference.

All 12 scored periods give positive net work on Roma and sharp. For Roma, the mean increases by 2.485 μJ from the first four periods to the last four, including a 2.539 μJ increase in vertical bending. For the sharp wall the entire observed range is 8.163999 to 8.164105 μJ.

**Bao5 extracts energy in every scored period.** Averaged over all 12 periods, the vertical force contributes −6.344 μJ through bending and −3.181 μJ through twist. The streamwise and spanwise terms add only 0.226 and 0.032 μJ, respectively. The sign difference between the wall models therefore persists with every force sample included.

Over all 12 periods, the **load discrepancy** is the compliance norm of the difference between mean complex generalized load and vortex load, relative to the norm of the vortex load. The last three columns are [signed projections of that difference](orbit-forces.md#amplitude-and-phase-of-the-generalized-load). The vertical component includes subtraction of the entire vortex reference. Negative entries oppose the overall difference.

| Wall | Net mean [min, max] (μJ) | Load discrepancy | x | y | z minus reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Roma | +10.365 [+5.316, +13.127] | 33.80% | +4.29% | +0.22% | +95.49% |
| Sharp | +8.164 [+8.164, +8.164] | 35.75% | +0.35% | +0.08% | +99.57% |
| Bao5 | -9.267 [-14.613, -4.069] | 41.77% | +1.54% | -0.20% | +98.66% |

## Which work was missing from the snapshots?

Each entry is **every-step work minus estimated work** with the same sign, units and summaries as above. A positive difference means that the sampled projection understated the work into the wing. The total work in the earlier study used every step, so only the Cartesian partition needs this comparison.

| Orbit | Cycles | x torsion | y bending | z bending | z torsion | Net |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| orbit-dense-roma-16 | 4–7 | -0.005 [-0.015, +0.008] | 0 [-0.002, +0.001] | -0.132 [-1.820, +0.709] | +0.162 [-0.308, +0.514] | +0.025 [-1.323, +0.921] |
| orbit-dense-roma-16 | 12–15 | +0.005 [-0.003, +0.016] | 0 [-0.002, +0.002] | +0.051 [-1.936, +1.468] | -0.193 [-0.638, +0.187] | -0.136 [-1.754, +1.557] |
| orbit-dense-sharp-16 | 4–7 | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | -0.001 [-0.001, -0.001] | -0.001 [-0.001, -0.001] |
| orbit-dense-sharp-16 | 12–15 | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | -0.001 [-0.001, -0.001] | -0.001 [-0.001, -0.001] |
| orbit-dense-bao5-16 | 4–7 | +0.032 [-0.017, +0.075] | -0.001 [-0.005, +0.007] | +1.520 [-3.296, +4.470] | -0.291 [-1.453, +0.574] | +1.261 [-3.851, +4.461] |
| orbit-dense-bao5-16 | 12–15 | -0.013 [-0.049, +0.055] | 0 [-0.005, +0.003] | +0.009 [-4.246, +2.607] | +0.298 [-1.859, +1.513] | +0.295 [-3.551, +3.392] |

For Roma the +0.025 μJ mean over periods 4–7 conceals substantial cancellation. The largest individual vertical work discrepancy is 2.087 μJ, in period 10. For the sharp wall the discrepancy in each direction is small even before adding directions. Bao5 period 9 illustrates why temporal sampling matters. The sparse estimate gives −8.085 μJ and the complete record gives −4.069 μJ. Although the sampled energy loss is nearly double, the sign of net work agrees for all 36 cycles across the three walls.

Use **nJ** for the following root mean squares over all 12 periods. A zero in the preceding table can be a rounding effect.

| Wall | x RMS (nJ) | y RMS (nJ) | z RMS (nJ) | Net RMS (nJ) | Largest absolute z error (nJ) | Period |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Roma | 11.27 | 1.293 | 1256 | 1257 | 2087 | 10 |
| Sharp | 0.02372 | 0.0003846 | 0.5929 | 0.617 | 0.6402 | 8 |
| Bao5 | 44.59 | 4.139 | 2941 | 2951 | 4390 | 4 |

## Check the histories and frame times

The [driver](../tools/beam_orbit.py) records the raw generalized force on each Cartesian axis before adding displaced-fluid inertia. The file `direction.npz` contains `Q_axis_Nm` indexed by accepted step minus one, then direction ($x,y,z$), then four bending and four twist coordinates. The same linear virtual-displacement map gives zero bending from $x$ and zero torsion from $y$. These directions refer to the integrated wall reactions in the fixed coordinate system. They do not isolate pressure, shear or any particular location.

The [comparison](../tools/orbit_dense.py) requires an exact common history. It checks the run settings, reference mode, solver and ASTRA sources, and every byte of the 23,212-row original history against the start of the longer run. The two driver versions have separate digests. The [orbit audit](../tools/beam_orbit_audit.py) verifies the archive checksums and the sum over axes at all 49,740 steps. Both sets of saved nodal forces are independently projected onto each Cartesian component and checked against the repeat at the corresponding step.

Rounding sample locations over the full run can move frames in an early cycle by a native step even when the histories are identical. The first four comparisons use the **original frame indices**. All subsequent cycles use the repeat’s frame indices. The `repeat_minus_sample_steps` and `repeat_minus_sampled` fields isolate what would change by sampling the repeated first four cycles on their own clock instead.

All three pairs agree byte for byte through the original 23,212 steps. The 113 original frames and 241 repeat frames per pair all match the recorded Cartesian loads with zero computed difference. Across periods 4–7, 24 saved phases moved one step later in each repeat. Using those later frames would have changed the sampled net work in Roma period 6 by −0.234 μJ and in Bao5 period 6 by +0.675 μJ. The largest corresponding change for the sharp wall is +0.143 nJ in period 5.

## Compute the differences

On each direction $a$, use the measured generalized loads $Q_{a,j}$ and analytic coordinate increments. With $D_a$ the [displaced-fluid return](orbit-forces.md#projection-and-work-convention), compare

$$
\begin{aligned}
W_a^{\text{native}}
 &= \sum_{j=0}^{n-1}
      \tfrac12 (Q_{a,j+1}+Q_{a,j})^T(q_{j+1}-q_j)+W(D_a),\\
W_a^{\text{sampled}}
 &= W(R_a+D_a).
\end{aligned}
$$

Here $R_a$ is the fundamental estimated on the actual frame clock. Each term is also computed separately over bending and twist. The all-step harmonic projection has to recover the direct trapezoidal sum. The mass correction cancels in their difference. Resolve that difference by [finite-cycle Fourier bins and endpoint change](orbit-forces.md#identify-what-the-clock-missed). During periods 4–7 the sum over directions must equal the work previously marked *Unassigned*.

The archive gives individual cycles, all 12 combined, and the two four-period blocks. Each group includes the complex-load projection against the [neutral vortex reference](neutral-mode.md). Work here characterizes these imposed cycles. Neither the force comparison nor the variation with period establishes free flutter onset.

## Reproduce

Use the [original four-cycle directories](beam-orbit.md#reproduce-the-comparison) at level 16. To generate the repeats, time pilot inputs with `--pilot` first and give them separate output directories. The following commands require a matching ASTRA build.

```sh
for wall in roma sharp bao5
do
    python -m tools.beam_orbit --wall "$wall" --level 16 --angle 0.05 \
        --cycles 12 --directional --out "runs/orbit-dense-$wall-16"
done
```

For existing directories, use the following offline commands from the source checkout. No ASTRA binary is required. Provide one or more matched pairs and a fresh JSON path.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m tools.orbit_dense \
    --pair runs/orbit-roma-16 runs/orbit-dense-roma-16 \
    --pair runs/orbit-sharp-16 runs/orbit-dense-sharp-16 \
    --pair runs/orbit-bao5-16 runs/orbit-dense-bao5-16 \
    --out runs/orbit-dense.json
python -m pytest -q tests/test_orbit_forces.py tests/test_orbit_dense.py
```

The [manufactured pair](../tests/test_orbit_dense.py) has cancelling force couples. The sparse estimate gets the total work right even though the errors in the $x$ and $z$ directions each exceed 10 μJ. The all-step archive recovers both errors.
