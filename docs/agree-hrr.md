# Can a stress blend keep the AGREE WALE calculation running?

The [WALE closure control](agree-closure.md) stopped during startup.
This follow-up tests the optional stress blend in
[ASTRA a031e24](https://github.com/5njtgrv9wn-svg/ASTRA/blob/a031e2460022bfcf866af9556c03c6285343062f/les/WALE_MODES.md).
It repeats both options on that build and compares its unblended
record with the earlier build. The original rejection remains in the
closure study.

The blend allowed all 89,659 steps to run. **The computed work has
the wrong sign in every scored cycle.** The mean is −0.217 J per
cycle compared with the inferred +3.418 J. A stable calculation can
still give misleading aerodynamic damping.

![Matched startup, activation of blending and reflected torque differences](figures/agree-hrr.png)

## Matched startup

Without blending, the two builds give bit-for-bit identical accepted
histories, all 222 sampled rows and the [same stress failure](agree-closure.md#rejected-pitch-history)
at step 22,168. The speed limit was respected, but the raw stress norm
reached 1.009. The largest contribution was the out-of-plane shear
$A_{xy}$, a component that should vanish in a symmetric planar flow.

| Quantity | Original WALE | WALE with blend |
| --- | ---: | ---: |
| Fixed hold, mean moment coefficient | −0.07320 | −0.07325 |
| Fixed hold, RMS second difference / 4 | 0.00204 | 0.00000178 |
| Last shared 1,000 steps, mean moment coefficient | −0.1236 | −0.1513 |
| Same window, RMS second difference / 4 | 0.01670 | 0.00107 |
| Same window, RMS moment coefficient in high band | 0.01672 | 0.00103 |
| Same window, RMS drag coefficient in high band | 0.06757 | 0.00229 |
| Same window, RMS difference in reflected moments | 0.06594 | 0.00313 |

The fixed rows use only the second half of the hold. The last shared
window is steps 21,168–22,167 in the pitch ramp. High-frequency
variations in moment are much smaller with blending. The mean and
lower frequencies also change. The unblended run is already affected
by a spanwise disturbance, so the difference cannot measure physical
load accuracy.

Across 896 regular samples of the blended run, the time mean of the
spatial mean of $\beta$ was $1.74\times10^{-5}$. The maximum sampled
value was 0.00901 and 0.249% of sites on average exceeded 0.001.
No sampled weight reached 0.01. Peak sampled lattice Mach and density
excursion were 0.236 and 4.14% including startup. The sampled peak
$\nu_t/\nu$ reached 2,486. Small typical weights therefore do not
imply small unresolved or compressibility effects.

## Six-cycle comparison

The blended run passes both original mirror checks. The RMS moment
coefficient difference is 0.00848 and the RMS normal wall velocity
is $0.00174U$. Their common limit is 0.01 in normalized units.
A post hoc split shows that the moment difference was 0.0188 in the
first scored cycle and 0.000583 in the last. The original and
reflected bodies separately give mean work of −0.210 and −0.224 J.
The tunnel check would fail if applied only to the first scored cycle.
Neither of these mirror tests constrains spanwise velocity. The
completed run did not retain spanwise fields or populations.

| Quantity | WALE with blend |
| --- | ---: |
| Work in consecutive cycles 4–9 (J) | −0.145, −0.222, −0.243, −0.202, −0.265, −0.225 |
| Mean first harmonic of moment / inferred amplitude | 7.57% |
| Phase error at 3.5 Hz | +84.7° |
| Mean work from quarter-chord moment (J) | −0.5762 |
| Mean lift-arm and drag-arm contributions (J) | +0.3531 and +0.0063 |
| Mean work less nominal damping loss (J) | −3.5664 |

The modeled fluid removes energy. In contrast, the
[Smagorinsky case](agree.md) gives +0.150 J on the same trajectory.
Neither result supports the rig's nominal damping loss of 3.350 J.
The blend has no unblended WALE score for a direct comparison over
the last six cycles.

## What changes

Both cases use the original [prescribed orbit](agree.md), 40 cells
per chord, one periodic span interval, two reflected sharp sections,
nominal lattice speed 0.05, recursive collision, and WALE with
$C_w=0.5$. The section Reynolds number is 580,000. The nominal
3.5 Hz clock is an assumption for the published angle loop.
The source moment never enters either computation.

The only option changed within the pair is `hrr="defect"`. Hybrid
recursive regularization combines two second-moment estimates.
[Jacob, Malaspinas & Sagaut (2018)](https://doi.org/10.1080/14685248.2018.1540879)
introduced this approach for large-eddy simulation.
[Spinelli et al. (2023), equations 15–17](https://elib.dlr.de/194583/2/1-s2.0-S0045793023000580-main.pdf#page=3)
show the raw and gradient terms. In
[ASTRA's D3Q19 implementation](https://github.com/5njtgrv9wn-svg/ASTRA/blob/a031e2460022bfcf866af9556c03c6285343062f/les/lattice.h#L133-L151)
let $A$ denote the trace-free incoming nonequilibrium stress and
$S$ the trace-free symmetric gradient of the streamed velocity.
In lattice units, with density $\rho$ and shear relaxation time
$\tau$, the gradient estimate is $A_g=-2\rho\tau S/3$. Use

$$
B=A-A_g,\quad D=\frac{9 B:B}{4\rho^2},\quad
\beta=\frac{D}{1+D},\qquad A_{\rm used}=A-\beta B .
$$

The local weight is specific to ASTRA. Neither reference validates this
choice or its accuracy in separated flow. The original stress and speed
limits still apply. The WALE formula remains fixed, but stress changes
can alter the evolving velocity, modeled viscosity and dissipation.
A small mean weight can coexist with local changes to the force.

Both cases use the following predictor bounds on the active bulk fluid.
The site check takes place before the correction at the moving wall.

| Quantity | Original WALE | WALE with blend |
| --- | --- | --- |
| Density ratio | $(0.5,1.5)$ | Same |
| Lattice speed | $<0.2$ | Same |
| Raw stress norm | $<1$ | Same |
| Modeled viscosity | Finite, nonnegative | Same |
| Defect $D$ | Unused | Finite, nonnegative |
| Weight $\beta$ | Unused | $[0,1]$ |
| Blended stress norm | Unused | $<1$ |

The dashed speed limit in the figure uses lattice Mach
$\sqrt{3}\times0.2$. It is shown for context. The plotted field values
are postcollision samples. Rejection can occur on the next pull and
can be driven by another quantity, as happened in the original WALE
run. The extra check on the blended stress does not weaken the
raw-stress guard.

## Protocol

The issue and geometry were chosen after the earlier failure. We set
the following comparison windows before running this new pair.

* Compare steps 8,002–16,003, the second half of the fixed hold, and
  the last 1,000 mutually accepted steps. Time starts at the beginning
  of the inflow ramp. One step lasts 34.911 μs.
* For each coefficient compute the mean, RMS around that mean, RMS
  of $(a_j-2a_{j-1}+a_{j-2})/4$, and RMS in 0.4–0.5 cycles per step.
  Use the untapered one-sided spectrum after subtracting the mean.
  The Nyquist bin, when present, counts once. This high band is about
  11.46–14.32 kHz. The second difference gives unit gain at Nyquist
  and $\sin^2(\pi f)$ at $f$ cycles per step. Physical transients,
  occupancy changes and spectral leakage can contribute to both.
  The plot uses 98 differences within each 100-step block. No force
  filter is applied in the solver or in the work estimate.
* Every 100 steps record peaks of Mach number, fractional density
  excursion and $\nu_t/\nu$. Record the mean and maximum of $\beta$
  and fractions above 0.001 and 0.01. Viscosity and weight use active
  interior sites, excluding the two axial end planes. Each regular
  snapshot carries equal weight. The final accepted state is retained
  separately when it falls between samples. A sampled peak can miss
  the next predictor failure.
* For a rejected step, retain the previous state and recompute the raw
  streaming moments on ordinary interior fluid sites as described in
  the [rejection check](agree-closure.md#rejected-pitch-history).
  Measure the distance to the last committed section in its rotating
  frame after folding any reflected site into the primary tunnel.
* A complete record still has to pass the original tunnel checks over
  cycles 4–9. The RMS difference in moment coefficient between the
  bodies must be below 0.01 and the RMS normal velocity on both mirror
  planes below $0.01 U$. Keep every moment and use the original
  400-step cadence plus the last step for the velocity check. A stopped
  or asymmetric run receives no work score.

The [summary](studies/agree-hrr.json) also checks power from the
elastic-axis torque and prescribed pitch rate, moment transfer from
the moving quarter chord, the occupancy and link histories, and
raw array digests. Prescribing a measured angle does not test the
growth of a free oscillation. One span plane excludes spanwise
instabilities and the 40-cell grid severely under-resolves the physics
near the wall.

## Reproduce

First complete the [original orbit](agree.md#reproduce) and
[rejection replay](agree-closure.md#reproduce) on
[ASTRA f8b988c](https://github.com/5njtgrv9wn-svg/ASTRA/tree/f8b988c4267ca068809ac7c7161e34af6d2885ac/les).
Use a separate checkout of a031e24 for the two new runs. From Terra
with the same inputs and Python environment, run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../ASTRA-I/les"
make -C ../ASTRA-I/les
python -m pytest -q tests/test_agree_hrr.py
for mode in wale defect
do
    nice -n 19 python -m tools.agree_hrr runs/agree/results/orbit-40 \
        "runs/agree/trace/I-$mode" --model "$mode"
done
python -m tools.agree_hrr_report runs/agree/results/orbit-40 runs/agree/trace \
    --summary runs/agree/hrr-summary.json --figure runs/agree/hrr.png
```

Use fresh output directories. The optional `--pilot` flag gives only a
320-step timing estimate with abbreviated startup. The recorder
treats a low-Mach stop as an observed rejection and writes the last
accepted state. Inspect `completed` in `meta.json`. Solver version checks
and matched inputs cannot guarantee the same breakdown step on other
platforms.

The prescribed angle and reconstructed work are adapted from Dimitris
Gkiolas and Marinos Manolesos, *Experimental Database of Gust Induced
Stall Flutter*, [AGREE v2, Zenodo (2026)](https://doi.org/10.5281/zenodo.21827701)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We fitted the angle, integrated the published loop and calculated
the numerical comparisons.
