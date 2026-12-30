# How long must the cantilever vibrate?

**After 4.5 s the uniform 16-cell grid gives decay at 25.2405 m/s and growth at 25.5179 m/s.** The late [speed sweep](studies/beam-duration-sweep.json) passes all three time windows at both speeds. The dry-mass modal assurance criterion exceeds 0.99982 in each comparison, consistent with following the same motion.

This brackets a sign change **on this grid**. The three twist-rate secants suggest testing 25.43 m/s, about 8.3% below the [tunnel speed](molyneux.md) of 27.7368 m/s. Nearby, at 24.96312 m/s, [changing the grid at equal step size](beam-clock.md) reverses the sign. The bracket cannot establish a physical flutter speed. The reported 7.8 Hz is an average over several experimental settings.

## What changed with duration

The [two extended runs](studies/beam-duration.json) repeat the [sharp-wall cantilever](beam-wing.md) with the same single 8 Hz, 0.0002 m/s gust. Only the step count changes. The [original screen](beam-growth.md#one-rule-for-all-speeds) uses starts of 0.35, 0.55 and 0.75 s and ends at 1.50 s. Shift all four times forward by 1.50 s and again by 3.00 s. Keep the same motion, load, energy and angle criteria.

Each row shows the **last 0.75 s** of a block. Frequency is from twist. All five rates are in s⁻¹, positive for growth. Tip measures vertical displacement at the tip quarter chord. The combined decision uses all three starts. Rising and falling are supplementary whole-cycle estimates.

| Speed | End (s) | Hz | Twist | Tip | Window work | Rising | Falling | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 91% | 1.5 | 9.9001 | -0.09996 | -0.07347 | -0.01825 | -0.10368 | -0.11140 | uncertain |
| 91% | 3.0 | 9.9001 | -0.09418 | -0.09405 | -0.17517 | -0.09422 | -0.09402 | decay |
| 91% | 4.5 | 9.9001 | -0.09413 | -0.09413 | -0.12248 | -0.09413 | -0.09413 | decay |
| 92% | 1.5 | 9.8466 | +0.03641 | +0.05660 | +0.10930 | +0.03675 | +0.02691 | growth |
| 92% | 3.0 | 9.8469 | +0.04110 | +0.04113 | -0.05332 | +0.04113 | +0.04110 | uncertain |
| 92% | 4.5 | 9.8469 | +0.04112 | +0.04112 | +0.16041 | +0.04112 | +0.04112 | growth |

![Twist and work agree in sign on the late block. In the 92% middle block, energy falls between fixed endpoints while successive rising crossings show increasing energy.](figures/beam-duration.png)

**A** shows all three start times as a range, with markers at the latest start. **B** examines the highlighted disagreement. Squares mark the recorded energy at the work endpoints. Circles mark rising twist crossings. The grey curve is a reconstruction from the fitted motion.

- **First block.** The original 91% release remains uncertain. Its first tip fit misses the 20% criterion at 21.11%. At 92% the combined check gives growth, but starting at 0.35 s gives opposite whole-cycle estimates of +0.0152 and −0.0505 s⁻¹. The [multi-mode comparison](beam-tracking.md) tests sensitivity to competing components.
- **Middle block.** At 92% the motion grows while net window work is negative for every start. The combined direction remains uncertain. Every full cycle between like crossings gains energy at 92% and loses it at 91%.
- **Last block.** Tip residuals are below 0.0011% at both speeds. Across both crossing directions and all starts the whole-cycle rates range from −0.094132 to −0.094124 s⁻¹ at 91% and +0.041120 to +0.041124 s⁻¹ at 92%. These intervals share data. They measure sensitivity to window choice.

## Why work can disagree with twist

For this undamped wing, let $E=(q^TKq+v^TMv)/2$ be dry mechanical energy. Window work gives $g_W=W/(2\int E\,dt)$. The first work increment ends at the first fit sample. The [cycle check](../tools/beam_cycle_energy.py) begins at that sample and linearly interpolates energy and accumulated work at twist zeros. It uses both rising and falling crossings separately, requiring at least four periods, each within 10% of the fitted period. The amplitude estimate is $\log(E_b/E_a)/(2(t_b-t_a))$ between the first and last like crossings.

In panel B, energy falls from 4.640 to 4.245 nJ over the fixed window. Between rising crossings at 2.2861 and 2.9970 s it rises from 4.068 to 4.313 nJ over seven cycles. These are different portions of a real energy variation within each cycle.

The [retrospective check](studies/beam-duration-phase.json) fits all eight displacements and velocities to the measured twist exponent $g+i\omega$ with separate linear trends. Use only the complex tone amplitudes $A,V$ for reconstruction, with $\tau$ relative to the fit midpoint. Expanding the quadratic energy gives

$$
E_*(\tau)=e^{2g\tau}\left[B+\operatorname{Re}\left(H e^{2i\omega\tau}\right)\right],
\qquad
B=\frac{A^H K A+V^H M V}{4},\quad H=\frac{A^T K A+V^T M V}{4}.
$$

The twice-frequency component has amplitude $|H|/B=16.46\%$ here. The model reproduces the energy history to 0.0050% relative L2 error. Applying the original window to the model gives −0.05330 s⁻¹, close to the recorded −0.05332 s⁻¹. Equal phases cancel the oscillatory factor for a single tone. The check uses recorded motion and cannot independently validate the fluid forces.

## Reproduce

The first 33,124 and 33,488 accepted steps match the original CSV files byte for byte. Generalized displacements, velocities, accelerations and loads also match exactly. Both extended runs took two trials per step, with no site changes, retries or fallback links. Peak combined section rotation stayed below 0.000021 rad. Reconstructing step work from the averaged endpoint forces and displacement increments gives a cumulative energy defect below $7\times10^{-14}$ of peak energy in each run.

The [postprocessor](../tools/beam_duration_plot.py) prints the table from the archives. The optional figure needs Matplotlib.

~~~sh
python -m tools.beam_duration_plot --out runs/duration.png
python -m pytest -q tests/test_beam_duration*.py tests/test_beam_cycle_energy.py
~~~

For a fresh calculation, first follow the [pilot and short release commands](beam-sweep.md#example) for 91% and 92%. Use the same solver build throughout. The [duration generator](../tools/beam_duration.py) prepares two full simulations of 99,372 and 100,464 steps. The loop runs them. The last three commands are postprocessing only.

~~~sh
python -m tools.beam_duration --generate runs/duration-inputs
for input in runs/duration-inputs/*-long.json
do
    name=$(basename "$input" .json)
    terra run "$input" --out "runs/$name"
done
python -m tools.beam_duration --runs runs --out runs/duration.json
terra sweep runs/cantilever-sharp-91-16-small-long runs/cantilever-sharp-92-16-small-long \
    --starts 3.35 3.55 3.75 --out runs/duration-sweep.json
python -m tools.beam_duration_plot --runs runs --study runs/duration.json \
    --sweep runs/duration-sweep.json --phase runs/duration-phase.json --out runs/duration-new.png
~~~
