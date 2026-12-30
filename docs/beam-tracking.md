# Tracking the cantilever mode across releases

The sharp-wall [cantilever releases](beam-wing.md) show a change of sign in a twist-dominated oscillation between 91% and 92% of 27.7368 m/s. Across 18 matched fits the weakest dry-mass shape correlation between those two speeds is **0.99977**. The strongest competing shape scores 0.343. A switch between fitted poles is unlikely to explain this sign change.

The [combined screen](../tools/beam_growth.py) still reports **uncertain at 91%**. Its earliest quarter-chord tip fit has a 21.1% residual, above the 20% descriptive criterion. The shape result cannot promote that case to verified decay or establish a flutter speed.

![Cantilever frequencies, growth and shape correlations by speed](figures/beam-tracking.png)

The table uses rank 6 and 0.55–1.50 s. The rate range spans 18 fits. Dry 1 gives the first dry mode’s share of the tracked shape in the mass norm. The displacement residual includes all retained pole pairs and a trend. The last column follows the original combined motion and load checks.

| Speed | m/s | Hz | Rate (s⁻¹) | Rate range (s⁻¹) | Dry 1 | Residual | Screen |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 70% | 19.416 | 10.808 | −1.486 | −1.491 to −1.409 | 4.9% | 6.38% | uncertain |
| 80% | 22.189 | 10.423 | −1.090 | −1.095 to −0.974 | 9.4% | 4.39% | uncertain |
| 90% | 24.963 | 9.952 | −0.220 | −0.228 to −0.184 | 16.9% | 1.46% | uncertain |
| 91% | 25.240 | 9.900 | −0.094 | −0.102 to −0.069 | 17.9% | 1.25% | uncertain |
| 92% | 25.518 | 9.847 | +0.041 | +0.026 to +0.058 | 18.9% | 1.06% | growth |
| 95% | 26.350 | 9.681 | +0.510 | +0.480 to +0.510 | 22.2% | 0.59% | growth |
| 97% | 26.905 | 9.567 | +0.882 | +0.841 to +0.883 | 24.7% | 0.36% | growth |
| 100% | 27.737 | 9.390 | +1.552 | +1.539 to +1.554 | 28.7% | 0.15% | growth |

## Which motion is being followed?

All 126 adjacent-speed comparisons agree in both directions. The weakest match is 0.9845 from 90% to 80%. Of those 126 comparisons, 114 offer a competing pole at the lower speed. The strongest competitor scores 0.415. Matching by stiffness, closest frequency or largest twist would give the same selections across these releases.

At 70%, the 0.55–1.50 s rank-6 fit contains two substantial oscillations. The 4.126 Hz pair decays at −3.016 s⁻¹ and the 10.808 Hz pair at −1.486 s⁻¹. In the six fits beginning at 0.35 s, selecting by the largest mass-weighted displacement alone would pick the lower frequency. Across all windows a fit using only the tracked pair misses 58–77% of the mass-weighted motion at this speed. Other poles matter even when twist is well described.

At 91%, the tracked rate ranges from −0.1025 to −0.0687 s⁻¹. At 92% it ranges from +0.0261 to +0.0583 s⁻¹. The two reference fits give 9.900 and 9.847 Hz respectively. These windows overlap. Their ranges describe sensitivity to analysis choices, without independent repetitions or statistical confidence bounds.

Similar shapes at neighboring speeds still allow a substantial change from one end of the sweep to the other. Directly comparing 70% with 100% gives a mass-weighted score of 0.874–0.884. In the reference fits the phase of nose-up tip twist relative to downward tip-axis motion changes from −165.5° to −107.5°. Increasing the speed changes how the first two dry modes participate.

## How to repeat the analysis

Use the completed small-pulse directories from [the matched release study](beam-wing.md#matched-speeds-and-walls). Generate the case inputs, if needed, with `python -m tools.beam_study --generate runs/tracking-inputs --walls sharp --control small --levels 16 --speeds 70 80 90 91 92 95 97 100`. Follow the linked pilot and release instructions separately. The following commands read the completed histories without starting a flow solver.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m tools.beam_tracking runs --orbit docs/studies/beam-orbit.json \
  --out runs/beam-tracking.json
python -m tools.beam_tracking runs/beam-tracking.json --plot \
  --out runs/beam-tracking.png
python -m pytest -q tests/test_beam_tracking.py
```

The [analysis tool](../tools/beam_tracking.py) expects `cantilever-sharp-<percent>-16-small` folders. All runs start at rest with a 0.0002 m/s, one-cycle 8 Hz transverse gust. The analysis checks the exact cases, clocks, completion, endpoint equilibrium, displacement and velocity updates, tip motion and root loads. All six input digests for each of the eight releases in the [tracking report](studies/beam-tracking.json) match the corresponding files in the [release archive](studies/beam-wing.json).

The compact report retains complete complex shapes for the reference fit. Use `--full` for all shapes and `--partial` to identify gaps in an incomplete release matrix. A partial run requires the anchor release and ignores unfinished time histories.

## Identification and matching

1. Solve $K\Phi=M\Phi\Omega^2$ with $\Phi^T M\Phi=I$ using the dry beam stiffness and consistent mass. The first three dry frequencies are 3.511, 12.072 and 21.043 Hz. The eight coordinates comprise four semichord-scaled bending amplitudes followed by four nose-up twist amplitudes. Recover mass-normalized dry motion $x=\Phi^T M q$ and conjugate load $F=\Phi^T Q$.
2. Use the first two dry motion channels in Terra's [joint matrix pencil](../terra/response.py), following [Hua and Sarkar](https://intra.ece.ucr.edu/~yhua/MPM.pdf). Fit the six combinations of starts **0.35, 0.55, 0.75 s** and stops **1.25, 1.50 s**, each at ranks **4, 6, 8**. Use 0.55–1.50 s and rank 6 as the reference. The earlier stop is an additional sensitivity check. The archive includes the actual first and last accepted timestamps.
3. The pencil estimates positive-frequency poles $s=\sigma+i2\pi f$ using uniformly averaged blocks. Keep the existing pencil limits of 1.5 cycles or more, at least four blocks per cycle and at most 40 e-foldings in magnitude. The four-block limit excludes the highest dry frequency of 145.7 Hz in the reference window. At every native time sample, fit the retained pole pairs plus an offset and linear trend simultaneously to all eight dry coordinates. Fit velocities and endpoint forces separately on that same basis. The displacement convention is $\operatorname{Re}\{A\exp[s(t-\bar t)]\}$, with $A$ mapped back into the original eight coordinates. There is no frequency band chosen around an expected flutter mode.
4. Start at 100% speed with the pole contributing the largest norm of tip twist. At the next lower speed choose the highest mass-weighted modal assurance criterion (MAC), then require the reverse comparison to select the starting pole. This is a complex weighted form of [Allemang's criterion, §3.1](https://www.researchgate.net/publication/241159992_The_Modal_Assurance_Criterion_MAC_Twenty_Years_of_Use_and_Abuse).

$$
\operatorname{MAC}_M(A,B)=
\frac{|A^H M B|^2}{(A^H M A)(B^H M B)} .
$$

The score is unchanged by arbitrary nonzero complex scaling of either vector, including a time-origin shift. Ties to $10^{-12}$, numerically zero correlation or a failed reverse match stop continuation. No frequency or growth prior breaks ties. A single available pole has no runner-up. The report records all candidates, alternative choices by stiffness-weighted MAC, nearest frequency, twist and displacement magnitude, and skipped releases in partial reports. The four-channel motion and load screen is recomputed separately with its existing thresholds.

## Residuals and sensitivity

Measure residuals against the norm of the linearly detrended signal. For displacement, use either the dry mass norm $\|x\|_2$ or stiffness norm $\|\Omega x\|_2$ over samples and coordinates. Refit the selected pair alone with trend for the single-pair residual. A pair's strength is its reconstructed signal norm from the simultaneous fit divided by the detrended record norm. These strengths can exceed one because the fitted components can partially cancel.

The dry modal mass shares of a complex shape are $|(\Phi^T M A)_j|^2/(A^H M A)$. Multiplying the numerator by $\omega_j^2$ and changing the denominator to $A^H K A$ gives stiffness shares. They describe the fitted shape. They do not give the time-averaged energy fractions of a multi-frequency record.

Across all 144 fits the first two dry modes carry 99.12–99.71% of the tracked shape by mass and 96.33–99.04% by stiffness. At each speed the lowest mass-weighted correlation with its reference fit exceeds 0.9996.

For each fitted amplitude check the independently fitted velocity against $DA$ and the fitted force against $(K+DC+D^2M)A$, with $D=2\tanh(s\Delta t/2)/\Delta t$ from the native Newmark step. Normalize by the predicted magnitude using the mass norm for velocity and inverse-stiffness norm for load. These tests address the quality of a fitted exponential. The complete recorded trajectory obeys a separate per-step equilibrium check.

The velocity and force mismatches reach 1.58% and 8.45% respectively. The relative norms of the full-record discrete equilibrium and kinematic defects are below $3\times10^{-14}$. The difference measures the effect of fitting a small family of exponentials.

### Does the fitted load supply the expected work?

Let $a,V,F$ be the fitted displacement, velocity and force amplitudes of one pole in the mass-normalized dry basis, with $a=\Phi^T M A$ and $C_m=\Phi^T C\Phi$. Average over an arbitrary common phase at a fixed time. Divide the net input power by twice the structural energy to obtain

$$
g_W=\frac{\operatorname{Re}\{V^H(F-C_m V)\}}
{\|V\|_2^2+\|\Omega a\|_2^2}.
$$

An exact Newmark pole satisfies $V=Da$ and $F-C_m V=\Omega^2 a+DV$, so $g_W=\operatorname{Re}D$. This check uses the **fitted** $V,F$ in the numerator. It can expose errors in load phase even if the displacement fit looks good. It omits cross terms between poles and shares the same recorded trajectory. Use the [combined screen](beam-growth.md) for integrated work on the actual motion.

All 144 estimates of $g_W$ agree in sign with the tracked pole. Across all 18 fits at 91%, $g_W$ ranges from −0.1092 to −0.0811 s⁻¹. At 92% it ranges from +0.0327 to +0.0527 s⁻¹. The largest absolute difference from $\operatorname{Re}D$ at those two speeds is 0.0351 s⁻¹ at rank 4, 0.0131 s⁻¹ at rank 6 and less than 0.00007 s⁻¹ at rank 8.

### Changing which modes seed the fit

As an additional observability check after the initial fits, repeat the 0.55–1.50 s rank-8 pencil with the first **four** dry motion channels. Match its poles to the two-channel rank-8 result by dry-mass MAC. Neither this check nor the archived vortex comparison affects the tracked choices.

All eight matches exceed 0.99998. The largest differences between the two-channel and four-channel fits are 0.0086 Hz and 0.0343 s⁻¹, both at 80%. Some weaker poles are unreliable. For instance, the four-channel fit at 100% also finds 20.76 Hz near the third dry mode. Its fitted force differs from the predicted force by 108%.

The original joint fit of twist, axis motion and clamp loads shows a larger sensitivity at 80%. For 0.75–1.50 s at rank 4 the two dry channels give −1.095 s⁻¹ and the joint fit gives −0.824 s⁻¹. At rank 8 they give −1.091 and −1.088 s⁻¹. All three single-tone quarter-chord tip fits at 80% exceed the original residual limit.

## Comparison with the vortex-lattice shape

The optional `--orbit` input uses the six fields of `reference` in the [prescribed-orbit archive](studies/beam-orbit.json). It checks unit positive tip twist and the dry beam equation with the 12 × 24 [neutral lattice](neutral-mode.md) clock. The stored digest covers only those six fields, serialized as sorted compact JSON. Additional prescribed-flow cases do not change it.

That lattice gives a neutral motion at 26.992 m/s and 7.121 Hz, with 81.3% of its modal mass share in the first dry shape. At 27.737 m/s the tracked 9.390 Hz component has 28.7% in that shape. Its MAC against the lattice shape is 0.718 by mass and 0.874 by stiffness. A weak 5.190 Hz competitor gives 0.865 by mass and 0.694 by stiffness. It represents just 0.26% of the detrended mass-weighted displacement norm. A high score on one metric would be insufficient to identify this weak pole with the lattice solution.

These are different speeds and aerodynamic models. The measured 7.8 Hz was a pooled average for several [tunnel configurations](molyneux.md). The histories here come from one 16-cell-per-chord grid, one wall treatment and one gust amplitude. Mode continuity over those histories cannot establish convergence in time step, grid, wall model, excitation or structural resolution.

## Matching grids at the same speed

**At 24.96312 m/s, changing the uniform grid from 16 to 24 cells per chord reverses the sign of both the tracked rate and its fitted work in all 18 comparisons.** Every selected pole is the reciprocal best match. A swap to another fitted pole looks unlikely, but the mode shape changes appreciably. The speed trend at 16 cells per chord is insufficient to predict stability on a finer grid.

The [grid report](studies/beam-tracking-grids.json) pairs uniform grids U16 and U24 with fine boxes B16 and B24. Each number gives the cells per chord near the wall. The box exterior is 2:1 coarser. Each row uses the same rank-6 fit over 0.55–1.50 s. Phase is nose-up twist relative to downward tip-axis displacement. A [separate comparison](#holding-the-clock-or-the-grid-fixed) shortens the step on U16.

| Grid | Step (µs) | Hz | Rate (s⁻¹) | Work rate (s⁻¹) | Dry 1 | Phase | Twist (µrad) | Residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U16 | 45.79 | 9.952 | −0.220 | −0.213 | 16.9% | −137.9° | 12.6 | 1.46% |
| U24 | 30.53 | 9.407 | +2.172 | +2.172 | 38.6% | −70.3° | 171.7 | 0.10% |
| B16 | 45.79 | 9.928 | −0.221 | −0.209 | 17.0% | −137.7° | 99.1 | 6.17% |
| B24 | 30.53 | 9.749 | +2.419 | +2.431 | 19.3% | −129.3° | 4908.0 | 25.98% |

Twist is the amplitude of the selected exponential at 1.025 s. For the archived complex beam coordinates $A$, the four [twist shape functions](../terra/flutter.py) give $|A_5-A_6+A_7-A_8|$ radians at the tip. The total motion also contains other poles and a trend.

- **Uniform refinement.** The U16 to U24 dry-mass MAC spans 0.9336–0.9348, well below the minimum of 0.9845 between adjacent speeds on U16. Competing shapes score at most 0.3325 forward and 0.5742 in reverse. Stiffness MAC stays above 0.9875. The first dry mode gains substantial weight, and the relative bending and twist phase changes by 67.6°. The rate difference spans +2.326 to +2.393 s⁻¹, with U24 rates of +2.142 to +2.182 s⁻¹. All three pairings among U16, U24 and B16 agree on the selected poles across all 18 fits.
- **Changing the exterior.** U16 and B16 agree closely on shape, with dry-mass MAC above 0.99994. Both tracked rates stay negative. Yet the B16 component has 7.9 times the U16 twist amplitude at the fit midpoint. The rate difference spans −0.006 to +0.113 s⁻¹, with the largest shift at rank 4. The box calculation changes the response, even where the fitted rates nearly agree. Both combined screens remain uncertain.

### B24 has competing modes

**The B24 result is uncertain.** The tip reaches 0.803° of twist. The [grid study](beam-grid.md) records 1,370 site coverings and 1,439 uncoverings. The joint motion and load check fails in all three windows. The quarter-chord tip residuals are 33.3%, 29.1% and 27.4%. The predetermined reference fit has a 25.98% mass-weighted residual and a dry-mass MAC of 0.8925 with U24. Its rate alone is unreliable.

Two problems emerge when changing the rank and interval.

1. At rank 6 over 0.75–1.25 s, U16 selects 9.748 Hz, while U24 selects a weaker 7.870 Hz component. Both shape matches are reciprocal. The U24–B24 comparison therefore has 17 consistent pairs out of 18. The archive omits differences for the inconsistent pair.
2. At rank 8 over 0.55–1.50 s, both uniform grids select a weak 8.590 Hz pole at −0.800 s⁻¹. On U16 the MAC scores are 0.9786 for that pole and 0.9751 for a much stronger 9.762 Hz component at +2.500 s⁻¹. Stiffness MAC and twist strength select the stronger one. The weaker pole's fitted force differs from its required load by 90.6%, and its fitted work suggests +1.345 s⁻¹. A reciprocal best match can still be misleading.

The 18 B24 rates span −0.800 to +2.858 s⁻¹. Fitted growth and work disagree in sign twice. No low-quality fit is silently removed, and this calculation supplies no reliable grid-converged growth rate.

See the [grid study](beam-grid.md) for the independent checks on the full histories. To reproduce the comparison, use the same U16, U24, B16 and B24 histories and run

~~~sh
python -m tools.beam_tracking runs --grids runs/beam-tracking.json \
  --boxes 16 24 --out runs/beam-tracking-grids.json
~~~

Omit `--boxes` to compare the uniform pair alone. Supply `--boxes 16 24 32` to include all three local grids once those runs finish. Give the tool the speed report produced from the **same** U16 trajectory. It checks all six U16 file digests, its candidate frequencies and rates, the declared input and box bounds, the common Terra and ASTRA source and build identities, and each dry operator. The optional refinement driver has its own digest. The separate [grid diagnostics](../tools/beam_grid.py) cover pilot agreement, interface fluxes and inlet comparisons.

For each rank and interval, start from the U16 pole selected in the speed sweep. Compare each other grid directly with U16, then require every pair of grids to select the same poles reciprocally. A pair can disagree even if both match U16. Report all links and compute rate differences only for consistent pairs, second grid minus first. Each exponential fit uses the grid's native clock and its own $D$. No force or motion is interpolated between grids. Thin-wing resolution, wall alignment, time step and the placement of the coarse interface can all affect the result.

## Where the power changes

**The fitted torsional loads remove much less energy on U24.** For a common complex tip twist of +10 µrad, the U16 to U24 change in phase-averaged power is +7.49 nW. Bending accounts for −0.01 nW and torsion for +7.50 nW. Across the 18 matched fits the bending change spans −0.059 to +0.064 nW and the torsion change spans +7.484 to +7.539 nW.

The [work archive](studies/beam-mode-work.json) uses the same matched poles. Refit the eight beam amplitudes $A$, velocities $V$ and exterior loads $Q$ simultaneously with all retained frequencies and trend, then multiply all three vectors by the same complex scale to set tip twist. The scale removes the large differences in release amplitude. The following powers are **at that amplitude**. They average over phase at the window midpoint and exclude all other poles and cross terms. Positive power adds energy.

| Grid | Bending (nW) | Torsion (nW) | Total (nW) | Torsion phase | Total with exact pole velocity (nW) | Required by dry pole (nW) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| U16 | +9.046 | −9.683 | −0.636 | −118.9° | −0.651 | −0.659 |
| U24 | +9.036 | −2.178 | +6.858 | −99.6° | +6.858 | +6.857 |
| B16 | +9.028 | −9.653 | −0.624 | −118.4° | −0.616 | −0.660 |
| B24 | +14.864 | −7.411 | +7.454 | −107.9° | +7.682 | +7.398 |

For each family of four beam coordinates, form $Z=V^H Q/2$. Its real part gives power. The angle $\phi$ gives the effective phase of that family's force relative to its velocity. For torsion, $r=|Z|$ drops from 20.044 to 13.050 nW and the angle approaches −90°. Using arithmetic means, the exact symmetric split is

$$
\Delta\operatorname{Re}Z
= \bar r\,\Delta\cos\phi + \overline{\cos\phi}\,\Delta r .
$$

The phase term contributes +5.232 nW and the magnitude term +2.273 nW. Both terms include the structural motion. Dividing each family's power by twice **total** dry energy removes the arbitrary amplitude scale. From U16 to U24 the bending contribution changes by −0.160 s⁻¹ and torsion by +2.545 s⁻¹.

For a second check use $V=DA$, first with the fitted force and then with the required dry load $(K+D^2M)A$. The latter balances exactly at $\operatorname{Re}D$. The offset mass couples the families. If each receives half the real cross-energy term, the required bending power contains

$$
T=-\tfrac12 |D|^2\operatorname{Im}(D)\operatorname{Im}(A_b^H M_{bt} A_t)
$$

in addition to its signed energy-growth term. Torsion contains $-T$. Here $T$ is +9.032 nW on U16 and +8.787 nW on U24. The transfer cancels in total power. This check uses equilibrium on the recorded motion. It cannot independently validate the fluid loads or identify which flow feature changed their phase.

### Prescribing those shapes in the vortex lattice

Apply the [exponential wake response](beam-frequency.md#growing-motion-and-periodic-motion) with each fitted $A$, complex $s$ and native $DA$, at 24.96312 m/s with an exposed root and a 20-chord wake. The periodic sensitivity repeats the lattice calculation with growth set to zero and the same frequency and shape. The [history replay](beam-replay.md) instead includes a filtered superposition of motions.

| Grid motion | 12 × 24 bending (nW) | 12 × 24 torsion (nW) | Torsion phase | Total (nW) | 24 × 48 total (nW) | Periodic 12 × 24 total (nW) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| U16 | +15.446 | −30.611 | −138.0° | −15.166 | −13.323 | −15.024 |
| U24 | +8.771 | −25.034 | −133.4° | −16.263 | −14.347 | −17.038 |
| B16 | +15.451 | −30.468 | −137.9° | −15.017 | −13.182 | −14.875 |
| B24 | +23.284 | −28.556 | −137.0° | −5.272 | −3.730 | −6.980 |

The lattice removes energy on all 72 prescribed fits. On U24 its bending power is close to the fitted value, but it removes another 22.86 nW through torsion. Extending the 12 × 24 wake to 30 chords changes each reference total by less than 0.002 nW. Using the U24 clock throughout, the U16 shape with the U24 exponent gives −11.714 nW and the U24 shape with the U16 exponent gives −19.693 nW. The linear, attached-flow lattice cannot reproduce the sign reversal on these imposed motions. These work rates do not predict a free lattice pole. The B24 estimates inherit the mode ambiguity described above.

The [diagnostic](../tools/beam_mode_work.py) can recompute the split and panel study directly from archived complex amplitudes. Omit the second command if the raw releases are unavailable. The raw path checks all six digests per run, then verifies fitted power and velocity and load mismatches against the grid report.

~~~sh
python -m tools.beam_mode_work docs/studies/beam-mode-work.json --stored \
  --out runs/beam-mode-replayed.json
python -m tools.beam_mode_work runs --grids runs/beam-tracking-grids.json \
  --out runs/beam-mode-refitted.json
python -m pytest -q tests/test_beam_mode_work.py
~~~

## Holding the clock or the grid fixed

**The sign change persists at equal physical time step.** The [clock study](beam-clock.md) adds a release on the U16 grid with the shorter U24 step. This case, U16-24, retains the 16-cell wall placement and spatial grid. We check its complete 49,140-step record and fit the same windows and ranks as above on the original clock. We then match U16-24 directly to both uniform releases and repeat the +10 µrad power calculation.

| Release | Step (µs) | Hz | Rate (s⁻¹) | Fitted work rate (s⁻¹) | Bending (nW) | Torsion (nW) | Total (nW) | Screen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| U16 | 45.79 | 9.952 | −0.220 | −0.213 | +9.046 | −9.683 | −0.636 | uncertain |
| U16-24 | 30.53 | 9.970 | −0.307 | −0.300 | +9.125 | −10.022 | −0.897 | decay |
| U24 | 30.53 | 9.407 | +2.172 | +2.172 | +9.036 | −2.178 | +6.858 | growth |

All 18 fits agree on the directions of both changes. Every direct match is reciprocal.

- **Same spatial grid.** Shortening the U16 step by one third moves the fitted rate farther into decay, shifting it by −0.087 to −0.068 s⁻¹. Dry-mass MAC stays above 0.99947. The reference motion on U16-24 has a 1.29% displacement residual and 15.6% of its modal mass in the first dry mode. Torsional power decreases by 0.339 nW in this fit.
- **Same clock.** Changing from U16-24 to U24 raises the rate by +2.408 to +2.480 s⁻¹ and reverses the fitted work sign in all 18 fits. Dry-mass MAC ranges from 0.9225 to 0.9237. The first dry mode gains weight and twist relative to downward motion shifts by 70.2°. At the reference fit the net power increases by 7.754 nW. Bending contributes −0.090 nW and torsion +7.844 nW. The torsional phase and magnitude terms contribute +5.311 and +2.533 nW, respectively.

The small difference between Newmark velocity conventions cannot account for these changes. For each of the 54 fits hold $A$, $Q$ and $s$ fixed, normalize to 10 µrad, and evaluate $D$ at both steps. The largest change in $\operatorname{Re}D$ is below $2.3\times10^{-6}$ s⁻¹. The largest change in $\operatorname{Re}[(DA)^H Q]/2$ is below $2.6\times10^{-6}$ nW. This [archive check](../tests/test_beam_mode_work.py) isolates the conversion of a fitted pole to a velocity. It says nothing about time-discretization errors in the coupled trajectory itself.

The equal-clock runs use identical sampled inlet commands. They still differ in wall resolution, placement relative to lattice links, lattice velocity and collision scaling. The two changes along this path do not uniquely identify the underlying cause or establish convergence.

The [paired poles](studies/beam-tracking-clocks.json) and [paired powers](studies/beam-mode-work-clocks.json) use the same U16 and U24 files as the grid comparison. The clock labels follow the [control generator](../tools/beam_clock.py). Pass only the extra case codes. The tool includes U16 and U24 automatically.

~~~sh
python -m tools.beam_tracking runs --grids runs/beam-tracking.json \
  --clocks u16-24 --out runs/beam-tracking-clocks.json
python -m tools.beam_mode_work runs --grids runs/beam-tracking-clocks.json \
  --out runs/beam-mode-work-clocks.json
python -m tools.beam_mode_work docs/studies/beam-mode-work-clocks.json --stored \
  --grids docs/studies/beam-tracking-clocks.json --out runs/beam-clock-replayed.json
~~~
