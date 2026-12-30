# Which force directions do work on the cantilever?

The wing follows the [neutral vortex-lattice mode](neutral-mode.md) at 26.99221453 m/s and 7.12053883 Hz with 0.05° peak tip twist. These [three-dimensional ASTRA cases](beam-orbit.md) use 16 cells per chord. The motion is prescribed. Forces never feed back into the orbit, so these measurements alone cannot determine a free growth rate or flutter speed.

**The total work is measured at every time step. Directional work is estimated from snapshots.** The [records](studies/orbit-forces.json) retain both quantities and the difference between them. Forces act on the wing and positive work adds structural energy. The work and load comparisons average over cycles 4–7 after a stationary cycle, a smooth startup cycle and one full-amplitude settling cycle.

![Mean work associated with the horizontal forces and with the vertical force difference, and work missed by the sampled partition in each period](figures/orbit-forces.png)

## Work per cycle

In each row add $x$, $y$, $z$ and *Unassigned* to recover *All*. The latter uses all 3,316 native intervals per cycle. Components include the displaced-fluid correction for diffuse walls. The unsteady vortex lattice method (UVLM) uses vertical panel forces on the mean sheet. Its 12 × 24 reference has zero net work on this path. Refining to 24 × 48 gives +1.4683 μJ at the same speed and frequency, a [separate source of uncertainty](neutral-mode.md#hold-the-path-fixed-while-changing-resolution). The last column subtracts the 12 × 24 reference work from the estimated vertical term. A printed zero can indicate rounding to the nearest 0.0001 μJ.

| Orbit | Work (μJ) | x | y | z | Unassigned | All | UVLM | All − UVLM | z − UVLM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| orbit-roma-16 | Bending | 0 | +0.0395 | +15.6936 | -0.1320 | +15.6012 | +14.4571 | +1.1441 | +1.2366 |
| orbit-roma-16 | Torsion | +0.4430 | 0 | -7.6021 | +0.1570 | -7.0021 | -14.4571 | +7.4550 | +6.8550 |
| orbit-roma-16 | Total | +0.4430 | +0.0395 | +8.0916 | +0.0250 | +8.5991 | 0 | +8.5991 | +8.0916 |
| orbit-sharp-16 | Bending | 0 | +0.0189 | +4.9460 | +0.0002 | +4.9651 | +14.4571 | -9.4919 | -9.5111 |
| orbit-sharp-16 | Torsion | +0.4338 | 0 | +2.7659 | -0.0008 | +3.1989 | -14.4571 | +17.6560 | +17.2230 |
| orbit-sharp-16 | Total | +0.4338 | +0.0189 | +7.7119 | -0.0006 | +8.1641 | 0 | +8.1641 | +7.7119 |
| orbit-bao5-16 | Bending | 0 | +0.0322 | -8.6350 | +1.5190 | -7.0837 | +14.4571 | -21.5407 | -23.0920 |
| orbit-bao5-16 | Torsion | +0.2002 | 0 | -3.2246 | -0.2581 | -3.2825 | -14.4571 | +11.1746 | +11.2325 |
| orbit-bao5-16 | Total | +0.2002 | +0.0322 | -11.8596 | +1.2609 | -10.3662 | 0 | -10.3662 | -11.8596 |

**Most of the discrepancy lies in the estimated vertical load.** Roma and sharp give similar net work (+8.60 and +8.16 μJ), but the split changes enough that torsion reverses sign. For sharp, torsion delivers +3.20 μJ instead of absorbing the vortex model’s 14.46 μJ. The estimated vertical term contributes +17.22 μJ of the +17.66 μJ difference. For Bao 5, the −21.54 μJ bending change outweighs the +11.17 μJ torsional change.

All three estimates associate positive work with streamwise forces. These contributions are much smaller than the changes in the vertical terms. The sharp record provides the cleanest sampling check. For both diffuse walls the unassigned work in individual periods can exceed the estimated horizontal work.

## Amplitude and phase of the generalized load

The work uses only the part of the load in phase with velocity. To include the force in phase with displacement as well, compare the complex fundamental $F$ with the vortex result $F_V$. Define $\delta=F-F_V$ and use $\langle u,v\rangle=u^H K^{-1}v$ to account for coordinate scaling. *Gap / UVLM* is $\|\delta\|/\|F_V\|$. Each other column gives $\operatorname{Re}\langle a,\delta\rangle/\|\delta\|^2$ for one term $a$ of the difference. These signed percentages use the mean phasors and sum to 100% up to rounding. A negative term opposes the overall difference. The projection is undefined for a vanishing difference.

| Orbit | Gap / UVLM | x | y | z − UVLM | Unassigned |
| --- | ---: | ---: | ---: | ---: | ---: |
| orbit-roma-16 | 32.24% | 4.62% | 0.21% | 96.46% | -1.29% |
| orbit-sharp-16 | 35.75% | 0.35% | 0.08% | 99.57% | -0.002% |
| orbit-bao5-16 | 42.83% | 1.38% | -0.19% | 104.34% | -5.52% |

For Bao 5 the estimated vertical projection exceeds 100% because other terms oppose it. These projections measure alignment with a load difference. Taking the norm after averaging the phasors gives a different statistic from the [mean of four separate force differences](beam-orbit.md#what-the-wing-receives). For Bao 5 these are 42.83% and 43.92%, respectively.

## Check sampling before comparing the directions

Each cycle includes 16 nodal intervals and both ends. The following percentages are maxima over the four cycles. We flag cycles above 5% on any of the first four checks, or at least 5% on the last. These are reporting thresholds. Passing the checks cannot bound the error of a particular direction.

| Orbit | Work | Split frames | Shifted clock | Force | High variance | Warned cycles |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| orbit-roma-16 | 12.60% | 447.28% | 15.85% | 5.99% | 53.58% | 4, 5, 6, 7 |
| orbit-sharp-16 | 0.006% | 0.03% | 0.008% | <0.001% | <0.001% | none |
| orbit-bao5-16 | 30.96% | 1763.55% | 32.12% | 14.48% | 23.23% | 4, 5, 6, 7 |

For the first three columns, take the largest absolute work discrepancy over bending, torsion and net, relative to the magnitude of the UVLM bending work (14.4571 μJ per cycle here). The vortex net is nearly zero.

* **Work** compares the sum of the sampled Cartesian estimates with all native steps.
* **Split frames** compares each direction with two coarser fits using alternating interior frames. Both retain the two endpoints.
* **Shifted clock** repeats the sparse fit on the complete generalized history, shifting the 16 interior phases by one quarter, one half or three quarters of a nominal sample interval and retaining both ends. It checks the sensitivity to when a frame was taken.
* **Force** compares the unassigned and reference complex phasors by their compliance norms.
* **High variance** measures the share of demeaned raw generalized-load variance at or above harmonic eight, the nominal sparse Nyquist frequency. The transform uses one native period in the same compliance norm, omits the repeated phase and applies no taper. Drift can spread power into high bins.

The largest offset of any saved frame from the nominal 22.5° phase spacing is 0.0814°. Even with that small offset, the limited frame count matters. For Roma the small +0.025 μJ mean unassigned net work conceals a range from −1.323 to +0.921 μJ in individual periods. For Bao 5 that range spans −3.851 to +4.461 μJ. For sharp the absolute net discrepancy stays below 0.00065 μJ. The diffuse-wall mass correction contributes +0.03338 μJ to bending and −0.03338 μJ to torsion on every cycle.

### Identify what the clock missed

The harmonic fit is linear. Write $e_j$ for the complex coefficient of step $j$ in the native projection minus its coefficient in the sparse projection. The latter is zero at unsampled steps. For the discrete Fourier coefficients $C_k$ of the **first** $n$ loads $g_0,\ldots,g_{n-1}$, the exact discrepancy is

$$
\sum_{j=0}^n e_jg_j=e_n(g_n-g_0)+
\sum_{k=0}^{n-1} C_k \sum_{j=0}^n e_j\,\exp(2\pi i k j/n).
$$

The first term keeps the measured change across the period. Pair bins $k$ and $n-k$ and keep the Nyquist bin once on an even clock. Apply the same work formula to each term. Constant and first-harmonic data give zero discrepancy. On a uniform 16-interval clock, harmonics 15 and 17 both look like the first harmonic. Small offsets from exact phases let other frequencies contribute too.

For Roma in period 5 the even subset of eight intervals overestimates net work by 63.136 μJ. Bins 7 and 9 contribute 50.629 and 9.354 μJ to that overestimate. Using all 16 intervals, native minus sampled work is instead +0.410 μJ. Bins 15 and 17 contribute +3.333 and −2.197 μJ to this difference, alongside the endpoint change and other bins. The large split-frame warning diagnoses sensitivity to coarser sampling. Its magnitude cannot be used as the error of the 16-interval result. These are finite-period Fourier bins. Their values do not identify a flow instability.

Even perfect agreement of all the totals cannot identify all Cartesian components between frames. One [manufactured test](../tests/test_orbit_forces.py) applies an opposing streamwise and vertical couple at the same span station. They cancel in generalized torque and net force at every step, yet perform opposite work. Multiplying both couples by $\sin\phi+\sin15\phi$ also makes them vanish on an equally spaced 16-interval clock. At irregular sample times, whole load histories can likewise be changed between frames without altering their samples. Treat small directional terms with particular caution.

## Projection and work convention

Use the [linear beam map](../terra/beam_wing.py) at each reference node $i$. The chord coordinate $x$ increases aft, $y$ runs toward the tip and $z$ is positive up. The spar is at $x_e$. Let $H_i$ be the positive-down bending row with its semichord scale, $B_i$ its spanwise derivative and $P_i$ the positive nose-up twist row. The conjugate load on the four bending and four torsion coordinates is

$$
Q_b=\sum_i\left(z_i B_i^T f_{yi}-H_i^T f_{zi}\right),\qquad
Q_t=\sum_i\left(z_i P_i^T f_{xi}-(x_i-x_e)P_i^T f_{zi}\right).
$$

Streamwise force therefore does zero bending work and spanwise force does zero torsional work in this model. Opposing nodal forces can still form a moment despite a small resultant. These are Cartesian components of **integrated nodal reactions** after wall transfer. They do not separate shear from pressure. Finite-rotation force arms in the [free releases](beam-arms.md) obey different equations.

Let $\Phi_a$ map the beam coordinates to nodal motion along direction $a$ and let $M_{f,a}$ be the corresponding Cartesian block of the consistent fluid mass in the reference volume. Diffuse walls add the analytic load phasor $D_a=-\omega^2\Phi_a^T M_{f,a}\Phi_a\hat q$ to the measured reaction, with $\hat q$ including the actual amplitude. This approximates the return of the fictitious interior mass. The sharp wall omits the correction. Each symmetric block does zero net work on the closed orbit. The vertical block can transfer work between bending and torsion because it contains both coordinate families.

For each scored period use the integer steps $k_j$ relative to the start and set $\phi_j=2\pi k_j/n$ with $n$ native steps per cycle. Fit a mean and complex first harmonic $R$ of each raw directional generalized force $g$. The least-squares objective uses the actual endpoint averages and weights by the interval length.

$$
\min_{c,R}\sum_j(\phi_{j+1}-\phi_j)
\left\|\frac{g_j+g_{j+1}}2-c-
\operatorname{Re}\left(R\frac{e^{i\phi_j}+e^{i\phi_{j+1}}}2\right)\right\|_2^2.
$$

This recovers a constant plus a single sinusoid exactly on the nonuniform clock. With every native step it equals the [independent endpoint projection](../tools/beam_orbit_audit.py), including for nonperiodic loads. Each cycle retains its measured first and last loads separately. Use the native clock for the work of a phasor $F$ on coordinates $S$.

$$
W_S(F)=\frac n2\sin(2\pi/n)
\sum_{i\in S}\operatorname{Im}(\overline{\hat q_i}F_i).
$$

The [analysis](../tools/orbit_forces.py) compares that expression against the measured native trapezoidal work. Directly applying the trapezoid to just 16 uniform intervals would already lose 2.55% on a pure fundamental. The separate `coarse_raw_trapezoid` entries check the actual sparse trapezoids against direct nodal displacements. *Unassigned* is the full raw phasor minus the sum of sampled raw directional phasors, or its signed work. It stays separate from all three directions.

## Reproduce

From a source checkout with completed orbit directories, the following commands recheck the UVLM mode, case, motion archive checksum, spatial and generalized loads, power and work. They use no ASTRA binary. Choose a fresh JSON path. Use any subset of the run directories to print the corresponding Markdown tables.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m tools.orbit_forces runs/orbit-roma-16 runs/orbit-sharp-16 \
    runs/orbit-bao5-16 --out runs/orbit-forces.json
python -m pytest -q tests/test_orbit_forces.py
```

Generate the inputs with the [orbit driver recipe](beam-orbit.md#reproduce-the-comparison) for level 16. That step requires ASTRA. To print the tables and regenerate the figure from the published archive, install the plotting extra and run

```sh
python -m tools.orbit_forces --read docs/studies/orbit-forces.json \
    --plot runs/orbit-forces.png
```

The JSON records hashes of the input case, metadata, history, status, summary, motion archive and analysis sources. Work entries are in J and phasors in N m. The phase offsets, alternate sample estimates and finite-bin work sums are stored by period under `sampling`. Arrays of work use bending, torsion, net in that order. The two split-frame arrays use even then odd indices. The three shifted-clock arrays use increasing offset.
