# Frequency and work of a released cantilever

A coarse [beam-wing release](beam-wing.md) at the measured aft-mass speed of 27.7368 m/s oscillates near **9.4 Hz** in its early response. Replaying the same motion in the [vortex lattice](vortex.md) increases the energy taken out by the torsional loads. The finite interval can change the sign of the lattice work. The evidence supports a difference in energy transfer. It does not establish a flutter speed.

The [four archived audits](studies/beam-frequency.json) use 16 fluid
cells per chord and a 12 × 24 vortex lattice. The keys `16a` and
`16b` refer to the larger pulse with default time limits and with
`--start-s 0.42 --end-s 0.85`. The corresponding smaller-pulse
entries use `16small` for default limits and `16small2` for
`--start-s 0.56249 --end-s 1.35372`. The exact limits after aligning
the two clocks are recorded in the file.

## Repeat the check

Use a complete linear run of [the case with 16 sites per chord](../cases/beam-wing.json) including step zero. From the repository root use fresh output paths. The commands below only postprocess existing data.

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m tools.beam_replay runs/beam-wing --start-s 0.42 --end-s 0.85 \
    --out runs/replay.json --fields runs/replay.npz
python -m tools.beam_frequency runs/beam-wing --replay runs/replay.json \
    --fields runs/replay.npz --out runs/frequency.json
python -m tools.beam_frequency runs/beam-wing --start-s 0.5 --end-s 0.95 \
    --out runs/frequency-shifted.json
python -m pytest -q tests/test_beam_frequency.py
~~~

The [frequency tool](../tools/beam_frequency.py) checks input hashes against the [replay](beam-replay.md), adopts its native endpoints, panel grid and cutoff and checks the native work. Optional `--fields` checks the common clock, peak energy and integrated work by coordinate before analyzing both loads and their difference. Omitting the replay selects unfiltered native samples inside the requested window, a 12 × 24 lattice with 20 wake chords and an exposed aerodynamic root. By default that window starts after the ramp and finite gust command, estimated transit from inlet to trailing edge and two more chord transits. These margins cannot guarantee a completely free response.

## What the fits resolve

The example uses a one-cycle 8 Hz gust of 0.02 m/s. The early replay aligns both clocks over 0.420000–0.848571 s. We selected this additional window after observing the trajectory, allowing wake initialization and stopping before the linear rotation indicator exceeded 0.05 rad. It retains four oscillations, reaching 2.57° in combined bending slope and twist. The continuously fitted frequencies below have finer spacing than the 2.33 Hz Fourier bins. The spread across methods is more informative than the printed digits.

| Early diagnostic | Frequency, Hz | Growth, 1/s | Relative fit residual |
|---|---:|---:|---:|
| Spar tip, positive down | 9.471 | +4.02 | 3.17% |
| Twist, positive nose up | 9.342 | +4.52 | 1.52% |
| Joint motion in the stiffness norm | 9.347 | +4.50 | 3.11% |
| Dominant two-channel pencil, ranks 4, 6, 8 | 9.421–9.437 | +4.03–4.37 | varies by rank and channel |
| Median extrema spacing, tip and twist | 9.476 and 9.368 | — | — |

The separate [beam-wing study](beam-wing.md#measurement-plan) uses the quarter-chord tip for one of its fits. Here we use the spar tip to separate flexure from twist. We retain its descriptive criteria for both the individual and joint fits. A fit must span at least four cycles, stay off the bounds and have residual below 20%. That screen cannot establish physical validity. For the 0.25–0.80 s native window the joint fit gives 9.374 Hz, +4.51/s and 3.97% residual.

Each channel and the joint fit allow a drifting mean. The joint model minimizes $\sum_t r(t)^T K r(t)$ over all coordinates for

$$q(t)=b+d\tau+\operatorname{Re}(A e^{s\tau}),\qquad
 \tau=t-t_{\mathrm{mid}},\quad s=\sigma+i\omega .$$

Fit the linear coefficients at each trial $s$. Start at the strongest detrended Hann bin, restrict frequency to within 1.5 bins and growth or decay to eight e-foldings. Inspect `converged`, `at_bound`, cycle count and residual relative to the linearly detrended signal. A null fit indicates insufficient oscillation. The [matrix pencil](../terra/response.py) scales the two channels independently. Check pole strength and persistence with rank before assigning a mode. The extrema control filters the complete record forward and backward with a sixth-order Butterworth low-pass at 30 Hz, then uses the time between successive peaks and between successive troughs inside the window. This check targets low frequencies and is sensitive to endpoints.

Repeating the first two commands without the replay time limits includes motion through 1.474 s and about **49°** rotation. Tip and pitch residuals rise to 22.6% and 13.5%. Their extrema medians remain near 9.47 and 9.41 Hz, but the pencil roots move with rank. A single growth rate for that whole interval is unreliable. Linear kinematics and a planar attached wake are especially suspect at such angles.

### Spatial modes and temporal frequencies

Project onto mass-normalized dry eigenvectors $\Phi$ using $x=\Phi^T M q$ and $F_x=\Phi^T F$. This preserves work and partitions dry energy into $(\dot x_j^2+\omega_j^2 x_j^2)/2$. The first two shapes have dry frequencies 3.51 and 12.07 Hz. In the early release both coordinates peak at the **same 9.33 Hz bin**. Together they carry 96.9% of time-averaged dry energy and receive 97.5% of net work. Fitting just these two coordinates gives 9.346 Hz, +4.51/s and 2.41% residual. This projection of a recorded solution cannot determine how a reduced structural solver would feed back on the flow.

## Where the work differs

Every generalized coordinate is dimensionless. Bending uses semichord as its length scale. Generalized forces have units N m and positive work adds energy to the beam. Use the displaced-fluid estimate for the diffuse wall, retaining the raw balance in `native`. It cannot isolate true exterior traction. For the early release, corrected native work is +37.337 mJ. On the same filtered common motion the ASTRA estimate contributes +65.648 mJ in bending and −28.333 mJ in twist. The lattice contributes +68.153 and −78.285 mJ, respectively. The main difference is in twist.

For interval loads $F_j$ and increments $\Delta q_j$, compute $\operatorname{Re}(\widehat F_k^H\widehat{\Delta q}_k)/N$ and double the interior positive-frequency bins. The sum recovers the native work including its sign. Use endpoint averages, or the supplied interval force for impulse exchange. The second spectrum multiplies each signal by a Hann window, so its sum equals work weighted by the **square** of that window. It suppresses endpoint leakage and changes the effective time weighting. Cumulative thresholds use frequencies strictly above each cutoff. Ratios to small net work can be misleading. Check joules, absolute step work and force RMS in the $K^{-1}$ norm.

In the early rectangular spectrum, bins above the 182 Hz replay cutoff account for −0.194% of net corrected native work. In the tapered spectrum of the common force difference a 56 Hz bin is conspicuous. Frequencies above 50 Hz carry 32.7% of the difference RMS but only 0.063% of the signed work difference. These checks cannot detect frequencies already aliased by the original fluid or structural time step.

## Growing motion and periodic motion

The early fit gives 71.5° pitch lag relative to downward motion, $c|\theta|/|h|=4.16$ at the tip and 5.1% of fitted elastic energy in bending. The independent [Molyneux calculation](molyneux.md) gives 39.8°, 2.12 and 15.1% at its own neutral speed of 26.99 m/s. At 27.7368 m/s its [free lattice pole](studies/molyneux.json) has frequency 6.91 Hz and growth +1.87/s. Prescribing the ASTRA motion forces a different modal combination. The experimental 7.8 Hz was a pooled mean across configurations.

For the fitted motion use the native Newmark symbol $D=2\tanh(s\Delta t/2)/\Delta t$. Compare the required dry load $(K+DC+D^2 M)A$, the exterior amplitude fitted to **averages of the same basis at consecutive endpoints**, and the vortex response to $(A,DA)$. The latter eliminates the discrete convected wake with lag $\ell=\exp(-s\Delta t_v)$ and uses $(1-\ell)(3-\ell)/(2\Delta t_v)$ for the circulation derivative on the lattice clock $\Delta t_v$. These symbols describe a single ideal exponential. They omit the fitted drift, residual motion and transients.

Using the same exponent, the early velocity residual is 5.50% in the dry mass norm, and the fitted velocity amplitude differs from $DA$ by 1.23%. The force residual is 9.13% in the inverse stiffness norm. Relative to the complex load required for an exact exponential, the fitted ASTRA load differs by 3.06% and the vortex load by 15.51%. Fitting the histories separately does not enforce dynamic equilibrium. Compare the resulting work with the integral from the full recorded path.

For any complex load amplitude $Q$, let $z=e^{s\tau}$, $\bar z$ be the interval mean of its endpoints, and $B=\sum\bar z^*\Delta z$. The exact trapezoidal work on that exponential separates into

$$W=\tfrac12\operatorname{Re}(B^* A^H Q)
 +\tfrac14\operatorname{Re}[(z_{\mathrm{end}}^2-z_{\mathrm{start}}^2)A^T Q].$$

The first term averages over a common phase shift of motion and load. The second depends on the endpoint phases and can remain large over whole cycles of a growing response.

| Early single-exponential calculation | Phase mean, mJ | Endpoint term, mJ | Window, mJ |
|---|---:|---:|---:|
| Required dry load | +47.222 | −6.192 | +41.030 |
| Fitted ASTRA exterior estimate | +42.646 | −6.591 | +36.055 |
| Vortex response | −0.023 | −12.004 | −12.028 |

At the midpoint the phase-averaged continuous power is $P=[\sigma\operatorname{Re}(A^HQ)+\omega\operatorname{Im}(A^HQ)]/2$. The diagnostic $P/(2E)$ uses phase-averaged dry energy $E=(A^H K A+|D|^2 A^H M A)/4$. Setting $\sigma=0$ and recomputing the lattice response at the same frequency and complex amplitude gives periodic work $\pi\operatorname{Im}(A^H Q)=-0.594$ mJ per cycle. Moving the native window to 0.50–0.95 s gives +15.2 mJ phase-mean growing lattice work against +107.9 mJ fitted ASTRA work. The weaker input persists in these windows, but even the phase-mean lattice work changes sign.

## A 100-fold smaller pulse

Use the [small-amplitude control](beam-wing.md#matched-speeds-and-walls) at the same speed and grid, with a 0.0002 m/s pulse. Maximum tip twist stays below 0.56°. Feed the native windows below directly to the frequency tool. For the replay rows first run the replay tool using its defaults, then repeat with limits 0.5625 and 1.354 s. Give the frequency tool each summary and its fields.

| Interval, s | Joint Hz | Growth, 1/s | Joint residual | First two dry shapes, Hz | Two-shape residual |
|---|---:|---:|---:|---:|---:|
| Native 0.25–0.80 | 9.467 | +4.56 | **63.7%** | 9.469 | 11.3% |
| Native 0.35–1.50 | 9.443 | +4.51 | 7.42% | 9.443 | 1.09% |
| Replay 0.41909–1.47404 | 9.444 | +4.52 | 8.17% | 9.444 | 1.17% |
| Replay 0.56250–1.35371 | 9.447 | +4.52 | 12.57% | 9.447 | 1.78% |

The earliest joint fit fails the residual screen. Dry shapes 5 and 6 carry 28.2% of mean energy over that interval. Frequencies above 50 Hz contribute 48.9% of its tapered native signed work. In the two longer replay windows a 56.875 Hz bin is prominent in the loads. Frequencies above 50 Hz account for 96.8% and 97.5% of the tapered difference RMS, yet 10.9% and 13.7% of the signed work difference. The low-frequency pencil estimates stay within 9.445–9.448 Hz across ranks in those windows. These checks cannot identify the origin of the faster oscillation.

Across the two replays the common ASTRA work is +1.589 and +0.604 mJ, versus −0.330 and +0.052 mJ from the lattice. On the fitted exponentials the lattice phase means are −0.249 and −0.085 mJ. The endpoint terms are −0.055 and +0.161 mJ, enough to reverse the sign in the shorter interval. The phase sensitivity remains even at small angles.

The [tests](../tests/test_beam_frequency.py) compare exact phase averaging with rotated histories, two-clock exponential loads with a time-domain wake, endpoint and interval timing, and signed work with analytical frequency bins. No measured frequency enters the fits.
