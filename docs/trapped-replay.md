# Time refinement of the wing and five trapped gas volumes

The [six-cell redistribution](sealed-repair.md#local-layer-exchanges-on-the-same-wing) left five sealed spaces besides the two viscous chambers. The [replay](../tools/trapped_replay.py) puts air into those spaces. It applies the same prescribed exterior, front and aft forces at each level of time refinement. The test isolates the structural and acoustic time step. The three original fluids supply data and receive no feedback.

The replay predicts a **6.17% drop in peak stress** when the extra gas pushes on the walls. The live eight-region solve gives 6.00% and locates the same critical cell. Pressure fluctuations are much less predictable from sparse loads. The [archived comparison](studies/trapped-replay.json) includes the load and geometry digests, per-cavity peaks, errors against the smallest time step and independent conservation checks.

## What changes with the time step

The primary comparison uses the first 16 ms of the 80 ms solution on the same physical cut before adding the five gas regions. The cross-check transfers loads from the original three-spar cut through the same surface nodes. Both intervals cover the inlet ramp. The structural and gas meshes stay fixed.

**On the same cut**, all four levels give 0.750915 mm peak tip displacement and 34.7391 kPa peak stress. The maximum occurs at Gauss point 6 in original cell 1115, within 0.5 µs of 9.088 ms. Minimum projected spacing is 98.96% of the initial value. Extra digits in this table distinguish numerical changes under identical loads. They convey no physical precision.

| Step (µs) | Peak stress (Pa) | Largest stress history difference (Pa) | Peak nodal pressure (Pa) | Peak absolute mean (Pa) | Peak pressure departure (Pa) | Largest nodal history difference (Pa) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 34,739.121 | 0.518 | 325.163 | 324.658 | 0.883 | 0.155 |
| 1 | 34,739.125 | 0.121 | 325.124 | 324.658 | 0.906 | 0.094 |
| 0.5 | 34,739.125 | 0.023 | 325.119 | 324.658 | 0.931 | 0.077 |
| 0.25 | 34,739.125 | Reference | 325.119 | 324.658 | 0.924 | Reference |

The largest pressure occurs in `gas163`. The high-mode share is at most $3.21\times10^{-9}$ across these runs. Differences in tip motion and chamber means at common times are below $4.5\times10^{-11}$ m and 0.000277 Pa. The worst relative nodal history error at 2 µs is below 0.252% for full pressure and reaches 106% for pressure after subtracting its chamber mean. The latter remains 28.3% at 0.5 µs. The pressure departures depend strongly on phase even when mean compression dominates the peak. Maximum work imbalance is below $3.3\times10^{-11}$ of accumulated absolute work, and the mean-pressure balance error is below $2.6\times10^{-10}$ Pa.

With the **three-spar loads**, all four levels give 0.755146 mm peak tip displacement and 34.0746 kPa peak stress on the six-cell repair. The peak nodal pressure changes from 325.179 Pa at 2 µs to 325.135 Pa at 0.25 µs, while the largest absolute mean stays at 324.673 Pa. Both occur in `gas163`. The time of peak pressure moves from 9.080 to 9.08475 ms. At common output times the largest differences are 0.519 Pa or less in peak stress, 0.156 Pa in nodal pressure and 0.000277 Pa in chamber means. The pressure departures alone have a relative error of 106% in `gas104`. Their amplitude over all chambers is below 1 Pa.

### What changes when the extra gas exerts pressure

For an independent load check, solve the structural midpoint equations at 2 µs with two sets of forces. Each column receives identical reconstructed exterior, front and aft forces. Leave the additional voids traction-free in the first column. In the second column, apply $D^T(p_n+p_{n+1})/2$ using all five pressure fields saved from the monolithic run. No acoustic unknowns enter either structural solve. The second column must reproduce the monolithic tip, stress and clearance histories. Its total pressure work must equal the negative of the final acoustic energy, reconstructed by integrating pressure from rest.

**Gas pressure changes which cell carries the highest stress.** Under these prescribed loads the peak drops 6.17% while tip motion rises 0.45%. The stress in cell 266 falls 16.22%, versus 4.92% in cell 1115. The peaks below occur at Gauss point 6 using zero-based indices.

| Extra voids | Peak in cell 266 (kPa) | Peak in cell 1115 (kPa) | Step of global maximum | Tip peak (mm) | Minimum spacing ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Traction-free | **37.0225** | 36.5364 | 4,526 | 0.747580 | 0.9896065 |
| With gas tractions | 31.0182 | **34.7391** | 4,544 | 0.750915 | 0.9896069 |

The original three-fluid simulation without the extra gas reached 37.0609 kPa in cell 266 at step 4,594. Sparse load reconstruction alone lowers this peak by 0.104% and advances it by 136 µs. That difference is smaller than the change induced by the five gas tractions in this test. A live eight-region run can also change the original three flow loads.

The traction-free control supplies zero pressure on these extra walls. Peak absolute added pressures in `gas104`, `gas163`, `gas589`, `gas649` and `gas871` are 19.94, 325.16, 182.27, 209.34 and 18.36 Pa respectively. Applying those pressure **histories** recovers the monolithic structural solution to within $3.7\times10^{-15}$ m in tip motion and $3.8\times10^{-7}$ Pa in the peak stress history. The five gases store 0.14385 µJ at 16 ms. Their work on the solid is negative by that amount, with an imbalance below $7\times10^{-19}$ J.

### Check against simultaneous flow and structural feedback

Both live runs took 40,000 accepted steps at 2 µs. Compare their **first 8,000 steps** with the prescribed-load runs over the same 16 ms. All stress maxima use the full step history. The three-fluid case has an exterior and two viscous chambers. The eight-region case couples those flows to the structure and five additional acoustic volumes.

| Run over 16 ms | Peak stress (kPa) | Original cell | Peak time (ms) | Tip peak (mm) |
| --- | ---: | ---: | ---: | ---: |
| Replay, traction-free | 37.0225 | 266 | 9.052 | 0.747580 |
| Live, three fluids | 37.0609 | 266 | 9.188 | 0.750712 |
| Replay, added gas | 34.7391 | 1115 | 9.088 | 0.750915 |
| Live, eight regions | 34.8367 | 1115 | 9.378 | 0.752396 |

For the filled wing, the replay underpredicts peak stress by 0.28% and reaches it 0.290 ms early. The largest differences at equal times are 0.586 kPa in peak stress and 3.05 µm in tip displacement. The corresponding relative history errors are 0.602% and 0.254%. Both live runs reach their stress peaks within the first 16 ms. Their largest tip motions over the full 80 ms occur later, reaching 1.02625 mm without added gas and 1.03052 mm with it.

In `gas163` the replay and live pressure maxima differ by just 0.039 Pa, at 325.163 and 325.124 Pa. The peak chamber means are 324.658 and 324.939 Pa. At equal times the largest difference reaches 5.07 Pa in the history of maximum absolute nodal pressure and 4.88 Pa in the volume mean. At the 17 shared pressure snapshots the largest absolute departure from the chamber mean is **0.402 Pa in replay and 1.484 Pa live**. These are snapshot extrema only. Sparse loading and changed flow feedback both affect this comparison. Agreement in the largest pressure gives little assurance about local wave motion.

## Common forcing

Each completed three-fluid history stores 81 sets of nodal forces. The replay uses the first 17, from step 1 at 2 µs to step 8,000, sampled every 1 ms after the first frame. The extra state at maximum stress verifies the history but does not enter the interpolant. The checker uses original node IDs, rejects missing wet loads and checks the separate exterior and chamber forces against their sum.

* Join the exterior endpoint values by straight lines from zero at rest.
* The two chamber forces are interval averages. Start their sum at the known +60 Pa front and −30 Pa aft precharge forces, then choose the first endpoint to reproduce the first recorded impulse. Hold each subsequent recorded mean over the interval of 2 µs ending at its timestamp. Join the gaps linearly.
* Every smaller time step divides the original step. Integrate the resulting piecewise linear force exactly over each interval. The nodal impulses agree between levels even across slope changes.

The 1 ms recording cadence corresponds to a nominal Nyquist frequency of 500 Hz. A sharp startup and changes of interpolation slope can excite much faster vibrations. Both source archives have `force` and `force_outer` without the combined interval force. The exterior impulse over a sampled interval therefore depends on interpolation of the preceding endpoint. The record cannot recover the true high-frequency forces or rule out aliasing. Missing force samples, spatial error and changes to the three live flows are outside this comparison.

### Two prescribed pulses

Apply 2,100 Pa inward on the exterior, +60 Pa in the front chamber and −30 Pa in the aft chamber, all scaled by $\sin^2(\pi t/T)$ for $0<t<T$ and zero elsewhere. Integrate the analytic load over each step and follow the motion to 128 µs. The 40 µs pulse spans 20 coarse steps. The 2 µs pulse fits into just one. The latter deliberately exercises the consequences of inadequate temporal resolution with a known impulse. The peak pressures are artificial calibration loads.

| Pulse duration | Time step | Tip peak (nm) | Stress peak (Pa) | Nodal pressure peak (Pa) | Chamber mean peak (Pa) | Largest nodal history error (Pa) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 µs | 2 µs | 20.362 | 15,799 | 359.975 | 112.504 | 24.154 |
| 40 µs | 0.25 µs | 20.363 | 15,805 | 364.20 | 112.64 | 0.552 |
| 40 µs | 0.03125 µs | 20.363 | 15,805 | 364.245 | 112.641 | Reference |
| 2 µs | 2 µs | 1.109 | 856.976 | 57.590 | 6.137 | 81.786 |
| 2 µs | 0.25 µs | 1.106 | 857.67 | 71.137 | 6.153 | 18.646 |
| 2 µs | 0.015625 µs | 1.106 | 857.687 | 71.438 | 6.153 | 0.107 |
| 2 µs | 0.0078125 µs | 1.106 | 857.687 | 71.440 | 6.153 | Reference |

For the 2 µs pulse, the coarse step underestimates peak nodal pressure by **19.4%** while changing peak stress by 0.08% and peak mean pressure by 0.26%. The largest pressure occurs at the same node in `gas649` at 10.0 and 8.195 µs respectively. At 0.25 µs the peak magnitude comes within 0.43%, yet the waveform still differs by up to 18.65 Pa because the phases differ. The last halving changes the peak by 0.002 Pa and the worst relative full pressure history by 0.84%. A correct impulse alone does not recover local wave motion.

The largest high-mode shares at the finest steps are 4.86% for the fast pulse and 0.0000693% for the slower one. These are the largest fractions over the five cavities, independent of which cavity reaches the largest pressure.

## Independent time integration

The [linear Hex8 wing](solid.md) has 933 elements with 4,266 free structural degrees of freedom, a clamped root and 1% stiffness-proportional damping at its first dry frequency of 61.774 Hz. The five [acoustic domains](cavity.md) have 413 nodal pressures on 153 gas elements, with density 1.2 kg/m³, sound speed 343 m/s and zero initial gauge pressure. Each domain has a separate mean pressure. The linear approximation neglects viscosity in the five new regions, heat transfer, finite changes of geometry and gas leakage.

The reference solver uses the same discrete volume matrices as Terra. It integrates the work matrix $D$ independently from both bilinear wall traces using a 2 × 2 Gauss rule and gas-outward normals. A uniform pressure must have zero resultant on a closed wall, do work $3pV$ under unit virtual isotropic expansion and reproduce the marker-transfer operator. The code checks those properties before removing the clamped degrees of freedom.

Write $M,K$ for the solid mass and stiffness, $v$ for solid velocity, $\psi=\rho\phi$ for the density-scaled acoustic potential and $p$ for gauge pressure. Stack gas mass and stiffness blocks as $H_i=M_i/(\rho_i c_i^2)$ and $A_i=K_i/\rho_i$. With damping coefficient $b=0.01/(\pi f_1)$, the equations are

$$
M\dot v+Ku+bKv=f+D^Tp,\qquad \dot u=v,\qquad
H\dot p=A\psi-Dv,\qquad\dot\psi=-p .
$$

At every interval solve once for midpoint velocity and pressure with $h=\Delta t/2$ and exact interval mean load $\bar f$.

$$
\begin{bmatrix}
M+h(b+h)K&-hD^T\\
hD&H+h^2A
\end{bmatrix}
\begin{bmatrix}\bar v\\\bar p\end{bmatrix}
=
\begin{bmatrix}
Mv_n+h(\bar f-Ku_n)\\
Hp_n+hA\psi_n
\end{bmatrix}.
$$

Update $u$ by $\Delta t\,\bar v$ and $\psi$ by $-\Delta t\,\bar p$. The new velocity and pressure are twice each midpoint minus its old value. Subtract the arbitrary mean of the potential in each cavity. A spanwise block factorization solves the full system without modal truncation or coupling iterations. For this linear problem, the centered time rule is equivalent to the production average-acceleration Newmark step with endpoint acoustic forces. The [tests](../tests/test_trapped_replay.py) compare the direct solution with converged same-step iterations on two irregular gas volumes. A further check feeds back its pressure loads into the production structural step with simultaneous, independently varying endpoint and interval inputs.

A separate test clamps all but one wall degree of freedom per cavity and computes the continuous-time matrix exponential for constant loads. From 64 to 1,024 steps over 8 µs, halving the step reduces the displacement, velocity and pressure errors by a factor of four within 4%. This checks temporal order against a separate integration method on the same small discrete geometry.

The interface terms cancel in discrete work. The diagnostic checks external work against accumulated structural dissipation plus

$$
E=\tfrac12(v^TMv+u^TKu+\psi^TA\psi+p^THp).
$$

Each closed gas must also satisfy $\langle p_i\rangle=-\rho_i c_i^2\mathbf1^T D_i u/V_i$, where the angle brackets denote the consistent volume average. Pressure means and extreme local values serve different purposes. Oscillations with little net volume change can have substantial local peaks.

## Diagnostics

Measure the largest absolute thickness-averaged quarter-chord tip displacement, the maximum von Mises stress over all 7,464 solid Gauss points, projected skin clearance and gas pressure extrema at every integration endpoint. Report pressure both as a full nodal value and as departure from its own chamber mean. For waveform comparisons store all nodal pressures, chamber means, tip, clearance and maximum stress on a common 2 µs clock including rest. Compare with the finest run using maximum absolute difference and the ratio of Euclidean norms of the error and reference samples. Sampling on this clock can miss fast fluctuations between samples. The per-step peak search avoids that particular loss.

In each cavity, project pressure onto mass-orthonormal rigid-wall acoustic eigenvectors and integrate the squared coefficients with the trapezoidal rule at every step. The reported high-mode share divides the contribution above 250 kHz by the sum over all modes including uniform pressure. This describes the **spatial** representation. The coupled frequencies differ, and temporal dispersion can be appreciable well below Nyquist. The highest rigid frequency is 621.20 kHz in `gas871`, where 75 of 150 modes lie above 250 kHz.

For an isolated undamped mode with frequency $f$, the midpoint amplification factor is $(1+i\pi f\Delta t)/(1-i\pi f\Delta t)$. Its magnitude stays one while the numerical frequency becomes $\arctan(\pi f\Delta t)/(\pi\Delta t)$. For 621.20 kHz that gives 210.08 kHz at 2 µs, 349.27 kHz at 1 µs and 577.94 kHz at 0.25 µs. Stability and good energy balance do not ensure correct pressure phase.

## Choosing a step for the live wing

**For tip displacement and structural stress**, first compare peaks, critical cells, peak times and waveforms while halving the step with matched prescribed forces. At the first dry frequency alone the 2 µs midpoint phase lag over 16 ms would be about $3\times10^{-7}$ rad. Local stress can also depend on much faster modes, so the replay checks the full structural field. A small replay difference supports use of that step for these quantities **under the imposed loads and damping**.

In particular, the assumed stiffness-proportional damping gives each dry structural mode a damping ratio $\zeta(f)=0.01f/f_1$. A mode at 6.18 kHz would already be critically damped. This strongly suppresses fast structural motion. The inviscid gas equations have no corresponding direct damping.

**For pressure**, test chamber means and local fluctuations separately. Specify the frequencies and observation duration that matter. For a single undamped mode the phase lag over duration $L$ is $2\pi f L[1-\arctan(x)/x]$ with $x=\pi f\Delta t$. At 621.20 kHz over the 128 µs calibration window this gives 0.618, 0.155 and 0.039 rad for the last three fast-pulse refinements. A longer record can accumulate larger shifts. Record at the integration rate in the interval of interest, check the same physical pressure locations and compare both the full trace and the departure from its chamber mean. Refine the gas mesh as well if individual pressure waves matter. No single time step follows from the highest rigid frequency alone.

**For the eight-region solve**, the direct mechanics check and conservation identities still apply. Restoring feedback from the three viscous flows changes the wall loading, including startup frequencies absent from these archives. The replay cannot establish convergence of that feedback, moving-boundary forces, live pressure extrema or the longer post-ramp motion. Repeat the live calculation over equal physical windows, preserve the wall timing conventions and ramp duration, and check interface residuals at each time step. Track changes in lattice parameters as well as the time step. To isolate the mechanical part of any disagreement, retain high-rate nodal loads over a short live window and repeat the fixed-force comparison from the same initial state.

## Reproduce the comparison

Start from [the six-cell cut and its three-fluid history](sealed-repair.md#scope-of-the-screening) in `runs/repair-6` and `runs/repair-6-flow` and the automatic wing history in `runs/automatic`. Generate the filled case with `terra fill runs/automatic/case.json --design runs/repair-6 --out runs/gas-s6.json`.

For the live comparison use the completed eight-region history in `runs/gas-s6-flow`. Creating it with `terra run runs/gas-s6.json --design runs/repair-6 --out runs/gas-s6-flow` starts a long CFD calculation. Omit the `--live` line below to skip that comparison. The commands below use existing records and perform no CFD. Only the pulse tests can run without the recorded force histories.

```sh
bash <<'SH'
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
root=runs/gas-reference
replay () {
    name=$1
    end_us=$2
    levels=$3
    shift 3
    for dt in $levels
    do
        python -m tools.trapped_replay run runs/gas-s6.json --design runs/repair-6 \
            --dt-us "$dt" --end-us "$end_us" "$@" --out "$root/$name-$dt"
    done
    python -m tools.trapped_replay compare "$root/$name-"[0-9]* --out "$root/$name.json"
}
replay primary 16000 '2 1 0.5 0.25' --source runs/repair-6-flow
replay cross 16000 '2 1 0.5 0.25' --source runs/automatic --cross
replay pulse-40 128 '2 1 0.5 0.25 0.125 0.0625 0.03125' --pulse-us 40
replay pulse-2 128 '2 1 0.5 0.25 0.125 0.0625 0.03125 0.015625 0.0078125' --pulse-us 2
python -m tools.trapped_replay control runs/gas-s6.json "$root/primary-2" \
    --design runs/repair-6 --source runs/repair-6-flow --out "$root/traction-control.json"
python -m tools.trapped_replay compact \
    --study primary "$root"/primary-[0-9]* --study cross "$root"/cross-[0-9]* \
    --study pulse-40 "$root"/pulse-40-[0-9]* --study pulse-2 "$root"/pulse-2-[0-9]* \
    --live primary runs/repair-6-flow runs/gas-s6-flow \
    --control primary "$root/traction-control.json" --out "$root/collected.json"
SH
```

Use new paths for outputs. `compare` requires at least two distinct time steps with matching geometry, forcing, duration and sampling. It verifies the saved time-series checksums. The smallest time step is a numerical reference with its own remaining discretization error.

`compact` validates each group from its original run folders. In its JSON, pressure peak arrays and high-mode fractions follow `zones` order. For each common-clock pressure metric, `common_clock_worst` reports the largest absolute and relative error across chambers separately. Those maxima can occur in different chambers. For newer archives containing `increment_force`, add `--check-intervals primary runs/repair-6-flow` to compare reconstructed interval means against the recorded structural work forces at those timestamps.

The main refinement runs used the source in commit `7433909`. The traction check used `b55eb22`. The live history comparison was added afterward. The archive preserves the generating solver, control and audit digests and selected source hashes. Keep the same source, numerical libraries and input archives across levels when repeating the commands.
