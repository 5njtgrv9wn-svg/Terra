# Why does the cantilever twist change at small angles?

A load present before the wing twists can still change its moment **to first order in twist**. The [linear and rotating releases](beam-rotation.md) use the same undeformed basis. Only the rotating calculation continuously updates the lever arms. In the [0.020 m/s gust records](studies/beam-arms.json), the mean streamwise forces supply a positive torque derivative equal to 9.09% of the first torsion coordinate’s stiffness. This effect is already appreciable while the largest section angle is below 0.001 rad.

The numbers below describe matched histories of a 27.7368 m/s stream at 16 cells per chord, with a single 8 Hz inlet pulse. All differences are rotating minus linear, sampled on the same clock without phase alignment. Both the forces and the motion changed during each coupled solve. Decomposing their measured differences cannot show what the fluid would have done if just one term had changed.

## Check the direction and size of the moment

Use the [section axes](beam-rotation.md#configuration-and-virtual-work), with $x$ increasing aft, $y$ toward the tip and $z$ up. At node $i$ let $\xi_i$ be the signed distance aft of the spar, $z_i$ the reference height and $\theta_i=P_i q_t$ the nose-up twist. Since $X_{i,x}=x_e+\xi_i\cos\theta_i+z_i\sin\theta_i$, a fixed nodal streamwise force contributes

$$
Q_{t,i}^{x}=P_i^T f_{xi}(z_i\cos\theta_i-\xi_i\sin\theta_i),
\qquad
G_{x,tt}=\left.\frac{\partial Q_t^x}{\partial q_t}\right|_0
=-\sum_i \xi_i f_{xi}P_i^TP_i .
$$

A positive streamwise force ahead of the spar and a negative one aft both amplify a positive twist. Even at $z_i=0$, where the linear projection vanishes, this derivative survives. The two basis factors convert the generalized rotation to the local angle and the local moment back to the generalized coordinate.

For a reference load $\bar f$, average the linear run’s six saved nodal-force fields in $0.175<t\le0.25$ s (actual range 0.175014–0.237527 s). This samples the post-pulse flow without assuming it is steady. The forces are ASTRA reactions transferred to the wet nodes in N. These are signed forces after the nodal transfer. The split at the spar cannot identify a local exterior pressure or a center of pressure. The inertia term below accounts for the fictitious interior fluid.

| Nodes relative to spar | Net streamwise force (N) | First torsion derivative (N m per rad) |
| --- | ---: | ---: |
| Forward | +51.543 | +2.2442 |
| At or aft | −15.574 | +0.7141 |
| Total | +35.969 | +2.9583 |

Including all three force directions gives +2.9808 N m against $K_{t1,t1}=32.5502$ N m. Write $\bar G$ for the complete symmetric Hessian of $\sum_i\bar f_i\cdot X_i$ at rest. For completeness let $\beta_i=B_i q_b$ be the downward bending angle and $D_i=\int_0^{s_i} B^TB\,ds$. The other nonzero blocks, with symmetry understood, are

$$
\begin{aligned}
G_{y,bb} &=-\sum_i f_{yi}D_i, & G_{y,bt}&=-\sum_i \xi_i f_{yi} B_i^TP_i,\\
G_{z,bb} &=-\sum_i z_i f_{zi} B_i^TB_i, & G_{z,tt}&=-\sum_i z_i f_{zi} P_i^TP_i .
\end{aligned}
$$

As a scale check, solve the undamped eight-coordinate eigenproblem at fixed reference mass $M_0$ with $K$ and with $K-\bar G$. The second mode has 94.47% of its reference strain energy in twist. Its frequency goes from 12.1056 to 11.5763 Hz (11.5742 Hz for the streamwise term alone), with squared mass overlap 0.99984. The first goes from 3.5193 to 3.5064 Hz.

The second mode’s −0.529 Hz change is comparable in size and direction to the [coupled frequency difference](beam-rotation.md#one-gust-on-the-three-dimensional-wing) of −0.583 Hz. The reference operator includes the displaced-mass subtraction and omits the unsteady response of the exterior. Its frequencies differ from the fitted 9.371 and 8.788 Hz. A constant symmetric tangent does work $\Delta(q^T\bar Gq/2)$, zero over a closed path. It cannot explain sustained energy input on its own.

## Separate force arms from changed spatial loads

Let $J_R$ be the rotating virtual displacement map, $\Phi=J(0)$, and $f_R,f_L$ the two force fields. Evaluate the following equality on each of the 121 paired frames.

$$
\begin{aligned}
\Delta Q &= \underbrace{(J_R-\Phi)^T f_R}_{A\ \mathrm{arm}}
           +\underbrace{\Phi^T(f_R-f_L)}_{S\ \mathrm{spatial}},\\
M_0\Delta\ddot q+C\Delta\dot q+K\Delta q
         &= \Delta Q+I,\qquad I=(M_0-M_R)\ddot q_R-g_R .
\end{aligned}
$$

Here $M_0$ is dry reference mass less displaced fluid mass, $M_R$ the corresponding moving mass and $g_R$ the velocity-quadratic term. The [diagnostic](../tools/beam_arms.py) independently forms the virtual angular velocity $-e_x\delta\beta+t\delta\theta$ and crosses it with the rotated section radius. It integrates the spar motion directly to each station by 32-point Gauss quadrature. Spatial accelerations include angular and centripetal terms. Subtract the physical dry inertia from $M_{d0}\ddot q_R$ and add $J_R^T M_f\ddot X_R-\Phi^T M_f\Phi\ddot q_R$, with $M_f$ the nodal displaced-fluid mass. The sum agrees with $I$ within $2.0\times10^{-13}$ N m for the 0.020 m/s pair.

Use the first torsion component of $\Delta Q+I$ as the target $d$. Each percentage is a signed projection $100\sum_j a_jd_j/\sum_j d_j^2$ onto that target over the stated interval. Terms in the same split sum to 100% up to rounding. A negative projection means cancellation. RMS magnitudes do not add. All time intervals exclude the lower endpoint and include the upper one.

| Time (s) | Frames | RMS change (N m) | Arm | Spatial | Inertia |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–0.10 | 8 | 0.001321 | +97.90% | +2.10% | +0.00013% |
| 0.10–0.25 | 12 | 0.002395 | +147.83% | −47.83% | −0.00046% |
| 0–0.25 | 20 | 0.002034 | +139.41% | −39.41% | −0.00036% |
| 0.25–0.80 | 45 | 0.13729 | +21.50% | +78.50% | −0.00137% |
| 1.15–1.50 | 28 | 4.4653 | +33.47% | +55.48% | +11.05% |

Through 0.25 s the RMS arm is 0.004050 N m. The streamwise part alone is 0.004009 N m. Replacing $A$ by the instantaneous first-order approximation $G(f_R)q_R$ leaves an RMS error of $1.02\times10^{-8}$ N m. Using $\bar G q_R$ instead leaves $5.13\times10^{-5}$ N m, 1.27% of the arm magnitude. For first bending the arm projects onto only −0.22% of the change. Across all coordinates, weighting loads by the compliance inner product $a^TK^{-1}d$, it projects onto +0.46%.

Assigning the cross term differently gives the equally exact split $(J_R-\Phi)^Tf_L + J_R^T(f_R-f_L)$. Its early torsional arm projection is also +139.41% through 0.25 s. In the last interval it gives −11.75%, versus +33.47% above. Late motion reaches 1.43 rad and makes any unique attribution particularly unreliable.

## Follow the measured tip difference on the full clock

Generalized forces and motion are available every accepted step, including between spatial frames. Starting from zero, propagate the response of the reference system $M_0\partial_t^2+C\partial_t+K$ separately for each of four recorded inputs.

* $X=\bar G_x q_R$ gives the contribution from the mean streamwise forces.
* $O=(\bar G_y+\bar G_z)q_R$ gives the rest of the reference force tangent.
* $E=\Delta Q-X-O$ contains both changed spatial loads and all departures of the arm from the reference tangent.
* $I$ is measured by evaluating the rotating inertia at every recorded state.

For $Y=(q,\dot q)$, write each first-order system as $\dot Y=HY+B F$. Use the exact discrete identity for the recorded trapezoidal kinematics, with $h=\Delta t/2$,

$$
(\mathrm{Id}-hH)Y_{j+1}=(\mathrm{Id}+hH)Y_j+hB(F_{j+1}+F_j).
$$

No forces are interpolated. For quarter-chord height also add the observation change at the recorded rotating coordinates,

$$
\int_0^L(\beta-\sin\beta)\,ds+
(c/4-x_e)(\theta_\text{tip}-\cos\beta_\text{tip}\sin\theta_\text{tip}).
$$

For a sensitivity check move $\bar G\Delta q$ to the left, using $K-\bar G$ and applying the same two tangent terms to $q_L$. The remaining inputs $E,I$ stay fixed. Both sums reproduce the full measured tip differences to within $1.2\times10^{-12}$ rad and $1.4\times10^{-13}$ m. Individual terms can differ.

| Time (s) | Steps | RMS twist difference (°) | $X$ twist | Shifted $X$ twist | RMS height difference (mm) | $X$ height | Shifted $X$ height |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–0.10 | 2,426 | 0.003525 | +85.81% | +85.89% | 0.008255 | +55.59% | +55.55% |
| 0–0.25 | 6,066 | 0.02784 | +41.96% | +43.15% | 0.06064 | −31.73% | −43.32% |
| 0.25–0.80 | 13,347 | 1.4536 | +10.92% | −7.84% | 2.1344 | −2.29% | −13.33% |

The early twist change is sensitive to the streamwise force arms. Repeating the mean over 0.10–0.25 or 0.25–0.40 s or using the rotating load changes the first two unshifted twist percentages by less than 0.05 percentage point. By 0.25–0.80 s even the sign depends on the grouping. The decomposition uses the entire recorded histories and a retrospective reference load. It cannot isolate an aerodynamic derivative or validate a flutter boundary.

## Smaller pulse

The [0.0002 m/s gust records](studies/beam-arms-small.json) repeat the comparison with 1/100 of the inlet amplitude. Through 0.25 s the maximum rotating section angle is just $3.71\times10^{-5}$ rad. The twist difference remains 34.5% of the linear RMS.

| Measurement through 0.25 s | 0.020 m/s | 0.0002 m/s |
| --- | ---: | ---: |
| Mean axial tangent, first torsion (N m per rad) | +2.95827 | +2.95896 |
| RMS arm, first torsion (N m) | 0.004050 | 0.00004048 |
| RMS inertia correction, first torsion (N m) | $3.53\times10^{-8}$ | $3.54\times10^{-14}$ |
| RMS twist difference (°) | 0.027836 | 0.00027798 |
| $X$ twist projection | +41.96% | +42.07% |
| Shifted $X$ twist projection | +43.15% | +43.29% |

The arm magnitude fell by a factor of about 100 while the already small inertia correction fell by about a million. Compare the complete twist difference traces $d$ using $\lVert100d_\text{small}-d_\text{standard}\rVert_2/\lVert d_\text{standard}\rVert_2$. The discrepancy is 0.29% through 0.25 s but 22.37% over 0.25–0.80 s. The two amplitudes support a first-order explanation for much of the initial sensitivity. They give no evidence that a constant tangent alone captures the later growth.

## Reproduce

Use completed runs from the [paired release recipe](beam-rotation.md#reproduce-the-paired-release). For the smaller pulse use `small rotating-small` in both loops in place of `one rotating`. Run from the source checkout with fresh output paths. Analysis and the [manufactured tests](../tests/test_beam_arms.py) require no ASTRA binary.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m tools.beam_arms runs/cantilever-roma-100-16-one \
    runs/cantilever-roma-100-16-rotating --out runs/beam-arms.json
python -m tools.beam_arms runs/cantilever-roma-100-16-small \
    runs/cantilever-roma-100-16-rotating-small --out runs/beam-arms-small.json
python -m pytest -q tests/test_beam_arms.py
```

To compare pulse amplitudes on the full clock, use the accepted histories. The two compact reports retain tip samples only at the spatial frames.

```sh
python - <<'PY'
from pathlib import Path
import numpy as np

def trace(label):
    path = Path("runs") / ("cantilever-roma-100-16-" + label) / "history.csv"
    with path.open() as f:
        columns = next(f).strip().split(",")
        use = [columns.index(k) for k in ("time_s", "twist_deg")]
        return np.loadtxt(f, delimiter=",", usecols=use).T

(t, a), (u, b), (v, c), (w, d) = map(trace, ("one", "rotating", "small", "rotating-small"))
assert all(np.array_equal(t, x) for x in (u, v, w))
for lo, hi in ((0, 0.25), (0.25, 0.80)):
    keep = (t > lo) & (t <= hi)
    standard, small = (b - a)[keep], (d - c)[keep]
    error = np.linalg.norm(100 * small - standard) / np.linalg.norm(standard)
    print(lo, hi, f"{error:.2%}")
PY
```

Each JSON file includes the case, input hashes, force tangent matrices, signed frame terms and interval summaries. Use `first_torsion_Nm` for sampled loads and `tip_twist_deg` or `tip_z_m` for the full-clock response. The `shifted_` entries use the second stiffness grouping. The `axial_wider`, `axial_later` and `axial_rotating` entries are alternative evaluations of $X$ and must be excluded from the sum. The tool checks clocks, case and ASTRA build agreement, nodal resultants and projections, kinematics, equilibrium and the tip reconstruction before writing its report.
