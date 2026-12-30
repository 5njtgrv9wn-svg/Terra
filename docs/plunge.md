# A plunging finite wing in water

[Cleaver, Calderon, Wang and Gursul (2016)](https://doi.org/10.1016/j.jfluidstructs.2016.04.004) measured a flexible wing driven by a translating clamp in a water tunnel. This comparison asks whether Terra and ASTRA can predict the still-water vibration frequency, the magnitude and phase of the absolute tip motion, and the mean lift with the fluid running. The prescribed root motion makes this a forced response problem. No flutter boundary is inferred.

**The measured response is not reproduced.** The measured still-water Strouhal number was about 1.54. The initial grid comparison gives 0.726 at 16 intervals per chord. The [stationary-water results](#stationary-water-comparison) separate the grid effect from the discrepancy that remains in an independent fluid-inertia calculation. The [driven comparison](#driven-comparison) shows that mean lift is too low even on the rigid control. The [reflected-root calculation](#root-plane-sensitivity) raises both mean lift coefficients substantially while leaving a large shortfall and increasing the elastic phase lag.

The compact evidence includes [structural and potential-flow checks](studies/plunge-dry.json), [periodic inertia estimates](studies/plunge-inertia.json), [coupled run summaries, traces and file hashes](studies/plunge.json) and [matched root-reflection controls](studies/plunge-root.json).

## Which wing and which measurements?

The [accepted manuscript, Tables 1–2 and Figs. 1–3](https://purehost.bath.ac.uk/ws/files/144103545/JFS_Flexible_Wings_pre_print.pdf#page=6) describes two specimen families. Use the **short** wing, a single hanging 150 mm span with a 100 mm chord and square leading and trailing edges. The semi-aspect ratio is 1.5. The flexible sheet is 1 mm PTFE, with measured Young's modulus 0.80 GPa and reported bending parameter $\lambda=3.4$. A rigid steel specimen is 1.5 mm thick. The other wing has twice the span and different edges and material.

| Quantity | Source | Terra interpretation |
| --- | --- | --- |
| Running flow | $Re_c=10{,}000\pm200$ | $U=0.107794$ or $0.112285$ m/s, inferred below |
| Incidence | $15^\circ\pm0.5^\circ$ | Fixed, nose above trailing edge |
| Root plunge | $a/c=0.15\pm0.003$ | 15 mm amplitude in the cross-stream direction |
| Strouhal number | $Sr_c=fc/U$, ±2.3% | 0.300, or 0.32338 Hz and 0.33686 Hz for the two dimensional choices |
| Impulse in stationary water | $Sr_c\approx1.54$ in §3.2, rounded to 1.5 in Table 2 | Fit the oscillation of force on the support after the pulse |
| Tip motion at 0.300 | Gain ≈1.02 and lag ≈3.4° from Fig. 8 | Absolute midchord displacement relative to the root harmonic |
| Time-mean lift at 0.300 | $C_L\approx1.09$ for PTFE and $\approx1.02$ for steel from Fig. 5 | Water force and force on the support reported separately |

The last two rows are **graph readings**. In the [300 dpi rendering of Fig. 8](https://purehost.bath.ac.uk/ws/files/144103545/JFS_Flexible_Wings_pre_print.pdf#page=30) the filled circle and square at 0.300 are only about 23 and 27 pixels above the baseline on a 1,085-pixel axis spanning one unit of gain and 135° of phase. In [Fig. 5](https://purehost.bath.ac.uk/ws/files/144103545/JFS_Flexible_Wings_pre_print.pdf#page=27) the filled diamond and circle are about 20 and 4 pixels above the unit lift line at 211 pixels per unit. Allow roughly 0.02 in gain, 2° in phase and 0.05 in lift for interpretation of the plots. These are reading allowances. The paper gives no corresponding specimen-specific confidence intervals. Its example force error bars are for a different high-aspect-ratio wing. At $Sr_c=1.5$ the authors explicitly give 1.53 and 98° for the short wing, which checks the axes. A case at that much larger deformation would need a separate geometric-nonlinearity assessment.

The reported midchord measurements used 1 mm slices, 24 images per cycle and at least ten cycles. Static camera calibration errors were below 0.15% of chord. Digital image correlation could not reach the exact endpoints. Report both the structural tip and the station at 95% span, with the absolute prescribed displacement as the denominator. The latter station is a sensitivity check, since the authors did not give an exact cut-off station.

### Dimensional choices and missing inputs

Use the full area $S=cs$, with $I=ct^3/12$ and $\rho_f=1000$ kg/m³. Solve $\lambda=EI/(\tfrac12\rho_f U^2 S b^2)$ for $U$, then set $\nu_f=Uc/Re_c$. Both dimensional values depend on the flexible span $b$. The available data do not establish the precise tank temperature or speed. For the pulse the actual inflow is zero. Use the nonzero running speed for the time axis, comparison frequency and force normalization.

The first runs treated all 150 mm of stated span as flexible. On closer inspection, [Fig. 2c](https://purehost.bath.ac.uk/ws/files/144103545/JFS_Flexible_Wings_pre_print.pdf#page=24) shows **6 mm of holder within the 150 mm overall dimension**. The preferred interpretation fixes the slope over that region, leaving 144 mm free. The drawing gives the holder dimension, while the effective clamping line is a modeling assumption. Keep the original setting as a controlled comparison. In both cases the total planform, 1 mm sheet, measured modulus, density and reported $\lambda$ are unchanged.

| Clamp model | $b$ (mm) | $U$ (m/s) | $\nu_f$ (m²/s) | $\Delta t$ (s) at 720 steps per chord |
| --- | ---: | ---: | ---: | ---: |
| Full-span baseline | 150 | 0.107794 | $1.07794\times10^{-6}$ | 0.00128847 |
| Drawing-based holder | 144 | 0.112285 | $1.12285\times10^{-6}$ | 0.00123693 |

The second case moves the first 6 mm with the support. The fluid still sees a sheet there. The steel holder's extra mass, thickness and rods are unknown or unresolved. Under prescribed translation a rigid attachment adds an inertial term to the actuator force. Its mean over a full period and its work over a closed cycle vanish. It also has no acceleration during the stationary-water fit. A flexible attachment or a change to the actual wetted geometry could change all three observables.

The [paper's definition of the bending parameter](https://www.researchgate.net/publication/301745280_Lift_enhancement_through_flexibility_of_plunging_wings_at_low_Reynolds_numbers) leaves a small area ambiguity at the holder. Counting only the free area $cb$ instead of the full area $cs$ would raise the speed inferred for the 144 mm case by $\sqrt{150/144}-1\approx2.06\%$. At the same dimensional force and speed, changing the force denominator alone to $cb$ would raise either lift coefficient by 4.17%. These are separate normalization checks. None of the runs or reference points is rescaled this way.

The authors give a range of flexible-sheet densities ending at 2,200 kg/m³. Assume this value for PTFE and $\nu_s=0.46$ as in [Daraio et al., numerical material data](https://arxiv.org/pdf/cond-mat/0506513#page=13), from a different specimen. [Rae and Brown](https://www.sciencedirect.com/science/article/pii/S0032386105009572) report a small-strain value near 0.36 in tension, used as a sensitivity. Keep the wing's measured modulus. For the steel control assume 7,850 kg/m³ to reconstruct the translational inertial force. Its deformation is prescribed to be zero. No structural loss coefficient is inferred from the water response. The default is zero.

The experiment used a free-surface 381 × 508 × 1530 mm water tunnel and a rigid steel holder. The simulations omit the free surface and tunnel walls. Reduced submerged weight acts down the span. The support variations, elastic modulus perturbations and reflection planes below are sensitivity cases with no assigned probabilities.

## How motion, force and work are exchanged

The solver uses $x$ downstream, $y$ down the span and $z$ along the root motion. A point's displacement is $h(t)e_z+w(x_c,y,t)n$, where $n$ is the undeformed plate normal and $x_c$ measures distance from the nose along the chord. The [plate model](../terra/plunge_plate.py) uses a Kirchhoff–Love displacement field with inertia of the translating and rotating material, distributed bending, Poisson coupling, twist and the geometric stiffness of the submerged axial tension $N=(\rho_s-\rho_f)g t(s-y)$. Its strain energy for a perfect clamp is

$$
V=\tfrac12\int_S D\big[w_{xx}^2+w_{yy}^2+2\nu_s w_{xx}w_{yy}
+2(1-\nu_s)w_{xy}^2\big]+Nw_y^2\,dS,\qquad
D=\frac{Et^3}{12(1-\nu_s^2)}.
$$

Use tensor products of seven shifted Legendre polynomials in chord and ten twice-integrated polynomials in span, imposing zero root displacement and slope for the flexible part. The optional rotational spring replaces the slope constraint with a distributed stiffness. Diagonalize the consistent mass and stiffness and retain eight mass-normalized modes $\Phi$. Set `"modes": 0` to retain the complete Ritz basis. The independent `"rigid": true` control disables every elastic coordinate.

At each physical endpoint solve

$$
\ddot q+C\dot q+Kq=\Phi^\mathsf{T}f_n-b\ddot h,\qquad
R=m\ddot h+b^\mathsf{T}\ddot q-\sum f_z,
$$

where $b=\int_S\rho_s t\,\Phi^\mathsf{T}(n\cdot e_z)\,dS$. The reaction $R$ acts on the wing. The balance measures the opposite force. Kinetic energy includes the cross term $\dot h\,b^\mathsf{T}\dot q$. A prescribed trajectory uses analytic position, velocity and acceleration at every endpoint. These do not exactly obey the trapezoidal rule used for the flexible coordinates. The raw physical ledger uses averaged endpoint water force and root force times the actual displacements. It also records the independently computable quadrature term

$$
(\Delta \dot h-\Delta t\,\overline{\ddot h})(m\overline{\dot h}+b^\mathsf{T}\overline{\dot q})
-(\Delta h-\Delta t\,\overline{\dot h})(\overline{R}+\sum\overline{f_z}).
$$

The [driver](../terra/plunge.py) advances separate ASTRA and structural trials from the same accepted state with [implicit coupling](../terra/coupling.py). The fluid receives absolute positions and velocities. Bilinear interpolation places one marker per quadrilateral. Its transpose transfers integrated reactions in newtons. Aitken relaxation starts at 0.22. Only converged endpoint displacements, velocities and forces are accepted. Both the final coupling error and the internal immersed-wall slip are recorded.

ASTRA uses three-dimensional D3Q19 with recursive regularization, Smagorinsky coefficient 0.16, six Roma projection passes, a radiation outlet and periodic span and transverse directions. The fluid surface is one thin immersed sheet with no enclosed fictitious-fluid volume. The solid retains the full physical mass. This approximation avoids placing two sets of markers less than a fifth of a lattice interval apart. It cannot resolve the 1 mm edge thickness, near-wall shear layers or detailed surface stresses at these resolutions. See the [ASTRA method](https://github.com/5njtgrv9wn-svg/ASTRA/blob/22166150cd4029fed55b7567861c482723a48e3a/les/METHOD.md).

The wall projection has its own energy accounting. At the trial velocity $v_\ast$ its endpoint work on the wing is $W_\ast=\Delta t\sum_j f_j\cdot v_{\ast j}$. The archive records the change $\Delta K_\mathrm{IB}$ in fluid kinetic energy during those local corrections and checks that $-(\Delta K_\mathrm{IB}+W_\ast)$ is nonnegative up to roundoff. This number quantifies dissipation in the projection alone. Transport, collision and boundaries also affect the water energy. The trapezoidal work of the water force on the structure uses the accepted physical displacement increments instead. Checking $W_\ast$ against work at the accepted endpoint velocity also checks the sign and size of the final coupling power discrepancy.

For the linear transverse model a large slope would artificially lengthen a material line. The archive reports the largest nodal gradient over all steps and the longest deformed spanwise polyline at the saved frames. Treat the extension as a measure of omitted finite-rotation kinematics. There is no membrane constitutive model here.

## Checks before advancing the fluid

- With gravity and Poisson coupling off, 1 Pa normal loading gives the cantilever prediction of 0.949219 mm. The plate's 4.329399 Hz differs from the Euler–Bernoulli value of 4.329437 Hz by 0.00086%, including rotary inertia.
- A second check uses an unloaded square plate, $\nu_s=0.3$, $t/s=0.001$ and no gravity. The first five values of $\omega s^2\sqrt{\rho_s t /D}$ are 3.471, 8.507, 21.285, 27.199 and 30.958. All agree within 0.51% with [Leissa, NASA SP-160, Tables 4.51 and 4.52](https://ntrs.nasa.gov/api/citations/19700009156/downloads/19700009156.pdf#page=90). The second and fifth shapes have the expected antisymmetry.
- With submerged tension and no fluid inertia, the first frequency changes from 4.80583 to 4.80271 to 4.80200 Hz for orders 5 × 8, 7 × 10 and 11 × 14. This is an independent structural check at the expected preload.
- A prescribed pulse in air with gravity gives maximum energy defects of 0.0979%, 0.0245% and 0.0061% of peak energy at 360, 720 and 1,440 steps per chord transit. Removing the analytically predicted base quadrature term leaves at most $3.3\times10^{-15}$ relative.
- A separate inextensible spanwise strip under a uniform dead load of once and twice the reference dynamic pressure gives 0.091% and 0.363% lower tip travel with exact rotations. This tests geometric effects under modest static loading. Dynamic and nonuniform forcing can produce different slopes.

The [independent potential-flow calculation](../terra/plunge_added.py) places rectangular panels on a thin sheet. A unit potential jump gives a unit circulation around the panel perimeter. Integrating the Biot–Savart law along each side yields a normal velocity matrix $A$. With panel area $\Delta S$ and normal modal displacement matrix $P$, solve $A\Gamma=P$ and form $M_a=\rho_f\Delta S P^\mathsf{T}\Gamma$. For a long rigid strip this recovers the analytical added mass per unit span $\rho_f\pi c^2/4$ under refinement. None of this added mass is supplied to ASTRA.

The calculated first submerged $Sr_c$ rises from 0.9173 on 12 × 18 panels through 0.9423 on 24 × 36 to 0.9530 on 40 × 60. On the last grid the first wet mode has about 21 times as much fluid inertia as solid inertia. With 24 × 36 panels, increasing the retained modes from eight to forty changes $Sr_c$ by less than 0.00001. This numerical stability still leaves a large discrepancy from the reported 1.54.

| Assumption varied at 24 × 36 panels | Predicted water $Sr_c$ |
| --- | ---: |
| Baseline | 0.942 |
| No submerged tension | 0.913 |
| Poisson ratio 0.36 | 0.916 |
| Rigid / zero-potential reflection at root | 0.934 / 0.947 |
| First 6 mm rigidly held | 1.028 |
| First 10 mm rigidly held | 1.093 |
| Root spring $30EI/s$ | 0.871 |
| Spring, 10% lower modulus, rigid reflection | 0.827 |
| 10 mm grip, 10% higher modulus, zero-potential reflection | 1.149 |

The image cases impose either a zero normal velocity or a zero potential across the root plane. A real free surface supports waves. Neither image includes them. All rows keep the original dimensional water speed for normalization.

Accounting for the 6 mm holder increases the first preloaded structural frequency from 4.803 to 5.200 Hz. After recomputing the reference speed to retain $\lambda=3.4$, the potential-flow estimate gives $Sr_c=0.987$ on 24 × 36 panels and 0.999 on 40 × 60. At the coarser of these two resolutions a rigid reflection across the root reduces 0.987 to 0.980.

## Protocol for the stationary and moving water cases

The baseline clock uses $c/U=0.927699$ s, with $\Delta t=0.00128847$ s and 720 steps per chord transit. The water box starts two chords before the nose and reaches five chords past a one-chord streamwise extent. It measures six chords across the span and four chords in the direction of motion. Hold the wall mesh fixed at 16 × 24 quads and compare 12 and 16 lattice intervals per chord. The two grids have the same physical time step and displacement history at the root. This also changes marker spacing relative to the lattice and the lattice speed of sound. Two such runs cannot establish a spatial order of convergence.

At 16 intervals per chord compare both clamp models at 360 and 720 steps per chord. Keep 8 chord transits in stationary water and 13 cycles in running water. At each time resolution one rigid steel run serves both comparisons. The prescribed dimensionless kinematics, Reynolds number, incidence, lattice speed, geometry and time step in units of $c/U$ are identical for this control. Compare the dimensionless coefficient and phase. Its dimensional force and clock belong to the baseline speed.

In stationary water use a 0.4 mm support translation over $0.2c/U$, with shape $10r^3-15r^4+6r^5$ for normalized ramp time $0 \le r \le 1$. Hold the root fixed through $tU/c=8$. The impulse duration and amplitude are choices for a small-motion test. The experiment does not specify the waveform. Discard the first 0.7 reference chord transits. Fit the unfiltered balance force to an offset, drift and decaying sinusoid. Initialize from the strongest Hann-windowed spectral line above two cycles per analysis window and below the first dry frequency. [The response code](../terra/plunge_response.py) records the frequency, decay constant, number of cycles and relative residual, with separate fits to water lift and relative tip displacement. Repeat for the two halves. The frequency comparison uses the damped balance frequency in each case. Large residuals or inconsistent observables would make a single-mode interpretation suspect.

In running water use a cosine plunge with the same quintic amplitude envelope over the first period. The steady amplitude is 15 mm and phase zero is the **top** of the motion. Ramp the inlet speed over two chord transits. Discard three periods in all, retaining ten full cycles. Fit $h=h_0+\operatorname{Re}(H e^{i2\pi f t})$ independently at the support and midchord tip. Report $|H_\mathrm{tip}/H_\mathrm{root}|$ and the negative argument of the ratio as a positive lag. Also report $|H_\mathrm{tip}-H_\mathrm{root}|$, a separate physical elastic amplitude. Check the result at the 95% station, at the DIC sampling rate of 24 phases per cycle and on each five-cycle half. Calculate $C_L$ and $C_D$ from water reaction on the sheet divided by $\tfrac12\rho_f U^2cs$. Compare mean water lift with the mean signed force on the balance, which also includes plate inertia. The experiment used at least four runs to obtain a mean force. These calculations give one deterministic time record per configuration.

The laboratory graph readings give an approximate relative amplitude of $15\,\mathrm{mm}\left|1.02e^{-i3.4^\circ}-1\right|\simeq0.95$ mm. Small differences in absolute gain or lag can therefore represent large changes in the elastic displacement. The ranges implied by reading the two axes are broad. Treat the derived amplitude as a cross-check.

### Distinguishing the effects of the two loads

Because the plate model is linear, one can separate the response to support acceleration from the response to the realized fluid force history after each run. Starting from rest, solve each modal equation with only the base inertia $-b_j\ddot h$ and the original preload. The audit uses a second implementation of average acceleration. In the discrete equation $(D^2+d_jD+k_j)q_j=-b_j\ddot h$, substitute $D=(2/\Delta t)(1-z^{-1})/(1+z^{-1})$ and clear the denominator to obtain a second-order digital filter. Subtract its predicted elastic tip motion from the accepted relative motion. The remainder is the effect of the water forces along the coupled trajectory. It does not predict a different trajectory with the feedback removed. The two complex displacements add before their amplitudes are taken.

The archive also records mean actuator power from physical work, normalized by $\tfrac12\rho_f U^3cs$ for its coefficient. Positive means the drive supplies energy to the wing. The spanwise and chordwise shares of elastic energy average the field snapshots in the analysis window. They include submerged tension, and the archive gives the number of frames sampled.

### How the wall constraint affects water inertia

An [independent pressure projection](../tools/plunge_inertia.py) measures the kinetic cost of prescribing modal velocities at exactly the same marker locations. This is an inviscid, fully periodic diagnostic at the undeformed position. Use the same [three-point kernel](https://doi.org/10.1006/jcph.1999.6293) to map grid velocity to markers via $J$. On a Fourier grid define the orthogonal projection $P(k)=I-kk^\mathsf{T}/|k|^2$, using zero derivative for a Nyquist component and identity at zero derivative. Write $V$ for the marker velocities induced by unit modal rates. For compatible constraints, the divergence-free field of least kinetic energy satisfying $Ju=V$ gives

$$
B=JPJ^\mathsf{T},\qquad u=PJ^\mathsf{T}B^+ V,\qquad
M_a=\rho_f\,\Delta x^3\, V^\mathsf{T} B^+ V.
$$

Use the eigenvalues of $B$ above $10^{-11}$ times its largest. Keep the rank and the largest relative constraint error among the requested modes in the output. For a normal-velocity-only comparison project $J$ and $V$ on the sheet normal before solving. For the full constraint set impose all three velocity components. This construction follows the constrained immersed-boundary formulation of [Kallemov et al.](https://arxiv.org/abs/1505.07865), with a spectral projector and a kinetic-energy objective for this diagnostic. It differs from ASTRA's finite wall iterations, outlet, viscous effects and compressible lattice. It supplies no correction to any coupled frequency.

| Intervals per chord | Wall panels | Shift normal to flow | $Sr_c$, normal only | $Sr_c$, full | Full rank / constraints | Full added mass / modal mass |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 12 × 18 | 0 | 0.74030 | 0.73983 | 648 / 648 | 35.29 |
| 12 | 16 × 24 | 0 | 0.67614 | 0.67427 | 960 / 1,152 | 42.67 |
| 16 | 16 × 24 | 0 | 0.78461 | 0.78411 | 1,152 / 1,152 | 31.32 |
| 16 | 16 × 24 | $0.5\Delta x$ | 0.78466 | 0.78413 | 1,152 / 1,152 | 31.32 |

The oversampled 12-interval case has more wall constraints than independent velocity samples. The maximum relative velocity defect after projection is 0.0161%. The two 16-interval cases attain better than $2\times10^{-13}$. Changing marker count at 12 intervals strongly affects the predicted fluid inertia, while shifting half a cell in $z$ at 16 intervals has little effect on this particular observable.

Using the 6 mm holder and its corresponding reference speed, the 16-interval full projection predicts 0.8193. Adding the reflected impulse to the same spectral solve gives 0.8138. The tests compare this compressed reflection against the explicit doubled marker system.

## Stationary-water comparison

![Tip oscillations and frequency estimates compared with the laboratory impulse result](figures/plunge-pulse.png)

The computed frequency is **too low**. Refining from 12 to 16 lattice intervals per chord raises the fitted frequency by 14.7%. The finer result still falls 52.9% below the laboratory value of approximately 1.54. The discrepancy persists for both tip motion and the signed balance force, across windows and with the moving support at rest. Tight interface convergence alone does not establish predictive accuracy here.

| Metric | 12 intervals per chord | 16 intervals per chord |
| --- | ---: | ---: |
| Balance $Sr_c$, full window | 0.63288 | 0.72589 |
| Balance $Sr_c$, first / second half | 0.63287 / 0.63282 | 0.73781 / 0.72210 |
| Water force $Sr_c$, full window | 0.63286 | 0.72592 |
| Tip $Sr_c$, full window | 0.63281 | 0.72190 |
| Balance residual, full / late window | 61.73% / 0.120% | 54.22% / 0.154% |
| Tip residual, full / late window | 4.29% / 0.008% | 3.67% / 0.014% |
| Late fit damping ratio, balance | 0.0605 | 0.0401 |
| Peak nodal slope | 0.01150 | 0.01080 |
| Overall RMS wall slip (mm/s) | 0.01367 | 0.00482 |
| Trials per accepted step | 4.71 | 3.88 |
| Maximum physical work discrepancy / peak structural energy | 0.000756% | 0.000767% |

The balance contains additional oscillations after startup. A single decaying sinusoid is a poor representation of the early force record, especially at 16 intervals per chord where the first and second half estimates differ by 2.2%. In the late window the balance and tip agree within 0.00002 in $Sr_c$ on each grid. The late halves contain only about 2.3 and 2.6 cycles. The digits in the table let the observables be compared and do not imply corresponding experimental precision or grid accuracy. The fitted damping includes fluid, discretization and domain effects.

The pressure projection predicts a 16.3% increase under the same refinement, close to the coupled 14.7%. Its absolute frequencies exceed their coupled counterparts by 6.5% and 8.0%. The grid and marker constraints therefore explain much of the **sensitivity to refinement**. They cannot explain the full laboratory discrepancy. Even the independent unbounded-water calculation gives $Sr_c=0.953$ on the finest panel mesh. Determining the remaining cause would require better information on the tested specimen and fixture and a more faithful fluid model.

Over the two complete pulses the wall projection dissipates 5.35 and 4.23 µJ, respectively. The corresponding sums of the absolute work discrepancy between coupled endpoint velocities are $8.28\times10^{-12}$ and $4.30\times10^{-12}$ J. The difference in scale illustrates why converged coupling can coexist with significant dissipation inside the fluid update.

## Driven comparison

![Root and wing motion alongside lift, amplitude ratio and phase comparisons](figures/plunge-driven.png)

The figure shows the **144 mm free span**, with an exposed root and 720 steps per chord. The support moves 15 mm either side of the origin. The mean vertical shift at the tip is 2.56 mm. Its first harmonic has an absolute amplitude of 17.66 mm, giving a gain of **1.178** and a lag of **8.72°**. Its elastic amplitude is 3.635 mm. The water lift coefficient averages **0.5104** for PTFE and **0.5077** for steel. The corresponding PTFE balance estimate is 0.5104. None of the measured targets is reproduced.

Over the two five-cycle halves the 144 mm case gives gains of 1.1767 and 1.1783, lags of 8.68° and 8.76°, and mean lifts of 0.5144 and 0.5065. Both halves miss the targets. The mean drive power is 0.874 mW. The water force contributes 3.573 mm to the elastic harmonic and the base inertia contributes 0.092 mm, before combining the complex amplitudes. The root quarter stores 64.8% of sampled elastic energy. The peak slope is 0.0769 and the largest apparent span extension at the saved frames is 0.203 mm.

### Full-span control

The first 720-step-per-chord flexible run, with the original 150 mm clamp assumption, gives a tip gain of **1.194**, a phase lag of **9.46°** and a mean water lift coefficient of **0.5115**. All three miss the approximate laboratory readings of 1.02, 3.4° and 1.09. The fitted relative tip amplitude is 3.97 mm. The two five-cycle halves give gains of 1.1933 and 1.1946, lags of 9.41° and 9.50°, and mean lift coefficients of 0.5152 and 0.5077. Sampling only 24 phases per cycle changes the gain by 0.000033 and the lag by 0.00035°. Sampling at 95% span gives 1.1800 and 8.91°. These checks show that the endpoint definition and the sampling rate are insufficient to explain the discrepancy.

The peak slope in this run is 0.082, including the startup. The maximum physical structural work error is $3.55\times10^{-7}$ of the peak mechanical energy. The maximum recorded section Mach number is 0.066 and the RMS immersed-boundary slip is 0.281 mm/s. The small structural work imbalance is compatible with a large error in lift or in the fluid inertia.

The nominal rigid control gives $\overline C_L=0.5077$ against approximately 1.02. This substantial deficit persists with all elastic coordinates removed. The flexible result exceeds the rigid value by 0.0038. The experimental difference is about 0.07, comparable to the combined graph-reading allowance. For the nominal flexible case the balance and water mean coefficients differ by less than $10^{-6}$.

In the nominal flexible case the imposed-base inertial contribution to the elastic harmonic is 0.099 mm. The water-load contribution is 3.904 mm. Both are amplitudes of complex vectors. Mean drive power is 0.787 mW for PTFE and 0.661 mW for the rigid control. The measured time window contains 74 saved fields. In the PTFE calculation the root quarter of the span accounts for 69.6% of the sampled elastic energy. The maximum apparent extension of a spanwise line in the saved fields is 0.248 mm, about 0.17% of the span.

## Time step and clamp position

![Two time steps and two free spans compared with experiment](figures/plunge-sensitivity.png)

These cases all have an **exposed root**. At 16 cells per chord, the two PTFE configurations use the same area and bending parameter. Changing the free span therefore changes both the clamp and the dimensional velocity used for normalization. The steel control is shared at each time resolution.

| Free span | Steps per chord | Balance $Sr_c$ | Absolute gain | Lag | Elastic amplitude | Mean PTFE $C_L$ | Mean steel $C_L$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 150 mm | 360 | 0.72816 | 1.1865 | 9.45° | 3.88 mm | 0.5273 | 0.5177 |
| 150 mm | 720 | 0.72589 | 1.1940 | 9.46° | 3.97 mm | 0.5115 | 0.5077 |
| 144 mm | 360 | 0.76062 | 1.1706 | 8.73° | 3.56 mm | 0.5266 | 0.5177 |
| 144 mm | 720 | 0.75616 | 1.1775 | 8.72° | 3.63 mm | 0.5104 | 0.5077 |
| Experiment | | ≈1.54 | ≈1.02 | ≈3.4° | ≈0.95 mm derived | ≈1.09 | ≈1.02 |

At 360 steps per chord, the drawing-based clamp raises the fitted still-water frequency by 4.46% and lowers the elastic amplitude by 8.4%. The lift changes by less than 0.001. The first and last five cycles of the 144 mm case give mean lifts of 0.5271 and 0.5260 and phase lags of 8.725° and 8.727°. The stationary-water balance fit has a 25.1% relative residual over the full window and 13.5% over its second half. The late-window estimate of 0.75989 and the full tip estimate of 0.76010 support the frequency identification despite the additional components of the force.

For the 144 mm span, halving the time step lowers the pulse frequency by 0.59%. The 720-step full-window balance fit gives $Sr_c=0.75616$, with a large 49.0% residual. The late window gives 0.7542 from the balance, water force and tip to four decimal places. The balance residual drops to 0.147% there. All these frequencies remain about half the reported laboratory value.

In the driven 144 mm case, halving the step increases the absolute gain by 0.0069 and the elastic amplitude by 0.078 mm. The lag changes by less than 0.01°. Mean lift decreases by 0.0162 for PTFE and by 0.0099 for steel. The time-step effect on mean lift exceeds the simulated difference between flexible and rigid wings at either time resolution. A quantitative claim about the benefit of flexibility would require more refinement.

### What the water samples show

The [lattice equation of state](https://github.com/5njtgrv9wn-svg/ASTRA/blob/22166150cd4029fed55b7567861c482723a48e3a/les/METHOD.md) gives the relative departure from reference density as $3p\,(\Delta t/\Delta x)^2/\rho_f$. Check the peak departure on each saved midspan section, its spatial mean, and local variations about the spatial mean. Separate inlet startup from the ten-cycle fit. Halving the time step also doubles the modeled sound speed at fixed lattice spacing.

| Original 150 mm PTFE case | 360 steps per chord | 720 steps per chord |
| --- | ---: | ---: |
| Largest density departure including startup | 7.71% | 3.04% |
| Maximum absolute plane-mean shift including startup | 7.18% | 2.79% |
| Largest density departure during fit | 0.500% | 0.134% |
| Maximum absolute plane-mean shift during fit | 0.0615% | 0.000990% |
| Highest Mach number during fit | 0.133 | 0.066 |
| Lowest outlet $u_x/U$ during fit | 0.474 | 0.425 |
| Peak subgrid viscosity / molecular viscosity during fit | 22.1 | 20.4 |

The relatively large compression coincides with the discarded startup. The sampled outlet stays in forward flow during the driven fit. These section measurements cannot rule out reflections or more extreme values elsewhere. In stationary water small velocities of either sign occur at the outlet. The subgrid model is active on the coarse lattice. There is no grid-independent lift result or direct verification of the separated shear layers.

## Root-plane sensitivity

The laboratory describes a half wing. Its [apparatus drawing](https://purehost.bath.ac.uk/ws/files/144103545/JFS_Flexible_Wings_pre_print.pdf#page=23) shows a horizontal plate adjacent to the root. Section 3.1 specifies that a lower end plate was added at the tip for a separate nearly two-dimensional comparison. [Calderon et al., Fig. 3 and §II.A](https://purehost.bath.ac.uk/ws/files/100732047/Published_version.pdf#page=7) explicitly identify a submerged end plate at the root on a related Bath apparatus. [Calderon Robayo's thesis, §3.3, pp. 34–35](https://researchportal.bath.ac.uk/en/studentTheses/plunging-low-aspect-ratio-wings-in-low-reynolds-number-flows/) describes slots for the shafts and at most 1 mm clearance for other wings. These sources motivate a separate symmetry-plane test. The gap, slot geometry and plate dimensions for the tested short PTFE wing remain uncertain. No 1 mm clearance is assigned to it here.

With `"root_image": true`, [the exchange](../terra/plunge_image.py) places the reference sheet in $0<y\le s$ and reflects its markers into the **same** fluid at $y<0$. The root is at $y=0$, and the PTFE holder occupies the first 6 mm of the physical side. For $R=\operatorname{diag}(1,-1,1)$, the two marker velocities are $v$ and $Rv$. The force per physical half returned to the structural degrees of freedom is $f_e=(f_+ + R f_-)/2$. The projection work and kinetic-energy correction are divided by two. Thus

$$
v^\mathsf{T}f_e=\tfrac12\big[v^\mathsf{T}f_+ + (Rv)^\mathsf{T}f_-\big].
$$

This changes only the immersed source, keeping the same 129 × 96 × 64 lattice, 6.25 mm spacing, flow and time resolution as the 360-step-per-chord controls. Both halves together have 768 markers. The projected force and the mechanical energies still refer to one half. The flow section in the viewer remains at the midpoint of the physical half.

If the flow retains reflection symmetry, the normal velocity vanishes on the root plane. There is no imposed no-slip surface on that plane. This limit excludes effects of the finite plate, boundary layer, slot, gap and free-surface waves. The periodic span is six chords, so the symmetric field also has a second reflection plane three chords from the root. The gap to the next periodic wing tip decreases from 4.5 to 3 chords. A reflection calculation changes these neighboring images as well.

Record the odd force $f_o=(f_+ - Rf_-)/2$ and the ratio of space-time norms $\|f_o\|/\|f_e\|$. Save raw velocity and pressure at $y=-s/2$ to check the physical section at $+s/2$. Save the signed normal velocity at $y=0$, using the mean of the two surrounding layers for a root between sites. These are separate tests of antisymmetric growth and leakage. The time-dependent solver is free to break symmetry. In that event the computation represents two constrained moving halves with possible flow across their common plane.

The [480-step pilot](studies/plunge-image-pilot.json) resolved all coupled steps. The ratio of odd to even force norms was $1.04\times10^{-13}$. The nine archived sections gave peak normal leakage of $1.24\times10^{-14}U$, velocity mismatch of $2.72\times10^{-14}U$ and pressure mismatch of $3.76\times10^{-13}$ of dynamic pressure. The largest virtual-work discrepancy in reducing the two forces to one was $6.35\times10^{-21}$ J. This verifies the symmetry and work conventions during startup. The pilot covers only 0.4 cycles and has no fitted response.

![Matched exposed and reflected root histories for the water pulse, driven displacement and lift](figures/plunge-root.png)

Reflection lowers the coupled still-water balance frequency by 0.86%, from 0.76062 to 0.75409. The late-window reflected fit gives 0.75434 and the full tip fit gives 0.75350. The balance residual remains substantial at 43.2% over the full interval and 22.4% over the late half. The independent pressure projection predicts the same direction and a comparable change, from 0.8193 to 0.8138.

| Driven 144 mm PTFE case | Exposed root | Reflected wing | Experiment |
| --- | ---: | ---: | ---: |
| Tip / root gain | 1.1706 | 1.1430 | ≈1.02 |
| Tip lag | 8.73° | 10.79° | ≈3.4° |
| Elastic amplitude | 3.56 mm | 3.70 mm | ≈0.95 mm derived |
| Mean water $C_L$ | 0.5266 | 0.7199 | ≈1.09 |
| Mean water $C_D$ | 0.4194 | 0.4735 | |

Reflection closes about one third of the PTFE lift shortfall. The gain approaches the graph reading while the phase lag departs further from it. Both changes enter the elastic amplitude, which increases slightly. At 95% span the reflected gain and phase are 1.132 and 10.12°. The two five-cycle averages of lift are 0.7192 and 0.7206. Peak slope reaches 0.0902, and the peak absolute tip twist is 0.91°. The maximum physical work error is $1.26\times10^{-6}$ of peak structural energy.

The rigid steel response is similarly sensitive. Mean lift rises from 0.5177 to 0.7072 against a graph reading of approximately 1.02. The two five-cycle averages with reflection are 0.7067 and 0.7077. The reflected PTFE wing exceeds the reflected steel result by 0.0127. Changing the fluid boundary has a much greater effect on mean lift than allowing the wing to flex in these runs.

| Reflection check | Pulse | Driven PTFE | Driven steel |
| --- | ---: | ---: | ---: |
| Odd / even force norm | 9.54e−13 | 3.08e−14 | 3.12e−14 |
| Peak sampled normal velocity at root / $U$ | 1.71e−13 | 1.02e−13 | 9.08e−14 |
| Peak sampled reflected velocity difference / $U$ | 3.27e−13 | 1.42e−13 | 1.40e−13 |
| Peak sampled reflected pressure difference / dynamic pressure | 4.87e−13 | 4.51e−13 | 4.12e−13 |
| Peak work difference on folding the pair (J) | 4.76e−22 | 3.05e−20 | 3.05e−20 |

The solution retains reflection symmetry to roundoff in these checks. This supports the slip-plane interpretation. During the driven fits, sampled density departures reach 0.582% for PTFE and 0.543% for steel, with maximum Mach numbers of 0.125 and 0.124. The reflection experiment uses only 360 steps per chord. The independent 720-step time check above uses an exposed root. Accuracy at a finer time step with reflection remains untested.

### Locating the lift change

![Mean sectional lift with the root exposed or reflected in water](figures/plunge-span.png)

Each midpoint marker shares its integrated force equally among four corner nodes. For the rectangular mesh, invert this transfer along each coordinate. In one direction node $i$ receives $(F_{i-1}+F_i)/2$, with zero force outside the sheet. Starting at the first edge, solve successively for each marker force. Reapplying the four-corner transfer must reproduce every saved nodal force, including the opposite edges. For reflected cases also check the recovered marker norm against the even force norm at those steps.

Sum the recovered lift in each 6.25 mm spanwise strip and divide by $\tfrac12 \rho_f U^2 c\,\Delta y$. The span average must equal the accepted lift coefficient at every saved frame. To estimate the time mean from the 74 unevenly phased snapshots in the analysis window, fit a constant and three harmonics at the imposed frequency. The archive also gives the unweighted means and fits with one or five harmonics. Compare the strip integrals with the mean of **all** accepted steps. The shaded range in the figure spans the estimates from each five-cycle half. It measures sensitivity to the window. There is no measured strip-load reference here.

| Mean local lift coefficient | Root quarter | Second quarter | Third quarter | Tip quarter |
| --- | ---: | ---: | ---: | ---: |
| PTFE, exposed | 0.524 | 0.504 | 0.524 | 0.553 |
| PTFE, reflected | 0.654 | 0.728 | 0.794 | 0.704 |
| Steel, exposed | 0.529 | 0.506 | 0.506 | 0.529 |
| Steel, reflected | 0.643 | 0.717 | 0.785 | 0.685 |

The reflected wing changes the broad spanwise loading, with the biggest increase in the third quarter on both materials. The span-integrated three-harmonic means differ from the complete histories by at most 0.00018 in lift coefficient. Increasing the order from three to five changes any one full-window strip estimate by less than 0.00006.

**Individual marker loads remain unresolved.** Adjacent strip coefficients oscillate strongly beside free edges. Even the rigid, exposed wing gives 0.949, −0.195 and 1.031 on the first three strips. This persists when the number of fitted harmonics changes. Halving the time step on the same exposed-root steel case gives 1.014, −0.312 and 1.135 there. The lower panels average neighboring strips in pairs to show the scale of this sensitivity while preserving the integrated load.

An [alternating-load test](../tests/test_plunge_diagnostics.py) illustrates why global force checks alone miss this pattern. For an even number of span stations, a component $F_j=(-1)^jF$ contributes zero total force. Its midpoint transfer gives zero on every interior line of nodes, leaving only the two edge lines. The inverse recovers that component exactly. This explains the limited diagnostic power of the total force. It does not establish the origin of the oscillation. A design study using local tractions here would need a separate check under refinement of both lattice pitch and marker spacing.

## Reproduction

Build the [pinned ASTRA solver](https://github.com/5njtgrv9wn-svg/ASTRA/tree/22166150cd4029fed55b7567861c482723a48e3a/les) and follow [the setup](../README.md) for the Python environment and `PYTHONPATH`. Install the `plots` extra to make the figures. Use fresh run directories. The pilot has 240 physical steps and no frequency result.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m tools.plunge_dry --out runs/plunge-dry.json
python -m tools.plunge_inertia --out runs/plunge-inertia.json
terra run cases/plunge-pilot.json --out runs/plunge-pilot
terra estimate cases/plunge-pulse.json --pilot runs/plunge-pilot
terra run cases/plunge-pulse.json --out runs/plunge-pulse-n12
terra run cases/plunge-pulse-fine.json --out runs/plunge-pulse-n16
terra run cases/plunge-wing.json --out runs/plunge-wing-n16
terra run cases/plunge-rigid.json --out runs/plunge-rigid-n16
terra run cases/plunge-pulse-grip.json --out runs/plunge-pulse-grip-n16
terra run cases/plunge-wing-grip.json --out runs/plunge-wing-grip-n16
for case in pulse pulse-grip wing wing-grip rigid; do
    terra run "cases/plunge-$case-360.json" --out "runs/plunge-$case-n16-ts360"
done
terra view runs/plunge-wing-grip-n16 --out runs/plunge-wing.html
python -m tools.plunge_audit runs/plunge-pulse-n12 runs/plunge-pulse-n16 \
    runs/plunge-wing-n16 runs/plunge-rigid-n16 \
    runs/plunge-pulse-grip-n16 runs/plunge-wing-grip-n16 \
    runs/plunge-pulse-n16-ts360 runs/plunge-pulse-grip-n16-ts360 \
    runs/plunge-wing-n16-ts360 runs/plunge-wing-grip-n16-ts360 \
    runs/plunge-rigid-n16-ts360 --out runs/plunge.json
terra run cases/plunge-image-pilot.json --out runs/plunge-image-pilot
terra estimate cases/plunge-wing-image.json --pilot runs/plunge-image-pilot
python -m tools.plunge_audit runs/plunge-image-pilot --pilot --out runs/plunge-image-check.json
for case in pulse wing rigid; do
    terra run "cases/plunge-$case-image.json" --out "runs/plunge-$case-image"
done
python -m tools.plunge_audit runs/plunge-pulse-image runs/plunge-wing-image \
    runs/plunge-rigid-image --out runs/plunge-root.json
python -m tools.plunge_plot --study runs/plunge.json --dry runs/plunge-dry.json \
    --inertia runs/plunge-inertia.json --root runs/plunge-root.json --out runs/plunge-figures
```

Each `history.csv` row is one accepted physical step. The [archive check](../tools/plunge_audit.py) rejects incomplete histories, recomputes root motion, work and response fits, and recovers modal coordinates from the archived physical displacement and velocity at every saved frame. It checks the marker and resultant water loads, root reaction, mechanical energy, cell energies, tip displacement and twist, and slice vorticity. The [figure generator](../tools/plunge_plot.py) checks that the controls use identical ASTRA files and that a reflected case differs from its partner only in the reflection setting. `fields.npz` stores undeformed positions, quadrilateral IDs, absolute displacement, velocity, force, cell energy and a midspan flow section. The section averages both adjacent planes when the spanwise lattice size is even. Section extrema describe the sampled planes and times only.
