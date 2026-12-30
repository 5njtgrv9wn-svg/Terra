# Measured flutter of two cantilever wings

Aft mass movement **lowered the observed flutter speed** of a rectangular model in the Royal Aircraft Establishment tunnel. Terra reproduces that trend. At the aft setting both readings of the archived input agree. The model predicts **26.99 m/s** against **27.74 m/s** measured. A separate Loring comparison gives **96.63 m/s** against **90.3 m/s**, an overprediction that would place the measured flutter point on the stable side. These are checks of a [linear, three-dimensional unsteady vortex lattice](vortex.md) coupled to a uniform beam. They establish no safe operating speed and do not test ASTRA LES.

![Predicted and measured flutter speeds and torsional resonances, with freely evolving simulated tip peaks below and above onset](figures/molyneux.png)

The [coupled ASTRA case](beam-wing.md) uses the aft-mass setting and the same dry basis. Its assumed NACA 0012 section and the resolved wall forces enter only that separate calculation.

## What the RAE measured

W. G. Molyneux tested a spruce-spar wing with symmetric ribs, a silk covering and repositionable weights in a five-foot open jet. Use only the **untapered, unswept** case at zero incidence. The experimenters disturbed the flow and increased speed until oscillations sustained themselves. They observed flexure and torsion visually, without measuring their amplitudes and phase as a mode. Speed repeatability was within 2% over three months. The estimated stiffness error was 3–4% after initial settling. These observations do not supply confidence intervals. [ARC R&M 2796, §§1.2–1.5](https://reports.aerade.cranfield.ac.uk/bitstream/handle/1826.2/3348/arc-rm-2796.pdf?isAllowed=y&sequence=1#page=3)

Use the experimental column at zero sweep in [Table 4](https://reports.aerade.cranfield.ac.uk/bitstream/handle/1826.2/3348/arc-rm-2796.pdf?isAllowed=y&sequence=1#page=14). [Figure 9](https://reports.aerade.cranfield.ac.uk/bitstream/handle/1826.2/3348/arc-rm-2796.pdf?isAllowed=y&sequence=1#page=23) gives **7.8 Hz as an approximate mean across sweep angles and mass settings**. The report describes a roughly 10% frequency rise with aft mass movement. It gives no individual frequency here against which to score the zero-sweep points.

| Mass axis / chord | Measured ft/s | Measured m/s | Predicted m/s | Speed difference | Predicted Hz |
|---:|---:|---:|---:|---:|---:|
| 0.40 | 117 | 35.66 | 33.71 / 37.60 | −5.46% / +5.43% | 6.40 / 6.85 |
| 0.45 | 103 | 31.39 | 29.40 / 31.32 | −6.36% / −0.23% | 6.75 / 7.01 |
| 0.50 | 91 | 27.74 | 26.99 | −2.68% | 7.12 |

Pairs give the provisional visual reading of [Table 2](https://reports.aerade.cranfield.ac.uk/bitstream/handle/1826.2/3348/arc-rm-2796.pdf?isAllowed=y&sequence=1#page=7) followed by its extracted text. The first two mass-axis radii were difficult to resolve in the scan. Both readings are retained as discrete alternatives throughout. They bracket transcription sensitivity only. At 0.40 chord the reading even changes the sign of computed growth at the experimental speed. The calculated frequency increases by 11.3% or 4.0% across the three positions.

## Dimensions and independent dry checks

[Tables 1–3](https://reports.aerade.cranfield.ac.uk/bitstream/handle/1826.2/3348/arc-rm-2796.pdf?isAllowed=y&sequence=1#page=7) give 4 ft span, 1 ft chord, a spar at 0.35 chord and 1.2 lbm/ft. At $y=0.7L$ the bending and torsion readings were 417 and 27.8 lbf ft/rad. Interpreting the flexural angle as $w(y)/y$ gives $EI=(F y^2/w)y/3=160.84$ N m² and $GJ=(T/\theta)y=32.17$ N m². These are effective uniform rigidities, including any support flexibility in the readings.

For spar displacement $w$ positive down, pitch $\theta$ positive nose up and mass offset $e$ positive aft, integrate $m[(\dot w+e\dot\theta)^2+r_G^2\dot\theta^2]/2$ per unit span. The parallel-axis term belongs in the mass matrix. Bending and twist strain energy use $EI(w'')^2/2+GJ(\theta')^2/2$. Four cantilever functions of each family supply the generalized coordinates. An independent 80-element cubic Hermite bending and linear torsion discretization recovers the two applied-load readings and agrees within 0.002% on each of the first three frequencies. The minimum corresponding mass-weighted nodal mode assurance is above 0.9999. Both models use the same section properties.

| Mass axis / chord | $r_G/c$ visual / extracted | Apparent $r/c$ | Model bending, torsion, bending (Hz) | Measured with altered tip (Hz) |
|---:|---:|---:|---|---|
| 0.40 | .259 / .179 | .192 | 3.57, 11.02, 22.16 / 3.57, 15.88, 22.33 | 3.6, 14.9, 23.3 |
| 0.45 | .249 / .209 | .197 | 3.54, 11.46, 21.63 / 3.55, 13.57, 21.89 | 3.6, 14.5, 22.6 |
| 0.50 | .235 | .205 | 3.51, 12.07, 21.04 | 3.5, 13.9, 21.6 |

The dimensional check $r/c=\sqrt{GJ/m}/(4Lcf_t)$ uses the uncoupled torsion limit and measured resonance $f_t$. It cannot identify the actual radius because it ignores bending coupling, air loading and tip changes. **No apparent radius or measured resonance enters the predictions.** The visual reading reverses the measured torsion trend. Neither reading resolves the 13% torsion deficit at 0.50 chord. The still-air resonances refer to a tip modified for sweep, while the zero-sweep flutter speeds refer to the original tip. At 0.50 chord the model recovers the flexure–torsion–flexure order, the negative relative twist of mode two and a third-mode interior spar node at 0.83 span, qualitatively consistent with [Fig. 2](https://reports.aerade.cranfield.ac.uk/bitstream/handle/1826.2/3348/arc-rm-2796.pdf?isAllowed=y&sequence=1#page=17). At flutter the predicted pitch lags downward tip displacement by 40° and bending carries 15% of the elastic energy.

## Identifying onset and checking work

The reference uses 12 chord panels, 24 span panels, a 20-chord wake, an exposed aerodynamic root and $U\Delta t=c/12$. Assume air density 1.225 kg/m³, zero structural damping and no axial preload. The actual vertical rig had a platform and fairing. The model omits tunnel and viscous effects, finite amplitude, separation and saturation.

1. For zero structural damping at fixed $k=\omega c/(2U)$ the discrete dynamic stiffness is $K+U^2F(k)$. Track the eigenvalues of $-Fv=\beta Kv$. At neutrality $\beta=1/U^2$ is real positive. Check imaginary sign changes with 145 and 289 logarithmic samples on 0.015–2, then solve the coupled equations locally. Each scan finds one oscillatory crossing below static divergence. Neighbouring poles at 99% and 101% change from decay to growth.
2. On a 4 × 10 lattice with an eight-chord wake, diagonalize the [full 414-state time step](../tools/vortex_spectrum.py) directly. On the reference grid count unstable multipliers by winding the characteristic determinant in lag $q=1/z$. Retain the trailing-edge equations and multiply each structural column by $(1+q)^2$ to clear the Newmark denominators. The [tests](../tests/test_molyneux.py) compare this determinant with $\det(I-qA)$ up to a constant, where $A$ is the full step. The 4,096- and 8,192-point contours agree. At 60%, 95%, 99%, 101% and 105% of each grid's onset, both approaches count 0, 0, 0, 2 and 2 unstable multipliers. Finite sampling cannot rule out every missed crossing.
3. Release the steady wing and wake from 0.000005° incidence to zero for 2.5 s. At 0.50 chord, independent fits to tip displacement from 1 s give −2.973, 0.000 and +3.291 s⁻¹ at 95%, 100% and 105%. The plotted lines use spectral growth, anchored at the peak nearest 1 s. Across both readings and all 15 releases, fits to pitch and plunge from 1 or 1.25 s differ from their poles by at most 0.032 s⁻¹ and 0.007 Hz. The largest relative fit residual is 9.1%. All pitches stay below 0.1°. The error in structural energy minus trapezoidal fluid work stays below $2\times10^{-14}$ of peak energy. Reconstructed panel forces and total lift at 14 steps agree within $2\times10^{-14}$ relative to sampled maxima.

At 0.50 chord the speed/frequency pairs on 6 × 12, 12 × 24 and 18 × 36 lattices with 10, 20 and 30 wake chords are 27.09/6.90, 26.99/7.12 and 26.95/7.21 in m/s and Hz. Joint refinement masks cancellation. Changing chord resolution from 8 to 16 alone takes speed from 27.22 to 26.86, whereas changing span resolution from 16 to 32 alone takes it from 26.81 to 27.09. Two or six functions per family and a doubled wake change speed by under 0.01 m/s. Separate assumptions give 27.02 with root reflection, 27.05 with upright self-weight compression, 27.24 with 1% modal damping, 26.28–27.77 for density 1.30–1.15 kg/m³ and 26.34–27.63 for ±4% torsional rigidity. No sensitivity option was selected to improve agreement.

## Loring companion with a matched speed and frequency

The original [1944 SAE paper](https://doi.org/10.4271/440156) describes a model experiment. Its full text was unavailable for inspection. This comparison uses two published transcriptions. [Lillico, Table 4.8 and Appendix 3](https://purehost.bath.ac.uk/ws/portalfiles/portal/346632734/240187257_Redacted.pdf#page=133) supplies the target pair, dry frequencies, 2.0574 m semispan, 0.3048 m chord, 8.047 kg/m, axes at 0.30 and 0.423 chord, $EI=677.3$ and $GJ=1018.9$ N m². Interpreting the 0.2795-chord radius as about the elastic axis gives mass-axis inertia $m c^2(0.2795^2-0.123^2)=0.04709$ kg m, consistent with 0.0471 in [Berci and Torrigiani, §5](https://doi.org/10.3390/aerospace7110161), who also give 1.11 kg/m³ and the same experimental pair. Use a reflected root as an assumption for their stated full aspect ratio 13.5. At 90.3 m/s the nominal Mach number is about 0.27 for 340 m/s sound speed. This solver omits compressibility.

| Check | Reported | Predicted |
|---|---:|---:|
| Dry bending, bending, torsion, bending (Hz) | 1.29, 7.70, 18.1, 21.0 | 1.21, 7.57, 17.89, 21.13 |
| Flutter speed (m/s) | 90.3 | 96.63 (+7.01%) |
| Flutter frequency (Hz) | 10.2 | 9.95 (−2.49%) |

At the measured speed the reference model has zero unstable multipliers. At predicted onset the second dry bending mode contributes 54% of modal kinetic energy. One bending and one torsion function predict 111.22 m/s. Two of each give 96.62 and six each give 96.63. Removing root reflection gives 97.21. Refining to 18 × 36 with a 30-chord wake gives 96.49 m/s and 10.08 Hz. The speed discrepancy persists. This companion uses the spectral checks only.

## Reproduce

The [input](../cases/molyneux.json) is for the standalone study tool. The [archived results](studies/molyneux.json) include both radius interpretations, pole slopes at measured speeds, dry mode checks, sensitivities, release diagnostics and source hashes. From the repository root with the plots extra installed, use fresh output paths.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m tools.molyneux_study --out runs/molyneux.json --figure runs/molyneux.png
python -m pytest -q tests/test_molyneux.py
```

Use `--pilot` without `--figure` for a coarse eigenspectrum at the aft setting.
