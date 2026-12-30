# When does the aerodynamic work scale with wing motion?

At 24 cells per chord, the [same bending and twist mode](beam-orbit.md) gives opposite signs of work at 0.030° and 0.050° peak tip twist. At the three smallest amplitudes the scaled work agrees within 0.07%. The first large departure coincides with the wall changing the fluid or solid status of some lattice sites. This identifies a sensitivity of the discrete system. The physical damping of a real wing cannot be inferred from this sign change.

![Scaled cycle work and its distribution over phase, before and after removing each period’s mean load](figures/orbit-amplitude.png)

## The five amplitudes

At 26.9922 m/s impose a periodic deformation at 7.12054 Hz with the same spanwise mode, sharp interface, [local grid](orbit-refinement.md), time step, inflow and startup. Score periods 4 through 7 at 4,975 steps per period. If the incremental load is linear in motion with amplitude $A$, cyclic work varies as $A^2$. Scale each measured work by $(0.050^\circ/A)^2$. Positive work supplies energy to the wing.

| Twist (°) | Sites | Work (µJ) | Scaled bending (µJ) | Scaled twist (µJ) | Scaled total (µJ) | Nonharmonic |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.012 | 0 | +1.865 | +27.110 | +5.263 | +32.373 | 0.00% |
| 0.025 | 0 | +8.096 | +27.125 | +5.261 | +32.386 | 0.01% |
| 0.030 | 0 | +11.661 | +27.133 | +5.260 | +32.393 | 0.02% |
| 0.035 | 16 | +11.805 | +18.220 | +5.872 | +24.092 | 20.14% |
| 0.050 | 68 | -49.073 | -51.351 | +2.278 | -49.073 | 38.64% |

**Sites** counts distinct lattice sites that the wing covers and uncovers per cycle. **Nonharmonic** is the norm of the fluctuating generalized force after removing its first harmonic, divided by the norm before that removal. It uses all eight coordinates and the same consecutive endpoint averages as the work integration. The [full audit](studies/orbit-amplitude.json) retains per-cycle forces, motion hashes, site locations and load residuals. A discrepancy of the prescribed load from the required harmonic force can remain even with nearly sinusoidal loads.

- At 0.030°, all sites retain their status. The scaled bending work is +27.13 µJ.
- At 0.035°, 16 sites change status and the scaled bending contribution falls to +18.22 µJ. The scaled torsional term changes by less than 1 µJ.
- At 0.050°, 68 sites change status. The scaled bending term is −51.35 µJ and the torsional term still contributes positive work. All four scored cycles remove energy.

The sharp-wall algorithm records 136 steps with a change of status per period at 0.050°, 2.73% of the clock. The [geometry reconstruction](../tools/orbit_sites.py) checks the counts against the moving triangles. Comparing 0.012° with 0.050°, only 2.87 µJ of the 81.45 µJ difference is accumulated on the event steps themselves. The force also differs between those steps. Omitting or smoothing just the affected samples would leave most of the discrepancy.

## Steady force within each cycle

With generalized positions $q_i$ and loads $Q_i$, the exact discrete work of a constant vector $Q_0$ on a closed path is $Q_0^T(q_N-q_0)=0$. Its contribution at an intermediate phase can still be large. For each scored period subtract its own mean vector of endpoint-averaged loads, then repeat the cumulative work integral. Between the 0.012° and 0.025° cases the largest separation on the plotted phase grid falls from 32.896 to 0.01255 µJ. The end-of-period work stays unchanged. The high-amplitude difference survives this check.

This imposed motion cannot establish a self-excited flutter boundary. A separate [free release at matched time steps](beam-clock.md) changes growth sign across grids even without site changes. Tracking site changes alone is therefore insufficient.

## Repeat the comparison

Use the same [ASTRA build](../README.md#add-astra-for-physical-time-flow) for all five records. Run the pilots first, inspect their cost and then run the full histories.

```sh
for a in 0.050 0.035 0.030 0.025 0.012
do
    python -m tools.beam_orbit --pilot --wall sharp --level 24 --angle "$a" \
        --box 24 12 22 84 132 50 --out "runs/test-amplitude-$a"
done
for a in 0.050 0.035 0.030 0.025 0.012
do
    python -m tools.beam_orbit --wall sharp --level 24 --angle "$a" \
        --box 24 12 22 84 132 50 --out "runs/amplitude-$a"
done
python -m tools.orbit_amplitude runs/amplitude-0.* --out runs/amplitude.json
python -m tools.orbit_amplitude_plot runs/amplitude.json --plot runs/amplitude.png
```

Rebuild the plot without running a solver using `python -m tools.orbit_amplitude_plot docs/studies/orbit-amplitude.json --plot runs/amplitude.png`. The phase curves retain every increment up to each display boundary.
