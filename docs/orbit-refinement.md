# The same orbit on uniform and locally refined grids

**Changing the outer grid preserves the work sign at both tested resolutions.** Increasing the number of cells per chord from 16 to 24 reverses the sign on both grid types. The motion also changes its relationship to the lattice. At 16/c no site changes from fluid to solid. At 24/c the moving wall covers and releases 68 sites per cycle.

| Cells/chord | Exterior | Bending (µJ) | Torsion (µJ) | Net (µJ) | Difference in harmonic force |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | Uniform | +4.965 | +3.199 | +8.164 | Reference |
| 16 | Coarser | +4.677 | +3.169 | +7.846 | 1.01% |
| 24 | Uniform | −52.018 | +2.133 | −49.885 | Reference |
| 24 | Coarser | −51.351 | +2.278 | −49.073 | 1.18% |

The [imposed wing mode](beam-orbit.md) has 0.050° maximum tip twist at 7.12054 Hz and 26.9922 m/s. Positive work supplies energy to the structure. Values are means over periods 4–7 with trapezoidal endpoint loads. Harmonic force differences use the complex first harmonic in the compliance norm, relative to the uniform grid at that resolution. This is a comparison on a prescribed path. The [free cantilever test](beam-grid.md) also permits the motion to change.

The [amplitude series](orbit-amplitude.md) holds the 24-cell box fixed and scales the imposed deformation. At 0.030° the moving surface leaves every lattice site on its original side and the sign returns to positive.

## The mean and oscillating part tell different stories

| Cells/chord | Quantity | Uniform mean | Local mean | Relative difference | After subtracting each mean |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | Lift coefficient | ~0 | −0.000542 | 61.67% | 0.92% |
| 24 | Lift coefficient | ~0 | −0.000902 | 105.05% | 5.91% |
| 16 | Drag coefficient | 0.153155 | 0.153378 | 0.146% | 74.97% |
| 24 | Drag coefficient | 0.109173 | 0.109670 | 0.455% | 5.55% |

Differences use all 13,264 or 19,900 paired time samples in the four recorded periods, relative to the uniform series. For the centred differences the denominator is also centred. At 16/c the standard deviation of the uniform drag coefficient is only about 0.0000011, which makes a small absolute change large in relative terms.

The mean lift on the coarser exterior can be comparable with the fluctuating signal. A constant force does zero net work over a closed path. At 24/c the absolute changes in individual work increments sum to 50.62% of the uniform absolute-work sum. The *signed* change accounts for just 1.24%. At 16/c these figures are 96.70% and −1.40%. Keep both the forces and work in a refinement study.

## Reproduce the pairs

Use the [ASTRA LES build](../README.md#add-astra-for-physical-time-flow) and a source checkout. The fine box corners are inclusive. The moving wing has a minimum clearance of 10.50 or 11.50 fine spacings from the transfer surfaces. Each pair has an identical step size, origin, trajectory, inlet, surface tessellation, physical properties and domain extent. The exterior of the local grid is coarser in space and advances every second fine step. The two resolutions have different step sizes and box margins, so neither pair measures a spatial convergence order.

```sh
for n in 16 24
do
    if test "$n" = 16
    then
        set -- 10 4 10 68 90 36
    else
        set -- 24 12 22 84 132 50
    fi
    python -m tools.beam_orbit --pilot --wall sharp --level "$n" --out "runs/pilot-u$n"
    python -m tools.beam_orbit --pilot --wall sharp --level "$n" --box "$@" --out "runs/pilot-b$n"
done
```

Check the cost of both pilots before running the two complete pairs.

```sh
for n in 16 24
do
    if test "$n" = 16
    then
        set -- 10 4 10 68 90 36
    else
        set -- 24 12 22 84 132 50
    fi
    python -m tools.beam_orbit --wall sharp --level "$n" --out "runs/u$n"
    python -m tools.beam_orbit --wall sharp --level "$n" --box "$@" --out "runs/b$n"
    python -m tools.orbit_refinement "runs/u$n" "runs/b$n" --out "runs/orbit-grid-$n.json"
done
```

The [audit](../tools/orbit_refinement.py) requires identical trajectories, mass and stiffness operators, common native flow sources and binary, and checks each cycle against every work increment. For the [16/c record](studies/orbit-grid-16.json) and [24/c record](studies/orbit-grid-24.json), the Python driver gained box support after the uniform simulations. The two uniform pilots passed with `--uniform-pilots` in each audit used the two corresponding driver versions and identical inputs. The stored common prefix covers 120 steps of startup. With one checkout and build the comparison needs no such bridge.
