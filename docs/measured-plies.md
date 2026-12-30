# Where the composite wing stored energy

The [six-layer wing](../cases/wing-composite.json) used two carbon cloth faces
and four layers of homogenized aramid honeycomb. The core accounted for
**6.29% of the dry mass** and **37.25% of the time-integrated elastic energy**
over the final 0.16 s of this simulation. That share varied through the gust
cycle. One low-energy snapshot would give a poor guide to material removal.

These are outputs of a coupled numerical run. The [analytical coupon checks](ply.md)
verify the layer calculation separately.

## Conditions and reproduction

The clamped wing had an 80 mm chord, 160 mm span and 5° incidence. A continuous
37.5 Hz vertical inlet gust of amplitude 0.30 m/s acted in a 7.5 m/s stream
at chord Reynolds number 40,000. The calculation used 16 fluid cells per
chord, recursive collision, a radiation outlet and a diffuse moving wall. The
solid used 12 × 20 × 6 bricks, ten modes and a displaced-fluid inertia
correction. The 8,000 accepted steps of 40 μs covered 0.32 s. The 41 saved
frames include startup. The largest absolute tip displacement in the full
history was 1.244 μm at step 1,243.

With ASTRA available as described in the [wing guide](wing.md), run the case
once and reuse its output for all reports.

```sh
python -m terra run cases/wing-composite.json --out runs/rec-rad-composite-16
python -m terra ply runs/rec-rad-composite-16 --step 1200
python -m terra ply runs/rec-rad-composite-16 --step 8000
python -m terra loads runs/rec-rad-composite-16 --first-step 4000
```

## Layer results at 0.32 s

The dry solid weighed 41.6242 g. Total strain energy was 10.7831 nJ.
Layer 0 is the lower skin. For the faces the table shows local normal stress
σ₁₁ along the span. In the 90° core, local 2 points toward the root and 3
follows the section normal. The table reports the corresponding shear τ₂₃.
Signs follow the local axes. The peak column preserves the sign of the largest
absolute value sampled in that component.

| Layer | Material | Mass (g) | Energy (nJ) | Share | Component | Volume mean (Pa) | Gauss peak (Pa) |
| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| 0 | T300 cloth | 19.5028 | 2.7460 | 25.47% | σ₁₁ | +2,881 | −23,016 |
| 1 | Nomex | 0.6546 | 1.1592 | 10.75% | τ₂₃ | −52.81 | −603.58 |
| 2 | Nomex | 0.6546 | 1.1606 | 10.76% | τ₂₃ | −52.84 | −603.36 |
| 3 | Nomex | 0.6546 | 1.1606 | 10.76% | τ₂₃ | −52.84 | −603.39 |
| 4 | Nomex | 0.6546 | 1.1593 | 10.75% | τ₂₃ | −52.80 | −603.66 |
| 5 | T300 cloth | 19.5028 | 3.3974 | 31.51% | σ₁₁ | −2,881 | +38,093 |

The signed σ₁₁ work terms summed to 72.54% of the face energy.
The τ₂₃ terms accounted for 99.58% of the core energy. The largest sampled
energy density was 0.01243 J/m³ near the clamped leading edge of the upper
face, in cell (0, 0, 5). All four core layers peaked in the leading-edge
strip at span index 4. The differing signs of the face means and local peaks
show why the averages alone can miss highly localized loads.

Step 1,200 had the highest total energy among saved frames, 42.0373 nJ, with
45.84% in the core. From step 4,000 to 8,000 the core share ranged from 4.31%
at step 6,200 to 43.42% at step 4,000. The 37.25% aggregate above divides the
trapezoidal time integral of core energy by that of total energy over the
same 21 frames. These frames contain only about 3.3 samples per gust period.
The fast structural modes are undersampled. Use denser output for temporal
peaks or a converged cycle average.

## Independent checks on the archive

1. The x–z quadrilateral area at one span station times each brick's span
   reproduced all archived volumes within 3 × 10⁻¹³ relative error.
   Densities of 1,430 and 48 kg/m³ reproduced the reported physical mass.
2. For each frame, solving the least-squares projection of the nodal
   displacement onto the ten saved mass-normalized modes gave coordinates
   q. Their energy `0.5 Σ (2π fᵢ qᵢ)²` agreed with the structural time
   history within 3.2 × 10⁻¹¹ relative error on all 40 nonzero frames.
   The independent sum of archived energy densities times the geometrical
   volumes agreed within 6.7 × 10⁻¹¹. The first frame had zero energy.
3. Local rotation of the final VTK cell stress tensors reproduced the
   material-frame stresses to within 10⁻¹¹ Pa. Forming half the product of
   cell-mean stress and cell-mean strain would have underestimated the total
   energy by 8.38%. Terra integrates the product at the Gauss points.

These checks establish consistency of the numerical fields. At this coarse
resolution the maximum snapshot density departure was 9.94%, and the largest
RMS wall slip was 0.0604 m/s. Recheck these quantities under flow refinement,
along with the time step, the solid mesh near the clamp and the retained
modes. The calculation cannot establish a failure load, design allowable or
flutter threshold.
