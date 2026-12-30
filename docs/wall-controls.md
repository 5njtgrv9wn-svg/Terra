# Where the exterior wall returns mass

A sharp wall in ASTRA reflects fluid on each cut lattice link. The boundary update usually leaves a small change in fluid mass. The published exterior solver returns this mass to the rest populations of the cut fluid sites before collision. The correction carries no direct momentum. Its distribution can still affect pressure, shear and the next force on the wing.

These four controlled comparisons use [an earlier ASTRA revision](https://github.com/5njtgrv9wn-svg/ASTRA/tree/09c66935b66c90d2cd6b5998dddf1249ea9a1bde/les). The alternatives are experimental and confined to uniform exterior grids. The [sealed chamber](https://github.com/5njtgrv9wn-svg/ASTRA/blob/f8b988c4267ca068809ac7c7161e34af6d2885ac/les/CAVITY.md) has a separate volume balance.

| Rule | Operation | Status |
| --- | --- | --- |
| Baseline | Spread the imbalance uniformly over the cut sites before collision | Published |
| Band | Apply the same distribution immediately after collision, on acceptance | Control |
| Global | Apply after collision across the entire active fluid | Control |
| Local | First remove the discrepancy of each reflected link at its origin, allowing for wall displacement. Spread the remainder over cut sites before collision | Control |

## What changed

The [finite wing](rigid.md) has 16 cells per chord, the [section](section.md) has 32 and the [prescribed pitching wing](pitch.md) has 16. Loads use the same geometry, motion, time window and dimensionless normalization within each comparison. The controls use one worker. Some baseline trajectories used five. The rigid plots connect only the published algorithm at different resolutions.

| Rule | Finite wing mean lift | Mean drag | Section mean lift | Section RMS lift | Pitch power at $U^*=2$ | Pitch power at $U^*=6$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.14355 | 0.13894 | 0.49789 | 0.05942 | −0.0050014 | −0.0001019 |
| Band | 0.14355 | 0.13894 | 0.49789 | 0.05942 | −0.0050016 | −0.0001018 |
| Global | 0.08931 | 0.13051 | 0.49134 | 0.05988 | −0.0049568 | −0.0001580 |
| Local | 0.13705 | 0.15926 | 0.49946 | 0.04665 | −0.0044493 | −0.0000186 |

Changing when the cut sites receive the correction has little effect here. Changing where they receive it moves mean finite-wing lift by up to 38%. The local scheme reduces the section fluctuation and raises finite-wing drag. All four give negative aerodynamic power in the two coarse pitch cases. The magnitude at $U^*=6$ changes by a factor of 8.5 between the local and global schemes. None of these tests establish a general improvement over the published choice. Include spatial resolution and wall treatment in any estimate of damping uncertainty.

The [finite wing](studies/rigid.json), [section](studies/section.json) and [pitch](studies/wall-controls/pitch.json) archives retain pressure and force diagnostics or cycle fits. Each control is identified in the first two studies from the pair of recorded source digests for `surface.h` and `flow.cpp`. Historical binaries with these source changes do not share a curve with the base grid sequence.

## Repeat the comparisons

From Terra with the [ASTRA repository](../README.md#add-astra-for-physical-time-flow) available locally, create independent source directories. The generator extracts [the historical baseline](https://github.com/5njtgrv9wn-svg/ASTRA/commit/09c66935b66c90d2cd6b5998dddf1249ea9a1bde) and all three variants from the same revision. It checks the changed sources against the study digests and leaves the original checkout alone. A local Git clone containing that revision is required.

```sh
python -m tools.mass_controls --astra ../ASTRA-LES --out runs/variants
for mode in band global local
do
  dir="$PWD/runs/variants/mass-$mode/les"
  make -C "$dir"
  for id in link-section-32 sharp-rec-rad-fixed-re1000-16 pitch-sharp-u2-16 pitch-sharp-u6-16
  do
    PYTHONPATH="$dir" terra run "docs/studies/wall-controls/$id.json" --out "runs/m-$mode-$id"
  done
done
# Use the unmodified build from the same revision for the rigid plots.
base="$PWD/runs/variants/mass-base/les"
make -C "$base"
for id in link-section-32 sharp-rec-rad-fixed-re1000-16
do
  PYTHONPATH="$base" terra run "docs/studies/wall-controls/$id.json" --out "runs/base-$id"
done
python -m tools.rigid_audit --runs runs --out runs/wall-results
python -m tools.pitch_audit runs/m-*-pitch-sharp-u[26]-16 --out runs/wall-pitch.json
```

For the full comparison include the ordinary runs from the linked studies in the same results directory. Use a fresh output location and inspect costs with `terra estimate` before production runs.
