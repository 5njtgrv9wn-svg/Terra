# Compare free vibration across flow speeds

Use `terra sweep` on two or more completed `beam-wing` runs. It measures the response after a finite inlet gust ends. It runs without ASTRA once the release folders are available. It accepts a custom equivalent beam, linear kinematics, endpoint or impulse loads, positive structural damping or none, a uniform grid or a fixed fine box. To inspect a single release, a continuing excitation or a rotating beam, use `terra response`.

## Example

In a checkout, generate the two [measured-setting releases](beam-wing.md#matched-speeds-and-walls). The commands below use the same settings as the [recorded comparison](beam-growth.md). Run in a fresh directory. Each full history advances over 33,000 physical time steps.

```sh
python -m tools.beam_study --generate runs/pair-inputs --levels 16 \
    --walls sharp --speeds 91 92 --control small
for u in 91 92
do
    name=cantilever-sharp-$u-16-small
    terra estimate "runs/pair-inputs/$name.json"
    terra run "runs/pair-inputs/pilot-$name.json" --out "runs/pilot-$name"
done
```

Inspect the timing, memory and convergence of both pilot runs before proceeding.

```sh
for u in 91 92
do
    name=cantilever-sharp-$u-16-small
    terra run "runs/pair-inputs/$name.json" --out "runs/$name"
done
terra sweep runs/cantilever-sharp-91-16-small runs/cantilever-sharp-92-16-small \
    --starts 0.35 0.55 0.75 --out runs/beam-sweep.json
```

For a different model, pass your own folders. The speed order on the command line is immaterial. Supply three increasing start times in seconds or a single `--after` value. For `--after`, the three windows start at 0%, 25% and 50% of the remaining interval. The default first start is 0.3 s. Each window ends at the end of its run. Start at least two chord transits after the later of the inlet ramp and gust. A developed wake can still drive the structure. The upstream signal is included in each window.

## Read the result

| Field | Use |
| --- | --- |
| `rows[].direction` | Combined direction across all three time windows. Possible values are `decay`, `growth` and `uncertain`. |
| `rows[].checks` | Per-window amplitude rates in s⁻¹ for twist, tip height, crests, joint motion and loads, and net mechanical energy. |
| `rows[].issues` and `rows[].twist.issues` | Reasons for withholding a direction. Inspect both when an estimate is uncertain. |
| `rows[].windows` | Single-tone estimates, mode fits, energy and native-time work by generalized coordinate. |
| `adjacent[].mass_mac` | Three dry-mass-weighted shape correlations between adjacent releases, one per window. |
| `brackets` | Qualified changes of direction. Each contains the speed interval and three secants based on the twist fits. |

At 25.240 and 25.518 m/s, the original sharp-wall histories give final-window twist rates of −0.100 and +0.036 s⁻¹. The three shape correlations all exceed 0.9998. The lower-speed release fails the first tip-motion fit, and the higher-speed release passes the growth screen. **The bracket list is empty.** The same check on the eight recorded speeds reproduces the [common direction screen](beam-growth.md). Each reported rate is conditional on the grid, amplitude and duration.

[After extending both histories to 4.5 s](beam-duration.md), the late-window check gives a bracket between 25.240 and 25.518 m/s on the 16-cell grid. The original short-time checks stand. The middle part of the higher-speed run also illustrates why endpoint energy can decrease while the amplitude grows.

## How the test works

Terra requires one speed per folder and an uninterrupted history starting from rest. The [reader](../terra/beam_history.py) checks the step sequence, structural and flow clocks, dry operators, wet load projection, generalized equilibrium, section forces and Newmark energy balance. It reconstructs the work of each step. It includes the displaced-fluid inertia correction for diffuse walls. The gust, beam, wall model, discretization and builds must match. Choose step counts so that the ramp and full physical duration agree within one time step. Snapshots and checkpoint frequency can differ.

The [growth screen](../terra/beam_sweep.py) uses the same joint-motion criteria as the [research comparison](beam-growth.md#one-rule-for-all-speeds). For structural damping it subtracts the dissipated energy $D$ from the corrected exterior work $W$ before comparing the rate $(W-D)/(2\int E_\mathrm{dry}\,dt)$ with amplitude growth. A flow can supply positive work during decay. The energy test also requires the observed change in dry energy to have the same sign. The reported gross and dissipated work remain separate.

In each window Terra fits the generalized displacement to the damped sinusoid inferred from twist, plus a linear trend. The complex coefficients form a mode shape. The dry mass projection is independent of scale and phase. An adjacent pair must have opposite qualified directions, shape correlations of at least 0.90 and fitted frequencies within a factor of 1.10 in every window. An uncertain station breaks the chain. A secant only suggests a speed for a new experiment. The [separate multi-mode check](beam-tracking.md) varies the number of fitted poles and tests for competing shapes.

A sign change on one grid is insufficient to predict a physical flutter speed. Check time and spatial resolution, grid placement, inlet signal at the wing, pulse amplitude, structural damping and comparison with independent data.
