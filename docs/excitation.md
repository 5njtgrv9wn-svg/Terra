# Release a wing after a short load at the support

Does the same mode grow when the inlet remains steady? The [torque case](../cases/wing-torque.json) excites the spring support directly. Unlike a change in the freestream, a load at the root can inject mechanical energy without sending an imposed gust through the flow domain. The fluid starts from rest and ramps up as usual. The moving wing still generates its own unsteady flow.

```sh
terra estimate cases/wing-torque.json
terra run cases/wing-torque.json --out runs/wing-torque
terra response runs/wing-torque --after 0.30
terra view runs/wing-torque --out runs/release.html
```

## Specify the actuator

Add a `root_pulse` object to a [wing with support springs](wing.md). For a purely mechanical test, set `gust_amplitude_m_s`, `gust_frequency_Hz` and `gust_cycles` to zero. The following example applies a pitch moment, starting at 125 ms and ending at 150 ms.

```json
{
  "start_s": 0.125,
  "duration_s": 0.025,
  "down_N": 0.0,
  "nose_up_Nm": 0.00008
}
```

The time is measured from physical step zero, including any inlet ramp. Set either signed load or both. Missing components default to zero. Choose a duration of at least four time steps and repeat at a smaller step to check the resolved motion. The actuator force at time $t$ is scaled by

$$
s(t)=\sin^2\left(\pi(t-t_0)/T\right)
$$

during the interval and is zero at all other times. Its continuous impulse is the specified peak load times $T/2$. This torque pulse has an angular impulse of 1 µN m s. No displacement, angle or velocity is prescribed. The two spring coordinates and all retained elastic coordinates respond to the combined load inside the same coupling iteration.

## Where the loads act

The code distributes global vertical nodal loads $f_i$ across the complete root plane. At the peak it solves for the minimum Euclidean norm subject to

$$
-\sum_i f_i=F_\text{down},\qquad
-\sum_i (x_i-x_\mathrm{ea}) f_i=M_\text{nose up}.
$$

Here $x_\mathrm{ea}$ is the dimensional elastic-axis position. The first rigid coordinate is downward displacement divided by semichord $b$. Its generalized force is $b F_\text{down}$. The elastic modes vanish at the clamp. With a linearized support the second generalized force is the specified moment. With exact support rotations, each force keeps its direction in the laboratory. Its current lever arm changes, and the actual moment can differ from the reference value. The history reports that change.

## Distinguish external and aerodynamic energy

| Quantity | Meaning |
| --- | --- |
| `pulse_fraction`, `pulse_down_N`, `pulse_nose_up_Nm` | Command fraction and applied force and moment, with current lever arms |
| `pulse_work_J` | Actuator work, using the average of endpoint forces and the displacement increment |
| `outer_work_J` | Work by the air on the structure using the same quadrature |
| `work_J` | Total external work for the structural energy balance |
| `plunge_work_J`, `pitch_work_J`, `elastic_work_J` | Work by the fluid through each family of generalized coordinates |
| `work_quadrature_gap_J` | Additional difference between nodal and generalized work for a rotating support |
| `force`, `force_pulse` in `fields.npz` | Combined force and applied pulse. Subtract the pulse to recover the fluid load. |

The lift, drag and moment coefficients exclude the actuator. For the linear support, the first three work columns in the energy balance satisfy $W_{\text{pulse}}+W_{\text{outer}}=W_{\text{total}}$ up to roundoff. The same relation holds for rotating supports when both contributions use nodal work. To get aerodynamic work from generalized forces on a rotating support, include the quadrature gap. A checkpoint stores the combined load, motion and fluid state. The solver reconstructs the previous actuator load on the accepted clock, including when a run stops midway through the pulse.

`terra response` marks a window that includes a mechanical pulse or its unloading increment. It estimates free vibration only after the excitation ends. `terra sweep` also requires at least two chord transit times from the last prescribed excitation and compares matching supports and pulse definitions. Use a fresh output path when comparing the same wing with different triggers. Do not average decay rates across triggers.

## Compare two speeds

```sh
python -m tools.wing_matrix --out runs/pulse-inputs --levels 16 --speeds 6 7 --threads 1
for speed in 6 7
do
    id=rec-rad-spring-$speed-torque-16
    terra run "runs/pulse-inputs/$id.json" --out "runs/$id"
done
terra sweep runs/rec-rad-spring-6-torque-16 runs/rec-rad-spring-7-torque-16 --after 0.30
```

The generator also provides `-heave-` variants with 4 mN downward force, and `-no-gust-` baselines with neither a mechanical pulse nor a gust. Compare those with the [aerodynamic pulse](sweep.md). Short records, wake forcing and under-resolved flow can all bias growth estimates. The [tests](../tests/test_excitation.py) independently recover work from nodal histories, verify a virtual support motion and compare continuous and restarted solutions on both wall treatments.

## Measured response to torque, vertical force and a gust

Here the [matched diffuse-wall runs](studies/free-wing.json) use a 25 ms support pulse starting at 125 ms, or the separate two-cycle inlet pulse in [the speed sweep](sweep.md). Fit the same 0.30–1.00 s window. Rates are in s⁻¹. The energy columns give the half-log rate of quarter-window averages of total structural energy.

| Sites per chord | Speed (m/s) | Gust pitch | Torque pitch | Torque energy | Vertical force pitch | Vertical force energy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 6 | −0.043 | −0.043 | −0.022 | −0.103 | −0.132 |
| 16 | 7 | +0.538 | +0.535 | +0.222 | | |
| 16 | 9 | +1.982 | +1.989 | +1.099 | | |
| 24 | 5 | −0.418 | −0.421 | −0.267 | | |
| 24 | 6 | +0.340 | +0.343 | +0.248 | +0.291 | −0.185 |
| 24 | 9 | +5.596 | +4.056 | +3.607 | | |

The 24-site torque pulse at 6 m/s supplies 0.05259 µJ. All actuator work ends well before the analysis interval. The pitch fit after the torque pulse is close to the gust result at that speed. A downward force excites a different mix of coordinates. In the 24-site run its fitted pitch oscillation grows while total mechanical energy falls. A single-coordinate fit is insufficient to decide the stability of the whole system.

At 9 m/s on that same grid the peak pitch after the torque pulse is 2.01° and after the gust it is 10.69°. Their rates differ appreciably. See the [support rotation comparison](rotating.md) before interpreting large excursions.
