# Terra verification

**11 of 11 numerical checks met their limits.**

These checks apply to the specified meshes and time steps. They do not establish a physical flutter boundary or a structural strength limit.

## Numerical checks

The ring comparison uses 2 radial by 24 circumferential elements and 48 steps per period unless indicated. A normalized coupling residual of one is the acceptance limit.

| Quantity | Value | Criterion | Result |
| --- | ---: | ---: | --- |
| Cylinder, largest successive radial displacement error ratio | 0.271387 | < 1 | Met |
| Cylinder, fine relative L2 error in radial displacement | 0.000533843 | < 0.01 | Met |
| Cylinder, largest successive hoop stress error ratio | 0.351595 | < 1 | Met |
| Cylinder, fine relative L2 error in hoop stress | 0.000247395 | < 0.01 | Met |
| Ring, modal assurance | 1 | > 0.99 | Met |
| Ring, relative spatial error | 0.00561202 | < 0.02 | Met |
| Ring, relative displacement error against monolithic update | 1.72498e-13 | < 1e-06 | Met |
| Ring, relative energy drift | 3.13305e-13 | < 1e-06 | Met |
| Ring, worst normalized coupling residual across all meshes and clocks | 0.983704 | ≤ 1 | Met |
| One fluid, worst normalized coupling residual | 0.999866 | ≤ 1 | Met |
| Two fluids, worst normalized coupling residual | 0.999642 | ≤ 1 | Met |

## Comparisons without pass criteria

Signed difference is the computed value divided by the reference, minus one. The flutter rows use the linear Theodorsen model. The cantilever, duct and optional AGARD rows use their finest grids.

| Quantity | Computed | Reference | Unit | Difference | Compared with |
| --- | ---: | ---: | --- | ---: | --- |
| Ring, natural frequency | 46561.2 | 46301.4 | Hz | +0.561% | Continuum annulus |
| Cantilever, mean tip | -0.000778281 | -0.000782609 | m | -0.553% | Euler–Bernoulli |
| Cantilever, first frequency | 91.0412 | 90.7362 | Hz | +0.336% | Euler–Bernoulli |
| Wing II, neutral speed | 35.0554 | 34.8691 | m/s | +0.534% | Experiment |
| Wing II, frequency | 82.1518 | 77.2 | rad/s | +6.414% | Experiment |
| Goland, neutral speed | 136.95 | 137.4 | m/s | -0.327% | Published strip model |
| Goland, frequency | 70.0183 | 69.351 | rad/s | +0.962% | Published strip model |
| Duct, pressure convergence order | 1.99954 | 2 | – | -0.023% | Second-order scheme |
| AGARD 445.6, dry mass | 1.72121 | 1.86 | kg | -7.462% | Experiment |
| AGARD 445.6, dry mode 1 | 9.48848 | 9.6 | Hz | -1.162% | Experiment |
| AGARD 445.6, dry mode 2 | 39.8211 | 38.1 | Hz | +4.517% | Experiment |
| AGARD 445.6, dry mode 3 | 49.4032 | 50.7 | Hz | -2.558% | Experiment |
| AGARD 445.6, dry mode 4 | 96.0084 | 98.5 | Hz | -2.530% | Experiment |

## Harmonic shear errors

Relative errors against the analytical solution are distinct from the change between the final two cycles. A small cycle change alone cannot establish spatial accuracy.

| Fluid | Planes per depth | Wall motion | Velocity | Traction | Cycle change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single | 16 | 30.471% | 37.886% | 42.334% | 1.6e-06 |
| Single | 32 | 14.828% | 19.647% | 20.603% | 3.84e-07 |
| Single | 64 | 7.238% | 9.842% | 10.055% | 1.75e-07 |
| Inside | 8 | 18.262% | 43.309% | 48.605% | 7.6e-05 |
| Inside | 12 | 11.902% | 29.389% | 31.592% | 9.31e-05 |
| Inside | 16 | 8.829% | 22.234% | 23.379% | 0.000102 |
| Outside | 8 | 15.930% | 12.068% | 26.929% | 0.000114 |
| Outside | 12 | 10.525% | 8.380% | 17.491% | 0.000136 |
| Outside | 16 | 7.870% | 6.411% | 12.941% | 0.000148 |
