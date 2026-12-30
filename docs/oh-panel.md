# Two graphite/epoxy cantilevers measured by laser

The model predicted **20 of 21 scored frequencies too high**. The median absolute frequency difference was 3.15% for the quasi-isotropic panel and 4.05% for the ±75° panel. The same independently characterized material was used for both layups. No property, clamp length or added mass was fitted to the observed frequencies.

| Panel | Mode | Measured Hz | Terra Hz | Difference |
| --- | --- | ---: | ---: | ---: |
| Quasi-isotropic | First bending | 42.792 | 45.813 | +7.06% |
| Quasi-isotropic | First twist | 145.75 | 147.894 | +1.47% |
| ±75° | First bending | 58.920 | 61.377 | +4.17% |
| ±75° | First twist | 132.52 | 138.785 | +4.73% |

![Calculated frequency deviations and signed normal motion at the hammer sites](figures/oh-panel.png)

In both experiment and model, the ±75° layup raises the first bending frequency and lowers the first twist frequency. This dry, small-amplitude check of [Terra’s solid mechanics](solid.md) leaves flutter speed and large-amplitude behavior untested.

## Specimens and inputs

Kyoyul Oh tested two vertically clamped panels with a roving impact hammer and a stationary laser vibrometer. The comparison uses the experimental modal analysis columns of [Oh’s 1994 Virginia Tech dissertation, Table 4.2](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/0737cf61-1f03-4eac-b340-c8e59e600de8/content#page=68). The later shaker tests used a different fixture. Material values came from Anderson’s separate tests of uniaxial and cross-ply plates of the same material and cure. [Layups, dimensions and elastic data, pp. 55–56](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/0737cf61-1f03-4eac-b340-c8e59e600de8/content#page=66)

| Panel | Width × free length × thickness, mm | Outer face to midplane, degrees | Calculated free mass |
| --- | --- | --- | ---: |
| Quasi-isotropic | 174.498 × 292.100 × 3.5052 | 90, 30, −30, −30, 30, 90 | 278.77 g |
| ±75° | 174.2186 × 292.354 × 3.5306 | −75, 75, 75, −75, 75, −75 | 280.58 g |

Each six-angle sequence is mirrored to give 12 equal, perfectly bonded plies. Section 4.2.1 divides thickness by 12. We use the measured total, avoiding the rounded 0.012 inch ply estimate. Width is $x$, length is $y$ and thickness is $z$. Angles run from $+x$ toward $+y$. We interpret length as exposed span, restrain all translations over the root cross-section at $y=0$ and leave all other faces traction-free. The [hammer grid](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/0737cf61-1f03-4eac-b340-c8e59e600de8/content#page=47) extends to 11.213 inches above the clamp. Fixture compliance, gravity preload, damping and air inertia are omitted.

[Table 4.1](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/0737cf61-1f03-4eac-b340-c8e59e600de8/content#page=67) gives all nine elastic constants and density. The [study-local ply law](../tools/oh_panel.py) uses $1\,\mathrm{in}=0.0254\,\mathrm{m}$ and $1\,\mathrm{lbf}=0.45359237\times9.80665\,\mathrm{N}$. Density $1.460\times10^{-4}\,\mathrm{lbf\,s^2/in^4}$ converts to 1560.29 kg/m³. The implied panel masses conflict with the qualitative comparison to a 2.5 g accelerometer on p. 36. We use the tabulated units and have no independent scale measurement.

An independent check integrates the rotated in-plane ply stiffness times $z^2$ through the stack. All six quasi-isotropic bending coefficients printed on [p. 41](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/0737cf61-1f03-4eac-b340-c8e59e600de8/content#page=52) match to rounding with **zero thickness strain** and a multiplier of $10^3$ lbf·in. The scan prints $10^{-3}$ lbf·in, a factor of a million smaller. For example, the computed $D_{yy}$ is 282.80 N·m under that constraint and 274.77 N·m in plane stress. The 3-D solve uses the elastic law in Table 4.1 directly, with thickness strain free to develop.

## Which peaks can be compared?

We interpolate each surface mode on the test’s 5 × 7 grid. At the fixed laser point 5Z, the magnitude of normal motion divided by the largest sampled **vector** amplitude is 60.20% for the first quasi-isotropic bending mode, 79.20% for twist and only **0.019%** for the first in-plane mode at 1640.93 Hz. Even the strongest normal hammer projection for that in-plane mode is only 0.114%. Both the drive and the readout couple weakly to this mode. The ratios describe geometry alone. An actual detection threshold would need instrument noise and force data.

- Separate the predominantly in-plane mode by its share of kinetic energy in the normal direction, computed with consistent mass. A 50% split is unambiguous here. The in-plane mode has less than 0.001% and the compared transverse modes exceed 99%.
- Compare transverse peaks in increasing frequency order, retaining the missing quasi-isotropic row 10. The first modes have the expected bending and twisting symmetry in [Fig. 3.4](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/0737cf61-1f03-4eac-b340-c8e59e600de8/content#page=54) and [Fig. 4.2](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/0737cf61-1f03-4eac-b340-c8e59e600de8/content#page=72). The paper supplies contour plots without numerical shape vectors. Frequency ordering alone cannot establish higher-mode identity.
- [Oh, pp. 58–59](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/0737cf61-1f03-4eac-b340-c8e59e600de8/content#page=69) reports a shape interchange between the shell model and experiment for quasi-isotropic rows 11 and 12. We exclude both from the score. In table order Terra’s 1724.36 and 1817.34 Hz differ by +2.65% and +4.81%. Reversing the pairing gives −0.55% and +8.19%. Neither assignment is established.
- The laser test used 0.5 Hz resolution and averaged 20 responses per site. Two extraction methods differed by about 4.2% for quasi-isotropic first bending. This measures processing sensitivity. [Test details](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/0737cf61-1f03-4eac-b340-c8e59e600de8/content#page=47) and [estimator comparison](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/0737cf61-1f03-4eac-b340-c8e59e600de8/content#page=51)

## Numerical checks and sensitivities

The [solver](../tools/oh_panel.py) uses enhanced Hex8 solids and consistent mass. Reflection about the midplane separates flexure and twist ($u_x=u_y=0$ there) from in-plane motion ($u_z=0$ there). A banded Cholesky solve keeps the two half-thickness eigenproblems small. On 5 × 8 planform cells the first 14 combined frequencies agree with an independent full 12-ply `Solid.modes` solve to $6\times10^{-9}$ relative or better.

The 5 × 8, 9 × 15, 12 × 20 and 15 × 25 grids use one brick through each ply. We track numerical shapes by maximizing total squared cosine similarity over all 35 three-component samples, one-to-one across grids. The first quasi-isotropic in-plane mode moves from ninth to tenth. Comparing by raw index would mix it with an out-of-plane mode. On the two finest grids the minimum sample similarity across both panels’ first 12 modes exceeds 0.996. Numerical free-DOF eigenpair residuals relative to the inertia term remain below $5\times10^{-7}$.

The 12 × 20 grid differs from the finest by at most 0.71% in the first six frequencies and about 0.05% for first bending. The ±75° twelfth frequency still changes by 3.21%, nearly its 3.44% experimental discrepancy. Further refinement would matter for that peak.

| Diagnostic at 9 × 15, change relative to baseline | Quasi bend | Quasi twist | ±75° bend | ±75° twist |
| --- | ---: | ---: | ---: | ---: |
| 1% more exposed length | −1.98% | −1.18% | −1.98% | −1.25% |
| 1% more thickness | +1.00% | +0.98% | +1.00% | +0.98% |
| Every angle increased by 1° | +0.03% | +0.14% | −0.11% | −0.01% |
| Two bricks per ply | <0.01% | −0.04% | <0.01% | −0.01% |

Each perturbation acts alone. The sizes are illustrative. The residual bias in first bending is appreciably larger than the last grid change. The available measurements cannot isolate its cause.

## Reproduction

From the repository root with the package installed, run the comparison on one numerical thread. The plot uses the optional `plots` extra.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -m tools.oh_panel --out runs/oh-panel.json
python -m tools.oh_panel_plot runs/oh-panel.json --out runs/oh-panel.png
python -m pytest -q tests/test_oh_panel.py
```

The [archived results](studies/oh-panel.json) include the source PDF digest, original and SI inputs, numerical mode tracking, sensitivity checks, signed differences and computed normal samples. The study needs neither ASTRA nor a data download. The [dissertation](https://hdl.handle.net/10919/39144) remains with Virginia Tech. The plotted fields come from the calculated modes.
