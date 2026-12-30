# How the composite cuts change dry vibration

The [97% dry mass design](mass-budget.md) saves 3.0046% of the original mass. Its first natural frequency **falls 11.75%**, from 315.18 to 278.13 Hz. The 68% volume design differs by just two honeycomb cells and gives nearly the same frequencies. At a common 37.5 Hz drive, the mass cut increases the tip response by **26.04%**. The ranking reverses between the two first-mode frequencies.

![Protected-shell mode comparisons and the direct tip amplitudes for three common rates](figures/mass-modes.png)

## Identical forces on three physical meshes

The [uncut simulation](measured-plies.md) supplied three nodal force vectors at accepted steps 7600, 7800 and 8000. These are the same end-equilibrium samples used for the [static comparison](studies/mass-budget.json). For each vector $F_j$ separately, the dry structure receives a prescribed force $F_j\sin(\omega t)$. This intentionally oscillates the entire spatial load pattern. The three snapshots cannot identify a gust harmonic, and 37.5 Hz is simply the original gust rate. The other two frequencies test sensitivity near a natural frequency. We added the common 278.135 Hz drive after observing the mass cut's fundamental.

The measured quantity is global vertical motion averaged through the thickness at the quarter-chord tip. The table gives $\sqrt{\sum_j |p^T U_j|^2/3}$, the RMS across three **peak amplitudes**, in µm. Each row uses the same rate and force patterns on all specimens. The [record](studies/mass-modes.json) also gives the individual amplitudes, signed phases and input work per cycle.

| Common drive | Uncut | 97% mass | 68% volume |
| --- | ---: | ---: | ---: |
| 37.5 Hz | 0.3941 | 0.4968 | 0.4969 |
| 278.135 Hz | 1.5999 | 21.6858 | 21.6933 |
| 315.176759 Hz | 17.1422 | 1.4542 | 1.4559 |

Near 315 Hz both cuts respond less because their first mode has moved away from the drive. Near 278 Hz the same cuts respond much more. This is forced detuning. Inferring coupled vibration, aerodynamic damping or flutter would require fresh flow and motion histories on each cut. The linear dry calculation also leaves out contact, buckling and strength limits.

Each design has a clamped root, the original orthotropic tensors and axes, enhanced-strain Hex8 stiffness $K$ and consistent dry mass $M$. The uncut, mass and volume models have 5,460, 5,013 and 5,001 free translations. Original node IDs transfer loads and the [archive audit](../tools/mass_budget.py) checks that no force disappears. A separate static band solve reproduces all nine compliances within $10^{-8}$ relative error.

The direct response uses a complex band LU over all free coordinates,

$$
[(1+i\omega\beta)K-\omega^2 M]U_j = F_j,
\qquad u_j(t)=\operatorname{Im}(U_j e^{i\omega t}).
$$

Following the wing's damping convention, $\beta=0.01/(\pi f_1)$ s gives each dry first mode 1% damping. The uncut and mass-cut values are 10.0994 and 11.4445 µs. Holding the uncut $\beta$ fixed instead raises the mass cut's 278.135 Hz result to 24.5734 µm while the 315.176759 Hz result changes to 1.4551 µm. Near resonance the assumed damping matters. The largest relative force residual across all direct solves was $3.47\times10^{-9}$. For each force the solver checks $-\pi\,\operatorname{Im}(F_j^H U_j)=\pi\omega\beta\,U_j^H K U_j$ to $10^{-6}$ relative tolerance.

## Tracking shapes through a change in frequency rank

The first 36 dry modes solve $K\phi_i=\omega_i^2 M\phi_i$ by shift-invert iteration with a real band Cholesky factor. To compare two shapes, expand both to the original node order and form a common consistent mass matrix $S$ from the 720 protected cells (39.2821 g). The modal assurance criterion (MAC) is $|a^T S b|^2/[(a^T S a)(b^T S b)]$. It ignores overall sign and scale. A one-to-one assignment maximizes the sum of MACs for the first ten uncut shapes among each cut's first 36 modes.

| Uncut rank | Hz | Mass rank | Hz | MAC | Volume rank | Hz | MAC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 315.177 | 1 | 278.135 | 0.9935 | 1 | 278.163 | 0.9935 |
| 2 | 647.250 | 2 | 614.677 | 0.9959 | 2 | 614.487 | 0.9959 |
| 3 | 1103.332 | 3 | 856.613 | 0.9773 | 3 | 856.411 | 0.9772 |
| 4 | 1674.179 | 6 | 1709.101 | 0.9999 | 6 | 1709.423 | 0.9999 |
| 5 | 1894.451 | 5 | 1639.423 | 0.7977 | 5 | 1638.742 | 0.7852 |
| 6 | 2198.221 | 4 | 1612.692 | 0.7478 | 4 | 1610.998 | 0.7358 |

The fourth uncut shape and both sixth cut shapes each have about **98.9% chordwise kinetic energy**. Comparing fourth frequencies alone would miss that this shape rises in frequency. Conversely, the mass cut's fourth mode has over 99% normal kinetic energy. The directional shares use each shape's full dry mass and the local chord, span and section-normal axes. The first ten cut-to-cut pairs keep their ranks, with MAC above 0.9987.

Shell motion can miss differences deep in the core. The assignment is especially uncertain for the tenth uncut mode, with a mass-cut match of 0.279 and an alternative of 0.265. The assignment provides a candidate for each row, even if several shapes mix. Only strong matches support individual mode tracking.

The largest dry eigenpair residual $\|K\phi-\omega^2 M\phi\|/\|\omega^2 M\phi\|$ was $1.33\times10^{-9}$. The archived coupled basis uses a separate 41.5260 g effective inertia after subtracting displaced fluid element by element, compared with 41.6242 g dry. Its 315.549 Hz first frequency differs from the dry 315.177 Hz. Its ten stored modes satisfy the corrected eigenproblem to $1.34\times10^{-9}$ relative residual. The dry transfer calculations use the physical solid mass throughout.

## How many modes reproduce the motion?

For the mass cut at 37.5 Hz, compare complex solutions across all three loads with the direct reference. Tip error is the relative Euclidean norm of the three complex tip differences. Field error uses the corresponding dry mass norm over all free displacements. The final column is the fraction of summed static compliance recovered by the retained modes.

| Modes | Tip error | Field error | Static compliance captured |
| ---: | ---: | ---: | ---: |
| 1 | 17.912% | 30.793% | 50.38% |
| 4 | 1.052% | 7.630% | 76.15% |
| 10 | 0.469% | 0.880% | 93.65% |
| 20 | 0.111% | 0.661% | 94.21% |
| 36 | 0.060% | 0.225% | 95.53% |

For these three rates and specimens the ten-mode tip and field errors stay below 0.5% and 1%, respectively. This does not bound local stress error. Cancellation can make tip error nonmonotonic. For example the uncut 37.5 Hz tip error rises from 0.081% to 0.127% between ten and twenty modes.

An additional offline check approximates the omitted response by its damped static flexibility. For mass-normalized retained modes $\Phi$ and eigenvalues $\Lambda$, it adds $(K^{-1}F-\Phi\Lambda^{-1}\Phi^TF)/(1+i\omega\beta)$ to each reduced response. This neglects inertia only in the omitted modes. On the mass cut the ten-mode relative tip error at 37.5 Hz falls to $3.94\times10^{-7}$. The correction requires a static solve for each force. The comparison addresses modal truncation on these fixed meshes. Spatial convergence, homogenized-core accuracy, damping uncertainty and changing aerodynamic loads remain separate questions.

## Reproduce

Use the original wing run and the two [saved cuts](mass-budget.md#independent-checks-and-comparison). The first command below needs no flow solver. The second uses the optional plotting dependencies. Both write new files.

```sh
python -m tools.mass_modes runs/rec-rad-composite-16 runs/mass-study --out runs/mass-modes.json
python -m tools.mass_modes_plot runs/mass-modes.json --out runs/mass-modes.png
python -m pytest -q tests/test_mass_modes.py
```

The [verification script](../tools/mass_modes.py) checks source, masks, axes, root constraints and dry masses. The [tests](../tests/test_mass_modes.py) compare four longitudinal eigenvalues and complex tip response with the analytic discrete recurrence for an orthotropic bar in two material orientations. They also check an independent dense solution, mode permutation, the common mass metric and the archived values. Two local executions reproduced the JSON and figure byte for byte. Floating-point details can vary across platforms.
