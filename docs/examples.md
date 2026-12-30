# Choose an example

Start with the quantity you need. The [run guide](../README.md#run-the-solid-and-two-fluid-examples) covers installation. The [results](validation.md) explain which physical comparisons passed and where the predictions remain sensitive to the model or discretization.

| Question | Starting point | Output |
| --- | --- | --- |
| Where does a force go? | [Loaded cantilever](../cases/cantilever.json) | Displacements, strains, stresses, strain energy, reactions and modes |
| How far does a flexible beam bend? | [Finite-rotation example](../cases/bending.json) | Incremental static solution and true stress on the deformed body |
| What changes when both sides are wet? | [Pressurized sleeve](../cases/tube.json) | A 3-D sleeve between two independent axial acoustic ducts |
| How do an internal pulse and external flow interact? | [Liquid-filled pipe](../cases/crossflow.json) | ASTRA gas crossflow, clamped elastic wall and an acoustic liquid column with transverse inertia |
| How does liquid pressure vary across a pipe? | [3-D bore and exterior gas](bore.md) | Liquid velocity, pressure cuts, pipe stress, external loads and two independent work balances |
| Does a disturbance cross from one fluid into the other? | [Two viscous layers](../cases/sandwich.json) | Two 3-D ASTRA states, an elastic layer and a harmonic reference |
| Can the steady wake bend an attached beam? | [Turek–Hron FSI1](flag.md) | Immersed channel flow, equilibrium tip displacement, drag and lift |
| Can a steady inlet sustain a large oscillation? | [Unsteady FSI2](flag-dynamic.md) | A bending beam behind a cylinder, compared with published displacements, loads and frequencies |
| Where could material be removed or added? | [Bracket](../cases/bracket.json) or [wet sleeve](../cases/sleeve-design.json) | Density history, binary mesh, load check and reanalysis |
| Can I optimize my own structure? | [Custom Hex8 design](custom-design.md) | Multiple load cases, support and attachment protection, and optional regions to keep |
| Can viscous flow develop inside a moving wing? | [Three ASTRA grids](../cases/wing-enclosed-impulse.json) | [Independent velocities, wall work and mass balance](enclosed.md) |
| How does changing the outside shape affect the loads? | [Wing with two chambers](../cases/wing-shape-flight.json) and [limits](../cases/wing-shape.json) | [Move the skin at constant dry mass](reshape.md) |
| Can several fluids load one wing? | [Pressurized wing](../cases/wing-pockets.json) and [redesign](../cases/wing-pockets-design.json) | [Exterior LES and two sealed chambers](pockets.md) |
| How does a finite wing respond to a gust? | [Flexible wing](../cases/wing.json) | Physical-time ASTRA LES, tip motion, twist, fluid loads and flow sections |
| How much do finite rotations matter? | [Finite wing](../cases/wing-finite.json) | Green strain, current Cauchy stress, nonlinear forces and a repeat of the clamped gust |
| Which plies carry the load? | [Composite wing](../cases/wing-composite.json) and [layer reports](ply.md) | Stress and strain by material direction, mass and energy by layer |
| Can a redesign reduce vibration at one frequency? | [Harmonic response design](vibration-design.md) | Complex load amplitudes, stiffness and inertia sensitivities, and a fresh coupled test of each cut |
| What structure does the flow grid resolve? | [Wake probes](wake.md) | Spanwise spectra from the committed 3-D velocity field |
| How do wing tips and the wake change the flutter calculation? | [Goland finite wing](vortex.md) | A linear unsteady vortex lattice, neutral roots and time histories of free vibration |
| How do I test a lighter wing on the same springs? | [Recovered designs and release](design-stability.md) | Rebuild both cuts from their original cell IDs and release the load on one wing |
| Which cantilever speeds sustain vibration? | [Free bending and twist](beam-wing.md) and [cantilever speed sweep](beam-sweep.md) | Joint motion, clamp reactions, energy, shape agreement and adjacent sign changes |
| Is motion growing after excitation stops? | [Spring support](../cases/wing-springs.json) and [speed sweep](sweep.md) | Pitch, plunge and elastic response after a finite gust, with separate linear screening |
| When does the air drive a pitch oscillation? | [NACA 0015 pitch study](pitch.md) | Exact rigid rotation, aerodynamic work over full cycles and free response of the hinge |
| How does an elastic hydrofoil ring down in water? | [Submerged cantilever](hydrofoil.md) | Dry and wet frequencies, free motion, gravity sensitivity and a rigid-flow control |
| Can the code reproduce a wind tunnel test? | [Pitch and plunge experiments](sodja.md) | Observed and calculated motion, spring stiffness, damping, phase and discrepancies |
| What sets the largest stress in a moving wing? | [Stress envelopes and modal checks](replay.md) | Peak value, time, location, load path and sensitivity to the retained structural basis |
| What happens when the inflow is steady? | [Wing at high incidence](steady-inlet.md) | Coupled lift, displacement and wake frequencies compared with a rigid control |
| Does an unforced square sheet flap? | [Flexible flag](square-flag.md) | Bending, strain, free-edge motion and resolution checks |
| How does spanwise flexibility affect propulsion? | [Plunging foil](plunge.md) | Relative tip motion, phase and force compared with a rigid specimen |

See the [input and output reference](cases.md), [offline viewer](viewer.md) and [archived calculations](archive.md).
