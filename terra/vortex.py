"""Linear unsteady vortex lattice and work-conjugate finite-wing dynamics.

Right handed axes, freestream along +x, semispan along +y, z up.
The undeformed wing lies in the xy plane. Chordwise-major panel ordering.
The lattice is a separate attached-flow model, independent of ASTRA LES.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import linalg, optimize

from .flutter import cantilever_shapes, goland


def ring(x, y, dx, dy):
    """Positive downwash from a unit clockwise rectangular vortex.

    A spanwise filament points toward +y at x=0. x,y are control-point
    offsets from its lower endpoint. No collocation point lies on a line
    extending a filament because both grids are staggered by half a panel.
    """

    def edge(a, b, db):
        return (b / np.hypot(a, b) - (b - db) / np.hypot(a, b - db)) / a

    return (edge(x, y, dy) - edge(x - dx, y, dy) + edge(y, x, dx) - edge(y - dy, x, dx)) / (
        4 * np.pi
    )


class Planform:
    """Finite rectangular wing with a convected, planar wake."""

    def __init__(self, chord, span, m, n, wake_chords, mirror):
        if (
            not all(type(k) is int and k > 0 for k in [m, n, wake_chords])
            or not 0 < chord < np.inf
            or not 0 < span < np.inf
            or type(mirror) is not bool
        ):
            raise ValueError("positive panel counts, chord, span and wake length required")
        self.m, self.n, self.steps, self.mirror = m, n, m * wake_chords, mirror
        self.chord, self.span = chord, span
        self.dx, self.dy = dx, dy = chord / m, span / n
        self.x = (np.arange(m) + 0.75) * dx
        self.y = (np.arange(n) + 0.5) * dy
        # One table of unique offsets, including the symmetric continuation
        # across y=0 when requested. Free tips at both ends otherwise.
        x = (np.arange(1 - m - self.steps, m)[:, None] + 0.5) * dx
        y = (np.arange(1 - n, 2 * n)[None, :] + 0.5) * dy
        self._table = ring(x, y, dx, dy)
        self._xindex = m + self.steps - 1 + np.repeat(np.arange(m), n)[:, None]
        yi = np.tile(np.arange(n), m)[:, None]
        self._yindex = n - 1 + yi

    def influence(self, start, stop):
        """Columns of the full influence matrix for a range of chord rows."""
        if not 0 <= start < stop <= self.m + self.steps:
            raise ValueError("invalid range of vortex rows")
        n = self.n
        x = self._xindex - np.repeat(np.arange(start, stop), n)
        j = np.tile(np.arange(n), stop - start)
        out = self._table[x, self._yindex - j]
        if self.mirror:
            out += self._table[x, self._yindex + j + 1]
        return out


@dataclass(frozen=True)
class Pole:
    speed_m_s: float
    omega_rad_s: float
    growth_per_s: float
    reduced_frequency: float
    residual: float


class FiniteWing:
    """Eliminate bound circulation once, retaining the full shed history.

    V at the collocation points maps qdot to local downward velocity. P maps
    q to nose-up angle. Bound force acts at each quarter-panel filament and
    the unsteady pressure term at its ring center. Their transpose maps
    are conjugate to the same downward displacement fields.
    """

    def __init__(self, grid, modes, H, P, tip_h, tip_p):
        self.grid = grid
        m, n = grid.m, grid.n
        dx, dy = grid.dx, grid.dy
        self.M, self.C, self.K = modes.dry_M, modes.C, modes.K
        self.r = r = len(self.M)
        self.b = b = modes.b
        self.rho = rho = modes.rho
        h, p, ht, pt = map(lambda a: np.asarray(a, dtype=float), (H, P, tip_h, tip_p))
        if (
            h.shape != (n, r)
            or p.shape != (n, r)
            or ht.shape != (r,)
            or pt.shape != (r,)
            or not np.isclose(2 * b, grid.chord)
            or not all(np.isfinite(x).all() for x in [h, p, ht, pt])
        ):
            raise ValueError("expected finite bending and pitch at each span station")
        self.axis = b * (1 + modes.a)
        self.tip_h, self.tip_p = b * ht, pt
        self.P = np.tile(p, (m, 1))
        arm = np.repeat(grid.x - self.axis, n)[:, None]
        self.V = b * np.tile(h, (m, 1)) + arm * self.P
        self.front = self.V - 0.5 * dx * self.P
        # Pressure from a circulation difference. For each column, subtract
        # the virtual motion at the downstream filament, except at the TE.
        self.R = rho * dy * self.front.T.copy()
        self.R[:, :-n] -= rho * dy * self.front[n:].T
        self.T = rho * dx * dy * self.V.T
        added = np.full((1, m * n), rho * dx * dy)
        aero = np.vstack((self.R, self.T, added, np.eye(n, m * n, k=(m - 1) * n)))
        A = grid.influence(0, m)
        self._lu = linalg.lu_factor(A)
        # output = [R Gamma, T Gamma, fluid impulse, trailing-edge Gamma]. Solve transposed
        # systems so the number of right hand sides depends only on r and n.
        E = linalg.lu_solve(self._lu, aero.T, trans=1).T.copy()
        self.vel = E @ self.V
        self.angle = E @ self.P
        self.gust = E.sum(axis=1)
        self.R0 = slice(0, r)
        self.T0 = slice(r, 2 * r)
        self.impulse = 2 * r
        self.te = slice(2 * r + 1, None)
        self.wake = np.empty((2 * r + 1 + n, grid.steps * n))
        for j in range(0, grid.steps, m):
            k = min(j + m, grid.steps)
            self.wake[:, j * n : k * n] = E @ grid.influence(m + j, m + k)
        self._W = self.wake.reshape(2 * r + 1 + n, grid.steps, n)
        self._lag = np.arange(1, grid.steps + 1)
        self.scale = 1 / np.sqrt(np.diag(self.K))

    @classmethod
    def goland(cls, m=6, n=18, wake_chords=15, *, count=4, mirror=True):
        """The 1.02 kg/m³ benchmark of Simpson and Palacios, tables 4 and 5."""
        strips = goland(count, rho=1.02, gj=0.99e6)
        grid = Planform(2 * strips.b, 6.096, m, n, wake_chords, mirror)
        h, p, _, _ = cantilever_shapes(
            np.r_[grid.y / grid.span, np.linspace(0.0, 1.0, n + 1)], count, grid.span
        )
        out = cls(grid, strips, h[:n], p[:n], h[-1], p[-1])
        out.node_modes = h[n:], p[n:]
        return out

    @classmethod
    def from_sections(cls, modes, stations, m=6, n=18, wake_chords=15, *, mirror=False):
        """Interpolate the same dry finite-element modes used by terra screen."""
        y = np.asarray(stations, dtype=float)
        if y.shape != (len(modes.H),) or y[0] != 0 or not np.all(np.diff(y) > 0):
            raise ValueError("supply increasing span stations from zero to the free tip")
        grid = Planform(2 * modes.b, y[-1], m, n, wake_chords, mirror)

        def sample(a, where):
            return np.column_stack([np.interp(where, y, q) for q in a.T])

        out = cls(
            grid, modes, sample(modes.H, grid.y), sample(modes.P, grid.y), modes.H[-1], modes.P[-1]
        )
        out.node_modes = tuple(
            sample(a, np.linspace(0.0, grid.span, n + 1)) for a in (modes.H, modes.P)
        )
        return out

    def _harmonic(self, speed, exponent):
        """Exact elimination of the discrete wake for exp(exponent * time)."""
        if not 0 < speed < np.inf or not np.isfinite(exponent):
            raise ValueError("positive speed and finite complex exponent required")
        dt = self.grid.dx / speed
        if abs(exponent.imag * dt) >= np.pi or -exponent.real * dt * self.grid.steps > 200:
            raise ValueError("pole outside resolved time or wake scales")
        lag = np.exp(-exponent * dt)
        # Newmark average acceleration (bilinear transform) and BDF2 for
        # the unsteady circulation force. Use the symbols of the time step.
        deriv = 2 * np.tanh(0.5 * exponent * dt) / dt
        rate = (1 - lag) * (3 - lag) / (2 * dt)
        W = np.einsum("ikl,k->il", self._W, lag**self._lag)
        drive = speed * self.angle + deriv * self.vel
        drive = np.column_stack((drive, self.gust))
        te = linalg.solve(np.eye(self.grid.n) + W[self.te], drive[self.te])
        return deriv, rate, drive - W @ te

    def aero(self, speed, exponent):
        """Applied generalized force per unit harmonic coordinate perturbation."""
        _, rate, y = self._harmonic(speed, exponent)
        return -speed * y[self.R0, :-1] - rate * y[self.T0, :-1]

    def dynamic_stiffness(self, speed, exponent):
        d, rate, y = self._harmonic(speed, exponent)
        return (
            self.K + d * self.C + d * d * self.M + speed * y[self.R0, :-1] + rate * y[self.T0, :-1]
        )

    def divergence(self):
        q = self.aero(1.0, 0.0)
        roots = linalg.eigvals(self.K, q)
        re = roots.real[(abs(roots.imag) < 1.0e-7) & (roots.real > 0) & np.isfinite(roots)]
        return float(np.sqrt(re.min())) if len(re) else None

    def _solve(self, seed, *, speed=None):
        def point(x):
            u = np.exp(x[0]) if speed is None else speed
            g = 0.0 if speed is None else x[0]
            return u, complex(g, np.exp(x[1]))

        def residual(x):
            u, s = point(x)
            matrix = self.scale[:, None] * self.dynamic_stiffness(u, s) * self.scale
            eig = linalg.eigvals(matrix)
            lam = eig[np.argmin(abs(eig))]
            return [lam.real, lam.imag]

        result = optimize.root(residual, seed, tol=1.0e-10)
        err = np.linalg.norm(residual(result.x))
        if not np.isfinite(err) or err > 1.0e-8:
            raise ValueError("no converged local frequency root for this initial guess")
        u, s = point(result.x)
        return Pole(float(u), s.imag, s.real, float(s.imag * self.b / u), float(err))

    def neutral(self, speed_guess, omega_guess):
        """Local oscillatory root. Check its direction and other modes separately."""
        if not (0 < speed_guess < np.inf and 0 < omega_guess < np.inf):
            raise ValueError("use positive speed and angular frequency guesses")
        return self._solve(np.log([speed_guess, omega_guess]))

    def pole(self, speed, omega_guess, growth_guess=0.0):
        """Complex growth rate of the neighboring time-discrete mode at fixed U."""
        if not (0 < omega_guess < np.inf and np.isfinite(growth_guess)):
            raise ValueError("use a positive angular frequency and finite growth guess")
        return self._solve([growth_guess, np.log(omega_guess)], speed=speed)

    def release(self, speed, duration, incidence_deg=0.05):
        """Release the statically deflected wing and its steady attached wake.

        Keep a full circulation history in each shed row, but store only
        the virtual-work projections needed from the interior bound panels.
        The initial perturbation is a uniform change in flow incidence.
        The solid and bound circulation are solved at the same new time.
        """
        if not 0 < speed < np.inf or not 0 < duration < np.inf or not 0 < abs(incidence_deg) < 90:
            raise ValueError("positive speed, duration and small nonzero incidence required")
        dt = self.grid.dx / speed
        r, n, depth = self.r, self.grid.n, self.grid.steps
        count = int(np.ceil(duration / dt)) + 1
        w0 = np.deg2rad(incidence_deg) * speed
        _, _, steady = self._harmonic(speed, 0.0)
        q = np.zeros((count, r))
        v = np.zeros_like(q)
        a = np.zeros_like(q)
        force = np.zeros_like(q)
        tail = np.empty((count + depth, n))
        stiff = self.K + speed * steady[self.R0, :r]
        q[0] = linalg.solve(stiff, -speed * steady[self.R0, -1] * w0)
        y = steady[:, :r] @ q[0] + steady[:, -1] * w0
        impulses = np.empty(count)
        impulses[0] = y[self.impulse]
        tprev = tlast = y[self.T0]
        force[0] = -speed * y[self.R0]
        tail[: depth + 1] = y[self.te]
        h = dt / 2
        displacement = h * h
        # The new pressure includes 3/(2*dt) times current potential.
        # Move the part linear in this step's acceleration to the left.
        dy = h * self.vel + speed * displacement * self.angle
        implicit = speed * dy[self.R0] + (1.5 / dt) * dy[self.T0]
        factor = linalg.lu_factor(self.M + h * self.C + displacement * self.K + implicit)
        # Older rows first in memory, so the history is a contiguous slice.
        W = self._W[:, ::-1, :].copy().reshape(2 * r + 1 + n, -1)
        for i in range(1, count):
            shed = tail[i : i + depth].ravel()
            v0 = v[i - 1] + h * a[i - 1]
            q0 = q[i - 1] + h * (v[i - 1] + v0)
            rhs = self.vel @ v0 + speed * (self.angle @ q0) - W @ shed
            memory = (2 * tlast - 0.5 * tprev) / dt
            free = -speed * rhs[self.R0] - (1.5 / dt) * rhs[self.T0] + memory
            a[i] = linalg.lu_solve(factor, free - self.C @ v0 - self.K @ q0)
            q[i] = q0 + displacement * a[i]
            v[i] = v0 + h * a[i]
            y = rhs + dy @ a[i]
            tail[i + depth] = y[self.te]
            impulses[i] = y[self.impulse]
            force[i] = -speed * y[self.R0] - (1.5 / dt) * y[self.T0] + memory
            tprev, tlast = tlast, y[self.T0]

        # Evaluate the work and equilibrium after the solve independently
        # from retained endpoint forces and actual coordinate increments.
        def quad(x, A):
            return np.einsum("ij,ij->i", x, x @ A.T)

        kinetic = 0.5 * quad(v, self.M)
        elastic = 0.5 * quad(q, self.K)
        previous = kinetic[0] + elastic[0]
        work = np.einsum("ij,ij->i", 0.5 * (force[1:] + force[:-1]), np.diff(q, axis=0))
        damping = dt * quad(0.5 * (v[1:] + v[:-1]), self.C)
        energy = kinetic + elastic - previous - np.r_[0.0, np.cumsum(work - damping)]
        balance = a @ self.M.T + v @ self.C.T + q @ self.K.T - force
        rates = (3 * impulses[1:] - 4 * impulses[:-1] + np.r_[impulses[0], impulses[:-2]]) / (
            2 * dt
        )
        lift = self.rho * speed * self.grid.dy * tail[depth:].sum(axis=1) + np.r_[0.0, rates]
        return dict(
            lift_N=lift,
            time_s=dt * np.arange(count),
            q=q,
            rate=v,
            acceleration=a,
            generalized_force=force,
            shed_m2_s=tail[depth:],
            tip_down_m=q @ self.tip_h,
            tip_pitch_rad=q @ self.tip_p,
            kinetic_J=kinetic,
            elastic_J=elastic,
            work_J=np.r_[0.0, work],
            damping_J=np.r_[0.0, damping],
            energy_error_J=energy,
            equilibrium_error=np.max(abs(balance) * self.scale, axis=1),
        )

    def panels(self, data, indices, speed, incidence_deg):
        """Reconstruct pressure and circulation by solving the original boundary equations."""
        grid = self.grid
        m, n = grid.m, grid.n
        t = np.asarray(indices)
        if (
            t.ndim != 1
            or t.dtype.kind not in "iu"
            or not len(t)
            or np.any(t < 0)
            or t.max() >= len(data["time_s"])
        ):
            raise ValueError("expected valid time step indices")
        t = t.astype(int)
        # For the first two samples, pre-release circulation is steady.
        all_steps, index = np.unique(np.maximum(0, t[:, None] - np.arange(3)), return_inverse=True)
        q = data["q"][all_steps]
        v = data["rate"][all_steps]
        rhs = self.V @ v.T + speed * (self.P @ q.T)
        rhs[:, all_steps == 0] += speed * np.deg2rad(incidence_deg)
        for j in range(0, grid.steps, m):
            k = min(j + m, grid.steps)
            prev = np.maximum(0, all_steps[:, None] - self._lag[j:k])
            wake = data["shed_m2_s"][prev].reshape(len(all_steps), -1)
            rhs -= grid.influence(m + j, m + k) @ wake.T
        gamma = linalg.lu_solve(self._lu, rhs).T
        g, prev, prev2 = gamma[index.reshape(len(t), 3)].transpose(1, 0, 2)
        dg = (3 * g - 4 * prev + prev2) * speed / (2 * grid.dx)
        jump = g.copy()
        jump[:, n:] -= g[:, :-n]
        dp = self.rho * (speed * jump / grid.dx + dg)
        # Independent virtual-work projection of the two distributed terms.
        projected = -self.rho * grid.dy * (speed * jump @ self.front + grid.dx * dg @ self.V)
        return g, dp, projected

    def sheet(self):
        """Display geometry of the mean plane with no assumed thickness."""
        grid = self.grid
        h, p = self.node_modes
        x, y = np.meshgrid(
            np.linspace(0, grid.chord, grid.m + 1),
            np.linspace(0, grid.span, grid.n + 1),
            indexing="ij",
        )
        nodes = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        ids = np.arange(x.size).reshape(x.shape)
        panels = np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), axis=-1)
        down = self.b * h[None, :, :] + (x[:, :, None] - self.axis) * p[None, :, :]
        return nodes, panels.reshape(-1, 4), -down.reshape(len(nodes), -1)


def run_vortex(
    run,
    *,
    panels,
    wake_chords,
    mirror_root,
    speed_m_s,
    duration_s,
    incidence_deg,
    neutral_guess,
    snapshots=181,
    wing=None,
    beam_modes=None,
    design=None,
):
    """A static release followed through physical time, with a local branch check."""
    from .response import envelope

    m, n = panels
    if type(snapshots) is not int or snapshots < 2 or len(neutral_guess) != 2:
        raise ValueError("choose at least two snapshots and a speed/frequency guess")
    if wing is None:
        if design is not None:
            raise ValueError("a physical design requires a nested wing case")
        model = FiniteWing.goland(
            m, n, wake_chords, count=4 if beam_modes is None else beam_modes, mirror=mirror_root
        )
        geometry = "Goland"
    else:
        from .study import dry_model

        if beam_modes is not None:
            raise ValueError("supply either a beam or a wing model")
        c, modes, frequencies, mass, y, _, _ = dry_model(wing, design=design, metadata=run.metadata)
        if c.section_only:
            raise ValueError("use a finite wing, not a periodic section")
        model = FiniteWing.from_sections(modes, y, m, n, wake_chords, mirror=mirror_root)
        run.metadata.update(dry_frequencies_Hz=frequencies, structural_mass_kg=mass)
        geometry = "Rigid wing" if c.rigid_support else "Hex8 modes"
    root = model.neutral(*neutral_guess)
    rates = [model.pole(root.speed_m_s * f, root.omega_rad_s) for f in (0.99, 1.01)]
    divergence = model.divergence()
    crossing = rates[0].growth_per_s < 0 < rates[1].growth_per_s and (
        divergence is None or root.speed_m_s < divergence
    )
    speed = root.speed_m_s if speed_m_s == "neutral" else speed_m_s
    if not isinstance(speed, (float, int)) or not 0 < speed < np.inf:
        raise ValueError("choose a positive speed or neutral")
    pole = model.pole(speed, root.omega_rad_s)
    grid = model.grid
    run.metadata.update(
        speed_m_s=speed,
        chord_m=grid.chord,
        span_m=grid.span,
        geometry=geometry,
        mirror_root=mirror_root,
        chord_panels=m,
        span_panels=n,
        wake_chords=wake_chords,
        rho_kg_m3=model.rho,
        dt_s=grid.dx / speed,
        coordinates=model.r,
    )
    d = model.release(speed, duration_s, incidence_deg)
    t = d["time_s"]
    tip = -d["tip_down_m"]
    pitch = np.rad2deg(d["tip_pitch_rad"])
    if not all(np.isfinite(x).all() for x in d.values()):
        raise ValueError("non-finite time response, shorten the release or reduce the step")
    if len(t) < 20:
        raise ValueError("choose at least twenty release samples")
    frames = np.unique(np.linspace(0, len(t) - 1, min(len(t), snapshots), dtype=int))
    nodes, cells, shape = model.sheet()
    u = np.zeros((len(frames), len(nodes), 3))
    u[:, :, 2] = d["q"][frames] @ shape.T
    gamma, pressure, force = model.panels(d, frames, speed, incidence_deg)
    # Save both a dense time history for analysis and a sampled lifting
    # surface for the same interactive viewer used by the direct solves.
    np.savez_compressed(run.path / "trajectory.npz", **d)
    np.savez_compressed(
        run.path / "fields.npz",
        step=frames,
        time_s=t[frames],
        points=nodes,
        cells=cells,
        u=u,
        lift_Pa=pressure,
        circulation_m2_s=gamma,
    )
    keys = ("lift_N", "kinetic_J", "elastic_J", "work_J", "damping_J", "energy_error_J")
    for i in range(len(t)):
        run.record(
            dict(
                step=i,
                time_s=t[i],
                tip_z_m=tip[i],
                tip_pitch_deg=pitch[i],
                **{key: d[key][i] for key in keys},
            )
        )
    fit = {}
    for key, lo, hi in [("middle", 0.3, 0.8), ("late", 0.5, 1.0)]:
        ids = (t >= t[-1] * lo) & (t <= t[-1] * hi)
        fit[key] = envelope(t[ids], pitch[ids])
    load_error = force - d["generalized_force"][frames]
    return dict(
        method="Linear unsteady vortex lattice, planar wake and attached incompressible flow",
        neutral=asdict(root),
        pole=asdict(pole),
        adjacent_poles=[asdict(x) for x in rates],
        decay_to_growth_below_divergence=bool(crossing),
        divergence_m_s=divergence,
        tip_pitch_fits=fit,
        peak_tip_m=max(abs(tip)),
        peak_pitch_deg=max(abs(pitch)),
        max_energy_error_J=max(abs(d["energy_error_J"])),
        max_scaled_equilibrium_error=max(d["equilibrium_error"]),
        max_scaled_projection_error=np.max(abs(load_error) * model.scale),
        max_lift_error_N=np.max(
            abs(pressure.sum(axis=1) * grid.dx * grid.dy - d["lift_N"][frames])
        ),
        max_shed_error_m2_s=np.max(abs(gamma[:, -n:] - d["shed_m2_s"][frames])),
        max_stored_energy_J=max(d["kinetic_J"] + d["elastic_J"]),
    )
