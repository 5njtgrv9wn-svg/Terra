"""Time refinement of the solid and trapped gases under prescribed surface loads.

All dynamic unknowns are advanced in one linear midpoint solve. The archived
flow histories are data only. No ASTRA library is loaded by this tool.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg import eigh, lu_factor, lu_solve
from scipy.sparse.linalg import splu

from terra import enclosed, pockets
from terra.cavity import Cavity, _boundary
from terra.harmonic_design import tip_measurement
from terra.output import Run, save_json, sha256
from terra.panel_audit import _unit_load
from terra.sealed_repair import _history
from terra.solid_hex import von_mises
from terra.wing import WingCase, build_wing
from terra.wing_clearance import WingClearance
from terra.wing_cut import validate_topology


def _read(path):
    return json.loads(Path(path).read_text())


def _case(data):
    if data.get("kind") != "wing":
        raise ValueError("need a wing case")
    return WingCase(**{k: v for k, v in data.items() if k != "kind"})


def trace(region):
    """Integrate both bilinear wall traces directly, using fluid-outward area vectors."""
    gas, wall = region.flow, region.surface
    if not isinstance(gas, Cavity) or gas._fixed.size or len(gas._vol) != 1:
        raise ValueError("need one closed acoustic region per gas")
    s = wall.points[wall.faces]
    if not np.array_equal(s, gas.points[gas.wet_faces]) or len(_boundary(gas.cells)) != len(s):
        raise ValueError("incomplete or nonmatching wet wall")
    a, b = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]).T
    block = np.zeros((len(s), 4, 4, 3))
    for x, y in product(np.array([-1.0, 1.0]) / np.sqrt(3.0), repeat=2):
        N = 0.25 * (1 + a * x) * (1 + b * y)
        tangent = (0.25 * a * (1 + b * y)) @ s
        span = (0.25 * b * (1 + a * x)) @ s
        area = np.cross(span, tangent)
        block += np.einsum("i,j,fa->fija", N, N, area)
    rows = np.broadcast_to(gas.wet_faces[:, :, None, None], block.shape)
    columns = np.broadcast_to(3 * wall.faces[:, None, :, None] + np.arange(3), block.shape)
    D = sparse.coo_matrix(
        (block.ravel(), (rows.ravel(), columns.ravel())), shape=(len(gas.points), wall.points.size)
    ).tocsr()
    # Uniform pressure has no resultant, and virtual isotropic expansion
    # gives exactly three times the reference volume.
    pressure = np.asarray(D.sum(axis=0)).reshape(-1, 3)
    defect = D - gas.B @ sparse.kron(wall.H, sparse.eye(3), format="csr")
    if (
        np.linalg.norm(pressure.sum(axis=0)) > 1e-10 * np.linalg.norm(pressure)
        or not np.isclose(np.sum(pressure * wall.points), 3 * gas.volume, rtol=1e-10, atol=0.0)
        or np.linalg.norm(defect.data) > 1e-10 * np.linalg.norm(D.data)
    ):
        raise ValueError("inconsistent wall normal, work or pressure trace")
    return D


def _factor(L, solid, regions):
    """Exact block elimination in span order. Each Hex8 touches two stations."""
    y = np.concatenate(
        [np.repeat(solid.points[:, 1], 3)[solid.free], *(r.flow.points[:, 1] for r in regions)]
    )
    stations, idx = np.unique(y, return_inverse=True)
    idx = idx.ravel()
    mat = L.tocoo()
    if np.bincount(idx).max() > 512 or np.any(abs(idx[mat.row] - idx[mat.col]) > 1):
        return splu(L.tocsc(), permc_spec="MMD_AT_PLUS_A").solve
    groups = [np.flatnonzero(idx == j) for j in range(len(stations))]
    rowmat = L.tocsr()
    diag, lower, upper = [], [], []
    for j, g in enumerate(groups):
        rows = rowmat[g]
        block = rows[:, g].toarray()
        if j:
            lower.append(rows[:, groups[j - 1]])
            block -= lower[-1] @ upper[-1]
        factor = lu_factor(block, check_finite=False)
        diag.append(factor)
        if j + 1 < len(groups):
            cross = rows[:, groups[j + 1]].toarray()
            upper.append(lu_solve(factor, cross, check_finite=False))

    def solve(rhs):
        sol = []
        for j, (g, factor) in enumerate(zip(groups, diag)):
            b = rhs[g]
            if j:
                b -= lower[j - 1] @ sol[-1]
            sol.append(lu_solve(factor, b, check_finite=False))
        x = np.empty_like(rhs)
        x[groups[-1]] = sol[-1]
        for j in range(len(groups) - 2, -1, -1):
            sol[j] -= upper[j] @ sol[j + 1]
            x[groups[j]] = sol[j]
        return x

    return solve


class Reference:
    """Monolithic midpoint equations in velocity and pressure, SI throughout."""

    def __init__(self, solid, regions, dt, beta):
        if (
            not 0 < dt < np.inf
            or not 0 <= beta < np.inf
            or not regions
            or len(set(r.name for r in regions)) != len(regions)
            or not len(solid.free)
        ):
            raise ValueError("invalid step, damping or acoustic regions")
        self.dt, self.beta = dt, beta
        self.solid = solid
        free = solid.free
        self.K, self.M = (x[free][:, free] for x in (solid.K, solid.M))
        d, m, k = [], [], []
        self.zones = {}
        n = 0
        for r in regions:
            gas = r.flow
            if (
                not np.array_equal(r.surface.points, solid.points)
                or gas.step
                or np.any(gas.pressure)
                or np.any(gas.potential)
                or gas.volume_change
            ):
                raise ValueError("use undeformed walls and initially quiescent, unpressurized gas")
            d.append(trace(r)[:, free])
            m.append(gas.M / gas.bulk)
            k.append(gas.K / gas.rho)
            self.zones[r.name] = slice(n, n + len(gas.points))
            n += len(gas.points)
        self.D = sparse.vstack(d, format="csr")
        self.H = sparse.block_diag(m, format="csr")
        self.A = sparse.block_diag(k, format="csr")
        self.weights = np.zeros((len(regions), n))
        self.squeeze = []
        for j, r in enumerate(regions):
            ids = self.zones[r.name]
            self.weights[j, ids] = r.flow.M.sum(axis=1).A1 / r.flow.volume
            self.squeeze.append(self.D[ids].sum(axis=0).A1 * r.flow.bulk / r.flow.volume)
        self.squeeze = np.stack(self.squeeze)
        h = dt / 2
        L = sparse.bmat(
            [
                [self.M + h * (h + beta) * self.K, -h * self.D.T],
                [h * self.D, self.H + h * h * self.A],
            ],
            format="csc",
        )
        self.scale = 1 / np.sqrt(L.diagonal())
        s = sparse.diags(self.scale)
        self._solve = _factor(s @ L @ s, solid, regions)
        self.u = np.zeros(len(free))
        self.v = np.zeros_like(self.u)
        self.p = np.zeros(n)
        self.psi = np.zeros(n)  # density times velocity potential
        self.work = self.dissipation = self.unsigned = 0.0

    def advance(self, mean_force):
        """One accepted interval. mean_force is restricted to the free solid DOFs."""
        h = 0.5 * self.dt
        if mean_force.shape != self.u.shape or not np.isfinite(mean_force).all():
            raise ValueError("need one finite force per free solid degree of freedom")
        rhs = np.concatenate(
            (
                self.M @ self.v + h * (mean_force - self.K @ self.u),
                self.H @ self.p + h * (self.A @ self.psi),
            )
        )
        mid = self.scale * self._solve(self.scale * rhs)
        v, p = mid[: len(self.u)], mid[len(self.u) :]
        du = self.dt * v
        self.u += du
        self.psi -= self.dt * p
        # A constant shift leaves the acoustic potential energy unchanged.
        drift = self.weights @ self.psi
        for ids, x in zip(self.zones.values(), drift):
            self.psi[ids] -= x
        self.v = 2 * v - self.v
        self.p = 2 * p - self.p
        work = mean_force @ du
        self.work += work
        self.unsigned += abs(work)
        self.dissipation += self.beta * (du @ (self.K @ v))

    def energy(self):
        return 0.5 * (
            self.u @ (self.K @ self.u)
            + self.v @ (self.M @ self.v)
            + self.psi @ (self.A @ self.psi)
            + self.p @ (self.H @ self.p)
        )

    def mass_defect(self):
        return self.weights @ self.p + self.squeeze @ self.u

    def displacement(self):
        full = np.zeros(self.solid.points.size)
        full[self.solid.free] = self.u
        return full.reshape(-1, 3)


def model(case, design):
    c = _case(_read(case))
    if (
        c.modes
        or c.displaced_mass
        or c.rigid_support
        or c.root_pulse is not None
        or c.mechanics != "linear"
        or c.outer_time_scheme != "endpoint"
        or not all(p.filled for p in c.pockets)
    ):
        raise ValueError(
            "need a full-space clamped linear sealed wing with exterior endpoint loading"
        )
    wet = tuple(p for p in c.pockets if p.lattice is not None)
    gas = tuple(p for p in c.pockets if p.lattice is None)
    if (
        not wet
        or not gas
        or any(p.lattice.time_scheme != "impulse" for p in wet)
        or any(p.cell_ids is None for p in gas)
    ):
        raise ValueError("need impulse chambers and distinct trapped gas volumes")
    mesh, surface, solid = build_wing(c, design)
    validate_topology(mesh.cells)
    if not np.array_equal(np.flatnonzero(~pockets.masks(c)[0]), mesh.cell_ids):
        raise ValueError("gas case must fill all unassigned cells of this cut")
    regions = pockets.regions(replace(c, pockets=gas), mesh)
    freq = solid.modes(1)[0][0]
    return c, mesh, surface, solid, regions, freq


def _initial_chambers(c, mesh, solid):
    full = c.structural_geometry
    f = np.zeros_like(mesh.points)
    for p in c.pockets:
        if p.lattice is None:
            continue
        face = _boundary(full.cells[p.element_ids(c.shape)])[:, [0, 3, 2, 1]]
        corner = np.searchsorted(mesh.node_ids, face)
        if (corner >= len(mesh.points)).any() or not np.array_equal(mesh.node_ids[corner], face):
            raise ValueError("missing chamber wall")
        wall = enclosed.skin(mesh.points, corner)
        f += wall.distribute(enclosed.reactions(wall, p.initial_Pa))
    return f.ravel()[solid.free]


def _digest(*arrays):
    hasher = hashlib.sha256()
    for a in arrays:
        hasher.update(np.ascontiguousarray(a, dtype="<f8").tobytes())
    return hasher.hexdigest()


def _pulse(duration, force):
    """Exact average of one sin² pulse over each step, including cut intervals."""

    def integral(t):
        if t >= duration:
            return 0.5 * duration
        return 0.5 * t - duration * np.sin(2 * np.pi * t / duration) / (4 * np.pi)

    def mean(t, dt):
        return force * ((integral(t + dt) - integral(t)) / dt)

    return mean


def _frozen(steps, outer, chambers, precharge, base_dt):
    """Continuous reconstruction preserving each sampled inner impulse exactly.

    The first interval starts at the known initial pressure. Subsequent
    sampled impulses occupy one original step. Connect the intervening
    gaps by straight lines. Refined time intervals must divide base_dt.
    """
    if (
        len(steps) < 2
        or steps[0] != 1
        or np.any(np.diff(steps) <= 1)
        or outer.shape != chambers.shape
        or len(outer) != len(steps)
        or np.shape(precharge) != outer.shape[1:]
        or not all(np.isfinite(a).all() for a in (outer, chambers, precharge))
    ):
        raise ValueError("need finite matching sparse force snapshots, starting at step one")
    # Union of endpoint and interval boundaries. With integer subdivision
    # every refined step is contained in a linear piece.
    grid = np.sort(np.r_[steps - 1, steps])
    x = np.vstack((np.zeros_like(precharge), outer))
    y = np.repeat(chambers, 2, axis=0)
    y[0] = precharge
    y[1] = 2 * chambers[0] - precharge
    for j in range(1, len(steps)):
        frac = 1.0 - 1.0 / (steps[j] - steps[j - 1])
        y[2 * j] += x[j] + frac * (x[j + 1] - x[j])
    y[1::2] += outer

    def mean(t, dt):
        tau = (t + dt * 0.5) / base_dt
        k = np.searchsorted(grid, tau)
        if k == 0 or k >= len(grid):
            raise ValueError("force history too short")
        alpha = (tau - grid[k - 1]) / (grid[k] - grid[k - 1])
        return y[k - 1] + alpha * (y[k] - y[k - 1])

    return mean


def _forcing(c, mesh, surface, solid, design, source, pulse_s, cross):
    initial = _initial_chambers(c, mesh, solid)
    if source is None:
        if not 0 < pulse_s < np.inf or cross:
            raise ValueError("select a finite pulse, or a completed wing history")
        field = 2100.0 * _unit_load(surface).ravel()[solid.free] + initial
        return _pulse(pulse_s, field), dict(
            kind="pulse", duration_s=pulse_s, outer_Pa=2100.0, force_sha256=_digest(field)
        )
    wet = replace(c, pockets=tuple(p for p in c.pockets if p.lattice))
    full = wet.structural_geometry
    expected = None if cross else mesh.cell_ids
    h = _history(source, wet, full, expected)
    design_sha = _read(source / "metadata.json")["design_sha256"]
    if (design_sha == sha256(design / "binary.npz")) == cross:
        raise ValueError(
            "the selected source and design must match unless explicitly using a different cut"
        )
    # Omit the nonuniform, extra stress peak. Keep the same sampled clock.
    steps = h.steps[h.saved]
    f = h.loads[h.saved]
    if np.any(f[:, np.setdiff1d(np.arange(len(full.points)), mesh.node_ids)]):
        raise ValueError("lost a wet force during transfer")
    with np.load(source / "fields.npz", allow_pickle=False) as data:
        fo = np.zeros_like(f)
        fo[:, data["node_ids"]] = data["force_outer"]

    def restrict(a):
        return a[:, mesh.node_ids].reshape(len(a), -1)[:, solid.free]

    outer = restrict(fo)
    inner = restrict(f) - outer
    return _frozen(steps, outer, inner, initial, c.dt), dict(
        kind="cross_cut" if cross else "same_cut",
        design_sha256=design_sha,
        source=h.record,
        step=steps,
        clock_s=c.dt,
        force_sha256=_digest(steps, outer, inner, initial),
    )


def _projection(region, cutoff):
    """Mass-orthogonal rigid acoustic modes. The uniform mode is retained."""
    flow = region.flow
    eigen, vectors = eigh(flow.K.toarray(), flow.M.toarray())
    if eigen[1] <= 0 or abs(eigen[0]) > 1e-8 * eigen[1]:
        raise ValueError("expected one uniform pressure mode")
    hz = flow.speed * np.sqrt(np.maximum(eigen, 0)) / (2 * np.pi)
    high = hz > cutoff
    return np.ascontiguousarray((flow.M @ vectors[:, high]).T), dict(
        nodes=len(hz),
        volume_m3=flow.volume,
        lowest_nonuniform_Hz=hz[1],
        highest_Hz=hz[-1],
        modes_above_coarse_Nyquist=int(high.sum()),
    )


def _clock(c, dt_us, end_us):
    if not (0 < dt_us < np.inf and 0 < end_us < np.inf):
        raise ValueError("need positive integration step and duration")
    ratio = c.dt * 1e6 / dt_us
    count = end_us * 1e-6 / c.dt
    if (
        round(count) < 1
        or round(ratio) < 1
        or not np.isclose(ratio, round(ratio), rtol=1e-12, atol=0)
        or not np.isclose(count, round(count), rtol=1e-12, atol=0)
    ):
        raise ValueError("step must divide and duration must span whole original intervals")
    return round(ratio), round(count)


def run(case, design, out, *, dt_us, end_us, source=None, pulse_us=None, cross=False):
    case, design = Path(case), Path(design)
    c, mesh, surface, solid, regions, freq = model(case, design)
    if (source is None) == (pulse_us is None):
        raise ValueError("choose exactly one source history or pulse duration")
    ratio, count = _clock(c, dt_us, end_us)
    if source is not None and count > c.steps:
        raise ValueError("record shorter than the requested duration")
    dt = c.dt / ratio
    mean_force, load = _forcing(
        c,
        mesh,
        surface,
        solid,
        design,
        None if source is None else Path(source),
        None if pulse_us is None else pulse_us * 1e-6,
        cross,
    )
    n = count * ratio
    beta = c.zeta_first / (np.pi * freq)
    nyquist = 0.5 / c.dt
    ref = Reference(solid, regions, dt, beta)
    guard = WingClearance(mesh, surface)
    tip = tip_measurement(c, mesh).ravel()[solid.free]
    stress = solid._d[:, None] @ solid._b
    high = []
    gas = {}
    for region in regions:
        projector, facts = _projection(region, nyquist)
        high.append(projector)
        gas[region.name] = dict(
            facts, peak_abs_Pa=0.0, peak_abs_mean_Pa=0.0, peak_abs_nonuniform_Pa=0.0
        )
    identity = dict(
        case_sha256=sha256(case),
        design_sha256=sha256(design / "binary.npz"),
        load=load,
        clock_s=c.dt,
        intervals=count,
        solid_dofs=len(ref.u),
        pressure_dofs=len(ref.p),
        zones=list(gas),
    )
    config = dict(kind="trapped-replay", identity=identity, dt_s=dt, steps=n)
    totals = np.zeros((len(regions), 2))
    impulse = np.zeros_like(ref.u)
    max_balance = max_mass = 0.0
    peak = dict(Pa=0.0)
    tip_peak = dict(abs_m=0.0)
    gap = 1.0
    t0 = perf_counter()
    with Run(out, config) as run:
        run.metadata.update(
            replay_sha256=sha256(Path(__file__)), dry_first_Hz=freq, rayleigh_s=beta
        )
        path = run.path / "series.npy"
        with path.open("wb") as stream:
            cols = 4 + len(regions) + len(ref.p)
            np.lib.format.write_array_header_1_0(
                stream, dict(descr="<f8", fortran_order=False, shape=(count + 1, cols))
            )
            zero = np.zeros(cols, dtype="<f8")
            zero[3] = 1.0
            stream.write(zero.tobytes())
            for i in range(1, n + 1):
                time = i * dt
                f = mean_force((i - 1) * dt, dt)
                ref.advance(f)
                impulse += dt * f
                u = ref.displacement()
                z = tip @ ref.u
                minimum = guard(u)
                gap = min(gap, minimum)
                vm = von_mises(np.einsum("eqij,ej->eqi", stress, u.ravel()[solid.edofs]))
                if not np.isfinite(vm.max() + np.max(abs(ref.p))):
                    raise ValueError("nonfinite replay")
                if vm.max() > peak["Pa"]:
                    k, g = np.unravel_index(vm.argmax(), vm.shape)
                    peak = dict(
                        Pa=vm[k, g], cell_id=int(mesh.cell_ids[k]), gauss=int(g), time_s=time
                    )
                if abs(z) > tip_peak["abs_m"]:
                    tip_peak = dict(abs_m=abs(z), signed_m=z, time_s=time)
                means = ref.weights @ ref.p
                max_mass = max(max_mass, np.max(abs(means + ref.squeeze @ ref.u)))
                for j, (name, ids) in enumerate(ref.zones.items()):
                    field = ref.p[ids]
                    q = gas[name]
                    k = int(np.argmax(abs(field)))
                    if abs(field[k]) > q["peak_abs_Pa"]:
                        q.update(
                            peak_abs_Pa=abs(field[k]),
                            signed_peak_Pa=field[k],
                            time_s=time,
                            node=k,
                            point_m=regions[j].flow.points[k],
                        )
                    q["peak_abs_mean_Pa"] = max(q["peak_abs_mean_Pa"], abs(means[j]))
                    q["peak_abs_nonuniform_Pa"] = max(
                        q["peak_abs_nonuniform_Pa"], np.max(abs(field - means[j]))
                    )
                    coefficients = high[j] @ field
                    weight = 0.5 if i == n else 1.0
                    totals[j, 0] += weight * (coefficients @ coefficients)
                    totals[j, 1] += weight * (field @ (regions[j].flow.M @ field))
                if i % ratio == 0:
                    defect = ref.energy() + ref.dissipation - ref.work
                    max_balance = max(max_balance, abs(defect))
                    run.record(
                        dict(
                            step=i,
                            time_s=time,
                            tip_m=z,
                            stress_Pa=vm.max(),
                            gap=minimum,
                            energy_error_J=defect,
                        )
                    )
                    row = np.r_[time, z, vm.max(), minimum, means, ref.p]
                    stream.write(row.astype("<f8", copy=False).tobytes())
        for j, zone in enumerate(gas.values()):
            zone["high_mode_pressure_share"] = (
                totals[j, 0] / totals[j, 1] if totals[j, 1] > 0 else 0.0
            )
        if not ref.unsigned > 0 or max_balance > 1e-7 * ref.unsigned or max_mass > 1e-5:
            raise ValueError("failed energy or mean-pressure balance")
        report = dict(
            dt_s=dt,
            steps=n,
            peak_stress=peak,
            peak_tip=tip_peak,
            min_gap=gap,
            gases=gas,
            max_energy_error_fraction=max_balance / ref.unsigned,
            max_mean_pressure_defect_Pa=max_mass,
            net_work_J=ref.work,
            absolute_work_J=ref.unsigned,
            dissipation_J=ref.dissipation,
            free_impulse_norm_Ns=np.linalg.norm(impulse),
            series_sha256=sha256(path),
            elapsed_s=perf_counter() - t0,
        )
        save_json(run.path / "summary.json", report)
    return report


def _archive(folder):
    path = Path(folder)
    case = _read(path / "case.json")
    status = _read(path / "status.json")
    summary = _read(path / "summary.json")
    a = case["identity"]
    file = path / "series.npy"
    if (
        status.get("status") != "complete"
        or case.get("kind") != "trapped-replay"
        or status["samples"] != a["intervals"]
        or not np.isclose(
            case["dt_s"] * case["steps"], a["clock_s"] * a["intervals"], rtol=1e-12, atol=0
        )
        or case["steps"] % a["intervals"]
        or case["steps"] != summary["steps"]
        or case["dt_s"] != summary["dt_s"]
        or list(summary["gases"]) != a["zones"]
        or sum(r["nodes"] for r in summary["gases"].values()) != a["pressure_dofs"]
        or sha256(file) != summary["series_sha256"]
    ):
        raise ValueError("inconsistent clock, gas layout or timeseries checksum")
    data = np.load(file, mmap_mode="r", allow_pickle=False)
    if (
        data.dtype != np.dtype("<f8")
        or data.shape != (a["intervals"] + 1, 4 + len(a["zones"]) + a["pressure_dofs"])
        or not np.allclose(data[:, 0], a["clock_s"] * np.arange(len(data)), rtol=1e-12, atol=0)
        or not np.isfinite(data).all()
        or abs(data[:, 1]).max() > summary["peak_tip"]["abs_m"]
        or data[:, 2].max() > summary["peak_stress"]["Pa"]
        or data[:, 3].min() < summary["min_gap"]
    ):
        raise ValueError("invalid common-clock measurements")
    i = 4 + len(a["zones"])
    for j, gas in enumerate(summary["gases"].values()):
        n = gas["nodes"]
        p = data[:, i : i + n]
        mean = data[:, 4 + j]
        if not (
            n > 0
            and 0 <= gas["high_mode_pressure_share"] <= 1 + 1e-10
            and gas["peak_abs_Pa"] == abs(gas.get("signed_peak_Pa", 0))
            and abs(p).max() <= gas["peak_abs_Pa"] < np.inf
            and abs(mean).max() <= gas["peak_abs_mean_Pa"] < np.inf
            and abs(p - mean[:, None]).max() <= gas["peak_abs_nonuniform_Pa"] < np.inf
        ):
            raise ValueError("invalid pressure envelope")
        i += n
    return a, summary, data


def _errors(field, reference):
    diff = field - reference
    norm = np.linalg.norm(reference.ravel())
    return dict(
        max_abs=float(abs(diff).max()),
        relative_L2=float(np.linalg.norm(diff.ravel()) / norm) if norm else None,
    )


def control(case, design, folder, *, source=None):
    """Solve twice on the unfilled cut, applying zero or recorded gas tractions.

    The common-clock pressure output contains all required endpoints only
    when the baseline was integrated at that rate.
    """
    case, design, folder = map(Path, (case, design, folder))
    config = _read(folder / "case.json")
    identity = config["identity"]
    load = identity["load"]
    pulse = load["kind"] == "pulse"
    if (
        config["steps"] != identity["intervals"]
        or sha256(case) != identity["case_sha256"]
        or sha256(design / "binary.npz") != identity["design_sha256"]
        or (source is None) != pulse
    ):
        raise ValueError("need matching inputs and a pressure trace at every time step")
    c, mesh, surface, solid, regions, freq = model(case, design)
    force, recorded = _forcing(
        c,
        mesh,
        surface,
        solid,
        design,
        None if pulse else Path(source),
        load.get("duration_s"),
        load["kind"] == "cross_cut",
    )
    if (
        recorded["force_sha256"] != load["force_sha256"]
        or c.dt != config["dt_s"]
        or [r.name for r in regions] != identity["zones"]
    ):
        raise ValueError("control requires the original forcing and gas layout")
    _, summary, rows = _archive(folder)
    dt = c.dt
    h = dt / 2
    beta = c.zeta_first / (np.pi * freq)
    free = solid.free
    K, M = (x[free][:, free] for x in (solid.K, solid.M))
    L = M + h * (h + beta) * K
    scale = 1 / np.sqrt(L.diagonal())
    s = sparse.diags(scale)
    solve = _factor(s @ L @ s, solid, [])
    wall = sparse.vstack([trace(r)[:, free] for r in regions]).T.tocsr()
    pressure = rows[:, 4 + len(regions) :]
    guard = WingClearance(mesh, surface)
    tip = tip_measurement(c, mesh).ravel()[free]
    stress = solid._d[:, None] @ solid._b
    # Two structural right-hand sides, no acoustic unknowns.
    u, v = np.zeros((2, len(free), 2))
    field = np.zeros((solid.points.size, 2))
    peaks = np.zeros((len(solid.cells), 2))
    times = np.zeros_like(peaks, dtype=int)
    gauss = np.zeros_like(times)
    max_tip = np.zeros(2)
    gap = np.ones(2)
    work, unsigned, dissipation, defect = np.zeros((4, 2))
    mismatch = np.zeros(3)
    gas_work = unsigned_gas_work = 0.0
    psi = np.zeros(pressure.shape[1])
    for i in range(1, len(rows)):
        p = 0.5 * (pressure[i - 1] + pressure[i])
        psi -= dt * p
        gas = wall @ p
        external = force(dt * (i - 1), dt)
        f = np.column_stack((external, external + gas))
        rhs = M @ v + h * (f - K @ u)
        mid = scale[:, None] * solve(scale[:, None] * rhs)
        du = dt * mid
        u += du
        v = 2 * mid - v
        transfer = gas @ du[:, 1]
        gas_work += transfer
        unsigned_gas_work += abs(transfer)
        dw = np.sum(f * du, axis=0)
        work += dw
        unsigned += abs(dw)
        dissipation += beta * np.sum(du * (K @ mid), axis=0)
        energy = 0.5 * np.sum(v * (M @ v) + u * (K @ u), axis=0)
        defect = np.maximum(defect, abs(energy + dissipation - work))
        z = tip @ u
        max_tip = np.maximum(max_tip, abs(z))
        field[free] = u
        for j in range(2):
            clearance = guard(field[:, j].reshape(-1, 3))
            gap[j] = min(gap[j], clearance)
            vm = von_mises(np.einsum("eqij,ej->eqi", stress, field[solid.edofs, j]))
            maximum = vm.max(axis=1)
            new = maximum > peaks[:, j]
            peaks[new, j] = maximum[new]
            times[new, j] = i
            gauss[new, j] = vm[new].argmax(axis=1)
        # The second column must independently reproduce the monolithic path.
        mismatch = np.maximum(
            mismatch, abs(np.array([z[1], maximum.max(), clearance]) - rows[i, 1:4])
        )
    # The chamber pressure histories also determine the final acoustic energy.
    first = 0
    acoustic_energy = 0.0
    for r in regions:
        gas = r.flow
        ids = slice(first, first + len(gas.points))
        first = ids.stop
        p = pressure[-1, ids]
        potential = psi[ids] - gas.M.sum(axis=0).A1 @ psi[ids] / gas.volume
        acoustic_energy += 0.5 * (
            p @ (gas.M @ p) / gas.bulk + potential @ (gas.K @ potential) / gas.rho
        )
    tolerance = np.array([1e-13, 1e-6, 1e-12]) + 1e-7 * abs(rows[:, 1:4]).max(axis=0)
    if (
        not np.all(mismatch <= tolerance)
        or not np.all(unsigned > 0)
        or not np.all(defect <= 1e-7 * unsigned)
        or abs(acoustic_energy + gas_work) > 1e-7 * unsigned_gas_work + 1e-16
    ):
        raise ValueError("failed structural work or pressure-feedback verification")

    def event(k, j):
        return dict(cell_id=mesh.cell_ids[k], Pa=peaks[k, j], step=times[k, j], gauss=gauss[k, j])

    names = ("traction_free", "recorded_pressure")
    critical = np.argmax(peaks, axis=0)
    selected = set(critical)
    if load["kind"] == "same_cut":
        source_id = load["source"]["critical"]["stress_cell_id"]
        selected.add(np.flatnonzero(mesh.cell_ids == source_id).item())
    cases = {}
    for j, name in enumerate(names):
        cases[name] = dict(
            peak_stress=event(critical[j], j),
            selected_cells=[event(k, j) for k in sorted(selected)],
            peak_tip_abs_m=max_tip[j],
            min_gap=gap[j],
            max_energy_error_fraction=defect[j] / unsigned[j],
            gas_work_J=gas_work if j else 0.0,
            total_work_J=work[j],
        )
    return dict(
        kind="trapped-traction-control",
        control_sha256=sha256(Path(__file__)),
        series_sha256=summary["series_sha256"],
        force_sha256=load["force_sha256"],
        dt_s=dt,
        steps=config["steps"],
        cases=cases,
        final_acoustic_energy_J=acoustic_energy,
        gas_energy_defect_J=acoustic_energy + gas_work,
        max_difference_from_monolithic=dict(
            tip_m=mismatch[0], stress_Pa=mismatch[1], gap=mismatch[2]
        ),
        peak_added_abs_Pa={z: g["peak_abs_Pa"] for z, g in summary["gases"].items()},
    )


def compare(folders):
    """Compare peak envelopes and common-clock traces against the smallest step."""
    if len(folders) < 2:
        raise ValueError("provide at least two completed runs")
    # Only two large arrays are live at once, including the reference.
    levels = sorted(map(Path, folders), key=lambda p: _read(p / "case.json")["dt_s"])
    identity, finest, ref = _archive(levels[0])
    results = [finest]
    for folder in levels[1:]:
        case, r, samples = _archive(folder)
        if (
            identity != case
            or r["dt_s"] <= results[-1]["dt_s"]
            or not np.isclose(
                r["free_impulse_norm_Ns"], finest["free_impulse_norm_Ns"], rtol=1e-10, atol=1e-17
            )
        ):
            raise ValueError("need matched geometry, loads, duration and distinct steps")
        errors = dict(
            tip_m=_errors(samples[:, 1], ref[:, 1]),
            peak_stress_Pa=_errors(samples[:, 2], ref[:, 2]),
            minimum_gap=_errors(samples[:, 3], ref[:, 3]),
            pressure={},
        )
        i = 4 + len(identity["zones"])
        for j, name in enumerate(identity["zones"]):
            n = r["gases"][name]["nodes"]
            if n != finest["gases"][name]["nodes"]:
                raise ValueError("changed gas node ordering")
            errors["pressure"][name] = dict(
                mean_Pa=_errors(samples[:, 4 + j], ref[:, 4 + j]),
                nodes_Pa=_errors(samples[:, i : i + n], ref[:, i : i + n]),
                departure_Pa=_errors(
                    samples[:, i : i + n] - samples[:, 4 + j, None],
                    ref[:, i : i + n] - ref[:, 4 + j, None],
                ),
            )
            i += n
        r["common_clock_errors"] = errors
        results.append(r)
        del samples
    return dict(identity=identity, reference_dt_s=finest["dt_s"], levels=results[::-1])


def _compact_level(r):
    """Keep all-step peaks. Reduce each common-clock error to its worst chamber."""
    row = {k: v for k, v in r.items() if k not in ("gases", "elapsed_s", "common_clock_errors")}
    gases = r["gases"]
    for k in (
        "peak_abs_Pa",
        "peak_abs_mean_Pa",
        "peak_abs_nonuniform_Pa",
        "high_mode_pressure_share",
    ):
        row[k] = [gas[k] for gas in gases.values()]
    peak = max(gases, key=lambda name: gases[name]["peak_abs_Pa"])
    row["local_peak"] = None
    if gases[peak]["peak_abs_Pa"] > 0:
        row["local_peak"] = dict(
            zone=peak,
            **{k: gases[peak][k] for k in ("signed_peak_Pa", "time_s", "node", "point_m")},
        )
    if "common_clock_errors" in r:
        errors = r["common_clock_errors"]
        summary = {k: v for k, v in errors.items() if k != "pressure"}
        for field in ("mean_Pa", "nodes_Pa", "departure_Pa"):
            summary[field] = {}
            for key in ("max_abs", "relative_L2"):
                values = {
                    z: p[field][key]
                    for z, p in errors["pressure"].items()
                    if p[field][key] is not None
                }
                zone = max(values, key=values.get) if values else None
                summary[field][key] = values.get(zone)
                summary[field][key + "_zone"] = zone
        row["common_clock_worst"] = summary
    return row


def _interval_audit(load, count, source):
    """Check the sparse interpolant against saved work-conjugate forces."""
    fields = Path(source) / "fields.npz"
    if load["kind"] == "pulse" or sha256(fields) != load["source"]["fields_sha256"]:
        raise ValueError("interval audit requires the same archived forces")
    with np.load(fields, allow_pickle=False) as data:
        if "increment_force" not in data or not np.array_equal(data["step"], load["step"]):
            raise ValueError("no matching interval force history")
        take = data["step"] <= count
        steps = data["step"][take]
        if not len(steps):
            raise ValueError("no saved interval forces within replay")
        # Clamped root at the minimum span coordinate.
        span = data["points"][:, 1]
        free = span > span.min()
        total, outer, mean = (
            data[k][take][:, free].reshape(len(steps), -1)
            for k in ("force", "force_outer", "increment_force")
        )
    if (
        steps[0] != 1
        or np.any(np.diff(steps) <= 0)
        or total.shape != outer.shape
        or total.shape != mean.shape
        or not all(np.isfinite(f).all() for f in (total, outer, mean))
    ):
        raise ValueError("invalid interval force history")
    delta = np.diff(outer, axis=0, prepend=np.zeros_like(outer[:1]))
    widths = np.diff(steps, prepend=0)
    prescribed = total - 0.5 * delta / widths[:, None]
    return dict(samples=len(steps), free_components_N=_errors(prescribed, mean))


def _live_trace(path, zones, dt, count):
    """Read just the required history columns. The raw CSV can exceed 150 MB."""
    keys = [
        "step",
        "time_s",
        "ratio",
        "tip_z_m",
        "cell_stress_Pa",
        "stress_cell_id",
        "stress_gauss",
        "min_separation_ratio",
    ]
    keys.extend(z + suffix for z in zones for suffix in ("_mean_Pa", "_peak_Pa"))
    data = np.empty((count, len(keys)))
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        i = 0
        for i, row in enumerate(reader, 1):
            if i > count:
                raise ValueError("extra accepted steps")
            data[i - 1] = [float(row[k]) for k in keys]
    h = dict(zip(keys, data.T))
    if (
        i != count
        or not np.isfinite(data).all()
        or not np.array_equal(h["step"], np.arange(1, count + 1))
        or not np.allclose(h["time_s"], dt * h["step"], rtol=1e-11, atol=0)
        or np.any((h["ratio"] < 0) | (h["ratio"] > 1))
        or np.any(h["cell_stress_Pa"] < 0)
        or np.any((h["stress_gauss"] < 0) | (h["stress_gauss"] >= 8))
        or np.any(h["stress_cell_id"] < 0)
        or any(np.any(h[k] % 1) for k in ("stress_gauss", "stress_cell_id"))
        or any(np.any(abs(h[z + "_mean_Pa"]) > h[z + "_peak_Pa"] + 1e-10) for z in zones)
        or np.any(h["min_separation_ratio"] <= 0)
    ):
        raise ValueError("inconsistent live history, clock or interface convergence")
    return h


def _live_peaks(h, count):
    k = np.argmax(h["cell_stress_Pa"][:count])
    tip = np.argmax(abs(h["tip_z_m"][:count]))
    return dict(
        steps=count,
        peak_stress=dict(
            Pa=h["cell_stress_Pa"][k],
            step=k + 1,
            cell_id=int(h["stress_cell_id"][k]),
            gauss=int(h["stress_gauss"][k]),
        ),
        peak_tip_abs_m=abs(h["tip_z_m"][tip]),
        peak_tip_step=tip + 1,
        min_gap=h["min_separation_ratio"][:count].min(),
    )


def live(folders, dry, filled):
    """Compare a same-cut sparse replay with the live run on its actual interval."""
    target = max(map(Path, folders), key=lambda f: _read(f / "case.json")["dt_s"])
    identity, summary, rows = _archive(target)
    count = identity["intervals"]
    dt = identity["clock_s"]
    load = identity["load"]
    if summary["steps"] != count or load["kind"] != "same_cut":
        raise ValueError("need the same-cut replay on the original clock")
    out = {"series_sha256": summary["series_sha256"], "audit_sha256": sha256(Path(__file__))}
    for tag, folder in (("dry", Path(dry)), ("filled", Path(filled))):
        expected = identity if tag == "filled" else load["source"]
        case = _read(folder / "case.json")
        meta = _read(folder / "metadata.json")
        status = _read(folder / "status.json")
        n = case["steps"]
        hashes = {
            k + "_sha256": sha256(folder / (k + ext))
            for k, ext in (
                ("case", ".json"),
                ("history", ".csv"),
                ("fields", ".npz"),
                ("envelope", ".npz"),
                ("metadata", ".json"),
                ("summary", ".json"),
            )
        }
        if (
            status["status"] != "complete"
            or status["samples"] != n
            or n < count
            or any(hashes[k] != expected[k] for k in hashes.keys() & expected.keys())
            or meta["design_sha256"] != identity["design_sha256"]
            or not np.isclose(meta["lattice_dt_s"], dt, rtol=1e-12, atol=0)
        ):
            raise ValueError("live comparison requires the same complete wing cases and design")
        zones = identity["zones"] if tag == "filled" else []
        h = _live_trace(folder / "history.csv", zones, dt, n)
        peak = _live_peaks(h, n)
        a = peak["peak_stress"]
        b = _read(folder / "summary.json")["envelope"]
        if (
            a["step"] != b["stress_step"]
            or a["cell_id"] != b["stress_cell_id"]
            or a["gauss"] != b["stress_gauss"]
            or not np.isclose(a["Pa"], b["peak_stress_Pa"], rtol=1e-11, atol=0)
        ):
            raise ValueError("live history disagrees with all-step stress envelope")
        out[tag] = dict(**hashes, full=peak, matched=_live_peaks(h, count))
    # Only the filled case above has counterparts for these pressure histories.
    errors = dict(
        tip_m=_errors(rows[1:, 1], h["tip_z_m"][:count]),
        stress_Pa=_errors(rows[1:, 2], h["cell_stress_Pa"][:count]),
        minimum_gap=_errors(rows[1:, 3], h["min_separation_ratio"][:count]),
    )
    gases = {}
    start = 4 + len(zones)
    for j, z in enumerate(zones):
        mean, local = h[z + "_mean_Pa"][:count], h[z + "_peak_Pa"][:count]
        replay_mean = rows[1:, 4 + j]
        n = summary["gases"][z]["nodes"]
        field = rows[1:, start : start + n]
        start += n
        source = Path(filled) / f"pocket-{z}.npz"
        with np.load(source, allow_pickle=False) as data:
            steps = data["step"]
            if not np.array_equal(steps, load["step"]):
                raise ValueError("different live pressure sampling clock")
            p = data["pressure_Pa"][steps <= count]
            ids = steps[steps <= count] - 1
        if p.shape != (len(ids), n) or not np.allclose(
            abs(p).max(axis=1), local[ids], rtol=1e-10, atol=1e-10
        ):
            raise ValueError("live pressure snapshots disagree with the history")
        gases[z] = dict(
            pressure_sha256=sha256(source),
            peak_abs_mean_Pa=abs(mean).max(),
            peak_abs_mean_step=abs(mean).argmax() + 1,
            peak_abs_Pa=local.max(),
            peak_abs_step=local.argmax() + 1,
            mean_difference_Pa=_errors(replay_mean, mean),
            local_peak_difference_Pa=_errors(abs(field).max(axis=1), local),
            snapshots=len(ids),
            saved_departure_Pa=abs(p - mean[ids, None]).max(),
            replay_saved_departure_Pa=abs(field[ids] - replay_mean[ids, None]).max(),
        )
    out["filled"].update(history_differences=errors, gases=gases)
    return out


def compact(studies, interval_sources=None, controls=None, live_runs=None):
    """Recheck the original time series before collecting a common-geometry report."""
    interval_sources = interval_sources or {}
    controls = controls or {}
    live_runs = live_runs or {}
    if not (set(interval_sources) | set(controls) | set(live_runs)).issubset(studies):
        raise ValueError("unknown study for interval or pressure audit")
    if not studies:
        raise ValueError("need at least one named study")
    results = {}
    shared = None
    keys = (
        "nodes",
        "volume_m3",
        "lowest_nonuniform_Hz",
        "highest_Hz",
        "modes_above_coarse_Nyquist",
    )
    for name, folders in studies.items():
        result = compare(folders)
        identity = result["identity"]
        item = {k: identity.pop(k) for k in ("load", "intervals")}
        item["reference_dt_s"] = result["reference_dt_s"]
        if name in interval_sources:
            item["interval_audit"] = _interval_audit(
                item["load"], item["intervals"], interval_sources[name]
            )
        if name in live_runs:
            item["live"] = live(folders, *live_runs[name])
        levels = result["levels"]
        if name in controls:
            report = _read(controls[name])
            if (
                report["kind"] != "trapped-traction-control"
                or report["force_sha256"] != item["load"]["force_sha256"]
                or report["series_sha256"] != levels[0]["series_sha256"]
                or report["dt_s"] != levels[0]["dt_s"]
                or report["steps"] != levels[0]["steps"]
            ):
                raise ValueError("traction control must match the common-clock solution")
            item["control"] = report
        zones = {z: {k: g[k] for k in keys} for z, g in levels[-1]["gases"].items()}
        for folder in folders:
            meta = _read(Path(folder) / "metadata.json")
            source = meta["source_sha256"]
            modules = (
                "cavity.py",
                "pockets.py",
                "enclosed.py",
                "solid.py",
                "solid_hex.py",
                "layup.py",
                "wing.py",
                "wing_cut.py",
                "wing_clearance.py",
                "sealed_repair.py",
                "panel_audit.py",
                "harmonic_design.py",
                "materials.py",
                "data/isotropic.csv",
            )
            operator = {
                k: meta[k]
                for k in ("python", "numpy", "scipy", "replay_sha256", "dry_first_Hz", "rayleigh_s")
            }
            operator["source_sha256"] = {k: source[k] for k in modules}
            header = dict(**identity, operator=operator, rigid_cavities=zones)
            if shared is None:
                shared = header
            elif header != shared:
                raise ValueError("geometry, software or operator differs across studies")
        item["levels"] = [_compact_level(r) for r in levels]
        results[name] = item
    return dict(kind="trapped-replay-comparison", **shared, studies=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    solve = commands.add_parser("run", help="monolithic structural and acoustic replay")
    solve.add_argument("case", type=Path, help="filled wing case")
    solve.add_argument("--design", type=Path, required=True)
    load = solve.add_mutually_exclusive_group(required=True)
    load.add_argument(
        "--source", type=Path, help="completed flow history before adding the extra gas regions"
    )
    load.add_argument(
        "--pulse-us", type=float, help="duration of the independent sin² pressure pulse"
    )
    solve.add_argument(
        "--cross", action="store_true", help="only for transferring loads from a different cut"
    )
    solve.add_argument("--dt-us", type=float, required=True)
    solve.add_argument("--end-us", type=float, required=True)
    solve.add_argument("--out", type=Path, required=True)
    audit = commands.add_parser("compare", help="measure common-clock differences")
    audit.add_argument("folders", nargs="+", type=Path)
    audit.add_argument("--out", type=Path, required=True)
    dry = commands.add_parser(
        "control", help="remove and independently reapply recorded gas wall tractions"
    )
    dry.add_argument("case", type=Path)
    dry.add_argument("folder", type=Path, help="original common-clock replay")
    dry.add_argument("--source", type=Path, help="same source history as for the replay")
    dry.add_argument("--design", type=Path, required=True)
    dry.add_argument("--out", type=Path, required=True)
    collect = commands.add_parser(
        "compact", help="collect named refinement groups on the same wing"
    )
    collect.add_argument(
        "--study",
        nargs="+",
        action="append",
        required=True,
        metavar="NAME_OR_FOLDER",
        help="one study name followed by its run directories, repeat for each study",
    )
    collect.add_argument(
        "--check-intervals",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "SOURCE"),
        help="check archived interval loads for this replay against its prescribed means",
    )
    collect.add_argument(
        "--control", nargs=2, action="append", default=[], metavar=("NAME", "REPORT")
    )
    collect.add_argument(
        "--live", nargs=3, action="append", default=[], metavar=("NAME", "DRY", "FILLED")
    )
    collect.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.out.exists():
            parser.error("--out must be new")
        if args.command == "run":
            result = run(
                args.case,
                args.design,
                args.out,
                source=args.source,
                pulse_us=args.pulse_us,
                dt_us=args.dt_us,
                end_us=args.end_us,
                cross=args.cross,
            )
            print(
                f"{result['steps']} steps, {result['peak_tip']['abs_m'] * 1e3:.6g} mm, "
                f"{result['peak_stress']['Pa'] / 1e3:.6g} kPa"
            )
        elif args.command == "compare":
            save_json(args.out, compare(args.folders))
        elif args.command == "control":
            save_json(args.out, control(args.case, args.design, args.folder, source=args.source))
        else:
            groups = {name: folders for name, *folders in args.study}
            if len(groups) != len(args.study):
                parser.error("give each study a unique name")
            checks = dict(args.check_intervals)
            if len(checks) != len(args.check_intervals):
                parser.error("check each study at most once")
            controls = dict(args.control)
            if len(controls) != len(args.control):
                parser.error("give at most one control per study")
            pairs = {name: folders for name, *folders in args.live}
            if len(pairs) != len(args.live):
                parser.error("give at most one live comparison per study")
            save_json(args.out, compact(groups, checks, controls, pairs))
    except (ValueError, OSError, KeyError, TypeError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
