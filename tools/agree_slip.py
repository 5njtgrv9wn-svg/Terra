"""Experimental AGREE slip-tunnel control for a single pinned ASTRA build.

Apply specular reflection at the physical walls after every step, with two
nonphysical halos for the direction-split outlet. No model/library changes
or restart files. This research driver uses a private in-memory state ABI.
See docs/agree-slip.md before attempting a local rebuild.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from terra.wing import _astra_sources
from tools import agree_analysis as report
from tools import agree_data as ag
from tools import agree_orbit as driver

LIBRARY = "e3ea92e0ca214681cf7136b583860594d44ce5da7d01ab8e000eff93f0f689bc"
SOURCES = "9b4dc4a43b50e7b9a68e4d4b8c3afa3b98ab2d84090b3303d9121899819d3cc8"
HALO = 2
ACTIVE = slice(HALO, -HALO)
# ASTRA H lattice.h, directions opposite in z share x and y. Leave the
# zero velocity, all z-tangential populations, and scalar viscosity alone.
D = np.array(
    [
        (0, 0, 0),
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
        (1, 1, 0),
        (-1, -1, 0),
        (1, -1, 0),
        (-1, 1, 0),
        (1, 0, 1),
        (-1, 0, -1),
        (1, 0, -1),
        (-1, 0, 1),
        (0, 1, 1),
        (0, -1, -1),
        (0, 1, -1),
        (0, -1, 1),
    ]
)
FLIP = np.r_[[(D == d).all(axis=1).nonzero()[0][0] for d in D * [1, 1, -1]], 19]
POS, NEG = [np.nonzero(D[:, 0] == sign)[0] for sign in (1, -1)]
CHECKS = (*driver.CHECKS, "gas_kg", "flux_kg", "mass_defect_kg", "volume_m3")


def guarded(astra, library):
    """Require exact source and binary identities before using the private ABI."""
    sources = _astra_sources(astra)
    tree = sources.copy()
    digest = tree.pop("build/libastra_les.so")
    base = Path(astra.__file__).resolve().parent
    header = "../solver/physics/types.h"
    tree[header] = sha256(base / header)
    payload = json.dumps(tree, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(payload).hexdigest() != SOURCES or digest != library:
        raise ValueError("require ASTRA f8b988c and the exact pinned library digest")
    if astra._ABI != 4 or astra._STATE_FIELDS != 20 or np.dtype(np.float64).itemsize != 8:
        raise ValueError("incompatible ASTRA state dimensions")
    lib = astra._library()
    if (
        lib.astra_les_abi() != 4
        or Path(lib._name).resolve() != (base / "build/libastra_les.so").resolve()
    ):
        raise ValueError("unexpected ASTRA native library")
    # Check the field, site and direction order independently against
    # nonuniform equilibrium populations with nonzero x,y,z velocities.
    with astra.Flow(
        (7, 3, 9),
        dx=1.0,
        dt=1.0,
        nu=0.07,
        rho=1.0,
        boundary="periodic",
        collision="regularized",
        velocity=(0.0, 0.0, 0.0),
        threads=1,
    ) as probe:
        rng = np.random.default_rng(281)
        u = rng.uniform(-0.035, 0.035, (*probe.shape, 3))
        rho = rng.uniform(0.998, 1.002, probe.shape)
        probe.initialize(u, rho)
        out = np.full((20, *probe.shape), np.nan)
        lib.astra_les_checkpoint(probe._handle, astra._ptr(out))
        eu = D @ np.moveaxis(u, -1, 0).reshape(3, -1)
        eu = eu.reshape((19, *probe.shape))
        w = np.repeat([1 / 3, 1 / 18, 1 / 36], [1, 6, 12])[:, None, None, None]
        f = w * rho * (1 + 3 * eu + 4.5 * eu**2 - 1.5 * (u * u).sum(-1))
        if not np.allclose(out[:19], f, rtol=0, atol=5e-16) or np.any(out[19]):
            raise ValueError("ASTRA lattice field order or equilibrium mismatch")
    return sources


def options(c):
    if c != driver.Case("orbit", c.n, "tunnel", c.pilot) or c.n not in (40, 80):
        raise ValueError("use the unshifted nominal 40/c or 80/c AGREE orbit")
    opt = c.options()
    nx, ny, nz = opt["shape"]
    if nz % 2:
        raise ValueError("tunnel must span an integer number of cells")
    opt["shape"] = (nx, ny, nz // 2 + 2 * HALO)
    x, y, z = opt["origin"]
    opt["origin"] = (x, y, z - HALO * c.h)
    z_phys = opt["origin"][2] + (HALO + np.arange(nz // 2)) * c.h
    walls = [z_phys[0] - c.h / 2, z_phys[-1] + c.h / 2]
    if not np.allclose(walls, ag.WIDTH * np.array([-0.5, 0.5]), rtol=0, atol=1e-14):
        raise ValueError("slip planes displaced")
    return opt


def reflect(state):
    """Write only halo populations. Inner lower ghost k=1 reflects k=2."""
    state[..., :2] = state[FLIP, ..., 3:1:-1]
    state[..., -2:] = state[FLIP, ..., -3:-5:-1]


def net_flux(state):
    """Signed streamed mass into the block excluding both x-end planes.

    Tangential streaming of the obliques at a slip corner remains a
    permutation of the physical z rows, once the ghost directions flip.
    """
    return np.sum(state[POS, 0, :, ACTIVE] - state[NEG, 1, :, ACTIVE]) + np.sum(
        state[NEG, -1, :, ACTIVE] - state[POS, -2, :, ACTIVE]
    )


class Tunnel:
    """Enforce a slip exterior after a commit. Private to this experiment."""

    def __init__(self, flow, astra, library=LIBRARY):
        guarded(astra, library)
        if type(flow) is not astra.Flow or flow.shape[1] != 1 or flow.shape[2] < 10:
            raise ValueError("expected one unrefined span plane")
        self.flow = flow
        self.state = np.empty((20, *flow.shape))
        self.ptr = astra._ptr(self.state)
        self.check = astra._check
        self.step = -1
        self.flux = 0.0

    def update(self, *, verify=False):
        f = self.flow
        with f._lock:
            f._ensure_open()
            if f.step != self.step + 1 or f._pending is not None:
                raise RuntimeError("reflect only at step zero and after each accepted step")
            f._lib.astra_les_checkpoint(f._handle, self.ptr)
            active = self.state[..., ACTIVE]
            if verify:
                original = active.copy()
            reflect(self.state)
            self.flux += net_flux(self.state)
            self.check(f._lib.astra_les_restore(f._handle, self.ptr))
            self.step = f.step
            if verify:
                f._lib.astra_les_checkpoint(f._handle, self.ptr)
                if (
                    not np.array_equal(original.view(np.uint64), active.view(np.uint64))
                    or not np.array_equal(self.state[..., :2], self.state[FLIP, ..., 3:1:-1])
                    or not np.array_equal(self.state[..., -2:], self.state[FLIP, ..., -3:-5:-1])
                ):
                    raise ArithmeticError("interior change or incomplete ghost update")

    def sample(self, c, diag):
        """Gas balance includes geometric volume and physical x-boundary flux."""
        f = self.flow
        fields = f.fields()
        mask = f.solid_mask()
        if (
            np.any(mask[:, :, :4])
            or np.any(mask[:, :, -4:])
            or diag["surface_reference_density"] != f.rho
        ):
            raise ValueError("body touches slip stencil or reference density changed")
        rho = fields["density"]
        u = fields["velocity"]
        normal = (u[:, :, 1, 2] + u[:, :, 2, 2], u[:, :, -3, 2] + u[:, :, -2, 2])
        leak = 0.5 * np.asarray(normal) / c.speed
        mach = np.sqrt(3.0) * c.dt / c.h * np.max(np.linalg.norm(u[:, :, ACTIVE], axis=-1))
        drho = rho[1:-1, :, ACTIVE] - f.rho
        excess = np.sum(drho, where=~mask[1:-1, :, ACTIVE]) * c.h**3
        volume = diag["solid_volume"]
        gas = f.rho * (drho.size * c.h**3 - volume) + excess
        # Exclude the most recent post-collision flux. It enters next step.
        inflow = (self.flux - net_flux(self.state)) * f.rho * c.h**3
        if self.step == 0:
            self.initial = gas
        defect = gas - self.initial - inflow
        deviation = np.max(
            np.abs(rho[:, :, ACTIVE] / f.rho - 1), where=~mask[:, :, ACTIVE], initial=0
        )
        return (
            f.step,
            mach,
            deviation,
            report.rms(leak),
            np.abs(leak).max(),
            gas,
            inflow,
            defect,
            volume,
        )


def run(baseline, destination, *, pilot=False, library=LIBRARY, data=ag.DATA):
    import astra_les as astra

    identity = guarded(astra, library)
    ref = ag.reference(data)
    c, prior = report.checked(baseline, ref)[:2]
    driver_hash = {p.name: sha256(p) for p in (Path(ag.__file__), Path(driver.__file__))}
    if identity != prior["astra_sha256"] or driver_hash != prior["driver_sha256"]:
        raise ValueError("must replay the same driver and native build")
    c = replace(c, pilot=pilot)
    opt = options(c)
    # Use a single body for both geometry and dimensional load integration.
    single = replace(c, domain="wide")
    section = driver.Section(single, ref.vertices)
    angle, rate = driver.waveform(c, ref)
    path = Path(destination)
    path.mkdir(parents=True, exist_ok=False)
    meta = dict(
        completed=False,
        case=asdict(c),
        flow=opt,
        baseline_series_sha256=prior["series_sha256"],
        astra_sha256=identity,
        driver_sha256=driver_hash,
        source_sha256=ag.HASHES,
        slip_sha256=sha256(__file__),
        source_tree_sha256=SOURCES,
        steps=c.steps,
        history_columns=driver.HISTORY,
        checks_columns=CHECKS,
        physical_walls_m=[-ag.WIDTH / 2, ag.WIDTH / 2],
        ghost_cells_per_side=HALO,
    )
    save_json(path / "meta.json", meta)
    history = np.empty((c.steps, len(driver.HISTORY)))
    checks = []
    with astra.Flow(**opt) as flow:
        points, _ = section.state(angle[0], rate[0])
        flow.set_surface(points, section.faces, periodic_y=True)
        bc = Tunnel(flow, astra, library)
        bc.update(verify=True)
        checks.append(bc.sample(c, flow.diagnostics()))
        start = time.perf_counter()
        for step in range(1, c.steps + 1):
            p, v = section.state(angle[step], rate[step])
            forces = flow.trial_surface(p, v)
            flow.commit()
            sample = step % (10 * c.n) == 0 or step == c.steps
            bc.update(verify=sample)
            diag = flow.diagnostics()
            history[step - 1] = driver.loads(single, p, forces, angle[step], rate[step], diag)
            if sample:
                checks.append(bc.sample(c, diag))
            if step % 5000 == 0:
                print(f"{step}/{c.steps} steps, {time.perf_counter() - start:.1f} s", flush=True)
        elapsed = time.perf_counter() - start
    if not np.isfinite(history).all() or not np.isfinite(checks).all():
        raise ArithmeticError("nonfinite slip data")
    np.savez(path / "series.npz", history=history, checks=np.asarray(checks))
    meta.update(
        completed=True,
        elapsed_s=elapsed,
        projected_s=elapsed * c.production_steps / c.steps,
        series_sha256=sha256(path / "series.npz"),
    )
    save_json(path / "meta.json", meta)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument(
        "--library-sha256",
        default=LIBRARY,
        help="Exact digest for a trusted local rebuild of the same sources",
    )
    p.add_argument("--data", type=Path, default=ag.DATA)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    result = run(
        args.baseline,
        args.destination,
        pilot=args.pilot,
        library=args.library_sha256,
        data=args.data,
    )
    print(
        f"{args.destination} {result['elapsed_s']:.3f} s for {result['steps']} steps, projected {result['projected_s']:.1f} s"
    )


if __name__ == "__main__":
    main()
