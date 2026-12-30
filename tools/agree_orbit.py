"""AGREE v2 prescribed-angle section and independent static pressure controls.

Pass --pilot to time a deliberately abbreviated startup without scoring it.
See docs/agree.md for the protocol and the approximations involved.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from terra.wing import _astra_sources
from tools import agree_data as ag

CASES = ("orbit", "static4", "static16", "static20")
REFLECT = np.array([1.0, 1.0, -1.0])
HISTORY = (
    "angle_rad",
    "rate_rad_s",
    "CL",
    "CD",
    "CM_ea",
    "CM_quarter",
    "work_J",
    "work_defect_J",
    "mirror_dCL",
    "mirror_dCD",
    "mirror_dCM",
    "links",
    "fallback",
    "covered",
    "uncovered",
    "wall_mass_error_kg",
)
PRESSURE = (
    "step",
    "CL_extrap",
    "CD_extrap",
    "CM_quarter_extrap",
    "CL_near",
    "CD_near",
    "CM_quarter_near",
)
CHECKS = (
    "step",
    "max_lattice_Mach",
    "max_abs_density_fraction",
    "wall_normal_rms_over_U",
    "wall_normal_max_over_U",
)


@dataclass(frozen=True)
class Case:
    name: str
    n: int
    domain: str
    pilot: bool = False
    harmonics: int = 5
    registration: float = 0.0
    lattice_speed: float = 0.05

    def __post_init__(self):
        if self.name not in CASES or self.domain not in ("tunnel", "wide"):
            raise ValueError("unrecognized condition or domain")
        if not isinstance(self.n, int) or self.n < 20 or self.n % 10:
            raise ValueError("n must be a multiple of ten, at least 20")
        if self.harmonics not in (1, 5) or (self.harmonics != 5 and not self.moving):
            raise ValueError("one harmonic is only a control on the prescribed orbit")
        if self.registration not in (0.0, 0.5) or not 0.02 <= self.lattice_speed <= 0.05:
            raise ValueError("invalid half-cell offset or speed")

    @property
    def moving(self):
        return self.name == "orbit"

    @property
    def tunnel(self):
        return self.domain == "tunnel"

    @property
    def speed(self):
        return ag.SPEED if self.moving else ag.STATIC_U

    @property
    def h(self):
        return ag.CHORD / self.n

    @property
    def period(self):
        # Even step count gives exact complete periods and half-periods.
        return 2 * math.ceil(self.speed / (2 * ag.FREQ * self.h * self.lattice_speed))

    @property
    def dt(self):
        return (
            1 / (ag.FREQ * self.period) if self.moving else self.h * self.lattice_speed / self.speed
        )

    @property
    def hold(self):
        return math.ceil(20 * ag.CHORD / (self.speed * self.dt))

    @property
    def production_steps(self):
        return self.hold + (9 * self.period if self.moving else self.hold)

    @property
    def steps(self):
        return 320 if self.pilot else self.production_steps

    @property
    def q(self):
        return 0.5 * ag.RHO * self.speed**2

    def options(self):
        x0, length, height = (-2.5, 7.5, 2 * ag.WIDTH) if self.tunnel else (-4, 12, 12 * ag.CHORD)
        z0 = -ag.WIDTH / 2 if self.tunnel else -height / 2
        return dict(
            shape=(round(length * self.n) + 1, 1, round(height / self.h)),
            dx=self.h,
            dt=self.dt,
            rho=ag.RHO,
            nu=ag.NU,
            velocity=(self.speed, 0, 0),
            origin=(x0 * ag.CHORD, self.h / 2, z0 + (0.5 + self.registration) * self.h),
            cs=0.16,
            boundary="radiation",
            collision="recursive",
            threads=1,
            ramp_steps=128 if self.pilot else self.hold // 2,
        )


def waveform(c, ref):
    """Position and exact derivative at each committed time including t=0."""
    if not c.moving:
        angle = np.deg2rad(ref.static[int(c.name[6:])][0])
        return np.full(c.steps + 1, angle), np.zeros(c.steps + 1)
    coeff = ag.fit_angle(ref.angle, c.harmonics)
    steps = np.arange(c.steps + 1) - (0 if c.pilot else c.hold)
    angle, rate, _ = ag.evaluate(coeff, 2 * np.pi * (steps % c.period) / c.period)
    if c.pilot:
        return angle, rate
    x = np.clip(steps / c.period, 0, 1)
    ramp = x**3 * (10 + x * (-15 + 6 * x))
    slope = 30 * x**2 * (1 - x) ** 2 * ag.FREQ
    deviation = angle - coeff[0].real
    return coeff[0].real + ramp * deviation, ramp * rate + slope * deviation


def rotate(xz, angle):
    """+y rotation about elastic axis. Nose up is positive."""
    co, si = math.cos(angle), math.sin(angle)
    return xz @ np.array([[co, -si], [si, co]])


def quarter(angle):
    return rotate(ag.CHORD * (np.array([0.25, 0.0]) - ag.EA), angle)


class Section:
    def __init__(self, c, normalized):
        self.h = c.h
        self.tunnel = c.tunnel
        self.relative = ag.CHORD * (normalized - ag.EA)
        n = len(normalized)
        i = np.arange(n)
        j = (i + 1) % n
        tri = np.vstack((np.stack((i, i + n, j + n), axis=1), np.stack((i, j + n, j), axis=1)))
        self.faces = np.vstack((tri, tri[:, ::-1] + 2 * n)) if self.tunnel else tri

    def state(self, angle, rate):
        n = len(self.relative)
        x, z = rotate(self.relative, angle).T
        p = np.empty((n * 2, 3))
        p[:n, 0], p[:n, 1], p[:n, 2] = x, 0, z
        p[n:] = p[:n]
        p[n:, 1] = self.h
        v = np.zeros_like(p)
        v[:, 0], v[:, 2] = rate * p[:, 2], -rate * p[:, 0]
        if self.tunnel:
            p = np.vstack((p, p * REFLECT + [0, 0, ag.WIDTH]))
            v = np.vstack((v, v * REFLECT))
        return p, v


def torque(points, force):
    return points[:, 2] @ force[:, 0] - points[:, 0] @ force[:, 2]


def loads(c, p, f, angle, rate, diag):
    """Compare reflected and original reactions before forming a per-body mean."""
    count = 2 if c.tunnel else 1
    size = len(p) // count
    body = p[:size]
    normalizer = c.q * ag.CHORD * c.h
    if c.tunnel:
        mirror = f[size:] * REFLECT
        diff = f[:size] - mirror
        dcl = diff[:, 2].sum() / normalizer
        dcd = diff[:, 0].sum() / normalizer
        dcm = torque(body, diff) / (normalizer * ag.CHORD)
        force = 0.5 * (f[:size] + mirror)
    else:
        dcl = dcd = dcm = 0.0
        force = f
    mz = torque(body, force)
    fx, fz = force[:, 0].sum(), force[:, 2].sum()
    qx, qz = quarter(angle)
    cm = mz / (ag.CHORD * normalizer)
    cm_q = (mz - qz * fx + qx * fz) / (ag.CHORD * normalizer)
    work = diag["ib_body_work"] * ag.SPAN / (count * c.h)
    defect = work - mz * rate * c.dt * ag.SPAN / c.h
    if abs(defect) > 1e-10 * (1 + abs(work)):
        raise ArithmeticError("elastic-axis power disagrees with integrated wall work")
    return (
        angle,
        rate,
        fz / normalizer,
        fx / normalizer,
        cm,
        cm_q,
        work,
        defect,
        dcl,
        dcd,
        dcm,
        diag["links"],
        diag["fallback_links"],
        diag["covered_sites"],
        diag["uncovered_sites"],
        diag["wall_mass_error"],
    )


def pressure_rule(xz, pivot, h, origin, mask):
    """Load linear maps on bilinear pressure samples, per unit span.

    Two Gauss points on each panel. Outward normals are (dz,-dx)/ds.
    Offsets ensure the nearest four sites are outside a locally flat wall.
    Verify that explicitly against the voxel mask for the actual geometry.
    """
    edge = np.roll(xz, -1, axis=0) - xz
    normal = edge[:, ::-1] * [1.0, -1.0]
    unit = normal / np.linalg.norm(normal, axis=1)[:, None]
    gauss = 0.5 * (1 + np.array([-1, 1]) / np.sqrt(3))
    x = xz[:, None, :] + edge[:, None, :] * gauss[:, None]
    arm = x - pivot
    # df_x=-p dz and df_z=p dx. Coefficients are ordered L, D, M_y.
    weights = np.empty((*x.shape[:2], 3))
    weights[:, :, :2] = -0.5 * normal[:, None, ::-1]
    weights[:, :, 2] = arm[:, :, 1] * weights[:, :, 1] - arm[:, :, 0] * weights[:, :, 0]
    offset = h * np.array([1.5, 2.5])[:, None, None, None]
    continuous = (x + offset * unit[:, None, :] - np.asarray(origin)[[0, 2]]) / h
    base = np.floor(continuous).astype(int)
    corners = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    ij = base[..., None, :] + corners
    fraction = continuous - base
    interp = np.prod(np.where(corners, fraction[..., None, :], 1 - fraction[..., None, :]), axis=-1)
    xk = ij.reshape(-1, 2)
    sites = np.column_stack((xk[:, 0], np.zeros(len(xk), int), xk[:, 1]))
    if np.any(sites < 0) or np.any(sites >= mask.shape) or mask[tuple(sites.T)].any():
        raise ValueError("pressure sampling stencil outside the fluid")
    unique, inverse = np.unique(sites, return_inverse=True, axis=0)
    coeff = (interp[..., None] * weights[:, :, None, :]).reshape(2, -1, 3)
    maps = np.zeros((2, len(unique), 3))
    for inverse_row, basis, co in zip(inverse.reshape(2, -1), maps, coeff):
        np.add.at(basis, inverse_row, co)
    return unique, maps


def pressure_sample(c, flow, rule):
    sites, maps = rule
    pressure = flow.probes(sites)["pressure"]
    near, far = np.einsum("jiq,i->jq", maps, pressure) / (
        c.q * ag.CHORD * np.array([1.0, 1.0, ag.CHORD])
    )
    return flow.step, *(2.5 * near - 1.5 * far), *near


def checks(c, flow):
    fields = flow.fields()
    ux = fields["velocity"][:, 0]
    mach = np.sqrt(3.0 * np.max(np.sum(ux**2, axis=-1))) * c.dt / c.h
    rho = fields["density"]
    density_error = np.max(abs(rho[~flow.solid_mask()] / ag.RHO - 1))
    rms = peak = 0.0
    if c.tunnel:
        # Two walls, at the periodic seam and half a period from it.
        indices = np.array([0, ux.shape[1] // 2])
        if c.registration:
            w = ux[:, indices - 1, 2]
        else:
            w = (ux[:, indices - 1, 2] + ux[:, indices, 2]) / 2
        rms, peak = (np.mean(w**2) ** 0.5 / c.speed, np.max(abs(w)) / c.speed)
    return flow.step, mach, density_error, rms, peak


def run(c, directory, data=ag.DATA):
    import astra_les as astra

    start = time.perf_counter()
    ref = ag.reference(data)
    wall = Section(c, ref.vertices)
    angle, rate = waveform(c, ref)
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=False)
    opt = c.options()
    meta = dict(
        case=asdict(c),
        flow=opt,
        source_sha256=ag.HASHES,
        driver_sha256={p.name: sha256(p) for p in (Path(__file__), Path(ag.__file__))},
        astra_sha256=_astra_sources(astra),
        period=c.period if c.moving else None,
        hold=c.hold,
        production_steps=c.production_steps,
        completed=False,
        steps=c.steps,
        q_Pa=c.q,
        reynolds=c.speed * ag.CHORD / ag.NU,
        shape=ref.shape,
        grid_bytes=astra.Flow.grid_bytes(opt["shape"], opt["boundary"]),
    )
    save_json(path / "meta.json", meta)
    history = np.empty((c.steps, len(HISTORY)))
    pressure = []
    field_checks = []
    with astra.Flow(**opt) as flow:
        p, _ = wall.state(angle[0], rate[0])
        flow.set_surface(p, wall.faces, periodic_y=True)
        if not c.moving:
            rule = pressure_rule(
                p[: len(ref.vertices), ::2], quarter(angle[0]), c.h, flow.origin, flow.solid_mask()
            )
        began = time.perf_counter()
        for step in range(1, c.steps + 1):
            p, v = wall.state(angle[step], rate[step])
            force = flow.trial_surface(p, v)
            flow.commit()
            history[step - 1] = loads(c, p, force, angle[step], rate[step], flow.diagnostics())
            if not c.moving and step % (c.n // 2) == 0:
                pressure.append(pressure_sample(c, flow, rule))
            if step % (10 * c.n) == 0 or step == c.steps:
                field_checks.append(checks(c, flow))
            if step % 5000 == 0:
                print(f"{step}/{c.steps} steps, {time.perf_counter() - began:.1f} s", flush=True)
        elapsed = time.perf_counter() - began
    series = dict(
        history=history,
        pressure=np.asarray(pressure).reshape(-1, len(PRESSURE)),
        checks=np.asarray(field_checks),
    )
    if not all(np.isfinite(arr).all() for arr in series.values()):
        raise ArithmeticError("nonfinite output")
    np.savez(path / "series.npz", **series)
    meta.update(
        completed=True,
        setup_s=began - start,
        elapsed_s=elapsed,
        projected_production_s=elapsed * c.production_steps / c.steps,
        peak_sampled_Mach=max(row[1] for row in field_checks),
        peak_sampled_density_error=max(row[2] for row in field_checks),
        peak_sampled_wall_leak_over_U=max(row[4] for row in field_checks),
        max_abs_mirror_dCL=np.max(abs(history[:, HISTORY.index("mirror_dCL")])),
        max_abs_work_defect_J=np.max(abs(history[:, HISTORY.index("work_defect_J")])),
        history_columns=HISTORY,
        pressure_columns=PRESSURE,
        checks_columns=CHECKS,
        series_sha256=sha256(path / "series.npz"),
    )
    save_json(path / "meta.json", meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=CASES)
    parser.add_argument("n", type=int, help="cells per chord, multiple of ten")
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=ag.DATA)
    parser.add_argument("--pilot", action="store_true", help="320 timing steps, no scoring")
    parser.add_argument("--domain", choices=("wide", "tunnel"))
    parser.add_argument("--registration", type=float, choices=(0.0, 0.5), default=0.0)
    parser.add_argument("--harmonics", type=int, choices=(1, 5), default=5)
    parser.add_argument("--lattice-speed", type=float, default=0.05)
    args = parser.parse_args()
    domain = args.domain or ("tunnel" if args.name == "orbit" else "wide")
    c = Case(
        args.name, args.n, domain, args.pilot, args.harmonics, args.registration, args.lattice_speed
    )
    meta = run(c, args.output, args.data)
    print(
        f"{args.output} {meta['elapsed_s']:.3f} s for {c.steps} steps, "
        f"projected {meta['projected_production_s']:.1f} s for {c.production_steps}"
    )


if __name__ == "__main__":
    main()
