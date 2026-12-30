"""Prescribed section motion on the same static geometry as tools.grid_phase.

List or run individual tests. Each call to run starts a fresh flow. This is an
open-loop fluid diagnostic: the trajectory never depends on the reactions.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from terra.mount import RigidVolume
from terra.output import Run, save_json, sha256
from terra.profile import sharp_skin
from terra.sharp import LinkBoundary
from terra.wing import _astra_sources, _flow_slice, astra_module, wetted_surface
from tools.grid_phase import CHORD, PIVOT, case, section

B = CHORD / 2
AXIS = PIVOT * CHORD
METHODS = ("roma", "sharp", "bao5")
MOTIONS = {"heave": (1, 0), "pitch": (0, 1), "both": (0.5j, 1)}
BASE = 0.0005


@dataclass(frozen=True)
class Experiment:
    n: int
    speed: int
    method: str
    motion: str
    amplitude: float = BASE
    offset: float = 0.0
    pilot: bool = False

    @property
    def period(self):
        target = {6: 15, 9: 14}[self.speed]
        return round(self.n * self.speed / (target * 0.06 * CHORD))

    @property
    def hold(self):
        return 0 if self.pilot else 200 * self.n  # 12 chord transits

    @property
    def steps(self):
        return 1024 if self.pilot else self.hold + 6 * self.period

    def config(self):
        wall = "sharp" if self.method == "sharp" else "diffuse"
        config = case(self.n, self.speed, wall, self.offset)
        if self.method == "bao5":
            config["marker_kernel"] = self.method
        config.update(steps=self.steps)
        return dict(experiment=asdict(self), section=config, hold=self.hold, period=self.period)


def matrix(pilot=False):
    if pilot:
        return {
            f"pilot-{n}-{method}": Experiment(n, 9, method, "both", pilot=True)
            for n, method in [(24, m) for m in METHODS] + [(32, "sharp")]
        }
    tests = {}
    for tag, n, speed, amp, height in (
        ("base6", 24, 6, BASE, 0.0),
        ("base9", 24, 9, BASE, 0.0),
        ("fine9", 32, 9, BASE, 0.0),
        ("large9", 24, 9, 4 * BASE, 0.0),
        ("shift9", 24, 9, BASE, 0.030),
    ):
        for method in METHODS:
            for motion in ("heave", "pitch"):
                key = f"{tag}-{method}-{motion}"
                tests[key] = Experiment(n, speed, method, motion, amp, height)
    # Held out of the two-column transfer identification. Test the complex
    # superposition on a physical heave/pitch orbit without fitting a phase.
    for method in METHODS:
        tests[f"base9-{method}-both"] = Experiment(24, 9, method, "both")
    return tests


def trajectory(test, dt):
    """H=h/b positive down and theta in radians positive nose up, including t=0."""
    cycle = (np.arange(test.steps + 1) - test.hold) / test.period
    duration = dt * test.period
    w = 2 * np.pi / duration
    x = np.clip(cycle, 0, 1)
    r = x**3 * (10 - 15 * x + 6 * x**2)
    dr = 30 * x**2 * (1 - x) ** 2 / duration
    ddr = 60 * x * (1 - x) * (1 - 2 * x) / duration**2
    # Imaginary part of exp(+i omega t). A positive imaginary amplitude
    # gives a cosine, ahead of the sine by a quarter cycle.
    carrier = test.amplitude * np.exp(2j * np.pi * cycle[:, None]) * MOTIONS[test.motion]
    q = r[:, None] * carrier.imag
    v = dr[:, None] * carrier.imag + w * r[:, None] * carrier.real
    a = (ddr - w**2 * r)[:, None] * carrier.imag + 2 * w * dr[:, None] * carrier.real
    return q, v, a


def kinematics(reference, q, v):
    """Exact rigid rotation about a translating elastic axis."""
    cs, sn = np.cos(q[1]), np.sin(q[1])
    x, z = reference[:, 0] - AXIS, reference[:, 2]
    dx, dz = cs * x + sn * z, cs * z - sn * x
    pos = reference.copy()
    pos[:, 0], pos[:, 2] = AXIS + dx, dz - B * q[0]
    velocity = np.zeros_like(reference)
    velocity[:, 0], velocity[:, 2] = v[1] * dz, -B * v[0] - v[1] * dx
    return pos, velocity


def resultant(pos, force, plunge):
    """SI lift and positive nose-up moment about the instantaneous pivot."""
    return force[:, 2].sum(), (
        (pos[:, 2] + B * plunge) @ force[:, 0] - (pos[:, 0] - AXIS) @ force[:, 2]
    )


def interior(mesh, rho):
    """Co-moving fluid mass, reference first moments, and pivot inertia."""
    mass = RigidVolume(mesh, rho).fluid_inertia[::3, ::3]
    x, z = mesh.points[:, 0] - AXIS, mesh.points[:, 2]
    weights = mass @ np.ones(len(x))
    return np.array([weights.sum(), x @ weights, z @ weights, x @ (mass @ x) + z @ (mass @ z)])


def inertia_load(moments, q, v, a):
    """Add integral of rho times rigid acceleration for the diffuse surface only."""
    m, mx, mz, inertia = moments
    cs, sn = np.cos(q[:, 1]), np.sin(q[:, 1])
    first_x, first_z = cs * mx + sn * mz, cs * mz - sn * mx
    lift = -m * B * a[:, 0] - first_x * a[:, 1] - first_z * v[:, 1] ** 2
    moment = inertia * a[:, 1] + first_x * B * a[:, 0]
    return np.column_stack((lift, moment))


def run(test, path):
    config = test.config()
    s = section(config["section"])
    mesh = s.structural_geometry
    sharp = s.wall == "sharp"
    skin = sharp_skin(mesh, s) if sharp else wetted_surface(mesh, s.marker_dx * s.dx)
    astra = astra_module()
    q, v, _ = trajectory(test, s.dt)
    samples = np.linspace(1, test.steps, 9, dtype=int)
    peaks = {}
    frames = []
    with Run(path, config) as output, astra.Flow(**s.flow_options) as flow:
        wall = LinkBoundary(flow, skin, periodic=True) if sharp else flow
        output.metadata.update(
            driver_sha256=sha256(__file__),
            astra_sha256=_astra_sources(astra, s),
            astra=flow.config,
            frequency_Hz=1.0 / (s.dt * test.period),
            area_m2=s.dx * CHORD,
            markers=skin.count,
        )
        old_x = skin.reference
        old_f = np.zeros_like(old_x)
        for i in range(1, test.steps + 1):
            if i <= test.hold:
                x, vel = skin.reference, np.zeros_like(old_x)
            else:
                x, vel = kinematics(skin.reference, q[i], v[i])
            try:
                force = wall.trial(x, vel, skin.area)
                wall.commit()
            except BaseException:
                wall.rollback()
                raise
            lift, moment = resultant(x, force, q[i, 0])
            diag = flow.diagnostics()
            output.record(
                dict(
                    step=i,
                    time_s=flow.time,
                    h_m=B * q[i, 0],
                    theta_rad=q[i, 1],
                    drag_N=force[:, 0].sum(),
                    lift_N=lift,
                    moment_Nm=moment,
                    ib_body_J=diag["ib_body_work"],
                    wall_work_J=0.5 * np.sum((old_f + force) * (x - old_x)),
                    **(
                        dict(
                            solid_sites=diag["solid_sites"],
                            covered=diag["covered_sites"],
                            uncovered=diag["uncovered_sites"],
                            fallback=diag["fallback_links"],
                            mass_error_kg=diag["wall_mass_error"],
                        )
                        if sharp
                        else dict(slip_rms_m_s=diag["slip_rms"])
                    ),
                )
            )
            if i in samples:
                _, extra = _flow_slice(flow, s)
                for key, value in extra.items():
                    peaks[key] = max(peaks.get(key, 0.0), float(value))
                frames.append(skin.distribute(force))
            old_x, old_f = x, force
        np.savez_compressed(path / "samples.npz", points=mesh.points, step=samples, force=frames)
        summary = dict(sampled=peaks, steps=flow.step, samples_sha256=sha256(path / "samples.npz"))
        save_json(path / "summary.json", summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="use short timing cases only")
    parser.add_argument("--run", help="run this named case, otherwise list names")
    parser.add_argument("--out", type=Path, help="root of new per-case folders")
    args = parser.parse_args()
    tests = matrix(args.pilot)
    if not args.run:
        print("\n".join(tests))
        return
    if args.run not in tests or args.out is None:
        parser.error("choose a listed case and supply --out")
    print(run(tests[args.run], args.out / args.run))


if __name__ == "__main__":
    main()
