"""Generate input variants, without launching the solver.

For example, python tools/wing_matrix.py --out runs/inputs --levels 16 24 32
Use an existing run as a pilot with terra estimate FILE --pilot RUN.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def variant(original, *, n=None, slower=False, rigid=False, speed=None, threads=None, **changes):
    """Hold physical time, ramp duration and gust units fixed on refinement."""
    c = dict(original)
    n = c["cells_per_chord"] if n is None else n
    speed = c["speed_m_s"] if speed is None else speed
    if speed <= 0 or n < 4:
        raise ValueError("use a positive speed and at least four cells per chord")
    scale = n / c["cells_per_chord"] * speed / c["speed_m_s"]
    if slower:
        c["lattice_speed"] /= 2.0
        scale *= 2.0
    if threads:
        c["threads"] = threads
    c.update(cells_per_chord=n, speed_m_s=speed)
    for key in ("steps", "ramp_steps", "checkpoint_every"):
        if key in c:
            c[key] = round(c[key] * scale)
    if rigid:
        c["kind"] = "rigid-wing"
        for k in (
            "modes",
            "material",
            "zeta_first",
            "controls",
            "displaced_mass",
            "checkpoint_every",
            "mount",
            "mechanics",
            "enrich",
            "enhanced_strain",
        ):
            c.pop(k, None)
    c.update(changes)
    return c


def matrix(levels, speeds, threads, boundary=None, collision=None, wall=None):
    def read(name):
        return json.loads((ROOT / "cases" / (name + ".json")).read_text())

    foil, ref, spring, section = (
        read(k) for k in ("wing", "wing-rigid", "wing-springs", "section")
    )
    results = {}
    for n in levels:

        def add(name, base, *, n=n, **kwargs):
            c = variant(base, n=n, threads=threads, **kwargs)
            if boundary is not None:
                c["boundary"] = boundary
            if collision is not None:
                c["collision"] = collision
            prefix = "rad-" if c.get("boundary") == "radiation" else ""
            if c.get("collision") == "recursive":
                prefix = "rec-" + prefix
            if wall == "sharp":
                c["wall"] = "sharp"
                if c["kind"] == "wing":
                    c["displaced_mass"] = False
                prefix = "sharp-" + prefix
            basename = f"{prefix}{name}-{n}"
            results[basename] = c
            pilot_steps = max(40, round(100 * 16 / n), c.get("wake_interval", 0) * 2)
            pilot = dict(c, steps=pilot_steps, snapshots=2)
            if "checkpoint_every" in pilot:
                pilot["checkpoint_every"] = 0
            results[f"pilot-{basename}"] = pilot

        add("gust", foil)
        add("rigid-gust", foil, rigid=True)
        add("gust-wake", foil, wake_interval=n)
        add("rigid-gust-wake", foil, rigid=True, wake_interval=n)
        add("gust-wake-no-sgs", foil, wake_interval=n, cs=0.0)
        add("gust-wake-large", foil, wake_interval=n, clearance=[2.5, 5.5, 1.75, 2.5])
        add("gust-wake-half-dt", foil, wake_interval=n * 2, slower=True)
        separated = dict(
            foil,
            steps=2 * foil["steps"],
            alpha_deg=14.0,
            gust_amplitude_m_s=0.0,
            gust_frequency_Hz=0.0,
        )
        for rigid in [False, True]:
            label = "separated-wake" + ("-rigid" if rigid else "")
            add(label, separated, wake_interval=n, rigid=rigid)
            add(label + "-half-dt", separated, wake_interval=2 * n, slower=True, rigid=rigid)
            add(
                label + "-large",
                separated,
                wake_interval=n,
                clearance=[2.5, 5.5, 1.75, 2.5],
                rigid=rigid,
            )
            if wall == "sharp":
                add(label + "-skin", separated, wake_interval=n, skin_panels=96, rigid=rigid)
        add("steady-inlet", foil, gust_amplitude_m_s=0.0, gust_frequency_Hz=0.0)
        # Only the inlet is held steady. Separated flow can remain unsteady.
        # Allow at least twice as long for wake development as in the gust run.
        add(
            "incidence-14",
            dict(foil, steps=2 * foil["steps"]),
            alpha_deg=14.0,
            gust_amplitude_m_s=0.0,
            gust_frequency_Hz=0.0,
        )
        add(
            "incidence-14-rigid",
            dict(foil, steps=2 * foil["steps"]),
            alpha_deg=14.0,
            gust_amplitude_m_s=0.0,
            gust_frequency_Hz=0.0,
            rigid=True,
        )
        add("gust-half-dt", foil, slower=True)
        add("gust-slow-start", foil, ramp_steps=round(3200 * n / 16))
        add("gust-ordinary", foil, enhanced_strain=False)
        add("gust-finite", foil, mechanics="finite", enrich=2)
        add("gust-ordinary-refined", foil, shape=[18, 40, 8], enhanced_strain=False)
        add("gust-finite-refined", foil, shape=[18, 40, 8], mechanics="finite", enrich=2)
        add("gust-finite-rich", foil, mechanics="finite", enrich=3)
        add("composite", read("wing-composite"))
        add("gust-length", foil, clearance=[1.5, 5.5, 1.0, 1.5])
        add("gust-large", foil, clearance=[2.5, 5.5, 1.75, 2.5])
        add("gust-wide", foil, clearance=[1.5, 5.5, 1.75, 2.5])
        add("gust-spacing", foil, cosine=0.35)
        add("gust-half-cell", foil, offset_dx=0.5)
        add("gust-refined-solid", foil, shape=[18, 30, 8])
        add("gust-modes", foil, modes=20)
        add(
            "gust-tighter",
            foil,
            controls=dict(
                foil["controls"],
                rtol=1.0e-7,
                force_atol=1.0e-11,
                velocity_atol=1.0e-10,
                displacement_atol=1.0e-14,
            ),
        )
        add("gust-ib", foil, ib_iterations=12)
        add("gust-no-sgs", foil, cs=0.0)
        add("fixed-re1000", ref)
        add("fixed-re1000-large", ref, clearance=[4.5, 14.5, 3.0, 5.0])
        add("fixed-re1000-ib", ref, ib_iterations=15)
        add("fixed-re1000-half-dt", ref, slower=True)
        add("section", section)
        add("section-long", section, steps=round(section["steps"] * n / 8))
        add("section-half-cell", section, offset_dx=0.5)
        add("section-half-dt", section, slower=True)
        add("section-ib", section, ib_iterations=15)
        add("section-large", section, clearance=[4.5, 10.5, 1.75, 5.0])
        add("section-low", section, alpha_deg=5.0)
        add("section-tall", section, clearance=[2.5, 5.5, 1.75, 5.0])
        add("section-stretched", section, clearance=[4.5, 10.5, 1.75, 2.5])
        if wall == "sharp":
            add("section-skin", section, skin_panels=96)
            add("section-large-skin", section, skin_panels=96, clearance=[4.5, 10.5, 1.75, 5.0])
            add("fixed-re1000-skin", ref, skin_panels=96)
            add("gust-wake-skin", foil, skin_panels=96, wake_interval=n)
            add("rigid-gust-wake-skin", foil, skin_panels=96, rigid=True, wake_interval=n)
            add("gust-wake-skin48", foil, skin_panels=48, wake_interval=n)
            add("gust-wake-skin-refined", foil, skin_panels=96, wake_interval=n, shape=[18, 30, 8])
        for speed in speeds:
            add(f"spring-{speed:g}", spring, speed=speed)
            if wall == "sharp":
                for convention in ["endpoint", "impulse"]:
                    add(
                        f"spring-{speed:g}-{convention}",
                        spring,
                        speed=speed,
                        outer_time_scheme=convention,
                    )
                    add(
                        f"spring-{speed:g}-{convention}-half-dt",
                        spring,
                        speed=speed,
                        slower=True,
                        outer_time_scheme=convention,
                    )
            add(f"spring-{speed:g}-wake", spring, speed=speed, wake_interval=2 * n)
            for drive, load in [("torque", dict(nose_up_Nm=8e-5)), ("heave", dict(down_N=0.004))]:
                add(
                    f"spring-{speed:g}-{drive}",
                    spring,
                    speed=speed,
                    gust_amplitude_m_s=0.0,
                    gust_frequency_Hz=0.0,
                    gust_cycles=0,
                    root_pulse=dict(start_s=0.125, duration_s=0.025, **load),
                )
            add(f"spring-{speed:g}-rotating", spring, speed=speed, support_motion="rotating")
            add(
                f"spring-{speed:g}-rotating-tiny",
                spring,
                speed=speed,
                support_motion="rotating",
                gust_amplitude_m_s=spring["gust_amplitude_m_s"] * 0.1,
            )
            add(
                f"spring-{speed:g}-tiny",
                spring,
                speed=speed,
                gust_amplitude_m_s=spring["gust_amplitude_m_s"] * 0.1,
            )
            add(f"spring-{speed:g}-no-sgs", spring, speed=speed, cs=0.0)
            add(f"spring-{speed:g}-fine-solid", spring, speed=speed, shape=[24, 24, 6])
            add(f"spring-{speed:g}-offset", spring, speed=speed, offset_dx=0.5)
            add(
                f"spring-{speed:g}-no-gust",
                spring,
                speed=speed,
                gust_amplitude_m_s=0.0,
                gust_frequency_Hz=0.0,
                gust_cycles=0,
            )
            add(f"spring-{speed:g}-modes", spring, speed=speed, modes=12)
            add(f"spring-{speed:g}-long", dict(spring, steps=2 * spring["steps"]), speed=speed)
            add(
                f"spring-{speed:g}-small",
                spring,
                speed=speed,
                gust_amplitude_m_s=spring["gust_amplitude_m_s"] * 0.5,
            )
            add(f"spring-{speed:g}-large", spring, speed=speed, clearance=[2.5, 5.5, 1.75, 2.5])
            add(f"spring-{speed:g}-half-dt", spring, speed=speed, slower=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new case directory")
    p.add_argument("--levels", type=int, nargs="+", default=[16, 24, 32])
    p.add_argument("--speeds", type=float, nargs="+", default=[6.0, 9.0, 12.0])
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--boundary", choices=["open", "radiation"], default=None)
    p.add_argument("--collision", choices=["regularized", "recursive"], default=None)
    p.add_argument("--wall", choices=["diffuse", "sharp"], default="diffuse")
    args = p.parse_args()
    cases = matrix(args.levels, args.speeds, args.threads, args.boundary, args.collision, args.wall)
    args.out.mkdir(exist_ok=False, parents=True)
    for name, c in cases.items():
        (args.out / (name + ".json")).write_text(json.dumps(c, indent=2) + "\n")
    print(f"Wrote {len(cases)} candidate inputs to {args.out}. No runs started.")


if __name__ == "__main__":
    main()
