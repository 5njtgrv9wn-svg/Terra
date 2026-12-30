"""Reproduce the Sodja and Gjerek section inputs and compare responses.

Run `python tools/sodja.py` for dry and linear results. No solver is launched.
See docs/sodja.md for the experimental sources, conventions and caveats.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import linalg

from terra.flutter import Strips
from terra.response import pencil
from terra.wing import WingCase

CHORD, SPAN = 0.16, 0.36
B = CHORD / 2


@dataclass(frozen=True)
class Rig:
    """Whole apparatus in SI. Inertia and first moment are about the pivot."""

    pivot: float
    mass: float
    static: float
    inertia: float
    kh: float
    ch: float
    kt: float
    ct: float

    def matrices(self):
        m = np.array([[self.mass, self.static], [self.static, self.inertia]])
        return m, np.diag([self.kh, self.kt]), np.diag([self.ch, self.ct])


# Sodja et al., Tables 1 and 2. Eq. 1 gives J about the airfoil CG.
_SODJA = dict(
    pivot=0.064,
    mass=0.622 + 0.441,
    static=0.622 * (0.067 - 0.064),
    inertia=0.00192 + 0.622 * (0.067 - 0.064) ** 2,
    kh=710,
    ch=1.5,
)
RIGS = {
    1: Rig(**_SODJA, kt=1.65, ct=0.0066),
    2: Rig(**_SODJA, kt=3.14, ct=0.0035),
    # Gjerek et al., Fig. 7. Eq. 1 gives J directly about the pivot.
    "gjerek": Rig(
        pivot=0.040,
        mass=1.207 + 0.511,
        static=1.207 * 0.023,
        inertia=0.00192,
        kh=873,
        ch=0.8,
        kt=0.6,
        ct=0.0038,
    ),
}
MEASURED = {
    1: dict(speed_m_s=15.3, frequency_Hz=4.54, ratio=0.420, phase_deg=-22.6),
    2: dict(speed_m_s=22.7, frequency_Hz=5.08, ratio=0.415, phase_deg=-20.3),
    "gjerek": dict(speed_m_s=9.0),
}
ADJACENT = {
    1: {15.2: "decay", 15.4: "growth"},
    2: {22.5: "decay", 22.7: "constant"},
    "gjerek": {8.6: "decay", 9.0: "approximately constant", 9.6: "growth"},
}
SWEEP = {
    1: [8, 10, 12, 14, 15.2, 15.3, 15.4, 16],
    2: [13, 16, 18, 20, 22.5, 22.7, 23.5],
    "gjerek": [6, 8, 8.6, 9.0, 9.6, 10.5, 12],
}
# US Standard Atmosphere 1976, table 10. Not measured in this experiment.
RHO, NU = 1.225, 1.4607e-5


def support(config, rho=RHO):
    rig = RIGS[config]
    m, k, c = rig.matrices()
    w = np.sqrt(np.diag(k) / np.diag(m))
    zeta = np.diag(c) / (2 * np.diag(m) * w)
    return dict(
        x_ea=rig.pivot / CHORD,
        x_cg=(rig.pivot + rig.static / rig.mass) / CHORD,
        radius_b=np.sqrt(rig.inertia / rig.mass) / B,
        mass_ratio=rig.mass / (rho * np.pi * B**2 * SPAN),
        plunge_Hz=w[0] / (2 * np.pi),
        pitch_Hz=w[1] / (2 * np.pi),
        plunge_damping=zeta[0],
        pitch_damping=zeta[1],
    )


def case(
    config,
    *,
    section=True,
    speed=None,
    cells=16,
    lattice=0.06,
    duration=1.8,
    wall="diffuse",
    gust=0.03,
    rho=RHO,
):
    """Choose the speed independently of all material and support properties."""
    if config not in RIGS or wall not in ("sharp", "diffuse"):
        raise ValueError("invalid configuration or wall")
    if speed is None:
        speed = MEASURED[config]["speed_m_s"]
    if (
        not np.isfinite([speed, lattice, duration, gust, rho]).all()
        or speed <= 0
        or rho <= 0
        or cells < 8
        or type(cells) is not int
        or duration < 0.1
        or gust < 0
        or not 0 < lattice * np.hypot(1, gust / speed) <= 0.1
    ):
        raise ValueError("invalid speed, resolution, time, density or gust")
    dt = CHORD / cells * lattice / speed
    return dict(
        kind="wing",
        chord_m=CHORD,
        span_m=SPAN,
        alpha_deg=0.0,
        material=None,
        shape=[64, 1 if section else 24, 2],
        modes=0,
        zeta_first=0.0,
        mount=support(config, rho),
        section_only=section,
        displaced_mass=wall == "diffuse",
        wall=wall,
        rho_kg_m3=rho,
        nu_m2_s=NU,
        speed_m_s=speed,
        cells_per_chord=cells,
        boundary="radiation",
        collision="recursive",
        lattice_speed=lattice,
        clearance=[1.5, 3.5, 1.0, 1.5],
        cs=0.16,
        ib_iterations=4,
        steps=round(duration / dt),
        ramp_steps=round(0.08 / dt),
        gust_amplitude_m_s=gust,
        gust_frequency_Hz=10.0,
        gust_cycles=1,
        threads=1 if section else 5,
        snapshots=91,
        checkpoint_every=round(0.6 / dt),
        controls=dict(rtol=1e-5, omega=0.9, velocity_atol=1e-9, force_atol=1e-10),
    )


def _delta(values, observed):
    return dict(
        frequency_percent=100 * (values["frequency_Hz"] / observed["frequency_Hz"] - 1),
        ratio_percent=100 * (values["ratio"] / observed["ratio"] - 1),
        phase_deg=(values["phase_deg"] - observed["phase_deg"] + 180) % 360 - 180,
    )


def _strips(config, rho):
    """Assemble with generalized coordinates h/b and theta."""
    rig = RIGS[config]
    m, k, c = rig.matrices()
    scale = np.diag([B, 1.0])
    strips = Strips(
        b=B,
        a=rig.pivot / B - 1,
        rho=rho,
        M=scale @ m @ scale,
        K=scale @ k @ scale,
        C=scale @ c @ scale,
        H=[[1, 0]],
        P=[[0, 1]],
        weights=[SPAN],
    )
    return strips


def analytical(config, rho=RHO):
    """Exact-wake strip prediction from the dimensional rig, independent of the case."""
    m, k, c = RIGS[config].matrices()
    strips = _strips(config, rho)
    divergence = strips.divergence_speed()
    # Brackets use the static divergence or a dry time scale, never measured onset.
    if np.isfinite(divergence):
        low, high = 0.2 * divergence, 0.99 * divergence
    else:
        # For a quarter-chord pivot the static lift has zero moment.
        low = B * np.sqrt(linalg.eigvalsh(k, m)[0])
        high = 2 * low
        while high < 64 * low and strips.growth(high).real <= 0:
            high *= 2
    approx, root = strips.neutral(low, high)
    z = strips.dynamic_stiffness(root.speed, root.omega)
    r = -z[0, 0] / z[0, 1]
    values = dict(
        speed_m_s=root.speed,
        frequency_Hz=root.omega / (2 * np.pi),
        ratio=abs(r),
        phase_deg=np.angle(r, deg=True),
        reduced_frequency=root.k,
    )
    observed = MEASURED[config]
    delta = _delta(values, observed) if "frequency_Hz" in observed else {}
    delta["speed_percent"] = 100 * (root.speed / observed["speed_m_s"] - 1)
    return dict(
        configuration=config,
        rho_kg_m3=rho,
        mass=m.tolist(),
        stiffness=k.tolist(),
        damping=c.tolist(),
        dry_Hz=(np.sqrt(linalg.eigvalsh(k, m)) / (2 * np.pi)).tolist(),
        divergence_m_s=divergence if np.isfinite(divergence) else None,
        jones_m_s=approx.speed,
        theodorsen=values,
        conventional=observed,
        prediction_minus_experiment=delta,
    )


# Table 2 in the TU Delft manuscript. The complex coefficients are quoted
# directly to avoid recomputing them from separately rounded phase and norm.
REPORTED_MODES = {
    1: {"observed": (15.3, 4.54, 0.388 - 0.162j), "pfm": (15.2, 4.57, 0.408 - 0.229j)},
    2: {"observed": (22.7, 5.08, 0.389 - 0.144j), "pfm": (21.2, 5.11, 0.385 - 0.146j)},
}


def balance(config, speed, frequency, pitch, rho=RHO):
    """Required and modeled loads per unit normalized heave at a neutral mode.

    Loads are positive up and nose up about the pivot, integrated over the
    span. Transform the full dynamic stiffness back to N and N m before
    comparing components. A ratio can be complex because it retains phase.
    """
    s = 2j * np.pi * frequency
    m, k, c = RIGS[config].matrices()
    q = np.array([1.0, pitch])
    dry = (k + s * c + s * s * m) @ (q * [B, 1.0])
    z = _strips(config, rho).dynamic_stiffness(speed, s.imag)
    defect = z @ q / [B, 1.0]
    required = dry * [-1, 1]
    computed = (dry - defect) * [-1, 1]

    def pair(value):
        return [float(value.real), float(value.imag)]

    def measure(req, calc):
        return dict(
            required=pair(req),
            theodorsen=pair(calc),
            difference=pair(req - calc),
            required_over_theodorsen=pair(req / calc) if calc else None,
        )

    return dict(
        speed_m_s=speed,
        frequency_Hz=frequency,
        pitch_over_normalized_heave=pair(pitch),
        rho_kg_m3=rho,
        lift_N=measure(required[0], computed[0]),
        pivot_moment_Nm=measure(required[1], computed[1]),
    )


def reported_balance(config):
    r = analytical(config)["theodorsen"]
    terra = (
        r["speed_m_s"],
        r["frequency_Hz"],
        r["ratio"] * np.exp(1j * np.deg2rad(r["phase_deg"])),
    )
    return dict(
        configuration=config,
        complex_format=["real", "imaginary"],
        terra_neutral=balance(config, *terra),
        **{label: balance(config, *row) for label, row in REPORTED_MODES[config].items()},
    )


def _window(t, motion, observed):
    """Joint pitch and heave poles and mode shapes in the exp(+i omega t) convention."""
    channels = dict(h_over_b=motion[:, 0], pitch_rad=motion[:, 1])
    poles = pencil(t, channels)
    if not poles:
        raise ValueError("no resolved displacement in the analysis window")
    x = t - t.mean()
    results = []
    for fit in poles["fits"]:
        modes = fit["oscillatory"]
        # Determine the complex amplitudes at full sample rate, sharing a
        # frequency and growth rate between the two sensors for each mode.
        columns = [np.ones_like(x), x]
        for mode in modes:
            wave = np.exp((mode["growth_per_s"] + 2j * np.pi * mode["frequency_Hz"]) * x)
            columns.extend([wave.real, wave.imag])
        design = np.column_stack(columns)
        coef, _, rank, _ = np.linalg.lstsq(design, motion, rcond=None)
        if rank != design.shape[1]:
            raise ValueError("dependent modes in the pitch and plunge fit")
        for j, mode in enumerate(modes):
            # y = Re[A exp((g+iω)t)] gives A = cosine coefficient − i sine coefficient.
            h, theta = coef[2 + 2 * j] - 1j * coef[3 + 2 * j]
            norm = mode["relative_norm"]
            if min(norm.get(key, 0) for key in channels) < 1e-6 or h == 0 or theta == 0:
                mode.update(ratio=None, phase_deg=None)
                continue
            r = theta / h
            mode.update(
                ratio=abs(r),
                phase_deg=np.angle(r, deg=True),
                ratio_real=float(r.real),
                ratio_imag=float(r.imag),
            )
            if observed and "frequency_Hz" in observed:
                mode["minus_experimental_onset"] = _delta(mode, observed)
        # Select by participation in both channels, never by proximity to data.
        common = [min(m["relative_norm"].get(key, 0) for key in channels) for m in modes]
        issues = []
        dominant = int(np.argmax(common)) if common else None
        if dominant is None or common[dominant] < 0.5:
            issues.append("weak or missing common mode")
        if dominant is not None and modes[dominant]["cycles"] < 4:
            issues.append("fewer than four cycles")
        if sum(v >= 0.05 for v in common) > 1:
            issues.append("competing modes")
        if max(fit["relative_fit_error"].values()) > 0.15:
            issues.append("large residual")
        for mode, participation in zip(modes, common):
            mode["weak"] = bool(participation < 0.05)
        results.append(dict(**fit, dominant_index=dominant, issues=issues))
    return dict(start_s=float(t[0]), end_s=float(t[-1]), fits=results)


def compare(run, after=0.3):
    """Resolve computed post-pulse motion. Do not infer a threshold from one speed."""
    path = Path(run)
    raw = json.loads((path / "case.json").read_text())
    status = json.loads((path / "status.json").read_text())
    if raw.pop("kind") != "wing" or status["status"] != "complete":
        raise ValueError("choose a completed mounted wing run")
    c = WingCase(**raw)
    if (
        not c.rigid_support
        or c.chord_m != CHORD
        or c.span_m != SPAN
        or c.alpha_deg
        or not c.gust_cycles
        or not c.gust_amplitude_m_s
    ):
        raise ValueError("expected a Sodja or Gjerek section or wing with finite excitation")
    matches = []
    for config in RIGS:
        nominal = support(config, c.rho_kg_m3)
        if c.mount.keys() == nominal.keys() and all(
            np.isclose(c.mount[k], v, rtol=1e-10, atol=0) for k, v in nominal.items()
        ):
            matches.append(config)
    if len(matches) != 1:
        raise ValueError("input inertia, stiffness or damping differs from the published rigs")
    config = matches[0]
    cutoff = max(c.ramp_steps * c.dt, c.gust_cycles / c.gust_frequency_Hz)
    if not np.isfinite(after) or after < cutoff + (c.clearance[0] + 2) * CHORD / c.speed_m_s:
        raise ValueError("allow the pulse and ramp to pass the wing before analysis")
    with (path / "history.csv").open() as f:
        header = f.readline().strip().split(",")
        keys = ("step", "time_s", "gust_m_s", "plunge_m", "pitch_deg", "ratio")
        data = np.loadtxt(f, delimiter=",", usecols=[header.index(k) for k in keys], ndmin=2)
    steps, t, gust, h, pitch, ratio = data.T
    if (
        len(t) != c.steps
        or not np.isfinite(data).all()
        or not np.array_equal(steps, np.arange(1, c.steps + 1))
        or not np.allclose(t, c.dt * steps, rtol=1e-10, atol=1e-13)
        or max(ratio) > 1
    ):
        raise ValueError("expected complete, sequential converged time steps")
    start = int(np.searchsorted(t, after))
    if len(t) - start < 64 or np.max(abs(gust[start:])) > 1e-10:
        raise ValueError("expected a post-pulse window with at least 64 samples")
    observed = MEASURED[config] if c.speed_m_s == MEASURED[config]["speed_m_s"] else None
    motion = np.column_stack([h / B, np.deg2rad(pitch)])
    late = start + (len(t) - start) // 4
    return dict(
        run=path.name,
        configuration=config,
        section_only=c.section_only,
        cells_per_chord=c.cells_per_chord,
        speed_m_s=c.speed_m_s,
        dt_s=c.dt,
        wall=c.wall,
        rho_kg_m3=c.rho_kg_m3,
        nu_m2_s=c.nu_m2_s,
        peak_ratio=float(max(ratio)),
        experimental_onset=observed,
        observed_response=ADJACENT[config].get(c.speed_m_s),
        full=_window(t[start:], motion[start:], observed),
        late=_window(t[late:], motion[late:], observed),
        note="Pitch in radians divided by downward heave in semichords, exp(+i omega t). "
        "Compare all ranks and both windows. Weak participation, multiple modes and "
        "residual flow excitation can invalidate an apparent phase or growth rate. "
        "A forced pulse at one speed cannot establish the flutter boundary.",
    )


def generate(args):
    cases = {}
    for config in args.config:
        for section in [True, False]:
            geom = "section" if section else "wing"
            if args.geometry not in (geom, "both"):
                continue
            for speed in args.speeds or SWEEP[config]:
                for cells in args.cells:
                    for lattice in args.lattice:
                        key = "gjerek" if config == "gjerek" else f"sodja-{config}"
                        name = f"{key}-{geom}-{args.wall}-u{speed:g}-n{cells}-l{lattice:g}"
                        if name in cases:
                            raise ValueError("duplicate case name")
                        cases[name] = case(
                            config,
                            section=section,
                            speed=speed,
                            cells=cells,
                            lattice=lattice,
                            duration=args.duration,
                            gust=args.gust,
                            rho=args.rho,
                            wall=args.wall,
                        )
    args.out.mkdir(parents=True, exist_ok=False)
    for name, cfg in cases.items():
        (args.out / f"{name}.json").write_text(json.dumps(cfg, indent=2, allow_nan=False) + "\n")
    return dict(cases=len(cases), directory=str(args.out))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action")
    gen = sub.add_parser("generate", help="write an input sweep in a new directory")
    gen.add_argument("out", type=Path)
    gen.add_argument(
        "--config",
        nargs="+",
        type=lambda x: int(x) if x.isdigit() else x,
        choices=list(RIGS),
        default=[1, 2],
    )
    gen.add_argument("--geometry", choices=["section", "wing", "both"], default="section")
    gen.add_argument("--speeds", nargs="+", type=float)
    gen.add_argument("--cells", nargs="+", type=int, default=[16])
    gen.add_argument("--lattice", nargs="+", type=float, default=[0.06])
    gen.add_argument("--wall", choices=["diffuse", "sharp"], default="diffuse")
    gen.add_argument("--duration", type=float, default=1.8)
    gen.add_argument("--gust", type=float, default=0.03)
    gen.add_argument("--rho", type=float, default=RHO)
    sub.add_parser("balance", help="audit force and moment at the reported neutral modes")
    cmp = sub.add_parser("compare", help="inspect the pitch and heave modes after the pulse")
    cmp.add_argument("runs", nargs="+", type=Path)
    cmp.add_argument("--after", type=float, default=0.3)
    args = cli.parse_args(argv)
    try:
        if args.action == "generate":
            result = generate(args)
        elif args.action == "balance":
            result = [reported_balance(i) for i in REPORTED_MODES]
        elif args.action == "compare":
            result = [compare(path, args.after) for path in args.runs]
        else:
            result = [analytical(i) for i in RIGS]
        print(json.dumps(result, allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
