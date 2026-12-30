"""Check the AGREE half-tunnel gas balance, symmetry and work.

Read committed records only. The mirrored calculation is never used
to prescribe a force or modify the single-body response.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools import agree_analysis as report
from tools import agree_data as ag
from tools import agree_gauge as gauge
from tools import agree_orbit as driver
from tools import agree_slip as slip


def mirror(c, h, fields):
    """Trace the post hoc growth of the difference between the two bodies."""
    spans = [0, c.hold // 2] + [c.hold + j * c.period for j in range(10)]
    windows = []
    for i, (lo, hi) in enumerate(zip(spans, spans[1:])):
        select = (fields["step"] > lo) & (fields["step"] <= hi)
        delta = h["mirror_dCM"][lo:hi]
        cm = h["CM_ea"][lo:hi]
        a = h["angle_rad"][lo:hi]
        item = dict(
            last_step=hi,
            interval=["inflow ramp", "fixed hold"][i] if i < 2 else f"pitch {i - 1}",
            scored=i >= 5,
            rms_delta_CM=report.rms(delta),
            rms_wall_normal_over_U=report.rms(fields["wall_normal_rms_over_U"][select]),
        )
        if item["scored"]:
            item["primary_J"] = ag.TORQUE * ag.closed_work(a, cm + delta / 2)
            item["reflected_J"] = ag.TORQUE * ag.closed_work(a, cm - delta / 2)
        windows.append(item)
    return dict(
        windows=windows,
        primary_mean_J=np.mean([w["primary_J"] for w in windows if w["scored"]]),
        reflected_mean_J=np.mean([w["reflected_J"] for w in windows if w["scored"]]),
        checks=report.diagnostics(c, h, fields),
    )


def metrics(c, area, h, v):
    """Check the physical block, excluding the two imposed x planes and ghosts."""
    opt = slip.options(c)
    nx, _, nz = opt["shape"]
    volume = area * ag.CHORD**2 * c.h
    initial = ((nx - 2) * (nz - 2 * slip.HALO) * c.h**3 - volume) * ag.RHO
    recomputed = v["gas_kg"] - v["gas_kg"][0] - v["flux_kg"]
    if not np.array_equal(recomputed, v["mass_defect_kg"]) or v["flux_kg"][0] != 0:
        raise ValueError("inconsistent mass balance record")
    gas = abs(recomputed).max() / initial
    geometry = max(abs(v["volume_m3"] / volume - 1).max(), abs(v["gas_kg"][0] / initial - 1))
    leak = v["wall_normal_max_over_U"].max()
    defect = h["work_J"] - ag.TORQUE * h["rate_rad_s"] * h["CM_ea"] * c.dt
    power = max(abs(h["work_defect_J"]).max(), abs(defect).max())
    quarter = report.components(h["angle_rad"], h["CL"], h["CD"], h["CM_quarter"])
    if not np.allclose(h["CM_ea"], sum(quarter.values()), rtol=0, atol=1e-11):
        raise ValueError("elastic-axis transfer mismatch")
    selected = v["step"] > c.hold + 3 * c.period
    return dict(
        initial_mass_kg=v["gas_kg"][0],
        final_mass_kg=v["gas_kg"][-1],
        integrated_net_inflow_kg=v["flux_kg"][-1],
        peak_mass_balance_error_kg=abs(recomputed).max(),
        peak_relative_mass_error=gas,
        peak_relative_geometry_error=geometry,
        peak_wall_normal_over_U=leak,
        peak_power_increment_error_J=power,
        peak_sampled_lattice_Mach=v["max_lattice_Mach"][selected].max(),
        peak_sampled_abs_density_fraction=v["max_abs_density_fraction"][selected].max(),
        pass_numerics=bool(gas < 1e-8 and geometry < 1e-10 and leak < 1e-12 and power < 1e-11),
    )


def load(path, old, c, baseline):
    m = json.loads((path / "meta.json").read_text())
    if (
        m["completed"] is not True
        or m["steps"] != c.steps
        or m["series_sha256"] != sha256(path / "series.npz")
        or m["flow"] != json.loads(json.dumps(slip.options(c)))
        or m["source_tree_sha256"] != slip.SOURCES
        or m["baseline_series_sha256"] != old["series_sha256"]
        or m["physical_walls_m"] != [-ag.WIDTH / 2, ag.WIDTH / 2]
        or m["ghost_cells_per_side"] != slip.HALO
        or any(m[k] != old[k] for k in ("case", "driver_sha256", "astra_sha256", "source_sha256"))
    ):
        raise ValueError("mismatched or incomplete slip record")
    with np.load(path / "series.npz", allow_pickle=False) as raw:

        def read(key, columns, count):
            a = raw[key]
            if (
                a.shape != (count, len(columns))
                or not np.isfinite(a).all()
                or m[key + "_columns"] != list(columns)
            ):
                raise ValueError(f"invalid slip {key}")
            return dict(zip(columns, a.T))

        expected = np.unique(np.r_[np.arange(0, c.steps, 10 * c.n), c.steps])
        h = read("history", driver.HISTORY, c.steps)
        fields = read("checks", slip.CHECKS, len(expected))
    if not np.array_equal(fields["step"], expected):
        raise ValueError("unexpected field sampling")
    for key in ("angle_rad", "rate_rad_s", "links", "covered", "uncovered"):
        expected = baseline[key] if key.endswith(("_rad", "_rad_s")) else baseline[key] / 2
        if not np.array_equal(h[key], expected):
            raise ValueError(f"not the same section motion or link set at {key}")
    return m, h, fields


def compare(c, ref, h, old, valid):
    sl = slice(-6 * c.period, None)
    angle = h["angle_rad"][sl].reshape(6, -1)
    cm = h["CM_ea"][sl].reshape(6, -1)
    source = ag.TORQUE * ag.closed_work(ref.angle, ref.cm)
    raw = old["CM_ea"][sl].reshape(6, -1)
    difference = np.array([ag.TORQUE * ag.closed_work(a, b) for a, b in zip(angle, cm - raw)])
    rms = report.rms(cm - raw)
    # Delta relative to the imposed first pitch harmonic. Positive
    # velocity coefficient means the flow supplies energy.
    z = ag.TORQUE * report.fundamental(cm.mean(axis=0)) / report.fundamental(angle.mean(axis=0))
    return dict(
        in_phase_Nm_per_rad=z.real,
        quadrature_Nm_per_rad=z.imag,
        velocity_coefficient_Nm_s_per_rad=z.imag / ag.OMEGA,
        comparable_to_mirrored=valid,
        rms_delta_CM=rms if valid else None,
        mean_delta_work_J=difference.mean() if valid else None,
        agrees_with_mirror=bool(rms < 0.01 and abs(difference.mean()) < 0.01 * source)
        if valid
        else None,
    )


def analyze(baseline, controls, data, grids):
    ref = ag.reference(data)
    summary = dict(
        experimental_source=dict(
            title="Experimental Database of Gust Induced Stall Flutter",
            creators=["Dimitris Gkiolas", "Marinos Manolesos"],
            year=2026,
            version="v2",
            url=f"https://doi.org/{ag.DOI}",
            license="CC BY 4.0",
            license_url="https://creativecommons.org/licenses/by/4.0/",
            adaptations="Fitted angle, integrated reconstructed moment and compared two slip-wall treatments.",
        ),
        source_sha256=ag.HASHES,
        source_tree_sha256=slip.SOURCES,
        inferred_work_J=ag.TORQUE * ag.closed_work(ref.angle, ref.cm),
        cases={},
    )
    curves = {}
    for n in grids:
        if n in summary["cases"]:
            raise ValueError("duplicate grid")
        name = f"orbit-{n}"
        c, previous, prior, _, checks = report.checked(Path(baseline) / name, ref)
        if c.n != n:
            raise ValueError("wrong baseline grid")
        doubled = mirror(c, prior, checks)
        m, h, v = load(Path(controls) / name, previous, c, prior)
        for key in ("driver_sha256", "astra_sha256", "slip_sha256"):
            if summary.setdefault(key, m[key]) != m[key]:
                raise ValueError(f"{key} changed between runs")
        quality = metrics(c, ref.shape["area_c2"], h, v)
        if not quality["pass_numerics"]:
            raise ValueError(
                f"exclude slip result at {n}/c after failed conservation or wall check"
            )
        valid = doubled["checks"]["passes_tunnel_check"]
        score, curves[n] = report.orbit(c, ref, h)
        frame = gauge.cycle(
            c, ref, *(h[k][-c.period :] for k in ("angle_rad", "rate_rad_s", "links"))
        )
        summary["cases"][n] = dict(
            case=m["case"],
            flow=m["flow"],
            series_sha256=m["series_sha256"],
            mirrored_series_sha256=m["baseline_series_sha256"],
            mirrored=doubled,
            slip_checks=quality,
            comparison=compare(c, ref, h, prior, valid),
            equilibrium_frame_only=frame,
            orbit=score,
        )
    return summary, ref, curves


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("controls", type=Path)
    p.add_argument("--data", type=Path, default=ag.DATA)
    p.add_argument("--cells", type=int, nargs="+", choices=(40, 80), default=[40, 80])
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--figure", type=Path)
    args = p.parse_args()
    summary, ref, curves = analyze(args.baseline, args.controls, args.data, args.cells)
    save_json(args.summary, summary)
    if args.figure:
        from tools.agree_slip_plot import render

        render(summary, ref, curves, args.figure)


if __name__ == "__main__":
    main()
