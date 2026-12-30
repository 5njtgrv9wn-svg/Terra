"""Compare two AGREE WALE collision options on one frozen ASTRA build.

Use exactly matching accepted windows for force and stability diagnostics.
No truncated pitching cycle or failed reflected tunnel receives a work score.
Analysis only, no flow solver required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools import agree_analysis as report
from tools import agree_closure_report as closure
from tools import agree_data as ag
from tools import agree_hrr as runner
from tools import agree_orbit as driver
from tools import agree_prefix as prefix
from tools import agree_slip_report as slip

CHOICES = ("wale", "defect")
TYPES_SHA256 = "9de20b5606261ac756d74ce58b51aa8e5c293309180d1b7b8a53a09840979454"
ATTRIBUTION = (
    "Prescribed angle and inferred work derived from D. Gkiolas and M. Manolesos, "
    "Experimental Database of Gust Induced Stall Flutter, AGREE v2 (2026), "
    f"https://doi.org/{ag.DOI} under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/"
)


def check_build(m, original, pair):
    """Check the source tree used in the I runner, separating the binary identity."""
    raw = m["astra_sha256"].copy()
    raw.pop("build/libastra_les.so")
    raw["../solver/physics/types.h"] = TYPES_SHA256
    digest = hashlib.sha256(
        json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if digest != runner.SOURCE_TREE:
        raise ValueError("unexpected ASTRA source for I comparison")
    if any(m[k] != pair[k] for k in ("trace_sha256", "astra_sha256")):
        raise ValueError("unmatched ASTRA binary, sources or trace script")
    if m["trace_sha256"] != original["trace_sha256"] or m["trace_sha256"] != sha256(
        prefix.__file__
    ):
        raise ValueError("H and I traces require the same recording script")


def validate(c, history, fields, hybrid):
    """Check the work arm, force transfer, and committed sample ranges."""
    h, s = history, fields
    parts = report.components(h["angle_rad"], h["CL"], h["CD"], h["CM_quarter"])
    expected = ag.TORQUE * h["CM_ea"] * h["rate_rad_s"] * c.dt
    if (
        np.max(abs(sum(parts.values()) - h["CM_ea"])) > 1e-10
        or np.max(abs(expected - h["work_J"])) > 1e-10
        or np.max(abs(h["work_defect_J"])) > 1e-10
    ):
        raise ValueError("history violates torque or work identity")
    if not (
        np.all((s["peak_nu_ratio"] >= 0) & (s["max_lattice_Mach"] >= 0))
        and np.all((0 <= s["beta_mean"]) & (s["beta_mean"] <= s["beta_max"]))
        and np.all(s["beta_max"] <= 1)
        and np.all((0 <= s["beta_over_01"]) & (s["beta_over_01"] <= s["beta_over_001"]))
        and np.all(s["beta_over_001"] <= 1)
        and np.all(s["beta_mean"] >= s["beta_over_01"] * 0.01)
        and np.all(s["beta_mean"] >= s["beta_over_001"] * 0.001)
        and (hybrid or np.all(s["beta_max"] == 0))
    ):
        raise ValueError("invalid WALE activation diagnostics")


def force_window(values):
    """Untapered one-sided RMS, DC excluded, and a local alternating-load indicator."""
    a = np.asarray(values)
    if len(a) < 3 or not np.isfinite(a).all():
        raise ValueError("at least three consecutive finite loads required")
    power = abs(np.fft.rfft(a - np.mean(a)) / len(a)) ** 2
    power[1 : None if len(a) % 2 else -1] *= 2
    band = np.arange(len(power)) * 5 >= 2 * len(a)
    return dict(
        mean=a.mean(),
        rms_about_mean=report.rms(a - a.mean()),
        rms_d2_over_4=report.rms(np.diff(a, n=2) / 4),
        rms_above_04_cycles_per_step=power[band].sum() ** 0.5,
    )


def window(history, fields, start, end):
    """Endpoints are inclusive 1-based step numbers. Use regular samples only."""
    if not 1 <= start <= end <= len(history["CL"]):
        raise ValueError("window outside accepted history")
    idx = slice(start - 1, end)
    steps = fields["step"]
    keep = (steps % 100 == 0) & (steps >= start) & (steps <= end)
    if not keep.any():
        raise ValueError("no regular field samples")
    loads = {key: force_window(history[key][idx]) for key in ("CL", "CD", "CM_ea")}
    return dict(
        start_step=start,
        end_step=end,
        samples=int(keep.sum()),
        loads=loads,
        mirror_dCM_rms=report.rms(history["mirror_dCM"][idx]),
        wall_normal_rms_over_U=report.rms(fields["wall_normal_rms_over_U"][keep]),
        peak_wall_normal_over_U=fields["wall_normal_max_over_U"][keep].max(),
        peak_sampled_lattice_Mach=fields["max_lattice_Mach"][keep].max(),
        peak_sampled_abs_density_fraction=fields["max_abs_density_fraction"][keep].max(),
        peak_sampled_nu_ratio=fields["peak_nu_ratio"][keep].max(),
        beta_mean=fields["beta_mean"][keep].mean(),
        beta_max=fields["beta_max"][keep].max(),
        beta_fraction_gt_001=fields["beta_over_001"][keep].mean(),
        beta_fraction_gt_01=fields["beta_over_01"][keep].mean(),
    )


def same_bits(a, b):
    """Compare raw doubles, including the sign of zero, on a shared prefix."""
    return a.keys() == b.keys() and all(
        np.array_equal(a[k].view(np.uint64), b[k].view(np.uint64)) for k in a
    )


def build_comparison(old, new):
    """Do not assume compiler and platform changes preserve the rejection step."""
    a, ha, sa = old
    b, hb, sb = new
    n = min(a["accepted"], b["accepted"])
    ha = {k: v[:n] for k, v in ha.items()}
    hb = {k: v[:n] for k, v in hb.items()}
    steps, x, y = np.intersect1d(sa["step"], sb["step"], return_indices=True)
    return dict(
        compared_through_step=n,
        common_samples=len(steps),
        loads_identical_bits=same_bits(ha, hb),
        samples_identical_bits=same_bits(
            {k: v[x] for k, v in sa.items()}, {k: v[y] for k, v in sb.items()}
        ),
        max_abs_load_delta={k: abs(ha[k] - hb[k]).max() for k in ("CL", "CD", "CM_ea")},
        H_first_rejected_step=a.get("first_rejected_step"),
        I_first_rejected_step=b.get("first_rejected_step"),
    )


def position(c, ref, point, angle):
    """Fold an x,z point into the primary body frame of the last accepted step."""
    x, _, z = point
    mirrored = z > ag.WIDTH / 2
    local = driver.rotate(np.array([x, ag.WIDTH - z if mirrored else z]), -angle)
    local = local / ag.CHORD + ag.EA
    distance = closure.distance_to_contour(local[None], ref.vertices)[0]
    return dict(
        reflected=bool(mirrored),
        x_c=local[0],
        z_c=local[1],
        foil_distance_cells=distance * c.n,
        last_angle_deg=np.rad2deg(angle),
    )


def conclusion(c, ref, path, m, h, fields):
    """Use the original two tunnel checks and their exact sampling cadence."""
    if not m["completed"]:
        reject = prefix.failure_record(path, m)
        reject["post_hoc_wake"] = closure.wake_check(path, c, reject)
        pull = reject["rejected_pull"]
        if pull and "first" in pull:
            reject["first_location"] = position(
                c, ref, pull["first"]["point_m"], h["angle_rad"][-1]
            )
        return dict(status="stopped", rejection=reject, work=None)
    take = (fields["step"] % (10 * c.n) == 0) | (fields["step"] == c.steps)
    original = {k: a[take] for k, a in fields.items()}
    checks = report.diagnostics(c, h, original)
    ok = checks["passes_tunnel_check"]
    return dict(
        status="scored" if ok else "tunnel_failed",
        checks=checks,
        late_window=window(h, fields, c.steps - 6 * c.period + 1, c.steps),
        work=report.orbit(c, ref, h)[0] if ok else None,
        post_hoc_mirrors=slip.mirror(c, h, original) if ok else None,
    )


def analyze(baseline, traces, data):
    ref = ag.reference(data)
    c, base, prior = report.checked(baseline, ref)[:3]
    if c != driver.Case("orbit", 40, "tunnel"):
        raise ValueError("expected baseline orbit-40")
    traces = Path(traces)
    original = prefix.load(traces / "H-trace", c, base, prior)
    if (
        original[0]["astra_sha256"] != base["astra_sha256"]
        or "hrr" in original[0]["flow"]
        or original[0].get("error") != prefix.REJECTION
    ):
        raise ValueError("expected rejected H WALE control")
    paired = {key: prefix.load(traces / f"I-{key}", c, base, prior) for key in CHOICES}
    old = original[0]
    validate(c, original[1], original[2], False)
    n = min(m["accepted"] for m, _, _ in paired.values())
    if n < c.hold + 1000:
        raise ValueError("short trace insufficient for preselected common windows")
    answer = dict(
        attribution=ATTRIBUTION,
        source_sha256=base["source_sha256"],
        reference_work_J=ag.TORQUE * ag.closed_work(ref.angle, ref.cm),
        baseline_series_sha256=base["series_sha256"],
        driver_sha256=base["driver_sha256"],
        trace_sha256=old["trace_sha256"],
        H_series_sha256=old["series_sha256"],
        I_astra_sha256=paired["wale"][0]["astra_sha256"],
        H_to_I_unblended=build_comparison(original, paired["wale"]),
        dt_s=c.dt,
        hold=c.hold,
        period=c.period,
        intended_steps=c.steps,
        cases={},
    )
    for name, (m, h, fields) in paired.items():
        check_build(m, old, paired["wale"][0])
        hybrid = name == "defect"
        if hybrid != ("hrr" in m["flow"]):
            raise ValueError("model and stress blend setting disagree")
        validate(c, h, fields, hybrid)
        answer["cases"][name] = dict(
            flow=m["flow"],
            series_sha256=m["series_sha256"],
            accepted=m["accepted"],
            all_accepted=window(h, fields, 1, m["accepted"]),
            second_half_hold=window(h, fields, c.hold // 2 + 1, c.hold),
            last_common_1000=window(h, fields, n - 999, n),
            **conclusion(c, ref, traces / f"I-{name}", m, h, fields),
        )
    return answer, paired


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("traces", type=Path)
    p.add_argument("--data", type=Path, default=ag.DATA)
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--figure", type=Path)
    args = p.parse_args()
    summary, paired = analyze(args.baseline, args.traces, args.data)
    save_json(args.summary, summary)
    if args.figure:
        from tools.agree_hrr_plot import render

        render(summary, paired, args.figure)


if __name__ == "__main__":
    main()
