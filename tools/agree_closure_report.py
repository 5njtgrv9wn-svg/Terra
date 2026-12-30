"""Audit two AGREE cases with matched wall surveys. No flow solver required.

The pressure survey covers the original section. Cross-check the survey
against the original unsampled reaction before comparing the two closures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from terra.output import save_json, sha256
from tools import agree_analysis as report
from tools import agree_closure as ctl
from tools import agree_contact as wall
from tools import agree_data as ag
from tools import agree_orbit as driver
from tools import agree_prefix as prefix


def distance_to_contour(points, polygon):
    """Euclidean distance to finite segments of the closed physical skin."""
    offset = points[:, None, :] - polygon
    side = np.roll(polygon, -1, axis=0) - polygon
    norm = (side * side).sum(axis=1)
    if np.any(norm == 0):
        raise ValueError("degenerate skin panel")
    t = np.clip((offset * side).sum(axis=2) / norm, 0, 1)
    return np.linalg.norm(offset - t[..., None] * side, axis=-1).min(axis=1)


def moments(f):
    """Moment and span-reflection checks at one site, in lattice units."""
    rho = f.sum()
    u = f @ prefix.D / rho
    c = prefix.D - u
    raw = c.T @ (c * f[:, None])
    raw -= np.eye(3) * np.trace(raw) / 3
    norm = np.linalg.norm(raw)
    odd = 2 * (raw[0, 1] ** 2 + raw[1, 2] ** 2)
    return dict(
        density_ratio=rho,
        velocity_lattice=u,
        min_population=f.min(),
        negative_populations=int(np.count_nonzero(f < 0)),
        stress_tensor=raw,
        stress_norm=norm,
        spanwise_odd_stress_fraction=odd / norm**2 if norm else 0.0,
    )


def wake_check(path, c, rejection):
    """Post hoc y-parity diagnostic. Read the last accepted state only."""
    pull = rejection["rejected_pull"]
    if not pull or "first" not in pull:
        return None
    first = pull["first"]
    x, y, z = first["index"]
    opt = c.options()
    nx, ny, nz = opt["shape"]
    # The section and its mirror lie entirely before x/c = 1 relative
    # to the pivot. Exclude the imposed outlet plane from this sample.
    begin = round((ag.CHORD - opt["origin"][0]) / c.h)
    with np.load(path / "last-accepted.npz", allow_pickle=False) as a:
        if (
            ny != 1
            or y != 0
            or not 0 < x < nx - 1
            or not 0 <= z < nz
            or a["surface_points"][:, 0].max() >= ag.CHORD - c.h
        ):
            raise ValueError("unexpected span, site or section extent")
        f = a["state"][:19, :, 0]
    i, _, k = prefix.D.T
    here = moments(f[:, x, z])
    pulled = moments(f[np.arange(19), x - i, (z - k) % nz])
    if not np.allclose(
        [
            pulled["density_ratio"],
            np.linalg.norm(pulled["velocity_lattice"]),
            pulled["stress_norm"],
        ],
        [first["density_ratio"], first["lattice_speed"], first["stress_norm"]],
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError("single-site moments disagree with full predictor")
    wake = f[:, begin:-1]
    uy = np.einsum("q,qij->ij", prefix.D[:, 1], wake) / wake.sum(axis=0)
    return dict(
        accepted=here,
        incoming=pulled,
        first_x_index=begin,
        stop_x_index_exclusive=nx - 1,
        wake_sites=uy.size,
        accepted_wake_negative_sites=int(np.any(wake < 0, axis=0).sum()),
        accepted_wake_peak_abs_uy_over_U=np.max(abs(uy)) * c.h / (c.dt * c.speed),
        accepted_wake_rms_uy_over_U=report.rms(uy) * c.h / (c.dt * c.speed),
    )


def affine_response(c, ref):
    """Exact contact response to a uniform pressure gradient on this airfoil.

    Reconstruct the static mask by vertical crossing parity. The first row
    and column of the reported tensor correspond to x, the second to z.
    """
    opts = c.options()
    angle = np.deg2rad(ref.static[4][0])
    xz = driver.rotate(ag.CHORD * (ref.vertices - ag.EA), angle)
    origin = np.array(opts["origin"])
    x, z = ((xz - origin[::2]) / c.h + wall.TIE).T
    end, top = np.roll(x, -1), np.roll(z, -1)
    mask = np.zeros(opts["shape"], bool)
    for i in range(int(x.min()), int(x.max()) + 1):
        hit = (i >= np.minimum(x, end)) & (i < np.maximum(x, end))
        height = z[hit] + (i - x[hit]) * (top - z)[hit] / (end - x)[hit]
        mask[i, 0] = np.searchsorted(np.sort(height), np.arange(mask.shape[2])) % 2 != 0
    contact = wall.contact_rule(xz, c.h, origin, mask)
    area = ref.shape["area_c2"] * ag.CHORD**2
    weight = c.h**2 / area * wall.BETA * (mask.sum() + contact.directed / 2)
    tensor = wall.AXES.T @ (weight[:, None] * wall.AXES)
    donors = (origin + c.h * contact.sites)[:, ::2]
    raw = -(donors.T @ contact.coeff[:, [1, 0]]).T / area
    if not np.allclose(raw, tensor, atol=1e-12, rtol=1e-12):
        raise ValueError("pressure contact tensor differs from affine field check")
    clearance = distance_to_contour(donors, xz)
    diffusion = np.sqrt(ag.NU * ag.CHORD / c.speed)
    return dict(
        occupied=int(mask.sum()),
        directed_per_family=contact.directed,
        sites=len(contact.sites),
        links=contact.native_links,
        normalized_force_tensor_xz=tensor,
        cell_Re=c.h * c.speed / ag.NU,
        chord_time_diffusion_m=diffusion,
        diffusion_over_spacing=diffusion / c.h,
        sites_within_one_diffusion_length=int((clearance <= diffusion).sum()),
        site_distance_over_spacing_min_median_max=np.percentile(clearance / c.h, [0, 50, 100]),
    )


def counts(rows):
    """Recover seven disjoint donor populations by inclusion and exclusion."""
    if rows.ndim != 2 or rows.shape[1] != len(wall.COUNT_COLUMNS) or np.any(rows < 0):
        raise ValueError("invalid pressure-stencil counts")
    c, links, a, b, ca, cb, ab, union = rows.T
    cab = union - c - a - b + ca + cb + ab
    groups = dict(
        contact_only=c - ca - cb + cab,
        near_only=a - ca - ab + cab,
        far_only=b - cb - ab + cab,
        contact_near_only=ca - cab,
        contact_far_only=cb - cab,
        near_far_only=ab - cab,
        all_three=cab,
    )
    if np.any(links < c) or any(np.any(v < 0) for v in groups.values()):
        raise ValueError("inconsistent pressure-stencil overlap")
    data = dict(zip(wall.COUNT_COLUMNS, rows.T))
    return {
        k: dict(min=int(v.min()), mean=float(v.mean()), max=int(v.max()))
        for k, v in {**data, **groups}.items()
    }


def check_statistics(sizes, stats, pooled):
    """Reconstruct the mean and maximum independently from the site counts."""
    if (
        stats.shape != (*sizes.shape, len(ctl.STATS))
        or sizes.shape[1:] != (len(ctl.RINGS),)
        or np.any(sizes <= 0)
        or not np.all(np.isfinite(stats))
        or np.any(stats < 0)
        or np.any(np.diff(stats[:, :, 1:], axis=-1) < 0)
    ):
        raise ValueError("invalid site-level diagnostics")
    for j, ring in enumerate(ctl.RINGS):
        data = pooled[ring]
        mean = np.average(stats[:, j, 0], weights=sizes[:, j])
        hist = data["histogram"]
        if (
            len(hist) != len(ctl.BINS)
            or min(hist) < 0
            or sum(hist) != data["count"]
            or not 0 <= data["zero_count"] <= hist[0]
            or data["count"] != sizes[:, j].sum()
            or data["maximum"] != stats[:, j, -1].max()
            or not np.isclose(data["mean"], mean, rtol=1e-12, atol=1e-14)
        ):
            raise ValueError(f"mismatched {ring} statistics")


def temporal_check(c, h, sampled, angle):
    """Separate integration/sampling effects from mirror averaging."""
    steps = ctl.sample_steps(c)
    index = steps - 1
    if not np.array_equal(h["angle_rad"][index], angle):
        raise ValueError("unmatched orientation in survey")
    cl = h["CL"] + 0.5 * h["mirror_dCL"]
    cd = h["CD"] + 0.5 * h["mirror_dCD"]
    cm = h["CM_ea"] + 0.5 * h["mirror_dCM"]
    original = np.column_stack((cl[index], cd[index], cm[index]))
    observed = sampled.copy()
    observed[:, 2] = sum(report.components(angle, *observed.T).values())
    if not np.allclose(original, observed, atol=2e-12, rtol=2e-12):
        raise ValueError("mismatched sampled reaction")
    if not c.moving:
        full = {key: h[key][c.hold :].mean() for key in ctl.COEFFICIENTS}
        return dict(
            full=full,
            sample_minus_full={
                key: sampled[:, j].mean() - full[key] for j, key in enumerate(ctl.COEFFICIENTS)
            },
        )

    def work(a, m):
        return np.array(
            [ag.TORQUE * ag.closed_work(x, y) for x, y in zip(a.reshape(6, -1), m.reshape(6, -1))]
        )

    start = c.steps - 6 * c.period
    full_angles = h["angle_rad"][start:]
    averaged = work(full_angles, h["CM_ea"][start:])
    primary = work(full_angles, cm[start:])
    sparse = work(angle, observed[:, 2])
    return dict(
        full_cycle_J=averaged,
        primary_minus_averaged_J=primary - averaged,
        sample_minus_primary_J=sparse - primary,
    )


def audit(path, c, meta, history):
    with np.load(path / "survey.npz", allow_pickle=False) as survey:
        counts_by_site = counts(survey["counts"])
        if not np.array_equal(survey["sizes"][:, 0], survey["counts"][:, 0]):
            raise ValueError("SGS sites differ from pressure contacts")
        check_statistics(survey["sizes"], survey["stats"], meta["nu_sgs_over_nu"])
        loads = survey["loads"]
        if not np.allclose(
            loads[:, 4], 2.5 * loads[:, 2] - 1.5 * loads[:, 3], atol=1e-13, rtol=1e-13
        ):
            raise ValueError("inconsistent pressure extrapolation")
        timing = temporal_check(c, history, loads[:, 0], survey["angles"])
    if c.moving:
        score = meta["orbit"]
        if not np.allclose(timing["full_cycle_J"], score["closed_J"], atol=1e-13, rtol=1e-13):
            raise ValueError("inconsistent full work")
        total = score["mean_closed_J"]
        dynamics = {
            key: score[key]
            for key in (
                "cm_fund_abs",
                "cm_fund_phase_error_deg",
                "phase_bin_rmse_cm",
                "mean_closed_J",
                "mean_minus_measured_J",
                "mean_minus_damping_loss_J",
                "nominal_damping_loss_J",
                "second_minus_first_half_J",
            )
        }
        field = {"orbit": dynamics}
    else:
        coeff = meta["static"]["coefficients"]
        for key in ctl.COEFFICIENTS:
            if not np.isclose(
                timing["full"][key], coeff[key]["total_force_method"], atol=1e-13, rtol=1e-13
            ):
                raise ValueError("inconsistent full static reaction")
        total = timing["full"]
        blocks = loads.reshape(4, -1, len(ctl.METHODS), len(ctl.COEFFICIENTS)).mean(axis=1)
        field = {"static_blocks": dict(zip(ctl.METHODS, blocks.transpose(1, 0, 2)))}
    return (
        counts_by_site,
        total,
        dict(
            **field,
            survey_sha256=meta["survey_sha256"],
            series_sha256=meta.get("series_sha256", meta["baseline_series_sha256"]),
            checks=meta["checks"],
            nu_sgs_over_nu=meta["nu_sgs_over_nu"],
            projections=meta["projections"],
            sampling=timing,
        ),
    )


def with_rejection(paths, trace, c, previous, old):
    """Report an instrumented native rejection. Never score a partial orbit."""
    p, q = paths
    m = json.loads((p / "meta.json").read_text())
    failed = json.loads((q / "meta.json").read_text())
    if (
        m["model"] != "smagorinsky"
        or not m["completed"]
        or m["exact_replay"] is not True
        or m["flow"] != json.loads(json.dumps(ctl.options(c, "smagorinsky")))
        or m["survey_sha256"] != sha256(p / "survey.npz")
        or failed["completed"]
        or failed["model"] != "wale"
        or failed["flow"] != json.loads(json.dumps(ctl.options(c, "wale")))
        or any(
            m[key] != failed[key]
            for key in (
                "case",
                "source_sha256",
                "baseline_series_sha256",
                "instrument_sha256",
                "astra_sha256",
                "driver_sha256",
            )
        )
    ):
        raise ValueError("expected a matching exact replay and incomplete WALE orbit")
    with np.load(p / "survey.npz", allow_pickle=False) as a:
        if (
            m["snapshots"] != len(a["steps"])
            or not np.array_equal(a["steps"], ctl.sample_steps(c))
            or not ctl._same_statistics(ctl.reconcile(c, a["angles"], a["loads"]), m["projections"])
        ):
            raise ValueError("mismatched Smagorinsky pressure records")
    detail, _, _ = prefix.load(trace, c, previous, old)
    if (
        detail["completed"]
        or detail["astra_sha256"] != previous["astra_sha256"]
        or detail["trace_sha256"] != sha256(prefix.__file__)
        or detail["flow"] != failed["flow"]
        or detail["error"] != prefix.REJECTION
    ):
        raise ValueError("unmatched WALE failure replay")
    rejected = prefix.failure_record(trace, detail)
    rejected["post_hoc_wake"] = wake_check(trace, c, rejected)
    return dict(models=dict(smagorinsky=m), rejected_wale=rejected)


def analyze(baseline, surveys, data, n=40, rejection=None):
    ref = ag.reference(data)
    answer = dict(
        experimental_source=dict(
            title="Experimental Database of Gust Induced Stall Flutter",
            creators=["Dimitris Gkiolas", "Marinos Manolesos"],
            year=2026,
            version="v2",
            url=f"https://doi.org/{ag.DOI}",
            license="CC BY 4.0",
            license_url="https://creativecommons.org/licenses/by/4.0/",
            adaptations="Selected one static pressure row and integrated the reconstructed "
            "moment loop. Calculated differences for two numerical closures.",
        ),
        cells_per_chord=n,
        static_angle_deg=ref.static[4][0],
        static_reference=dict(zip(ctl.COEFFICIENTS, ref.static[4][1:])),
        static_grid_geometry={
            str(cells): affine_response(driver.Case("static4", cells, "wide"), ref)
            for cells in (20, 40, 80)
        },
        inferred_work_J=ag.TORQUE * ag.closed_work(ref.angle, ref.cm),
        coefficients=ctl.COEFFICIENTS,
        histogram_lower_edges=ctl.BINS,
        source_sha256=ag.HASHES,
        cases={},
    )
    for condition in ("static4", "orbit"):
        label = f"{condition}-{n}"
        root = Path(baseline) / label
        paths = [Path(surveys) / f"{label}-{model}" for model in ctl.MODELS]
        c, previous, old = report.checked(root, ref)[:3]
        if c.name != condition or c.n != n:
            raise ValueError("unexpected baseline for closure study")
        failed = c.moving and rejection is not None
        paired = (
            with_rejection(paths, Path(rejection), c, previous, old)
            if failed
            else ctl.paired(paths)
        )
        models, totals = {}, []
        for mode, path in zip(ctl.MODELS, paths):
            if mode not in paired["models"]:
                continue
            m = paired["models"][mode]
            for key in ("driver_sha256", "astra_sha256", "source_sha256", "case"):
                if m[key] != previous[key]:
                    raise ValueError(f"inconsistent {key} in {path}")
            for key in ("driver_sha256", "astra_sha256", "instrument_sha256"):
                if answer.setdefault(key, m[key]) != m[key]:
                    raise ValueError(f"different {key} across runs")
            if (
                m["baseline_series_sha256"] != previous["series_sha256"]
                or m["methods"] != list(ctl.METHODS)
                or m["coefficients"] != list(ctl.COEFFICIENTS)
                or m["stats"] != list(ctl.STATS)
                or m["rings"] != list(ctl.RINGS)
                or m["count_columns"] != list(wall.COUNT_COLUMNS)
                or not np.array_equal(m["histogram_lower_edges"], ctl.BINS)
            ):
                raise ValueError("incompatible diagnostic or baseline")
            history = old
            if mode == "wale":
                with np.load(path / "series.npz", allow_pickle=False) as raw:
                    a = raw["history"]
                if a.shape != (c.steps, len(driver.HISTORY)) or not np.isfinite(a).all():
                    raise ValueError("incomplete WALE history")
                history = dict(zip(driver.HISTORY, a.T))
                for key in ("angle_rad", "rate_rad_s", "links", "covered", "uncovered"):
                    if not np.array_equal(history[key], old[key]):
                        raise ValueError(f"WALE trajectory mismatch in {key}")
            overlap, total, models[mode] = audit(path, c, m, history)
            totals.append(total)
        delta = (
            None
            if failed
            else (
                (totals[1] - totals[0])
                if c.moving
                else {k: totals[1][k] - totals[0][k] for k in ctl.COEFFICIENTS}
            )
        )
        comparable = not failed and (
            not c.moving or all(info["checks"]["passes_tunnel_check"] for info in models.values())
        )
        answer["cases"][condition] = dict(
            case=m["case"],
            steps=c.steps,
            snapshots=m["snapshots"],
            smagorinsky_exact_replay=True,
            counts_per_snapshot=overlap,
            models=models,
            comparable=comparable,
            wale_minus_smagorinsky_sampled=paired["wale_minus_smagorinsky"] if comparable else None,
            wale_minus_smagorinsky_full_work_J=delta if c.moving and comparable else None,
            wale_minus_smagorinsky_full_coefficients=None if c.moving else delta,
        )
        if failed:
            answer["cases"][condition]["rejected_wale"] = paired["rejected_wale"]
        if not c.moving:
            test = answer["static_grid_geometry"][str(n)]
            if (
                test["sites"] != overlap["contact"]["mean"]
                or test["links"] != overlap["directed_links"]["mean"]
            ):
                raise ValueError("affine pressure test used a different skin")
            answer["cases"][condition]["affine_contact"] = test
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("surveys", type=Path)
    parser.add_argument("--data", type=Path, default=ag.DATA)
    parser.add_argument("--cells", type=int, choices=(40, 80), default=40)
    parser.add_argument(
        "--rejection",
        type=Path,
        help="instrumented matching WALE rejection from tools.agree_prefix",
    )
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    summary = analyze(args.baseline, args.surveys, args.data, args.cells, args.rejection)
    save_json(args.summary, summary)
    if args.figure:
        from tools.agree_closure_plot import render

        render(summary, args.figure)


if __name__ == "__main__":
    main()
