"""Derive the release tables directly from the records used for each plot."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

CONTROLS = [
    ("", "None"),
    ("-tiny", "Tenfold smaller gust"),
    ("-torque", "[Mechanical torque pulse](excitation.md) instead of inlet pulse"),
    ("-heave", "Vertical force pulse instead of inlet pulse"),
    ("-modes", "Retain twelve elastic modes"),
    ("-offset", "Shift the lattice by half a cell"),
    ("-half-dt", "Halve the time step"),
    ("-rotating", "[Finite support rotation](rotating.md)"),
    ("-no-sgs", "Disable subgrid viscosity"),
    ("-fine-solid", "Refine the solid mesh"),
    ("-large", "Increase the domain"),
]


def number(value, digits=3, sign=False):
    if value is None:
        return "—"
    if not math.isfinite(value):
        raise ValueError("non-finite statistic")
    pattern = "+" if sign else ""
    return format(value, f"{pattern}.{digits}f").replace("-", "−")


def rates(row):
    pitch = row["fit"]["windows"]["full"]["pitch"] or {}
    return (
        number(pitch.get("frequency_Hz")),
        number(pitch.get("growth_per_s"), sign=True),
        number(row["budget"]["energy_rate_per_s"], sign=True),
    )


def baseline(study, sharp=False):
    """Peaks must use samples in the post-gust window, just like the energies."""
    if study["after_s"] != 0.3:
        raise ValueError("unexpected start time")
    lines = [
        "| Cells per chord | Speed (m/s) | Frequency (Hz) | Pitch rate (s⁻¹) | Energy rate (s⁻¹) | Post-pulse peak pitch (°) | Energy change (µJ) | Pitch check |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    entries = []
    for group in study["groups"].values():
        expected = "sharp" if sharp else "diffuse"
        if group["inputs"]["wall"] != expected:
            raise ValueError("unexpected wall")
        for name in group["rows"]:
            row = study["runs"][name]
            n = row["level"]
            speed = row["speed_m_s" if sharp else "speed"]
            if sharp and row["specimen"] != "original" or not sharp and row["tag"] != row["base"]:
                raise ValueError("use baseline runs only")
            entries.append((n, speed, row))
        missing = group["unavailable" if sharp else "failed_speeds"]
        for speed in missing:
            entries.append((group["inputs"]["cells_per_chord"], speed, None))
    if not entries or len(set((n, u) for n, u, r in entries)) != len(entries):
        raise ValueError("need distinct speed and grid pairs")
    for n, speed, row in sorted(entries):
        if row is None:
            lines.append(f"| {n} | {speed:g} | — | — | — | — | — | failed |")
            continue
        fields = (
            str(n),
            f"{speed:g}",
            *rates(row),
            number(row["signals"]["pitch_deg"]["peak"]),
            number(row["budget"]["difference_J"] * 1e6, 4, True),
            row["fit"]["direction"],
        )
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


def controls(study):
    rows = {r["tag"]: r for r in study["runs"].values()}
    lines = [
        "| Change from the 24-site baseline | Pitch frequency (Hz) | Pitch rate (s⁻¹) | Energy rate (s⁻¹) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for suffix, label in CONTROLS:
        key = f"rec-rad-spring-6{suffix}-24"
        if key in rows:
            lines.append("| " + " | ".join((label, *rates(rows[key]))) + " |")
        elif any(name.removesuffix("-one") == key for name in study["failed"]):
            lines.append(f"| {label} | failed | — | — |")
    return "\n".join(lines)


def replace(text, key, rows):
    start = f"<!-- {key} -->"
    end = f"<!-- /{key} -->"
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) > text.index(end):
        raise ValueError("expected a single marked table")
    return text.split(start)[0] + start + "\n" + rows + "\n" + end + text.split(end)[1]


def render(text, diffuse, sharp):
    text = replace(text, "diffuse-baseline", baseline(diffuse))
    text = replace(text, "diffuse-controls", controls(diffuse))
    return replace(text, "sharp-baseline", baseline(sharp, sharp=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=Path("docs"))
    p.add_argument("--update", action="store_true", help="replace only the three marked tables")
    opts = p.parse_args()
    doc = opts.docs / "sweep.md"
    studies = opts.docs / "studies"
    text = doc.read_text()
    revised = render(
        text,
        json.loads((studies / "free-wing.json").read_text()),
        json.loads((studies / "sharp-mount.json").read_text()),
    )
    if opts.update:
        doc.write_text(revised)
    elif revised != text:
        p.error("tables differ from the archived releases, check the records and use --update")


if __name__ == "__main__":
    main()
