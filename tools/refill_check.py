"""Compare two flow builds around a failed moving-surface refill.

A fresh strict solve with the corrected build and its bounded retry must
both match the original histories. Never splice two builds at a checkpoint.
"""

from __future__ import annotations

from terra.output import sha256
from tools.replay_events import audit, eligible, read


def prefix(before, after, count):
    """Require every accepted value, including cumulative work, from step zero."""
    with (before / "history.csv").open("rb") as a, (after / "history.csv").open("rb") as b:
        if a.readline() != b.readline():
            raise ValueError("history columns have changed")
        for j in range(1, count + 1):
            line = a.readline()
            if not line or line != b.readline() or int(line.split(b",")[0]) != j:
                raise ValueError(f"histories differ at accepted step {j}")
        if a.readline():
            raise ValueError("unexpected rows beyond reported failure")
    return dict(
        identical_steps=count,
        before_sha256=sha256(before / "history.csv"),
        after_sha256=sha256(after / "history.csv"),
    )


def refill_replay(original, stopped, corrected, done, case):
    """Original strict failure -> refill stop -> same strict failure -> completion."""
    old = eligible(original, case)
    new = eligible(corrected, case)
    for k in ["samples", "exception", "error", "failed_iterations"]:
        if old[k] != new[k]:
            raise ValueError("original strict failure changed on the corrected build")
    failure = read(stopped, "status")
    if (
        failure["status"] != "failed"
        or failure["exception"] != "RuntimeError"
        or failure["samples"] <= old["samples"]
        or "no exterior donor for an uncovered site" not in failure["error"]
        or read(stopped, "case") != dict(case, link_retry=True)
    ):
        raise ValueError("expected a moving-wall refill failure after a strict wall event")
    meta = [read(p, "metadata") for p in (original, stopped, corrected, done)]
    for k in ["source_sha256", "material", "astra", "cells", "restart_step"]:
        if any(v[k] != meta[0][k] for v in meta[1:]):
            raise ValueError(f"input or structure changed in {k}")
    old_build, old_retry, new_build, new_retry = [v["astra_sha256"] for v in meta]
    if (
        meta[0]["restart_step"]
        or old_build != old_retry
        or new_build != new_retry
        or old_build["surface.h"] == new_build["surface.h"]
    ):
        raise ValueError("expected two distinct matched surface builds and full runs")
    strict = prefix(original, corrected, old["samples"])
    retry = prefix(stopped, done, failure["samples"])
    events = []
    for path in sorted(stopped.glob("retry-*.json")):
        original_event = read(stopped, path.stem)
        if (
            original_event["step"] > failure["samples"]
            or not original_event["accepted"]
            or original_event != read(done, path.stem)
        ):
            raise ValueError("an earlier accepted recovery changed")
        events.append(original_event["step"])
    if not events or events[0] != old["samples"] + 1:
        raise ValueError("missing first retry at the original failed step")
    result = audit(corrected, done, case)
    return result, dict(
        original=original.name,
        stopped=stopped.name,
        corrected=corrected.name,
        complete=done.name,
        strict=strict,
        retry=retry,
        unchanged_events=events,
        failure_step=failure["samples"] + 1,
        reason=failure["error"],
        old_build=old_build,
        new_build=new_build,
    )
