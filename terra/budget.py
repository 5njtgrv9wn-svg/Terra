"""One linear resource constraint for a geometric envelope of Hex8 elements."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np


def requested(volume_fraction=None, mass_fraction=None, mass_limit_kg=None):
    """Preserve the original scalar OC update. Simultaneous caps need a different solve."""
    choices = {
        "volume_fraction": volume_fraction,
        "mass_fraction": mass_fraction,
        "mass_limit_kg": mass_limit_kg,
    }
    keys = [k for k, v in choices.items() if v is not None]
    if len(keys) != 1:
        raise ValueError("specify exactly one of volume_fraction, mass_fraction or mass_limit_kg")
    key = keys[0]
    x = choices[key]
    if (
        isinstance(x, bool)
        or not isinstance(x, Real)
        or not 0 < x <= np.finfo(float).max
        or (key != "mass_limit_kg" and x > 1)
    ):
        raise ValueError(f"invalid {key}, use a positive finite limit and fractions at most one")
    return key, float(x)


@dataclass(frozen=True, eq=False)
class Budget:
    """Cost to keep each material cell, in m³ or kg, before any SIMP interpolation.

    Volume uses the full geometric envelope for historical compatibility.
    Mass uses the uncut dry structure, so a permanent cavity contributes zero.
    """

    parameter: str
    weights: np.ndarray
    reference: float
    limit: float
    fraction: float

    @classmethod
    def from_cells(
        cls, volume, density, void, volume_fraction=None, mass_fraction=None, mass_limit_kg=None
    ):
        key, x = requested(volume_fraction, mass_fraction, mass_limit_kg)
        if key == "volume_fraction":
            total = float(volume.sum())
            return cls(key, volume, total, x * total, x)
        w = np.where(void, 0.0, volume * density)
        w.setflags(write=False)
        total = float(w.sum())
        if not 0 < total < np.inf or np.any(w[~void] <= 0):
            raise ValueError("mass budget needs finite positive physical cell masses")
        if key == "mass_fraction":
            limit, fraction = x * total, x
        else:
            # A redundant cap has an effective upper bound of the full dry mass.
            limit, fraction = x, min(x, total) / total
        if not limit > 0 or not fraction > 0:
            raise ValueError("underflow in physical mass budget")
        return cls(key, w, total, limit, fraction)

    @property
    def kind(self):
        return "volume" if self.parameter == "volume_fraction" else "mass"

    @property
    def is_mass(self):
        return self.kind == "mass"

    def available(self, required, *, bridges=False):
        spent = self.weights[required].sum()
        if bridges:
            amount = self.reference * (self.fraction + 1e-11) - spent
            message = "support paths and protected cells exceed the"
        else:
            amount = self.limit - spent
            message = "protected solid alone exceeds the"
        if amount < (0.0 if bridges else -1e-12 * self.reference):
            reason = f"{message} {self.kind} budget"
            if self.is_mass:
                reason += (
                    f" (need {spent:.10g} kg, {spent / self.reference:.8%} of the "
                    f"{self.reference:.10g} kg reference, cap {self.limit:.10g} kg)"
                )
            raise ValueError(reason)
        return max(0.0, amount)

    def within(self, kept):
        return self.weights[kept].sum() <= (self.fraction + 1e-10) * self.reference

    def mass_record(self, required):
        if not self.is_mass:
            return {}
        protected = float(self.weights[required].sum())
        return dict(
            mass_budget=dict(
                parameter=self.parameter,
                reference_mass_kg=self.reference,
                mass_limit_kg=self.limit,
                protected_mass_kg=protected,
                protected_mass_fraction=protected / self.reference,
            )
        )

    def verify_record(self, required, saved):
        """Compare declared caps, permanent masks and dry material properties."""
        expected = self.mass_record(required).get("mass_budget")
        if expected is None and saved is None:
            return
        if (
            expected is None
            or not isinstance(saved, dict)
            or saved.get("parameter") != self.parameter
            or any(
                type(saved.get(k)) not in (int, float)
                or not np.isclose(saved[k], v, rtol=1e-11, atol=0)
                for k, v in expected.items()
                if k != "parameter"
            )
        ):
            raise ValueError("archived and recomputed dry mass budgets disagree")

    def change(self, x, y):
        if not self.is_mass:
            return {}
        mass = float(y @ self.weights)
        return dict(
            next_mass_kg=mass,
            next_mass_fraction=mass / self.reference,
            added_mass_kg=float(np.maximum(y - x, 0) @ self.weights),
            removed_mass_kg=float(np.maximum(x - y, 0) @ self.weights),
        )

    def summary(self, required, x, cut):
        """Check both the surrogate fractions and the independently rebuilt solid."""
        if not self.is_mass:
            return {}
        fractional = float(x @ self.weights)
        measured = cut.solid.mass
        if (
            not np.isclose(self.weights[cut.cells].sum(), measured, rtol=1e-11, atol=0)
            or max(fractional, measured) > self.limit + 1e-10 * self.reference
        ):
            raise ValueError("inconsistent dry mass or physical cut exceeds the mass budget")
        return dict(
            **self.mass_record(required),
            mass_fraction=fractional / self.reference,
            binary_mass_fraction=measured / self.reference,
            binary_mass_headroom_kg=self.limit - measured,
        )
