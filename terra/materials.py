"""Small-strain 3-D elasticity in Pa and kg/m³.

Use get_material(id) for a sourced record, get_material(mapping) for a custom
SI specification, or the named constructors. Stresses and engineering
strains are ordered 11, 22, 33, 12, 23, 13 in a right-handed material frame.
The first subscript in nu_ij is the direction of the applied uniaxial stress.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from numbers import Real
from pathlib import Path

import numpy as np

_AXES = ("E1", "E2", "E3", "nu12", "nu23", "nu13", "G12", "G23", "G13")
_TRANSVERSE = ("E1", "E2", "nu12", "nu23", "G12")
_LAME = ("lambda", "mu")
_DATA = Path(__file__).with_name("data")
_PA = {
    "Pa": 1.0,
    "kPa": 1.0e3,
    "MPa": 1.0e6,
    "GPa": 1.0e9,
    "1e10 dyn/cm2": 1.0e9,
    "Msi": 1.0e6 * 0.45359237 * 9.80665 / 0.0254**2,
}
_KG_M3 = {
    "kg/m3": 1.0,
    "g/cm3": 1000.0,
    "Mg/m3": 1000.0,
    "kg/mm3": 1.0e9,
    "tonne/mm3": 1.0e12,
    "lb/in3": 0.45359237 / 0.0254**3,
}


@dataclass(frozen=True)
class Source:
    """One citation for a named subset of the SI properties.

    Inputs are triples of original quantity, value and unit. For an inferred
    property, 'method' explains how to obtain it from the listed inputs.
    """

    properties: tuple[str, ...]
    title: str
    url: str
    location: str
    inputs: tuple[tuple[str, float, str], ...]
    method: str = "Unit conversion only"
    references: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class _Publication:
    citation: tuple[str, str]
    basis: str


def _number(key, x):
    try:
        if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
            raise ValueError(f"{key} must be a finite real number")
        x = float(x)
    except OverflowError as exc:
        raise ValueError(f"{key} is outside the range of a float") from exc
    if not key.startswith("nu") and x <= 0:
        raise ValueError(f"{key} must be positive")
    return x


@dataclass(frozen=True)
class Material:
    """One homogeneous elastic law. Use the named constructors for clarity.

    Orthotropic laws use axes in the order specified in orthotropic(). For
    them E and nu are None. 'properties' returns named constants in SI.
    """

    density: float
    E: float | None = None
    nu: float | None = None
    axes: tuple[float, ...] | None = None
    name: str = "custom"
    id: str = "custom"
    family: str = "custom"
    condition: str = "User input"
    sources: tuple[Source, ...] = ()
    basis: str = "custom SI"

    @classmethod
    def isotropic(cls, E, nu, density, *, name="custom", id="custom"):
        """Young's modulus (Pa), Poisson's ratio and mass density (kg/m³)."""
        return cls(density, E=E, nu=nu, name=name, id=id)

    @classmethod
    def orthotropic(
        cls, E1, E2, E3, nu12, nu23, nu13, G12, G23, G13, density, *, name="custom", id="custom"
    ):
        """Three Young's moduli, three major ratios, three shear moduli and density."""
        return cls(density, axes=(E1, E2, E3, nu12, nu23, nu13, G12, G23, G13), name=name, id=id)

    @classmethod
    def transverse(cls, E1, E2, nu12, nu23, G12, density, *, name="custom", id="custom"):
        """Transversely isotropic about axis 1. The 2–3 plane is isotropic."""
        E2 = _number("E2", E2)
        nu23 = _number("nu23", nu23)
        if not -1 < nu23 < 1:
            raise ValueError("Isotropy in the 2–3 plane requires -1 < nu23 < 1")
        return cls.orthotropic(
            E1, E2, E2, nu12, nu23, nu12, G12, E2 / (2 * (1 + nu23)), G12, density, name=name, id=id
        )

    def __post_init__(self):
        for key in ("id", "name", "family", "condition", "basis"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a nonempty string")
        object.__setattr__(self, "density", _number("density", self.density))
        if self.axes is None:
            object.__setattr__(self, "E", _number("E", self.E))
            object.__setattr__(self, "nu", _number("nu", self.nu))
            if not -1 < self.nu < 0.5:
                raise ValueError("An isotropic solid needs -1 < nu < 0.5")
        else:
            try:
                axes = tuple(self.axes)
            except TypeError as exc:
                raise ValueError("axes must contain nine orthotropic constants") from exc
            if self.E is not None or self.nu is not None or len(axes) != 9:
                raise ValueError("Supply either E and nu or nine orthotropic constants")
            values = tuple(_number(k, x) for k, x in zip(_AXES, axes))
            object.__setattr__(self, "axes", values)
        object.__setattr__(self, "sources", tuple(self.sources))
        if self.sources:
            keys = [k for src in self.sources for k in src.properties]
            if sorted(keys) != sorted(self.properties):
                raise ValueError(f"{self.id} needs exactly one citation per property")
        # Reject invalid combinations of individually plausible ratios. Orthotropic
        # ratios need not obey the isotropic upper bound of 0.5.
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                d = self.stiffness()
                if not np.isfinite(d).all():
                    raise ValueError(f"{self.id} has nonfinite stiffness")
                np.linalg.cholesky(d)
        except (np.linalg.LinAlgError, ArithmeticError) as exc:
            raise ValueError(f"{self.id} needs positive definite elastic stiffness") from exc

    @property
    def model(self):
        return "isotropic" if self.axes is None else "orthotropic"

    @property
    def properties(self):
        """Return a new dictionary with all independent constants in SI."""
        data = {"density": self.density}
        if self.axes is None:
            data.update(E=self.E, nu=self.nu)
        else:
            data.update(zip(_AXES, self.axes))
        return data

    def provenance(self, key):
        """Return a Source for one property or None for a user-defined law."""
        if key not in self.properties:
            raise KeyError(key)
        return next((s for s in self.sources if key in s.properties), None)

    def as_dict(self):
        """Include model, SI values, provenance and conditions in one JSON-ready record."""
        return {
            "id": self.id,
            "name": self.name,
            "family": self.family,
            "basis": self.basis,
            "condition": self.condition,
            "model": self.model,
            "si": self.properties,
            "stiffness_Pa": self.stiffness().tolist(),
            "strain_convention": "local epsilon11 epsilon22 epsilon33 gamma12 gamma23 gamma13",
            "sources": [asdict(s) for s in self.sources],
        }

    def stiffness(self):
        """Return a fresh (6, 6) elasticity matrix in the local material axes."""
        d = np.zeros((6, 6))
        if self.axes is None:
            g = self.E / (2 * (1 + self.nu))
            lam = 2 * g * self.nu / (1 - 2 * self.nu)
            d[:3, :3] = lam
            np.fill_diagonal(d[:3, :3], lam + 2 * g)
            np.fill_diagonal(d[3:, 3:], g)
        else:
            e1, e2, e3, n12, n23, n13, g12, g23, g13 = self.axes
            # S21 = -nu12/E1 = S12 enforces Maxwell reciprocity.
            s = np.array(
                [
                    [1 / e1, -n12 / e1, -n13 / e1],
                    [-n12 / e1, 1 / e2, -n23 / e2],
                    [-n13 / e1, -n23 / e2, 1 / e3],
                ]
            )
            normal = np.linalg.inv(s)
            d[:3, :3] = (normal + normal.T) / 2
            np.fill_diagonal(d[3:, 3:], (g12, g23, g13))
        return d


def _rows(filename):
    with (_DATA / filename).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
        if not headers or len(headers) != len(set(headers)):
            raise ValueError(f"Missing or duplicate headers in {filename}")
        for i, row in enumerate(reader, 2):
            if None in row or not all(v and v.strip() for v in row.values()):
                raise ValueError(f"Malformed record in {filename} line {i}")
            yield row


def _direct(row, sources, keys):
    """Read tabulated constants in their published units."""
    rho_unit, modulus_unit = row["density_unit"], row["modulus_unit"]
    # A published range has no single measured central value.
    rho = [_number("density", float(v)) for v in row["density"].split("..")]
    if len(rho) not in (1, 2) or rho[0] > rho[-1]:
        raise ValueError(f"Invalid density interval for {row['id']}")
    density = sum(rho) / len(rho) * _KG_M3[rho_unit]
    inputs = []
    values = []
    for key in keys:
        raw = float(row[key])
        ratio = key.startswith("nu")
        inputs.append((key, raw, "1" if ratio else modulus_unit))
        values.append(raw if ratio else raw * _PA[modulus_unit])
    publication = sources[row["source"]]
    title, url = publication.citation
    if row["source"] == "faa":
        # Link to the actual table in the 1,728-page report.
        page = row["location"].partition("(PDF p. ")[2].rstrip(")")
        url += f"#page={int(page)}"
    citation = (title, url, row["location"])
    if len(rho) == 2:
        mass = Source(
            ("density",),
            *citation,
            (("density_min", rho[0], rho_unit), ("density_max", rho[1], rho_unit)),
            "Use midpoint of the source density interval",
        )
    else:
        mass = Source(("density",), *citation, (("density", rho[0], rho_unit),))
    elastic = Source(keys, *citation, tuple(inputs))
    if row["source"] == "bao-si":
        elastic = replace(
            elastic,
            method="Equivalent [110] and [-110] axes give nu13 = nu23. Reciprocal nu31 rounds to 0.28",
        )
    elif row["source"] == "tib2" and keys == _AXES:
        elastic = replace(
            elastic, method="Hexagonal symmetry with axis 3 along c. G12 = C66 and G13 = G23 = C44"
        )
    if keys == _LAME:
        lam, mu = values
        if not math.isfinite(lam + mu) or mu <= 0 or 3 * lam + 2 * mu <= 0:
            raise ValueError(f"Invalid Lamé constants for {row['id']}")
        params = dict(E=mu * (3 * lam + 2 * mu) / (lam + mu), nu=lam / (2 * (lam + mu)))
        elastic = replace(
            elastic,
            properties=("E", "nu"),
            method="Isotropic Lamé conversion E = μ(3λ + 2μ)/(λ + μ), nu = λ/[2(λ + μ)]",
        )
    elif keys == _TRANSVERSE:
        params = {"axes": Material.transverse(*values, density).axes}
    elif keys == _AXES:
        params = {"axes": tuple(values)}
    else:
        params = dict(zip(keys, values))

    # Keep direct rows in one citation. Split off density if its method differs.
    if elastic.method == mass.method:
        refs = (
            replace(
                elastic,
                properties=mass.properties + elastic.properties,
                inputs=mass.inputs + elastic.inputs,
            ),
        )
    else:
        refs = (mass, elastic)
    if keys == _TRANSVERSE:
        refs += (
            Source(
                ("E3", "nu13", "G23", "G13"),
                *citation,
                tuple(inputs),
                "Transverse isotropy gives E3=E2, nu13=nu12, G13=G12 and G23=E2/[2(1+nu23)]",
            ),
        )
    return Material(
        density,
        **params,
        id=row["id"],
        name=row["name"],
        family=row["family"],
        condition=row["condition"],
        sources=refs,
        basis=publication.basis,
    )


def _wood(row, sources):
    """USDA clear wood, with L, R, T as axes 1, 2, 3 respectively."""
    source = sources["usda"].citation
    values = {k: float(v) for k, v in row.items() if k not in ("id", "name")}
    sg = values["SG12"]
    bend = values["E_bend_MPa"]
    ratio_keys = ("ER_EL", "ET_EL", "GLR_EL", "GRT_EL", "GLT_EL")
    nu_keys = ("nuLR", "nuRT", "nuLT")
    ratios = tuple((k, values[k], "1") for k in ratio_keys)
    poisson = tuple((k, values[k], "1") for k in nu_keys)
    refs = (
        Source(
            ("density",),
            *source,
            "Table 5–3a, note b",
            (("SG12", sg, "1"),),
            "Oven-dry mass at 12% moisture volume. Density at 12% is 1000 kg/m³ × 1.12 × SG12",
        ),
        Source(
            ("E1", "E2", "E3", "G12", "G23", "G13"),
            *source,
            "Tables 5–1 and 5–3a, note c",
            (("E_bend", bend, "MPa"),) + ratios,
            "Estimate EL ≈ 1.10 × E_bend and multiply by the species ratios",
        ),
        Source(
            ("nu12", "nu23", "nu13"),
            *source,
            "Table 5–2",
            poisson,
            "Use major ratios LR, RT, LT. Obtain reverse ratios by reciprocity",
        ),
    )
    el = bend * 1.1e6
    er, et, glr, grt, glt = (el * values[k] for k in ratio_keys)
    axes = (el, er, et, *(values[k] for k in nu_keys), glr, grt, glt)
    return Material(
        1120 * sg,
        axes=axes,
        id=row["id"],
        name=row["name"],
        family="Wood",
        condition="Clear wood estimate at 12% moisture (L/R/T)",
        sources=refs,
        basis=sources["usda"].basis,
    )


@lru_cache(maxsize=1)
def _sources():
    sources = {}
    for row in _rows("sources.csv"):
        key = row["key"]
        if key in sources or not row["url"].startswith("https://"):
            raise ValueError(f"Invalid or duplicate source {key}")
        sources[key] = _Publication((row["title"], row["url"]), row["basis"])
    return sources


@lru_cache(maxsize=1)
def _catalog():
    sources = _sources()
    result = {}
    for path, keys in (
        ("isotropic.csv", ("E", "nu")),
        ("lame.csv", _LAME),
        ("orthotropic.csv", _AXES),
        ("transverse.csv", _TRANSVERSE),
        ("wood.csv", None),
    ):
        for row in _rows(path):
            material = _wood(row, sources) if keys is None else _direct(row, sources, keys)
            key = material.id
            if key in result or key != key.strip().casefold():
                raise ValueError(f"Invalid or duplicate material ID {key}")
            result[key] = material
    return result


def catalog():
    """Return a new mapping of stable material IDs to immutable records."""
    return _catalog().copy()


def get_material(material_id):
    """Look up an engineering ID or construct a custom material from a case object.

    A case object needs id, model and si. The optional name and condition are
    metadata. Use the fully expanded as_dict() record for reporting.
    """
    if isinstance(material_id, Mapping):
        return _custom(material_id)
    return _lookup(_catalog(), material_id, "search")


def _custom(spec):
    required = {"id", "model", "si"}
    if not required <= set(spec) <= required | {"name", "condition"}:
        raise ValueError(
            "A custom material requires id, model and si. Optional name and condition."
        )
    key = spec["id"]
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Custom material ID must be a nonempty string")
    slug = key.strip().casefold()
    if slug in _catalog() or slug.startswith("dft-"):
        raise ValueError(f"Custom material ID {key!r} would shadow a catalog ID")
    models = {
        "isotropic": (Material.isotropic, ("E", "nu")),
        "orthotropic": (Material.orthotropic, _AXES),
        "transverse": (Material.transverse, _TRANSVERSE),
    }
    model, si = spec["model"], spec["si"]
    if not isinstance(model, str) or model not in models:
        raise ValueError("Custom model must be isotropic, orthotropic or transverse")
    build, names = models[model]
    constants = names + ("density",)
    if not isinstance(si, Mapping) or set(si) != set(constants):
        raise ValueError(f"{model} material needs exactly {', '.join(constants)} in si")
    m = build(*(si[k] for k in constants), id=key, name=spec.get("name", key))
    return replace(m, condition=spec["condition"]) if "condition" in spec else m


def _lookup(records, material_id, finder):
    if not isinstance(material_id, str):
        raise TypeError("Material ID must be a string")
    key = material_id.strip().casefold()
    if key not in records:
        raise KeyError(f"Unknown material {material_id!r}. Use {finder}() to find an ID.")
    return records[key]


def search(query=""):
    """Match all words across ID, name, family, condition and basis, ignoring case."""
    return _search(_catalog(), query)


def _search(records, query):
    if not isinstance(query, str):
        raise TypeError("Material search requires a string")
    words = query.casefold().split()
    result = []
    for m in records.values():
        text = f"{m.id} {m.name} {m.family} {m.condition} {m.basis}".casefold()
        if all(word in text for word in words):
            result.append(m)
    return result


# The crystal data are deliberately separate from the default engineering
# catalog. A DFT prediction for an ideal phase is not a coupon measurement.
_ATOMIC_MASS_UNIT = 1.66053906892e-27  # kg, CODATA 2022


def _crystal(row, weights, sources):
    material_id = row["material_id"]
    label = f"{material_id}, space group {row['space_group']}"
    volume = _number("volume", float(row["volume"]))
    masses = []
    inputs = [("volume", volume, "Å³"), ("u", _ATOMIC_MASS_UNIT, "kg")]
    for token in row["atoms"].split():
        symbol, amount = token.split(":")
        count = _number("site count", int(amount))
        mass = _number("atomic weight", weights[symbol])
        masses.append(count * mass)
        inputs.extend(((f"n_{symbol}", count, "1"), (f"Ar_{symbol}", mass, "1")))
    density = math.fsum(masses) * _ATOMIC_MASS_UNIT / (volume * 1.0e-30)
    citation = (*sources["de-jong"].citation, label)
    rho_source = Source(
        ("density",),
        *citation,
        tuple(inputs),
        "Sum n_i × Ar_i × u over the POSCAR cell and divide by the relaxed volume in m³",
        (sources["ciaaw"].citation, sources["nist-u"].citation),
    )

    bounds = []
    for symbol in ("K", "G"):
        names = [f"{symbol}_{s}" for s in ("Reuss", "VRH", "Voigt")]
        lo, mid, hi = (_number(k, float(row[k])) for k in names)
        if lo <= 2 or hi + 1.0e-8 < lo or not math.isclose(mid, (lo + hi) / 2, rel_tol=1.0e-8):
            raise ValueError(f"Invalid {symbol} bounds for {material_id}")
        bounds.extend((key, v, "GPa") for key, v in zip(names, (lo, mid, hi)))
    bulk, shear = float(row["K_VRH"]), float(row["G_VRH"])
    e = 9 * bulk * shear / (3 * bulk + shear)
    nu = (3 * bulk - 2 * shear) / (6 * bulk + 2 * shear)
    moduli_source = Source(
        ("E", "nu"),
        *citation,
        tuple(bounds),
        "Voigt-Reuss-Hill averages K and G give E=9KG/(3K+G) and nu=(3K-2G)/(6K+2G)",
        (("de Jong et al. (2015) Tables 1 and 2", "https://doi.org/10.1038/sdata.2015.9"),),
    )
    return Material(
        density,
        E=e * 1.0e9,
        nu=nu,
        name=f"{row['formula']} ({label})",
        id=f"dft-{material_id}",
        family="DFT polycrystal",
        basis=sources["de-jong"].basis,
        condition="Ideal phase at 0 K and zero pressure. Isotropic VRH screening estimate.",
        sources=(rho_source, moduli_source),
    )


@lru_cache(maxsize=1)
def _crystals():
    weights = {r["symbol"]: float(r["atomic_weight"]) for r in _rows("atomic_weights.csv")}
    result = {}
    for row in _rows("crystals.csv"):
        m = _crystal(row, weights, _sources())
        if m.id in result or m.id != m.id.strip().casefold():
            raise ValueError(f"Invalid or duplicate DFT material ID {m.id}")
        result[m.id] = m
    return result


def crystal_catalog():
    """Opt in to a separate mapping of zero-temperature DFT estimates."""
    return _crystals().copy()


def get_crystal(material_id):
    """Look up a dft-mp-* ID from the crystal screening set only."""
    return _lookup(_crystals(), material_id, "search_crystals")


def search_crystals(query=""):
    """Search only isotropic DFT polycrystal estimates by formula, MP ID or group."""
    return _search(_crystals(), query)
