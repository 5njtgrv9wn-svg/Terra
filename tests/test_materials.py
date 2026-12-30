"""Elastic work, tensor ordering and provenance of the packaged material data."""

import csv
import json
import math
import re
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from terra.materials import Material, catalog, get_material, search


def test_isotropic_energy_bulk_and_shear():
    e, nu = 73.0e9, 0.32
    m = Material.isotropic(e, nu, 2700, name="coupon")
    assert m.provenance("E") is None
    assert m.model == "isotropic"
    assert m.as_dict()["basis"] == "custom SI"
    strain = np.array([0.01, 0.01, 0.01, 0.03, -0.04, 0.05])
    stress = m.stiffness() @ strain
    bulk, shear = e / (3 * (1 - 2 * nu)), e / (2 * (1 + nu))
    assert_allclose(stress[:3], bulk * sum(strain[:3]))
    assert_allclose(stress[3:], shear * strain[3:])
    assert_allclose(strain @ stress, bulk * 0.03**2 + shear * (strain[3:] @ strain[3:]))
    equivalent = Material.orthotropic(e, e, e, nu, nu, nu, shear, shear, shear, m.density)
    ti = Material.transverse(e, e, nu, nu, shear, m.density)
    assert_allclose(equivalent.stiffness(), m.stiffness(), rtol=2.0e-15)
    assert_allclose(ti.stiffness(), m.stiffness(), rtol=2.0e-15)


def test_orthotropic_engineering_shear_and_reciprocity():
    m = Material.orthotropic(20.0e9, 5.0e9, 3.0e9, 0.6, 0.2, 0.3, 2.0e9, 1.0e9, 1.5e9, 1600)
    assert m.model == "orthotropic"
    assert m.E is None and m.nu is None
    d = m.stiffness()
    assert_allclose(d, d.T, rtol=0, atol=0)
    s = np.linalg.inv(d)
    # One Pa along axis 1 causes two different Poisson contractions.
    assert_allclose(s[:3, 0], np.array([1, -0.6, -0.3]) / 20.0e9)
    assert_allclose(s[:3, 1], [-0.6 / 20.0e9, 1 / 5.0e9, -0.2 / 5.0e9])
    assert_allclose(d[3:, 3:], np.diag([2.0e9, 1.0e9, 1.5e9]))
    assert not np.any(d[:3, 3:])


@pytest.mark.parametrize("bad", [0, -1, math.nan, math.inf, True, "1000", [1], 10**400])
def test_invalid_density_or_modulus(bad):
    with pytest.raises(ValueError):
        Material.isotropic(10, 0.2, bad)
    with pytest.raises(ValueError):
        Material.isotropic(bad, 0.2, 1000)
    with pytest.raises(ValueError):
        Material.orthotropic(10, 10, 10, 0.1, 0.1, 0.1, 1, 1, bad, 1000)


@pytest.mark.parametrize("nu", [-1.0, 0.5, 1.0, math.nan, -math.inf, False])
def test_invalid_isotropic_ratio(nu):
    with pytest.raises(ValueError):
        Material.isotropic(1, nu, 1000)


def test_invalid_coupled_ratios_and_model_selection():
    with pytest.raises(ValueError, match="positive definite"):
        Material.orthotropic(10, 10, 10, 0.6, 0.6, 0.6, 1, 1, 1, 1000)
    with pytest.raises(ValueError, match="nu23"):
        Material.transverse(10, 10, 0.2, -1, 1, 1000)
    with pytest.raises(ValueError):
        Material(1000, E=10, nu=0.2, axes=[1] * 9)
    with pytest.raises(ValueError):
        Material(1000, axes=42)
    with pytest.raises(ValueError):
        Material(1000, axes=[1] * 8)
    with pytest.raises(ValueError):
        Material.isotropic(1.0e308, 0.499, 1000)
    with pytest.raises(ValueError):
        Material.isotropic(10, 0.1, 1000, id=" ")


def test_engineering_catalog_contract():
    records = catalog()
    data = Path(__file__).resolve().parents[1] / "terra" / "data"
    listed = []
    referenced = {"de-jong", "ciaaw", "nist-u"}
    for table in ("isotropic", "lame", "orthotropic", "transverse", "wood"):
        with (data / f"{table}.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                listed.append(row["id"])
                referenced.add(row.get("source", "usda"))
    assert sorted(records) == sorted(listed)
    with (data / "sources.csv").open(encoding="utf-8", newline="") as stream:
        assert sorted(referenced) == sorted(row["key"] for row in csv.DictReader(stream))
    families = {m.family for m in records.values()}
    assert {
        "Metal",
        "Aluminum alloy",
        "Carbon composite",
        "Glass composite",
        "Elastomer",
        "Wood",
        "Polymer",
        "Polymer foam",
        "Ceramic",
        "Glass",
    } <= families
    for key, m in records.items():
        assert key == m.id and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", key), key
        assert m.basis not in {"custom SI", "DFT-VRH"}
        assert m.name and m.condition
        assert m.density > 0 and math.isfinite(m.density)
        matrix = m.stiffness()
        assert matrix.shape == (6, 6) and np.isfinite(matrix).all()
        assert_allclose(matrix, matrix.T, rtol=0, atol=0)
        assert np.linalg.eigvalsh(matrix).min() > 0, key
        covered = [k for s in m.sources for k in s.properties]
        assert sorted(covered) == sorted(m.properties)
        for k in m.properties:
            s = m.provenance(k)
            assert s.url.startswith("https://") and s.title and s.location and s.method
            assert s.inputs and all(n and math.isfinite(v) and u for n, v, u in s.inputs)
        assert json.loads(json.dumps(m.as_dict(), allow_nan=False))["si"] == m.properties


def test_lookup_and_copies_cannot_contaminate_later_runs():
    m = get_material("  Al-6061-T6 ")
    assert m in search("6061 T6 aluminum")
    assert search("unlisted-material-123") == []
    assert set(search()) == set(catalog().values())
    catalog().pop(m.id)
    m.properties["E"] = 4.0
    m.as_dict()["si"]["E"] = 1.0
    m.stiffness()[:] = 0
    assert get_material(m.id).properties == {"density": 2700, "E": 69.0e9, "nu": 0.33}
    assert np.linalg.eigvalsh(m.stiffness()).min() > 0
    with pytest.raises(FrozenInstanceError):
        m.density = 1000
    with pytest.raises(KeyError, match="search"):
        get_material("almost-6061")
    with pytest.raises(KeyError):
        m.provenance("yield_strength")
    with pytest.raises(TypeError):
        get_material(None)
    with pytest.raises(TypeError):
        search(None)
    with pytest.raises(ValueError, match="citation"):
        replace(m, sources=m.sources * 2)


def test_reference_values_and_original_units():
    resin = get_material("epoxy")
    assert resin.properties == {"density": 1200, "E": 4.5e9, "nu": 0.4}
    assert resin.basis == "case assumption"
    wing = get_material("silicone-wing")
    assert wing.properties == {"density": 1290.0, "E": 6.5e6, "nu": 0.48}
    assert wing.provenance("E").location == "Table 2"
    sheet = get_material("al-2024-t3")
    assert_allclose(sheet.E, 10.5 * 6.894757293168e9, rtol=1.0e-11)
    assert_allclose(sheet.density, 0.1 * 27679.9047102031, rtol=1.0e-11)
    assert ("E", 10.5, "Msi") in sheet.provenance("E").inputs
    assert ("density", 0.1, "lb/in3") in sheet.provenance("density").inputs
    assert sheet.provenance("nu").url.endswith("#page=373")
    assert_allclose(get_material("im7-8552").density, 1570.0)
    assert get_material("im7-8552").properties["E1"] == 152689.0e6
    assert get_material("rohacell-31").properties == {"density": 31, "E": 36.0e6, "nu": 0.2}
    assert get_material("pu-acoustic").E == 185100.0
    assert get_material("ptfe").E == 0.47e9
    assert get_material("bk7-us").density == 2510.0
    assert get_material("bk7-us").basis == "ultrasonic"
    assert get_material("pmma").basis == "static test"
    core = get_material("al-honeycomb")
    assert_allclose(core.density, 70.2)
    assert_allclose(core.properties["G13"], 386.4e6)
    assert_allclose(core.properties["nu23"], 1.70e-4)
    assert get_material("nomex-eca-r-48").properties["G23"] == 25.0e6
    assert get_material("agard-445-6").properties["E1"] == 3.151e9


@pytest.mark.parametrize(
    "key, rho, scale, young, poisson, shear",
    [
        # Independent table order for Poisson ratios and shear moduli is 12, 13, 23.
        # NASA ACC (2017) Tables II–III. Select E11 in tension, not 140653 MPa.
        ("im7-8552", 1570, 1e6, (152689, 8703, 8703), (0.32, 0.32, 0.45), (5164, 5164, 3001)),
        # Nan et al. (2024) Table 1 and Gornet et al. (2006) Table 1, typical.
        ("t300-weave", 1430, 1e9, (62.4, 62.4, 8.1), (0.33, 0.33, 0.33), (3.14, 3.14, 1.312)),
        (
            "nomex-eca-r-48",
            48,
            1e6,
            (128.7, 12.6, 229.8),
            (0.2606, 0.2240, 0.0219),
            (1.6, 42.4, 25),
        ),
        # Sandia Table B-1 note 6, homogenized triaxial glass.
        ("glass-triax-sand", 1940, 1e9, (21.8, 15.1, 15.1), (0.263, 0.263, 0.5), (9.5, 3.3, 3.3)),
        # NTNU Table 2. Wood axes L, T, R here, unlike the USDA records.
        ("balsa", 160, 1e6, (3740, 56, 172), (0.49, 0.23, 0.23), (138, 202, 19)),
    ],
)
def test_ply_and_core_unit_loads_in_published_order(key, rho, scale, young, poisson, shear):
    material = get_material(key)
    # Apply six independent stresses of one source unit. Read transverse
    # strains under uniaxial loading and engineering shear under pure shear.
    s = np.linalg.solve(material.stiffness(), np.eye(6) * scale)
    assert_allclose(material.density, rho)
    assert_allclose(1 / s.diagonal()[:3], young)
    assert_allclose([-s[1, 0] / s[0, 0], -s[2, 0] / s[0, 0], -s[2, 1] / s[1, 1]], poisson)
    assert_allclose(1 / s.diagonal()[[3, 5, 4]], shear)


def test_sylgard_temperature_conditions():
    # Mao et al. Table 2 holds density and Poisson ratio fixed in the FE model.
    for temperature, mpa in ((22, 1.320), (60, 1.577), (80, 1.770), (100, 1.962), (120, 2.155)):
        m = get_material(f"sylgard-184-{temperature}c")
        assert f"{temperature} °C" in m.condition and m.basis == "FE input"
        assert m.density == 982 and m.nu == 0.495
        assert ("E", mpa, "MPa") in m.provenance("E").inputs
        assert_allclose(m.E, mpa * 1.0e6)


def test_lame_conversion_and_provenance():
    # Blaschke Tables 1 and 2. Test the resulting tensor against λ and μ directly.
    for key, rho, lam, mu in (
        ("copper", 8960, 105.5, 48.3),
        ("molybdenum", 10200, 176.4, 125),
        ("zinc", 7130, 43.1, 43.4),
        ("zirconium", 6520, 71.3, 36),
    ):
        m = get_material(key)
        d = m.stiffness() / 1e9
        assert_allclose(m.density, rho)
        assert_allclose(d[:3, :3], lam + 2 * mu * np.eye(3))
        assert_allclose(d[3:, 3:], mu * np.eye(3))
        assert m.provenance("E").inputs == (("lambda", lam, "GPa"), ("mu", mu, "GPa"))
        assert m.provenance("density").inputs[0][2] == "g/cm3"
        assert "Lamé" in m.provenance("nu").method
    assert "analytical" in get_material("molybdenum").condition
    assert "analytical" in get_material("zirconium").condition


@pytest.mark.parametrize(
    "key, longitudinal, shear",
    [
        # Ono (2022), independent wave-speed columns, Tables 3, 5, 6, 7 and A4.
        ("b4c-us", 14180, 8760),
        ("porcelain-thin-us", 6720, 4230),
        ("zeolite-pu-3-us", 1990, 1480),
        ("travertine-us", 5650, 3150),
        ("obsidian-us", 5630, 3870),
        # Cizek et al. (2019), Table 2, spray direction.
        ("w-ti-spray-us", 4284, 2195),
        ("w-cr-ti-spray-us", 4377, 2297),
        ("w-cr-ti-milled-us", 4361, 2192),
    ],
)
def test_ultrasonic_samples_recover_wave_speeds(key, longitudinal, shear):
    m = get_material(key)
    assert m.basis == "ultrasonic"
    d = m.stiffness()
    # Published speeds and elastic constants are rounded separately.
    assert_allclose(
        np.sqrt([d[0, 0] / m.density, d[3, 3] / m.density]), [longitudinal, shear], rtol=0.004
    )


def test_sourced_crystal_axes_and_reciprocity():
    # Ledbetter and Tanaka (2009), Table 1. Check independent Cij observations.
    tib = get_material("tib2-crystal")
    d = tib.stiffness() / 1e9
    assert_allclose(
        d[:3, :3],
        [[654.4, 48.98, 95.25], [48.98, 654.4, 95.25], [95.25, 95.25, 458.1]],
        atol=0.08,
        rtol=0,
    )
    assert_allclose(d[3:, 3:], np.diag([302.7, 262.6, 262.6]))
    silicon = get_material("silicon-110")
    s = np.linalg.inv(silicon.stiffness())
    assert round(-s[0, 2] / s[2, 2], 2) == 0.28
    assert_allclose(-s[2, 0] / s[0, 0], 0.36)
    assert_allclose(-s[2, 1] / s[1, 1], 0.36)
    assert "[110]" in silicon.provenance("nu13").method
    assert_allclose(silicon.stiffness()[3:, 3:] / 1e9, np.diag([50.9, 79.6, 79.6]))


def test_derived_properties_keep_their_inputs():
    petg = get_material("petg")
    assert petg.density == pytest.approx(1270.0)
    assert petg.provenance("density").inputs == (
        ("density_min", 1.26, "g/cm3"),
        ("density_max", 1.28, "g/cm3"),
    )
    assert "midpoint" in petg.provenance("density").method
    # Manconi Table 3 rounded G23 and Table 4 nominal density of each region.
    for volume, g23 in ((32, 1.38), (37, 1.40), (38, 1.41)):
        mat = get_material(f"flax-polyester-{volume}")
        assert mat.density == 1400
        assert round(mat.properties["G23"] / 1e9, 2) == g23
        assert "G23" in mat.provenance("G23").method
    m = get_material("sitka-spruce")
    el = 10800.0e6 * 1.10
    p = m.properties
    assert_allclose(
        [p[k] for k in ("density", "E1", "E2", "E3", "G12", "G23", "G13")],
        [448, el, 0.078 * el, 0.043 * el, 0.064 * el, 0.003 * el, 0.061 * el],
    )
    assert [p[k] for k in ("nu12", "nu23", "nu13")] == [0.372, 0.435, 0.467]
    assert ("SG12", 0.4, "1") in m.provenance("density").inputs
    assert ("E_bend", 10800.0, "MPa") in m.provenance("G23").inputs
    ti = get_material("carbon-epoxy-blade")
    props = ti.properties
    assert props["E3"] == props["E2"]
    assert props["nu13"] == props["nu12"]
    assert props["G13"] == props["G12"]
    assert_allclose(props["G23"], 9.0e9 / (2 * (1 + 0.32)))
    assert "G23" in ti.provenance("G23").method


@pytest.mark.parametrize(
    "model,si",
    [
        ("isotropic", {"density": 1600, "nu": 0.3, "E": 20.0e9}),
        (
            "orthotropic",
            {
                "G13": 1.5e9,
                "E1": 20.0e9,
                "E3": 3.0e9,
                "E2": 5.0e9,
                "nu12": 0.6,
                "nu23": 0.2,
                "nu13": 0.3,
                "G12": 2.0e9,
                "G23": 1.0e9,
                "density": 1600,
            },
        ),
        (
            "transverse",
            {"E1": 20.0e9, "nu23": 0.2, "nu12": 0.6, "G12": 2.0e9, "density": 1600, "E2": 5.0e9},
        ),
    ],
)
def test_custom_material_json_and_metadata(model, si):
    spec = {"id": "coupon-8", "model": model, "si": si, "condition": "Batch A, 22 C"}
    m = get_material(json.loads(json.dumps(spec)))
    published = json.loads(json.dumps(m.as_dict(), allow_nan=False))
    assert m.name == m.id == "coupon-8" and m.id not in catalog()
    assert published["condition"] == spec["condition"]
    assert published["basis"] == "custom SI" and published["sources"] == []
    assert "gamma12 gamma23 gamma13" in published["strain_convention"]
    for key, value in si.items():
        assert published["si"][key] == value
    assert_allclose(published["stiffness_Pa"], m.stiffness(), rtol=0, atol=0)
    if model == "transverse":
        assert published["si"]["G23"] == si["E2"] / (2 * (1 + si["nu23"]))


@pytest.mark.parametrize(
    "override",
    [
        {"id": " AL-6061-T6 "},
        {"id": "dft-mp-10003"},
        {"id": []},
        {"id": ""},
        {"model": "elastic"},
        {"basis": "published"},
        {"sources": []},
        {"condition": 12},
        {"si": {"E": 10.0e9, "nu": 0.3}},
        {"si": {"density": 1000, "E": "10 GPa", "nu": 0.3}},
        {"si": {"density": 1000, "E": 10.0e9, "nu": 0.3, "yield_Pa": 1.0e6}},
        {"si": {"density": 1000, "E": 10.0e9, "nu": 0.5}},
        {"si": None},
    ],
)
def test_custom_material_json_rejects_shadowing_unknown_fields_and_bad_values(override):
    config = {"id": "coupon", "model": "isotropic", "si": {"density": 1000, "E": 10.0e9, "nu": 0.3}}
    with pytest.raises(ValueError):
        get_material({**config, **override})


def test_cli_source_report_and_json_search(capsys):
    from terra.cli import main

    assert main(["materials", "--show", "al-6061-t6"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["id"] == "al-6061-t6" and report["si"]["E"] == 69.0e9
    assert report["sources"][0]["location"] == "Section 4 p. 3"
    assert main(["materials", "--json", "carbon epoxy"]) == 0
    matches = json.loads(capsys.readouterr().out)
    assert "im7-8552" in {m["id"] for m in matches}
    assert all(m["basis"] != "DFT-VRH" for m in matches)
    assert main(["materials", "--show", "unknown"]) != 0
    assert "Unknown material" in capsys.readouterr().err
