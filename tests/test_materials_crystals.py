"""The opt-in ideal-phase data are never part of a default engineering search."""

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from terra.materials import (
    catalog,
    crystal_catalog,
    get_crystal,
    get_material,
    search,
    search_crystals,
)


def test_dft_is_explicit_and_separate():
    dft = crystal_catalog()
    assert len(dft) == 1128
    # No standard weight, low Reuss bound, near-singular tensor, low precision.
    for excluded in ("mp-113", "mp-569289", "mp-10744", "mp-10390"):
        assert f"dft-{excluded}" not in dft
    assert not set(dft).intersection(catalog())
    m = get_crystal("DFT-MP-10003")
    assert m in search_crystals("Nb4CoSi mp-10003")
    assert not search("DFT-VRH")
    assert m.as_dict()["basis"] == "DFT-VRH"
    with pytest.raises(KeyError):
        get_material(m.id)
    with pytest.raises(KeyError, match="search_crystals"):
        get_crystal("titanium")
    dft.clear()
    assert get_crystal(m.id) is m


def test_de_jong_nb4cosi_against_archive():
    # de Jong et al., mp-10003. The POSCAR unit cell has two formula units.
    m = get_crystal("dft-mp-10003")
    k, g = 194.268884359e9, 97.1416044794e9
    assert_allclose(m.nu, 0.28570074252, rtol=1.0e-10)
    assert_allclose(m.E, 9 * k * g / (3 * k + g), rtol=1.0e-10)
    assert_allclose(m.stiffness()[3, 3], g, rtol=1.0e-10)
    cell_mass = (8 * 92.906 + 2 * 58.933 + 2 * 28.085) * 1.66053906892e-27
    volume = 6.221780**2 * 5.022400 * 1.0e-30
    assert_allclose(m.density, cell_mass / volume, rtol=1.0e-5)
    assert len(m.provenance("density").references) == 2
    atomic_mass_credit, url = m.provenance("density").references[0]
    assert "© CIAAW/IUPAC 2024" in atomic_mass_credit
    assert url.endswith("/abridged-atomic-weights.htm")
    assert ("G_Reuss", 96.8445345574, "GPa") in m.provenance("E").inputs


def test_crystal_bounds_and_metadata():
    for key, m in crystal_catalog().items():
        assert key.startswith("dft-mp-")
        assert m.model == "isotropic" and m.basis == "DFT-VRH"
        assert "0 K" in m.condition and "zero pressure" in m.condition
        assert m.density > 0 and np.isfinite(m.density)
        assert "n_Tc" not in {n for n, _, _ in m.provenance("density").inputs}
        assert m.provenance("E").url == "https://doi.org/10.5061/dryad.h505v"
        assert m.provenance("nu") == m.provenance("E")
        data = {k: x for k, x, _ in m.provenance("E").inputs}
        for k in ("K", "G"):
            assert data[f"{k}_Reuss"] > 2.0
            assert data[f"{k}_Reuss"] <= data[f"{k}_VRH"] + 1.0e-8
            assert data[f"{k}_VRH"] <= data[f"{k}_Voigt"] + 1.0e-8
        assert np.linalg.eigvalsh(m.stiffness()).min() > 0
        json.dumps(m.as_dict(), allow_nan=False)


def test_crystal_mass_can_be_replayed_from_each_report():
    # Reconstruct density from a standalone citation. This also guards the
    # Å³ to m³ factor, non-reduced cell multiplicities and CODATA edition.
    for m in crystal_catalog().values():
        source = m.provenance("density")
        quantity = {name: (value, unit) for name, value, unit in source.inputs}
        assert len(quantity) == len(source.inputs)
        assert quantity["volume"][1] == "Å³"
        assert quantity["u"] == (1.66053906892e-27, "kg")
        assert "CODATA 2022" in source.references[1][0]
        elements = {k[2:] for k in quantity if k.startswith("n_")}
        assert elements == {k[3:] for k in quantity if k.startswith("Ar_")}
        mass = 0.0
        for symbol in sorted(elements):
            n, unit = quantity["n_" + symbol]
            weight, weight_unit = quantity["Ar_" + symbol]
            assert n == int(n) and n > 0 and unit == weight_unit == "1"
            mass += n * weight * quantity["u"][0]
        assert m.density == pytest.approx(mass / (quantity["volume"][0] * 1e-30), rel=1e-13)


def test_crystals_cli_is_opt_in(capsys):
    from terra.cli import main

    assert main(["materials", "--show", "dft-mp-10003"]) != 0
    assert "Unknown material" in capsys.readouterr().err
    assert main(["materials", "--crystals", "--show", "dft-mp-10003"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["basis"] == "DFT-VRH"
    assert report["model"] == "isotropic"
