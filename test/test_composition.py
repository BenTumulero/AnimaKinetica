"""Stoichiometry derived from cell composition."""
import pickle

import pytest

from animakinetica import (
    CellCultureSimulation, FeedStrategy, OperatingMode, PerfusionStrategy, SimulationParameters)
from animakinetica.core.parameters import ParameterValidationError
from animakinetica.models import composition

AMINO_ACIDS = list(composition.PROTEIN_AMINO_ACIDS)
# anab_GFI.yaml differs from its source sheet for these two (0.4 % and 0.008 %).
KNOWN_GFI_DIFFERENCES = {"Cys": 5e-3, "Thr": 1e-4}


def load(*files):
    return SimulationParameters.load_parameters(["base_parameters", *files])


def gfi():
    return load("cell_properties/cell_GFI", "stoichiometry/anab_GFI", "stoichiometry/cata_GFI")


def humbird():
    return load("cell_properties/cell_Humbird", "stoichiometry/anab_Humbird_cell",
                "stoichiometry/cata_Humbird_wildtype")


def derive(params, anabolism="composition", catabolism="supplied", **options):
    changes = {"stoichiometry.anabolism": anabolism, "stoichiometry.catabolism": catabolism}
    changes.update({f"stoichiometry.{k}": v for k, v in options.items()})
    return params.create_modified_parameter_object(changes)


GFI_YIELDS = dict(Y_X_Glc=0.471, Y_X_Gln=1.979, td_measured=18.0)


@pytest.mark.parametrize("make, loose", [(gfi, KNOWN_GFI_DIFFERENCES), (humbird, {})])
def test_composition_reproduces_supplied_anabolism(make, loose):
    supplied = make()
    derived = derive(supplied)
    for name in ["Glc", "Glu", "CO2", "H2O", "delta_Hf", "delta_Gf", *AMINO_ACIDS]:
        expected = float(getattr(supplied.anabolic_reaction, name))
        assert float(getattr(derived.anabolic_reaction, name)) == pytest.approx(
            expected, rel=loose.get(name, 1e-5)), name
    for name in ["M_biomass", "M_protein", "M_AAs_ex_glutamine", "biomass_H", "biomass_O",
                 "biomass_N", "cells_per_mol"]:
        assert float(getattr(derived.cell_properties, name)) == pytest.approx(
            float(getattr(supplied.cell_properties, name)), rel=1e-9), name


@pytest.mark.parametrize("composition_", [(0.46, 0.14, 0.02, 0.12), (0.3, 0.4, 0.2, 0.05), (1, 0, 0, 0)])
def test_anabolism_closes_element_balances(composition_):
    result = composition.derive_anabolism(*composition_)
    for element in "CHON":
        net = result["biomass"][element] + sum(
            nu * composition._SPECIES[s][0][element]
            for s, nu in result["reaction"].items() if s != "DCM")
        assert net == pytest.approx(0, abs=1e-12), element


def test_only_the_proportions_matter():
    a = composition.derive_anabolism(0.46, 0.14, 0.02, 0.12)
    b = composition.derive_anabolism(*(x / 0.74 for x in (0.46, 0.14, 0.02, 0.12)))
    assert a["reaction"] == pytest.approx(b["reaction"])


@pytest.mark.parametrize("make, options", [
    (gfi, dict(catabolism="measured_yields", **GFI_YIELDS)),
    (gfi, dict(catabolism="fixed_yields")),
    (humbird, dict(catabolism="fixed_yields")),
])
def test_both_catabolism_routes_reproduce_supplied(make, options):
    supplied = make()
    derived = derive(supplied, anabolism="supplied", **options)
    for name in ["Glc", "Gln", "O2", "NH3", "Lac", "CO2", "H2O", "delta_Hf"]:
        assert float(getattr(derived.catabolic_reaction, name)) == pytest.approx(
            float(getattr(supplied.catabolic_reaction, name)), rel=1e-5), name


def test_switching_back_restores_supplied_values():
    supplied = humbird()
    derived = derive(supplied, catabolism="measured_yields", **GFI_YIELDS)
    assert float(derived.catabolic_reaction.Lac) != float(supplied.catabolic_reaction.Lac)
    back = derive(derived, anabolism="supplied")
    for section in ("cell_properties", "anabolic_reaction", "catabolic_reaction"):
        assert getattr(back, section) == getattr(supplied, section), section


def test_composition_change_updates_derived_values():
    base = derive(gfi())
    changed = base.create_modified_parameter_object({"cell_properties.lipid_fraction": 0.3})
    assert float(changed.anabolic_reaction.Glc) != float(base.anabolic_reaction.Glc)
    assert float(changed.cell_properties.cells_per_mol) != float(base.cell_properties.cells_per_mol)


@pytest.mark.parametrize("options, message", [
    (dict(catabolism="measured_yields"), "Y_X_Glc"),
    (dict(catabolism="measured_yields", **{**GFI_YIELDS, "td_measured": 36.0}), "lactate yield"),
    (dict(catabolism="measured_yields", **{**GFI_YIELDS, "Y_X_Glc": 5.0}), "no glucose"),
    (dict(catabolism="nonsense"), "catabolism must be one of"),
])
def test_impossible_input_is_refused(options, message):
    with pytest.raises(ParameterValidationError, match=message):
        # The Humbird files carry no measured yields.
        derive(humbird() if message == "Y_X_Glc" else gfi(), **options)


def test_save_load_and_pickle(tmp_path):
    from animakinetica.core.parameters import ParameterIO
    derived = derive(gfi(), catabolism="measured_yields", **GFI_YIELDS)
    path = tmp_path / "derived.yaml"
    ParameterIO.save_yaml(derived._to_yaml_dict(), path)
    loaded = SimulationParameters.load_parameters(str(path))
    for section in ("anabolic_reaction", "catabolic_reaction"):
        for name, value in vars(getattr(derived, section)).items():
            if value is not None:
                assert float(getattr(getattr(loaded, section), name)) == pytest.approx(float(value))

    old = gfi()
    del old.__dict__["stoichiometry"]
    assert pickle.loads(pickle.dumps(old)).stoichiometry.anabolism.value == "supplied"


@pytest.mark.parametrize("mode", list(OperatingMode))
def test_derived_stoichiometry_runs_and_matches_supplied(mode):
    supplied = gfi()
    derived = derive(supplied, catabolism="measured_yields", **GFI_YIELDS)
    mode_files = {"BATCH": [], "CHEMOSTAT": ["fed_batch", "chemostat"],
                  "BATCH_WITH_STARTUP_FEDBATCH": ["fed_batch"], "FEDBATCH": ["fed_batch"],
                  "PERFUSION": ["perfusion"], "CONCENTRATED_FEDBATCH": ["fed_batch", "perfusion"],
                  "CONTINUOUS_PERFUSION": ["fed_batch", "perfusion"]}[mode.name]
    strategies = {}
    if "fed_batch" in mode_files:
        strategies["feed_strategy"] = FeedStrategy.EXPONENTIAL
    if "perfusion" in mode_files:
        strategies["perfusion_strategy"] = PerfusionStrategy.CONSTANT
    stats = []
    for base in (supplied, derived):
        params = base
        for name in mode_files:
            params.update(f"operating_modes/{name}")
        sim = CellCultureSimulation(parameters=params, operating_mode=mode, **strategies)
        stats.append(sim.run_simulation(number_of_batches=1).summary_stats)
    for key in ("STY_kg_m3_day", "medium_conversion_efficiency_m3_kg",
                "feed_conversion_efficiency_kg_kg"):
        assert stats[1][key] == pytest.approx(stats[0][key], rel=2e-3), key
