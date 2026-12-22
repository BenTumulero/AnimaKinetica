"""Impossible parameter values are rejected before a simulation is built."""

import itertools

import pytest

from animakinetica import CellCultureSimulation, SimulationParameters
from animakinetica.core.parameters import PARAMETER_SETS_DIR, ParameterValidationError

BASE = [
    "base_parameters",
    "cell_properties/cell_GFI",
    "stoichiometry/anab_GFI",
    "stoichiometry/cata_GFI",
    "operating_modes/fed_batch",
    "operating_modes/chemostat",
    "operating_modes/perfusion",
]


@pytest.fixture(scope="module")
def parameters():
    return SimulationParameters.load_parameters(BASE)


@pytest.mark.parametrize("extra", sorted(
    path.relative_to(PARAMETER_SETS_DIR).with_suffix("").as_posix()
    for path in PARAMETER_SETS_DIR.rglob("*.yaml")
))
def test_bundled_parameter_sets_pass(extra):
    SimulationParameters.load_parameters(BASE + [extra]).validate()


@pytest.mark.parametrize("changes, named", [
    ({"reactor.V_reactor": -5}, "reactor.V_reactor"),
    ({"cell_properties.td": 0}, "cell_properties.td"),
    ({"reactor.N_max": 5}, "reactor.N_min"),
    ({"initial_conditions.X_inoc": 0}, "initial_conditions.X_inoc"),
    ({"cell_properties.protein_fraction": 2}, "cell_properties.protein_fraction"),
    ({"reactor.max_fill_fraction": 1.5}, "reactor.max_fill_fraction"),
    ({"reactor.d_impeller": 3}, "reactor.d_impeller"),
    ({"initial_conditions.C_Glc_init": float("nan")}, "initial_conditions.C_Glc_init"),
])
def test_impossible_values_stop_the_simulation(parameters, changes, named):
    with pytest.raises(ParameterValidationError, match=named):
        CellCultureSimulation(parameters=parameters.create_modified_parameter_object(changes))


def test_all_problems_are_reported_together(parameters):
    changed = parameters.create_modified_parameter_object(
        {"reactor.V_reactor": -5, "cell_properties.td": -1})
    with pytest.raises(ParameterValidationError) as error:
        changed.validate()
    assert "V_reactor" in str(error.value) and "cell_properties.td" in str(error.value)


def test_direct_assignment_is_checked(parameters):
    changed = parameters.create_modified_parameter_object({})
    changed.set_parameter_value("reactor.D_reactor", -1)
    with pytest.raises(ParameterValidationError, match="reactor.D_reactor"):
        CellCultureSimulation(parameters=changed)
