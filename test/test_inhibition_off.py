"""Compounds switched off with the "none" inhibition model."""

import contextlib
import io

import pytest

from animakinetica import CellCultureSimulation, OperatingMode, SimulationParameters
from animakinetica.models.events import ammonia_IC100_event, lactate_IC100_event

OFF = {f"inhibition_model_{name}": "none" for name in ("Lac", "Amm", "Osm", "O2", "CO2")}


def simulate(**models):
    with contextlib.redirect_stdout(io.StringIO()):
        parameters = SimulationParameters.load_parameters([
            "base_parameters", "cell_properties/cell_GFI",
            "stoichiometry/anab_GFI", "stoichiometry/cata_GFI"])
        return CellCultureSimulation(
            parameters=parameters, operating_mode=OperatingMode.BATCH, **models)


def events(simulation):
    return {event for phase in simulation._phase_events.values() for event in phase}


def test_no_compound_inhibits():
    factors = simulate(**OFF).kinetic_model.calculate_inhibition_factors(
        C_Lac=500.0, C_Amm=100.0, C_O2=1.0, C_CO2=50.0, Osm=900.0)
    assert set(factors.values()) == {1.0}


@pytest.mark.parametrize("name, event", [("Lac", lactate_IC100_event),
                                         ("Amm", ammonia_IC100_event)])
def test_none_removes_only_that_stop_condition(name, event):
    both = {lactate_IC100_event, ammonia_IC100_event}
    assert both <= events(simulate())
    chosen = events(simulate(**{f"inhibition_model_{name}": "none"}))
    assert both & chosen == both - {event}


@pytest.mark.parametrize("name", ["O2", "CO2"])
def test_unknown_on_off_choice_is_rejected(name):
    with pytest.raises(ValueError, match=name):
        simulate(**{f"inhibition_model_{name}": "linear"})
