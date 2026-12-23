"""Reactor schematic: it shows what the model uses, for every setup."""

import re
import xml.etree.ElementTree as ElementTree

import pytest

from animakinetica import (
    CellCultureSimulation,
    FeedStrategy,
    GasController,
    OperatingMode,
    PerfusionStrategy,
    SimulationParameters,
)
from animakinetica.analysis import draw_reactor_setup
from animakinetica.models.gas_controllers import allowed_gas_controllers

FILES = [
    "base_parameters",
    "cell_properties/cell_GFI",
    "stoichiometry/anab_GFI",
    "stoichiometry/cata_GFI",
    "operating_modes/fed_batch",
    "operating_modes/perfusion",
    "operating_modes/chemostat",
]
REACTORS = [None, "bubble_column", "airlift", "rocking_bag_10L", "shake_flask"]


def load(reactor=None, **changes):
    files = FILES + ([f"reactors/{reactor}"] if reactor else [])
    parameters = SimulationParameters.load_parameters(files)
    changes = {name.replace("__", "."): value for name, value in changes.items()}
    return parameters.create_modified_parameter_object(changes) if changes else parameters


def draw(parameters, mode=OperatingMode.FEDBATCH, **kwargs):
    return draw_reactor_setup(
        parameters, mode, FeedStrategy.EXPONENTIAL, PerfusionStrategy.CONSTANT, **kwargs)


def texts(svg):
    """Return the visible text, after checking that the SVG is valid XML."""
    root = ElementTree.fromstring(svg)
    return [node.text for node in root.iter("{http://www.w3.org/2000/svg}text")]


@pytest.mark.parametrize("reactor", REACTORS)
def test_every_mode_and_cascade_draws(reactor):
    parameters = load(reactor)
    for mode in OperatingMode:
        for controller in allowed_gas_controllers(parameters.reactor.reactor_type):
            shown = texts(draw(parameters, mode, gas_controller=controller))
            assert ("Oxygen is not controlled" in shown) == (
                controller is GasController.FIXED and reactor != "shake_flask")


@pytest.mark.parametrize("mode, present", [
    (OperatingMode.BATCH, set()),
    (OperatingMode.FEDBATCH, {"Feed"}),
    (OperatingMode.BATCH_WITH_STARTUP_FEDBATCH, {"Feed"}),
    (OperatingMode.CHEMOSTAT, {"Feed", "Chemostat medium", "Outflow"}),
    (OperatingMode.PERFUSION, {"Perfusion medium", "Cell separator"}),
    (OperatingMode.CONCENTRATED_FEDBATCH, {"Feed", "Perfusion medium", "Cell separator"}),
    (OperatingMode.CONTINUOUS_PERFUSION,
     {"Feed", "Perfusion medium", "Cell separator", "Bleed"}),
], ids=lambda value: getattr(value, "name", ""))
def test_the_mode_sets_the_flows(mode, present):
    flows = {"Feed", "Chemostat medium", "Outflow", "Perfusion medium",
             "Cell separator", "Bleed"}
    assert flows & set(texts(draw(load(), mode))) == present


def test_phases_match_the_simulated_ones():
    parameters = load()
    for mode, strategy in [(OperatingMode.CHEMOSTAT, None),
                           (OperatingMode.CONTINUOUS_PERFUSION, PerfusionStrategy.CONSTANT)]:
        simulation = CellCultureSimulation(
            parameters=parameters, operating_mode=mode,
            feed_strategy=FeedStrategy.EXPONENTIAL, perfusion_strategy=strategy)
        data = simulation.run_simulation(number_of_batches=1)
        chips = [text[3:] for text in texts(draw_reactor_setup(simulation))
                 if re.match("[ABC]  ", text)]
        simulated = [name for name, *_ in data.batches[0].phases]
        assert [chip.upper().replace("-", "").replace(" ", "_") for chip in chips] == simulated
        # The result alone gives the same drawing as the simulation.
        assert draw_reactor_setup(data) == draw_reactor_setup(simulation)


def test_result_without_a_stored_cascade_says_so():
    simulation = CellCultureSimulation(
        parameters=load(), operating_mode=OperatingMode.BATCH)
    data = simulation.run_simulation(number_of_batches=1)
    del data.gas_controller  # as in results saved before the field existed
    assert any("not stored" in text for text in texts(draw_reactor_setup(data)))


def test_only_changed_values_are_marked():
    parameters = load(reactor__Fg_max=2.0)
    assert not any("\u25cf" in text for text in texts(draw(parameters)))
    marked = [text for text in texts(draw(parameters, changed=["reactor.Fg_max"]))
              if text.startswith("\u25cf")]
    assert marked == ["\u25cf changed from the preset", "\u25cf 0.3\u20132 L/L/h"]


def test_the_vessel_follows_its_dimensions():
    def width(svg):
        left, right = map(float, re.search(r'd="M([\d.]+) 249 .*? H([\d.]+) Q', svg).groups())
        return right - left

    narrow = draw(load(reactor__D_reactor=1.3))
    wide = draw(load(reactor__D_reactor=1.5))
    assert width(narrow) < width(wide)
    assert "drawn wider than it is" in texts(draw(load(reactor__D_reactor=0.8,
                                                       reactor__d_impeller=0.3)))
    assert "drawn narrower than it is" in texts(draw(load(reactor__D_reactor=1.8)))
    assert "rotate(-6.00" in draw(load("rocking_bag_10L", reactor__angle_max=6))


def test_a_parameter_set_needs_an_operating_mode():
    with pytest.raises(ValueError, match="operating_mode"):
        draw_reactor_setup(load())
