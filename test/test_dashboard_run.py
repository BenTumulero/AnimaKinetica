"""Dashboard run form: every operating mode, input conflicts, and the export."""

import base64
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from animakinetica import FeedStrategy, GasController, OperatingMode, PerfusionStrategy
from animakinetica.models.gas_controllers import allowed_gas_controllers

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def widget(widgets, label):
    return next(w for w in widgets if w.label.startswith(label))


def open_form(mode, cell_set="GFI"):
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    widget(app.selectbox, "Operating mode").set_value(mode).run()
    widget(app.selectbox, "Growth preset").set_value(cell_set.split()[0]).run()
    widget(app.selectbox, "Stoichiometry preset").set_value(cell_set).run()
    return app


@pytest.mark.parametrize("cell_set", ["GFI", "Humbird (wild type)"])
@pytest.mark.parametrize("mode", list(OperatingMode), ids=lambda mode: mode.name)
def test_every_mode_runs_and_fills_the_tabs(mode, cell_set):
    app = open_form(mode, cell_set)
    widget(app.button, "Run simulation").click().run()
    assert not app.exception and not app.error
    assert float(widget(app.metric, "Space-time yield").value) > 0

    archive = app.session_state["run_result"][2]
    names = zipfile.ZipFile(io.BytesIO(archive)).namelist()
    assert {Path(name).suffix for name in names} == {".xlsx", ".yaml", ".pkl"}


def test_changed_value_reaches_the_model_and_marks_old_results():
    app = open_form(OperatingMode.FEDBATCH)
    widget(app.button, "Run simulation").click().run()
    before = widget(app.metric, "Space-time yield").value

    widget(app.slider, "Maximum doubling time").set_value(36.0).run()
    assert any("settings changed" in w.value for w in app.warning)

    widget(app.button, "Run simulation").click().run()
    simulation = app.session_state["run_result"][1].simulation_object
    assert float(simulation.parameters["cell_properties.td"]) == 36.0
    assert widget(app.metric, "Space-time yield").value != before


def test_conflicting_geometry_blocks_the_run():
    app = open_form(OperatingMode.FEDBATCH)
    widget(app.number_input, "Impeller diameter").set_value(2.0).run()
    assert any("impeller" in e.value for e in app.error)
    assert widget(app.button, "Run simulation").disabled


@pytest.mark.parametrize("mode", list(OperatingMode), ids=lambda mode: mode.name)
def test_optimization_runs_in_every_mode(mode):
    app = open_form(mode)
    widget(app.button, "Run simulation").click().run()
    widget(app.slider, "Search rounds").set_value(1).run()
    widget(app.button, "Optimize").click().run()
    assert not app.exception
    assert not any("failed" in e.value for e in app.error)
    result = app.session_state["optimize_result"][1]
    assert result.capabilities.has_optimization
    infeasible = result.simulation_object.optimization_manager.optimization_result.fun >= 1000
    assert infeasible == any("process criteria" in e.value for e in app.error)


REACTOR_TYPES = {
    "Bubble column": "bubble_column", "Airlift": "airlift",
    "Rocking bag": "rocking_bag", "Shake flask": "shake_flask",
}
REACTOR_LABELS = list(REACTOR_TYPES)


def load_reactor_type(app):
    label = widget(app.selectbox, "Reactor").value
    return REACTOR_TYPES[label]


@pytest.mark.parametrize("reactor", REACTOR_LABELS)
def test_every_reactor_and_gas_control_runs(reactor):
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    widget(app.selectbox, "Reactor").set_value(reactor).run()
    assert not app.exception and not app.error
    modes = widget(app.selectbox, "Operating mode").options
    assert (len(modes) == 3) == reactor.startswith("Shake")
    widget(app.selectbox, "Duration").set_value("One batch").run()
    reactor_type = load_reactor_type(app)
    for controller in allowed_gas_controllers(reactor_type):
        widget(app.selectbox, "Gas control cascade").set_value(controller).run()
        widget(app.button, "Run simulation").click().run()
        assert not app.exception and not app.error
        simulation = app.session_state["run_result"][1].simulation_object
        assert simulation.gas_controller is controller
        assert simulation.parameters.reactor.reactor_type == reactor_type


def test_changes_are_counted_and_reset():
    app = open_form(OperatingMode.FEDBATCH)
    preset = widget(app.slider, "Maximum doubling time").value
    widget(app.slider, "Maximum doubling time").set_value(36.0).run()
    widget(app.slider, "Glucose (").set_value(30.0).run()
    assert any("2 parameters changed" in m.value for m in app.markdown)
    widget(app.button, "Reset all").click().run()
    assert any("0 parameters changed" in m.value for m in app.markdown)
    assert widget(app.slider, "Maximum doubling time").value == preset


def assert_boxes_match(app):
    boxes = {w.label: w for w in app.number_input}
    assert app.slider
    for slider in app.slider:
        if isinstance(slider.value, tuple):
            held = tuple(boxes[f"{slider.label}, {end}"].value for end in ("lowest", "highest"))
        else:
            held = boxes[slider.label].value
        assert held == slider.value, slider.label


@pytest.mark.parametrize("reactor", ["Stirred tank", "Bubble column", "Airlift",
                                     "Rocking bag", "Shake flask"])
def test_every_slider_has_a_box_with_the_same_value(reactor):
    app = open_form(OperatingMode.FEDBATCH)
    widget(app.selectbox, "Reactor").set_value(reactor).run()
    for mode in widget(app.selectbox, "Operating mode").options:
        select = widget(app.selectbox, "Operating mode")
        select.select_index(select.options.index(mode)).run()
        assert not app.exception
        assert_boxes_match(app)


def test_slider_and_box_follow_each_other():
    app = open_form(OperatingMode.FEDBATCH)
    name = "Maximum doubling time"
    preset = widget(app.slider, name).value

    # A typed value need not lie on a step of the slider.
    widget(app.number_input, name).set_value(36.123).run()
    assert widget(app.slider, name).value == 36.123
    assert widget(app.selectbox, "Growth preset").value == "Custom"
    widget(app.slider, name).set_value(40.0).run()
    assert widget(app.number_input, name).value == 40.0

    # An emptied box goes back to the slider's value.
    widget(app.number_input, name).set_value(None).run()
    assert widget(app.number_input, name).value == widget(app.slider, name).value == 40.0

    widget(app.button, "Run simulation").click().run()
    simulation = app.session_state["run_result"][1].simulation_object
    assert float(simulation.parameters["cell_properties.td"]) == 40.0
    widget(app.number_input, "Search rounds").set_value(7).run()
    assert widget(app.slider, "Search rounds").value == 7

    widget(app.button, "Reset all").click().run()
    assert widget(app.slider, name).value == widget(app.number_input, name).value == preset
    assert not app.exception
    assert_boxes_match(app)


def test_range_slider_has_a_box_for_each_end():
    app = open_form(OperatingMode.FEDBATCH)
    widget(app.selectbox, "Reactor").set_value("Shake flask").run()
    name = "Wanted equilibrium pH of the medium"
    widget(app.number_input, f"{name}, highest").set_value(7.9).run()
    assert widget(app.slider, name).value == (7.0, 7.9)
    # An end typed past the other one takes the other along.
    widget(app.number_input, f"{name}, lowest").set_value(7.95).run()
    assert widget(app.slider, name).value == (7.95, 7.95)
    widget(app.slider, name).set_value((6.8, 7.4)).run()
    assert_boxes_match(app)


def test_batch_limit_starts_afresh_when_the_number_of_batches_changes():
    script = """
import streamlit as st
from views._ui import number_slider
n = st.session_state.get("n", 5)
number_slider("Max batches", 1, n, n, 1, key="max_batches")
"""
    sys.path.insert(0, str(APP.parent))
    app = AppTest.from_string(script).run()
    app.number_input[0].set_value(4).run()
    assert app.slider[0].value == 4
    app.session_state["n"] = 3
    app.run()
    assert not app.exception and app.slider[0].value == app.number_input[0].value == 3


def labels(app):
    return {w.label.split(" (")[0] for w in [*app.slider, *app.number_input]}


def test_inputs_follow_the_strategy_and_gas_cascade():
    app = open_form(OperatingMode.FEDBATCH)
    assert "Exponential feed rate" in labels(app)
    assert "Linear feed increase" not in labels(app)
    widget(app.selectbox, "Feed strategy").set_value(FeedStrategy.LINEAR).run()
    assert "Linear feed increase" in labels(app)
    assert "Exponential feed rate" not in labels(app)

    assert "Maximum stirrer speed" in labels(app)
    widget(app.selectbox, "Gas control cascade").set_value(GasController.FIXED).run()
    assert "Stirrer speed" in labels(app)
    assert "Maximum stirrer speed" not in labels(app)

    # A held value above the preset maximum must still run.
    widget(app.slider, "Stirrer speed").set_value(80.0).run()
    assert not app.error
    widget(app.button, "Run simulation").click().run()
    parameters = app.session_state["run_result"][1].simulation_object.parameters
    assert float(parameters["reactor.N_min"]) == float(parameters["reactor.N_max"]) == 80


def test_reactor_and_bag_size_set_the_starting_values():
    app = open_form(OperatingMode.FEDBATCH)

    def volume():
        assert not app.exception and not app.error
        assert any("0 parameters changed" in m.value for m in app.markdown)
        return widget(app.number_input, "Reactor volume").value

    assert not any(char.isdigit() for name in widget(app.selectbox, "Reactor").options
                   for char in name)
    for reactor, expected in [("Shake flask", 0.25), ("Bubble column", 2500),
                              ("Rocking bag", 10), ("Airlift", 2500), ("Stirred tank", 2500)]:
        widget(app.selectbox, "Reactor").set_value(reactor).run()
        assert volume() == expected
        assert ("Bag size" in [w.label for w in app.selectbox]) == (reactor == "Rocking bag")

    widget(app.selectbox, "Reactor").set_value("Rocking bag").run()
    widget(app.selectbox, "Bag size").set_value("50 L").run()
    assert volume() == 50
    widget(app.button, "Run simulation").click().run()
    parameters = app.session_state["run_result"][1].simulation_object.parameters
    assert float(parameters["gas_transfer.kla_coefficient"]) == 0.0012


def test_choices_sit_in_their_tabs():
    app = open_form(OperatingMode.CONTINUOUS_PERFUSION)
    tabs = {tab.label: tab for tab in app.tabs}
    assert {w.label for w in tabs["Reactor & operation"].selectbox} == {
        "Reactor", "Operating mode", "Duration"}
    schedule = {"Maximum culture age", "Yearly uptime"}
    assert schedule <= {w.label.split(" (")[0] for w in tabs["Reactor & operation"].slider}
    assert not schedule & {w.label.split(" (")[0] for w in tabs["Medium"].slider}
    for name, strategy in (("Fed-batch", "Feed"), ("Perfusion", "Perfusion")):
        assert [w.label for w in tabs[name].selectbox] == [f"{strategy} strategy"]
        assert {"Operation", "Medium formulation"} <= {
            h.value for h in tabs[name].subheader}
    assert list(tabs).index("Growth and Inhibition") + 1 == list(tabs).index(
        "Cell Composition and stoichiometry")
    composition = tabs["Cell Composition and stoichiometry"]
    assert any(w.label.startswith("Dry mass fraction") for w in composition.slider)
    assert not any(w.label.startswith("Dry mass fraction")
                   for w in tabs["Growth and Inhibition"].slider)
    assert {w.label for w in tabs["Gas and pH"].selectbox} == {
        "Gas control cascade", "Gas transfer model"}

    # A mode that the new reactor does not support falls back to fed-batch.
    widget(app.selectbox, "Reactor").set_value("Shake flask").run()
    assert not app.exception
    assert widget(app.selectbox, "Operating mode").value is OperatingMode.FEDBATCH
    assert "Perfusion" not in {tab.label for tab in app.tabs}

    # A mode that it does support is kept.
    widget(app.selectbox, "Operating mode").set_value(OperatingMode.BATCH).run()
    assert "Fed-batch" not in {tab.label for tab in app.tabs}
    widget(app.selectbox, "Reactor").set_value("Airlift").run()
    assert widget(app.selectbox, "Operating mode").value is OperatingMode.BATCH
    transfer = {w.label.split(" (")[0]
                for tab in app.tabs if tab.label == "Gas and pH"
                for w in [*tab.slider, *tab.number_input]}
    assert {"Headspace pressure", "Bubble diameter", "Bubble rise velocity",
            "Liquid film coefficient k_L"} <= transfer


def test_derived_numbers_follow_the_inputs():
    app = open_form(OperatingMode.FEDBATCH)

    def captions():
        return " | ".join(c.value for c in app.caption)

    assert "4.76 % of air saturation" in captions()
    assert "0.00381 % of air saturation" in captions()  # Monod constant
    assert "105 % of air saturation" in captions()  # IC50
    assert "Dry cell mass" in captions()
    assert widget(app.number_input, "Wet cell mass").label == "Wet cell mass (pg)"
    assert "Maximum culture volume: 2,000 L" in captions()
    assert "Initial volume: 600 L" in captions()
    widget(app.number_input, "Reactor volume").set_value(1000.0).run()
    widget(app.slider, "Dissolved oxygen setpoint").set_value(0.105).run()
    assert "Maximum culture volume: 800 L" in captions()
    assert "50 % of air saturation" in captions()


def test_cell_concentrations_are_in_billions_per_litre_with_cell_matter():
    app = open_form(OperatingMode.FEDBATCH)

    def captions():
        return " | ".join(c.value for c in app.caption)

    inoculum = widget(app.number_input, "Inoculum concentration")
    assert inoculum.value == pytest.approx(0.6) and "10⁹ cells/L" in inoculum.label
    inoculum.set_value(2.0).run()
    # Wet mass and dry fraction sit further down; the numbers must still follow.
    widget(app.number_input, "Wet cell mass").set_value(4000.0).run()
    widget(app.slider, "Dry mass fraction").set_value(0.25).run()
    assert "8 g/L WCM, 2 g/L DCM" in captions()
    assert "Dry cell mass: 1,000 pg" in captions()

    widget(app.button, "Run simulation").click().run()
    assert not app.exception and not app.error
    model = app.session_state["run_result"][1]
    assert float(model.simulation_object.parameters["initial_conditions.X_inoc"]) == 2e9
    assert float(model.simulation_object.parameters["cell_properties.wet_cell_mass"]
                 ) == pytest.approx(4e-9)
    row = next(d.value for d in app.dataframe if "Final WCM (g/L)" in d.value).iloc[0]
    assert row["Final WCM (g/L)"] == pytest.approx(
        4 * row["Final cell density (10⁹ cells/L)"], abs=0.03)
    assert row["Final DCM (g/L)"] == pytest.approx(row["Final WCM (g/L)"] / 4, abs=0.01)
    table = next(d.value for d in app.dataframe
                 if "Final Cell Density (g/L WCM)" in d.value).iloc[0]
    assert table["Final Cell Density (g/L WCM)"] == pytest.approx(
        4 * table["Final Cell Density (10^9 cells/L)"])
    assert table["Final Cell Density (g/L DCM)"] == pytest.approx(
        table["Final Cell Density (g/L WCM)"] / 4)


def test_inhibition_model_sets_its_own_inputs_and_reaches_the_model():
    app = open_form(OperatingMode.FEDBATCH)

    def model(name):
        return widget(app.selectbox, f"{name} inhibition model")

    # The preset models: power decay for lactate and ammonia, linear for osmolality.
    assert [model(name).value for name in ("Lactate", "Ammonia", "Osmolality")] == [
        "power_decay", "power_decay", "linear"]
    shown = labels(app)
    assert {"Lactate IC100", "Lactate power-decay exponent"} <= shown
    assert "Lactate IC50" not in shown
    assert {"Osmolality IC100", "Reference osmolality"} <= shown
    assert not {"Osmolality IC50", "Osmolality power-decay exponent"} & shown

    # Every model shows its own constants, and only those.
    model("Lactate").set_value("hyperbolic").run()
    shown = labels(app)
    assert "Lactate IC50" in shown
    assert "Lactate power-decay exponent" not in shown
    # The IC100 stays: it stops the run and scales the perfusion strategies.
    assert "Lactate IC100" in shown
    assert any("not used by this model" in c.value for c in app.caption)
    assert any(r"g_{Lac} = \frac{1}{1 + C_{Lac} / IC_{50,Lac}}" in e.value
               for e in app.latex)

    model("Osmolality").set_value("power_decay").run()
    assert "Osmolality power-decay exponent" in labels(app)

    # CO2 has no IC50 input, because its model does not use one.
    assert "CO2 IC50" not in labels(app)

    # The choice reaches the kinetic model, and changes the result.
    assert any("2 parameters changed" in m.value for m in app.markdown)
    widget(app.button, "Run simulation").click().run()
    assert not app.exception and not app.error
    simulation = app.session_state["run_result"][1].simulation_object
    assert simulation.kinetic_model.inhibition_model_Lac == "hyperbolic"
    assert simulation.kinetic_model.inhibition_model_Osm == "power_decay"

    # The optimization starts from the same models.
    widget(app.slider, "Search rounds").set_value(1).run()
    widget(app.button, "Optimize").click().run()
    assert not app.exception
    optimized = app.session_state["optimize_result"][1].simulation_object
    assert optimized.kinetic_model.inhibition_model_Lac == "hyperbolic"
    assert optimized.kinetic_model.inhibition_model_Osm == "power_decay"

    # Choosing another model afterwards marks the results as old.
    model("Ammonia").set_value("linear").run()
    assert any("settings changed" in w.value for w in app.warning)


def test_no_inhibition_hides_inputs_and_reaches_the_model():
    app = open_form(OperatingMode.FEDBATCH)
    names = ("Lactate", "Ammonia", "Osmolality", "Oxygen", "Carbon dioxide")
    for name in names:
        widget(app.selectbox, f"{name} inhibition model").set_value("none").run()
    assert not app.exception and not app.error
    assert any("5 parameters changed" in m.value for m in app.markdown)
    assert not {label for label in labels(app)
                if "IC50" in label or "IC100" in label or "inhibition" in label
                or label == "Reference osmolality"}

    widget(app.button, "Run simulation").click().run()
    assert not app.exception and not app.error
    simulation = app.session_state["run_result"][1].simulation_object
    factors = simulation.kinetic_model.calculate_inhibition_factors(
        C_Lac=500.0, C_Amm=100.0, C_O2=1.0, C_CO2=50.0, Osm=900.0)
    assert set(factors.values()) == {1.0}

    # The toxicity-based perfusion strategies still scale with the IC100.
    app = open_form(OperatingMode.PERFUSION)
    widget(app.selectbox, "Perfusion strategy").set_value(
        PerfusionStrategy.TOXICITY_BASED_STEP).run()
    widget(app.selectbox, "Lactate inhibition model").set_value("none").run()
    assert "Lactate IC100" in labels(app)


def test_setup_curves_follow_the_chosen_models_and_values():
    app = open_form(OperatingMode.FEDBATCH)

    def curves():
        cells = next(tab for tab in app.tabs if tab.label == "Growth and Inhibition")
        specs = [json.loads(chart.proto.spec) for chart in cells.get("plotly_chart")]
        return {spec["layout"]["xaxis"]["title"]["text"]: spec for spec in specs}

    def factors(title):
        values = curves()[title]["data"][0]["y"]
        return json.dumps(values)

    lactate = "Lactate Concentration (mmol/L)"
    assert len(curves()) == 9  # lag, three nutrients and five inhibitors
    assert not app.exception

    before = factors(lactate)
    widget(app.selectbox, "Lactate inhibition model").set_value("linear").run()
    linear = factors(lactate)
    assert linear != before
    widget(app.slider, "Lactate IC100").set_value(200.0).run()
    assert factors(lactate) != linear

    before = factors("Time (h)")
    widget(app.slider, "Lag phase duration").set_value(24.0).run()
    assert not app.exception and factors("Time (h)") != before

    before = factors("Glucose (mmol/L)")
    widget(app.slider, "Glucose Monod constant").set_value(3.0).run()
    assert factors("Glucose (mmol/L)") != before


def test_setup_curves_reach_constants_above_the_preset():
    app = open_form(OperatingMode.FEDBATCH)
    widget(app.slider, "Ammonia IC100").set_value(30.0).run()
    widget(app.slider, "Osmolality IC100").set_value(900.0).run()
    widget(app.slider, "Glucose Monod constant").set_value(5.0).run()
    assert not app.exception

    cells = next(tab for tab in app.tabs if tab.label == "Growth and Inhibition")
    specs = [json.loads(chart.proto.spec) for chart in cells.get("plotly_chart")]
    by_axis = {spec["layout"]["xaxis"]["title"]["text"]: spec for spec in specs}

    def reach(title):
        x = by_axis[title]["data"][0]["x"]
        # Plotly may send the values as a typed array.
        if isinstance(x, dict):
            x = np.frombuffer(base64.b64decode(x["bdata"]), dtype=x["dtype"])
        return max(x)

    assert reach("Ammonia Concentration (mmol/L)") >= 30
    assert reach("Osmolality (mOsm)") >= 900
    assert reach("Glucose (mmol/L)") >= 5


def test_growth_equation_lists_the_active_factors():
    app = open_form(OperatingMode.FEDBATCH)

    def overview():
        return next(e.value for e in app.latex if r"\mu &=" in e.value)

    assert r"IF &= g_{Lac} \cdot g_{Amm} \cdot g_{Osm} \cdot g_{O_2} \cdot g_{CO_2}" in overview()
    widget(app.selectbox, "Ammonia inhibition model").set_value("none").run()
    assert "g_{Amm}" not in overview() and "g_{Lac}" in overview()
    for name in ("Lactate", "Osmolality", "Oxygen", "Carbon dioxide"):
        widget(app.selectbox, f"{name} inhibition model").set_value("none").run()
    assert "IF &= 1" in overview()


def test_every_input_has_hover_text():
    sys.path.insert(0, str(APP.parent))
    from views.help import HELP
    from views.setup import LABELS

    # The two choices have their text in CHOICES, like the other selectors.
    assert set(HELP) == {p for p in LABELS
                         if p not in ("stoichiometry.anabolism", "stoichiometry.catabolism",
                                      "cell_properties.viscosity_limit_source")}
    for mode in (OperatingMode.FEDBATCH, OperatingMode.CONTINUOUS_PERFUSION):
        app = open_form(mode)
        assert all(w.help for w in [*app.slider, *app.number_input, *app.selectbox]
                   if w.label != "Result file")


def test_cell_preset_sets_the_values_and_turns_custom_on_edit():
    app = open_form(OperatingMode.FEDBATCH)

    def preset():
        return widget(app.selectbox, "Growth preset")

    def doubling():
        return widget(app.slider, "Maximum doubling time")

    gfi = doubling().value
    preset().set_value("Humbird").run()
    humbird = doubling().value
    assert humbird != gfi

    doubling().set_value(36.0).run()
    assert preset().value == "Custom"
    widget(app.button, "Run simulation").click().run()
    parameters = app.session_state["run_result"][1].simulation_object.parameters
    assert float(parameters["cell_properties.td"]) == 36.0

    preset().set_value("Humbird").run()
    assert doubling().value == humbird
    assert preset().value == "Humbird"

    doubling().set_value(36.0).run()
    preset().set_value("GFI").run()
    assert doubling().value == gfi

    # Other inputs leave the preset alone; Reset all returns to it.
    widget(app.number_input, "Reactor volume").set_value(1000.0).run()
    assert preset().value == "GFI"
    doubling().set_value(36.0).run()
    widget(app.button, "Reset all").click().run()
    assert preset().value == "GFI" and doubling().value == gfi


def drawing(app):
    panel = next(e for e in app.expander if e.label == "Reactor view")
    images = panel.get("image")
    if not images:
        return None
    header, data = images[0].proto.imgs[0].url.split(",", 1)
    assert header == "data:image/svg+xml;base64"
    return base64.b64decode(data).decode("utf-8")


def test_reactor_view_follows_the_setup():
    app = open_form(OperatingMode.FEDBATCH)
    assert "Stirred tank, fed-batch" in drawing(app)
    assert "\u25cf" not in drawing(app)
    widget(app.selectbox, "Reactor").set_value("Airlift").run()
    widget(app.selectbox, "Operating mode").set_value(OperatingMode.CHEMOSTAT).run()
    assert "Airlift, chemostat" in drawing(app)
    widget(app.number_input, "Reactor volume").set_value(1000.0).run()
    assert "\u25cf 1,000 L" in drawing(app)

    app = open_form(OperatingMode.FEDBATCH)
    widget(app.number_input, "Impeller diameter").set_value(2.0).run()
    assert not app.exception and drawing(app) is None


def test_reactor_view_shows_the_saved_result(tmp_path):
    app = open_form(OperatingMode.CONTINUOUS_PERFUSION)
    widget(app.button, "Run simulation").click().run()
    before = drawing(app)
    assert "Stirred tank, continuous perfusion" in before
    app.session_state["run_result"][1].simulation_data.save_pickle(tmp_path / "result.pkl")
    app.session_state["search_dir"] = str(tmp_path)
    widget(app.radio, "Source").set_value("pickle").run()
    assert not app.exception
    assert drawing(app) == before


def test_stoichiometry_choices_reach_the_model():
    app = open_form(OperatingMode.FEDBATCH)
    widget(app.selectbox, "Duration").set_value("One batch").run()
    widget(app.selectbox, "Biomass synthesis").set_value("composition").run()
    widget(app.selectbox, "Energy metabolism").set_value("measured_yields").run()
    assert not app.exception and not app.error
    assert widget(app.number_input, "Measured biomass yield on glucose").value == 0.471
    widget(app.slider, "Lipid fraction").set_value(0.2).run()
    widget(app.button, "Run simulation").click().run()
    assert not app.exception and not app.error
    parameters = app.session_state["run_result"][1].simulation_object.parameters
    assert parameters.stoichiometry.anabolism.value == "composition"
    assert float(parameters["cell_properties.lipid_fraction"]) == 0.2


def test_impossible_stoichiometry_blocks_the_run():
    app = open_form(OperatingMode.FEDBATCH, "Humbird (wild type)")
    widget(app.selectbox, "Energy metabolism").set_value("measured_yields").run()
    assert not app.exception
    assert any("Y_X_Glc" in e.value or "measured" in e.value.lower() for e in app.error)
    assert widget(app.button, "Run simulation").disabled


def test_shake_flask_reports_the_equilibrium_pH_against_the_wanted_range():
    app = open_form(OperatingMode.BATCH)
    widget(app.selectbox, "Reactor").set_value("Shake flask").run()

    def messages(elements):
        return [m.value for m in elements if "equilibrium pH of the medium" in m.value]

    # one at the incubator CO2 and one at the carbonate
    assert len(messages(app.success)) == 2 and not messages(app.warning)
    assert all("pH 7.44" in text for text in messages(app.success))

    widget(app.slider, "Total carbonate").set_value(50.0).run()
    assert len(messages(app.warning)) == 2
    assert all("outside your range" in text for text in messages(app.warning))

    widget(app.slider, "Wanted equilibrium pH").set_value((7.0, 7.9)).run()
    assert not app.exception and not messages(app.warning)
    assert len(messages(app.success)) == 2

def test_only_the_inputs_of_the_chosen_options_are_shown():
    app = open_form(OperatingMode.FEDBATCH)

    def shown():
        return labels(app) & {"Protein fraction of dry mass", "Lactate produced per glucose",
                              "Measured biomass yield on glucose", "Wet cell mass"}

    assert shown() == {"Wet cell mass"}
    widget(app.selectbox, "Biomass synthesis").set_value("composition").run()
    widget(app.selectbox, "Energy metabolism").set_value("fixed_yields").run()
    assert shown() == {"Wet cell mass", "Protein fraction of dry mass",
                       "Lactate produced per glucose"}
    widget(app.selectbox, "Energy metabolism").set_value("measured_yields").run()
    assert shown() == {"Wet cell mass", "Protein fraction of dry mass",
                       "Measured biomass yield on glucose"}
    assert not app.exception and not app.error


@pytest.mark.parametrize("cell_set", ["GFI", "Humbird (wild type)", "Humbird (enhanced)"])
def test_full_reaction_is_anabolic_plus_catabolic_and_balanced(cell_set):
    sys.path.insert(0, str(APP.parent))
    from views.composition_tab import full_reaction
    from views.run import load_defaults

    params = load_defaults(cell_set.split()[0], cell_set, None, "FEDBATCH")
    anabolic, n, catabolic, full = full_reaction(params)
    for species, value in full.items():
        assert value == pytest.approx(anabolic[species] + n * catabolic[species]), species
    assert anabolic["DCM"] == 1 and catabolic["DCM"] == 0 and n > 0


def test_the_two_presets_are_independent():
    app = open_form(OperatingMode.FEDBATCH)

    def value(kind, label):
        return widget(getattr(app, kind), label).value

    doubling, mass = value("slider", "Maximum doubling time"), value("number_input", "Wet cell mass")
    widget(app.selectbox, "Stoichiometry preset").set_value("Humbird (enhanced)").run()
    assert value("slider", "Maximum doubling time") == doubling
    assert value("number_input", "Wet cell mass") != mass
    assert any("combining" in i.value for i in app.info)

    widget(app.number_input, "Wet cell mass").set_value(2000.0).run()
    assert value("selectbox", "Stoichiometry preset") == "Custom"
    assert value("selectbox", "Growth preset") == "GFI"
    widget(app.button, "Run simulation").click().run()
    assert not app.exception and not app.error


def test_highest_concentration_can_follow_the_cell_diameter():
    app = open_form(OperatingMode.FEDBATCH, "Humbird (wild type)")
    widget(app.selectbox, "Duration").set_value("One batch").run()
    assert any("would fill" in w.value for w in app.warning)
    widget(app.selectbox, "Highest concentration from").set_value("diameter").run()
    assert not any("would fill" in w.value for w in app.warning)
    assert "Highest cell concentration (viscosity)" not in {
        w.label.rsplit(" (", 1)[0] for w in app.number_input}
    widget(app.button, "Run simulation").click().run()
    result = app.session_state["run_result"][1].simulation_object
    cell = result.parameters.cell_properties
    assert float(cell.Xv_limit) == pytest.approx(0.25 / cell.cell_volume_L)
    assert 0 < result.data.summary_stats["peak_cell_volume_fraction"] <= 0.2501
