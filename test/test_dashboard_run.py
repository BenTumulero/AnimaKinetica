"""Dashboard run form: every operating mode, input conflicts, and the export."""

import io
import zipfile
from pathlib import Path

import pytest

from animakinetica import OperatingMode

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def widget(widgets, label):
    return next(w for w in widgets if w.label.startswith(label))


def open_form(mode, cell_set="GFI"):
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    widget(app.selectbox, "Operating mode").set_value(mode).run()
    widget(app.selectbox, "Cell parameter set").set_value(cell_set).run()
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

    widget(app.number_input, "Doubling Time").set_value(36.0).run()
    assert any("settings changed" in w.value for w in app.warning)

    widget(app.button, "Run simulation").click().run()
    simulation = app.session_state["run_result"][1].simulation_object
    assert float(simulation.parameters["cell_properties.td"]) == 36.0
    assert widget(app.metric, "Space-time yield").value != before


def test_conflicting_geometry_blocks_the_run():
    app = open_form(OperatingMode.FEDBATCH)
    widget(app.number_input, "Impeller Diameter").set_value(2.0).run()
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
