"""Excess kinetics as a choice of energy metabolism, in the dashboard and in
the stoichiometry it uses."""

import io
import zipfile
from pathlib import Path

import pytest

from animakinetica import OperatingMode, SimulationParameters
from animakinetica.models.kinetics import Kinetics
from animakinetica.models.stoichiometry import StoichiometricModel, StoichiometryMode

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def widget(widgets, label):
    return next(w for w in widgets if w.label.startswith(label))


def open_excess(mode=OperatingMode.FEDBATCH):
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    widget(app.selectbox, "Operating mode").set_value(mode).run()
    widget(app.selectbox, "Energy metabolism").set_value("excess").run()
    assert not app.exception and not app.error
    return app


def run(app):
    widget(app.button, "Run simulation").click().run()
    assert not app.exception and not app.error
    return app.session_state["run_result"][1].simulation_object


@pytest.mark.parametrize("mode", list(OperatingMode), ids=lambda mode: mode.name)
def test_every_mode_runs_with_excess_kinetics(mode):
    app = open_excess(mode)
    simulation = run(app)
    assert simulation.kinetics is Kinetics.EXCESS
    assert float(widget(app.metric, "Space-time yield").value) > 0
    names = zipfile.ZipFile(io.BytesIO(app.session_state["run_result"][2])).namelist()
    assert {Path(name).suffix for name in names} == {".xlsx", ".yaml", ".pkl"}


def test_data_set_and_changed_value_reach_the_model():
    app = open_excess()
    widget(app.selectbox, "Excess kinetics data").set_value(
        "Optimised cell line (fictional)").run()
    assert widget(app.number_input, "Maximum Growth Yield on Glucose").value == 2.5
    widget(app.number_input, "Maximum Glucose Consumption Increment").set_value(0.05).run()
    simulation = run(app)
    assert simulation.kinetic_model.Y_Glc == 2.5e9
    assert simulation.kinetic_model.delta_q_Glc_Glc_max == pytest.approx(0.05e-9)


def test_going_back_uses_the_stoichiometric_kinetics():
    app = open_excess()
    widget(app.selectbox, "Energy metabolism").set_value("supplied").run()
    assert run(app).kinetics is Kinetics.STOICHIOMETRIC


def test_labels_are_the_package_names():
    import sys
    sys.path.insert(0, str(APP.parent))
    from views.excess import EXCESS_LABELS
    params = SimulationParameters.load_parameters(
        ["base_parameters", "excess_kinetics/excess_kinetics_batch"])
    for path, label in EXCESS_LABELS.items():
        assert params[path].name == label


def test_excess_enthalpy_follows_the_reaction_not_a_stored_value():
    files = ["base_parameters", "cell_properties/cell_GFI", "stoichiometry/anab_GFI",
             "excess_kinetics/excess_kinetics_batch"]
    extents = []
    for extra in ([], ["stoichiometry/cata_GFI"]):
        params = SimulationParameters.load_parameters(files + extra)
        model = StoichiometricModel(params, mode=StoichiometryMode.EXCESS_COUPLED)
        model.set_catabolic_yields(1.5, 0.2)
        extents.append(model.cat_extent)
    assert extents[1] == pytest.approx(extents[0])
