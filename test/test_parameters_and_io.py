"""Parameter loading, independent copies, exports, and notebook file names."""

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from animakinetica import CellCultureSimulation, SimulationParameters
from animakinetica.core import SimulationData
from animakinetica.core.parameters import PARAMETER_SETS_DIR

TEST_DIR = Path(__file__).parent
BUNDLED_FILES = sorted(PARAMETER_SETS_DIR.rglob("*.yaml"))


@pytest.fixture
def params():
    return SimulationParameters.load_parameters([
        "base_parameters",
        "stoichiometry/anab_GFI",
        "stoichiometry/cata_GFI",
        "cell_properties/cell_GFI",
    ])


@pytest.mark.parametrize("path", BUNDLED_FILES, ids=lambda path: path.stem)
def test_bundled_file_loads_on_top_of_base(path):
    name = path.relative_to(PARAMETER_SETS_DIR).with_suffix("").as_posix()
    SimulationParameters.load_parameters(["base_parameters", name])


def test_units_are_read_as_utf8_whatever_the_system_encoding(monkeypatch):
    """Windows reads text files as cp1252 unless told otherwise."""
    real_open = open

    def windows_open(file, mode="r", *args, **kwargs):
        if "b" not in mode and not args:
            kwargs.setdefault("encoding", "cp1252")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", windows_open)
    params = SimulationParameters.load_parameters(
        ["base_parameters", "cell_properties/cell_GFI"])
    assert params["cell_properties.cell_density"].unit == "g/cm³"
    assert params["cell_properties.cell_diameter"].unit == "µm"


def test_unknown_parameter_set_raises():
    with pytest.raises(FileNotFoundError):
        SimulationParameters.load_parameters("no_such_parameter_set")


def test_modified_copy_leaves_original_unchanged(params):
    original_td = params.get_parameter_value("cell_properties.td")
    original_mu_max = params.get_parameter_value("cell_properties.mu_max")
    modified = params.create_modified_parameter_object(
        {"cell_properties.td": 2 * original_td}
    )
    assert params.get_parameter_value("cell_properties.td") == original_td
    assert modified.get_parameter_value("cell_properties.mu_max") == pytest.approx(
        original_mu_max / 2
    )


def test_excel_and_pickle_round_trip(params, tmp_path):
    data = CellCultureSimulation(parameters=params).run_simulation(number_of_batches=1)

    workbook = data.save("run", export_dir=tmp_path, add_timestamp=False)
    assert len(pd.ExcelFile(workbook).sheet_names) > 1

    data.save_pickle("results", base_export_dir=tmp_path)
    loaded = SimulationData.load_pickle(tmp_path / "results.pkl")
    assert loaded.summary_stats == data.summary_stats


@pytest.mark.parametrize("notebook", sorted(TEST_DIR.glob("*.ipynb")), ids=lambda path: path.stem)
def test_notebook_parameter_names_match_file_case(notebook):
    """Windows ignores file-name case; Linux does not."""
    stems = {path.stem.lower(): path.stem for path in BUNDLED_FILES}
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    for quoted in re.findall(r"""["']([\w/.-]+)["']""", code):
        name = quoted.rsplit("/", 1)[-1]
        assert name == stems.get(name.lower(), name)
