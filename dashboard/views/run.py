"""Run page: configure and run a new simulation from the sidebar."""

from __future__ import annotations

import contextlib
import io
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Callable, Optional

import streamlit as st

from animakinetica import (
    CellCultureSimulation,
    FeedStrategy,
    OperatingMode,
    PerfusionStrategy,
    SimulationParameters,
)

from sources import DashboardModel, PickleSource

FEED_MODES = {
    OperatingMode.BATCH_WITH_STARTUP_FEDBATCH,
    OperatingMode.FEDBATCH,
    OperatingMode.CHEMOSTAT,
    OperatingMode.CONCENTRATED_FEDBATCH,
    OperatingMode.CONTINUOUS_PERFUSION,
}
PERFUSION_MODES = {
    OperatingMode.PERFUSION,
    OperatingMode.CONCENTRATED_FEDBATCH,
    OperatingMode.CONTINUOUS_PERFUSION,
}

# Display label -> bundled cell and stoichiometry parameter sets.
CELL_SETS = {
    "GFI": [
        "cell_properties/cell_GFI",
        "stoichiometry/anab_GFI",
        "stoichiometry/cata_GFI",
    ],
    "Humbird (wild type)": [
        "cell_properties/cell_Humbird",
        "stoichiometry/anab_Humbird_cell",
        "stoichiometry/cata_Humbird_wildtype",
    ],
}

# (parameter path, lowest, highest value the form accepts). These limits keep
# the form away from values the model cannot handle; they are not validated
# ranges for any cell line or reactor.
CELL_FIELDS = [
    ("cell_properties.td", 8.0, 120.0),
    ("initial_conditions.X_inoc", 1e7, 1e10),
    ("kinetics.IC50_Lac", 5.0, 200.0),
    ("kinetics.IC50_Amm", 0.5, 30.0),
]
REACTOR_FIELDS = [
    ("reactor.V_reactor", 1.0, 50000.0),
    ("reactor.D_reactor", 0.05, 6.0),
    ("reactor.d_impeller", 0.02, 3.0),
    ("reactor.N_max", 15.0, 500.0),
    ("reactor.DO_setpoint", 0.001, 0.2),
]
MEDIUM_FIELDS = [
    ("initial_conditions.C_Glc_init", 0.1, 100.0),
    ("initial_conditions.C_Gln_init", 0.1, 50.0),
    ("initial_conditions.C_AA_init", 0.1, 100.0),
]
FEED_FIELDS = [
    ("fed_batch.C_Glc_feed", 0.1, 500.0),
    ("fed_batch.C_Gln_feed", 0.1, 200.0),
    ("fed_batch.F_L0_specific", 0.0001, 0.2),
]
PERFUSION_FIELDS = [
    ("perfusion.D_baseline", 0.001, 0.2),
    ("perfusion.C_Glc_feed", 0.1, 500.0),
]

HORIZONS = {
    "One batch": {"number_of_batches": 1},
    "Full culture age, projected to a year": {},
}


def _quiet(function: Callable, *args: Any, **kwargs: Any) -> Any:
    """Call a package function without its console output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


@st.cache_resource(show_spinner=False)
def _load_defaults(cell_set: str, mode_name: str) -> SimulationParameters:
    """Load the bundled parameters for a cell set and operating mode.

    The object is shared between reruns: read it, never change it.
    """
    mode = OperatingMode[mode_name]
    files = ["base_parameters", *CELL_SETS[cell_set]]
    if mode in FEED_MODES:
        files.append("operating_modes/fed_batch")
    if mode in PERFUSION_MODES:
        files.append("operating_modes/perfusion")
    if mode is OperatingMode.CHEMOSTAT:
        files.append("operating_modes/chemostat")
    return _quiet(SimulationParameters.load_parameters, files)


def _parameter_inputs(defaults: SimulationParameters, fields: list, key: str) -> dict:
    """Render number inputs and return only the values that were changed."""
    changed = {}
    for path, low, high in fields:
        parameter = defaults[path]
        default = float(parameter)
        value = st.number_input(
            f"{parameter.name} ({parameter.unit})",
            min_value=low,
            max_value=high,
            value=default,
            step=default / 20,
            format="%.4g",
            key=f"run:{key}:{path}",
        )
        if value != default:
            changed[path] = value
    return changed


def _export_zip(simulation: CellCultureSimulation) -> bytes:
    """Return the package's Excel, YAML, and pickle export as one zip file."""
    buffer = io.BytesIO()
    with tempfile.TemporaryDirectory() as folder:
        _quiet(simulation.data.save, "animakinetica_run",
               export_dir=Path(folder), overwrite=True)
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for file in sorted(Path(folder).rglob("*")):
                if file.is_file():
                    archive.write(file, file.name)
    return buffer.getvalue()


def render_sidebar() -> Optional[DashboardModel]:
    """Render the simulation form and return the latest result, if any."""
    mode = st.selectbox(
        "Operating mode", list(OperatingMode),
        index=list(OperatingMode).index(OperatingMode.FEDBATCH),
        format_func=lambda m: m.value.replace("-", " ").capitalize(),
    )
    cell_set = st.selectbox("Cell parameter set", list(CELL_SETS))
    feed = perfusion = None
    if mode in FEED_MODES:
        feed = st.selectbox(
            "Feed strategy", list(FeedStrategy),
            index=list(FeedStrategy).index(FeedStrategy.EXPONENTIAL),
            format_func=lambda s: s.value.replace("_", " "),
        )
    if mode in PERFUSION_MODES:
        perfusion = st.selectbox(
            "Perfusion strategy", list(PerfusionStrategy),
            format_func=lambda s: s.value.replace("_", " "),
        )
    horizon = st.selectbox("Duration", list(HORIZONS))

    defaults = _load_defaults(cell_set, mode.name)
    groups = [("Cells", CELL_FIELDS), ("Reactor", REACTOR_FIELDS),
              ("Medium", MEDIUM_FIELDS)]
    if feed is not None:
        groups.append(("Feed", FEED_FIELDS))
    if perfusion is not None:
        groups.append(("Perfusion", PERFUSION_FIELDS))
    changes: dict = {}
    for title, fields in groups:
        with st.expander(title):
            changes |= _parameter_inputs(defaults, fields, f"{mode.name}:{cell_set}")

    def current(path: str) -> float:
        return changes.get(path, float(defaults[path]))

    problems = []
    if current("reactor.d_impeller") >= current("reactor.D_reactor"):
        problems.append("The impeller diameter must be smaller than the reactor diameter.")
    if current("reactor.N_max") < float(defaults["reactor.N_min"]):
        problems.append("The maximum stirrer speed is below the minimum stirrer speed.")
    for problem in problems:
        st.error(problem)

    setup = (mode, cell_set, feed, perfusion, horizon, tuple(sorted(changes.items())))
    if st.button("Run simulation", type="primary", disabled=bool(problems)):
        st.session_state.pop("run_result", None)
        try:
            with st.spinner("Running the simulation"):
                simulation = _quiet(
                    CellCultureSimulation,
                    parameters=_quiet(defaults.create_modified_parameter_object, changes),
                    operating_mode=mode,
                    feed_strategy=feed,
                    perfusion_strategy=perfusion,
                )
                _quiet(simulation.run_simulation, **HORIZONS[horizon])
                model = PickleSource().from_object(simulation, name="New simulation")
                st.session_state.run_result = (setup, model, _export_zip(simulation))
        except Exception as exc:  # noqa: BLE001 - surface model errors clearly
            st.error(f"The simulation failed: {exc}")

    if "run_result" not in st.session_state:
        return None
    run_setup, model, archive = st.session_state.run_result
    if run_setup != setup:
        st.warning("The settings changed after this run. Run again to update the results.")
    st.download_button("Download results (Excel, parameters, pickle)", archive,
                       "animakinetica_run.zip", "application/zip")
    return model
