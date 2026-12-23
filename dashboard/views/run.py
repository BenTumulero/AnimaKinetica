"""Run page: the process choices, the run button, and the results download."""

from __future__ import annotations

import contextlib
import io
import tempfile
import warnings
import zipfile
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional

import streamlit as st

from animakinetica import (
    CellCultureSimulation,
    FeedStrategy,
    GasController,
    OperatingMode,
    PerfusionStrategy,
    SimulationParameters,
)
from animakinetica.core.parameters import ParameterValidationError
from animakinetica.models.gas_controllers import (
    allowed_gas_controllers,
    default_gas_controller,
)

from sources import DashboardModel, PickleSource
from views import setup
from views._ui import section
from views.excess import DEFAULT_SET, EXCESS_SETS
from views.help import CHOICES
from views.setup import LABELS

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

# Display label -> cell file that sets the growth values (GROWTH_PATHS).
GROWTH_PRESETS = {
    "GFI": "cell_properties/cell_GFI",
    "Humbird": "cell_properties/cell_Humbird",
}
# Display label -> files that set the reactions, the composition and the cell mass.
_HUMBIRD = ["cell_properties/cell_Humbird", "stoichiometry/anab_Humbird_cell"]
STOICH_PRESETS = {
    "GFI": [
        "cell_properties/cell_GFI",
        "stoichiometry/anab_GFI",
        "stoichiometry/cata_GFI",
    ],
    "Humbird (wild type)": [*_HUMBIRD, "stoichiometry/cata_Humbird_wildtype"],
    "Humbird (enhanced)": [*_HUMBIRD, "stoichiometry/cata_Humbird_enhanced"],
}
# Cell values that come from the growth preset.
GROWTH_PATHS = tuple(f"cell_properties.{name}" for name in (
    "td", "cell_diameter", "cell_density", "Xv_min", "X_viscosity_limit"))

# Display label -> bundled reactor file; the stirred tank is in the base set.
REACTORS = {
    "Stirred tank": None,
    "Bubble column": "reactors/bubble_column",
    "Airlift": "reactors/airlift",
    "Rocking bag": "reactors/rocking_bag_10L",
    "Shake flask": "reactors/shake_flask",
}
# The two bags have their own kLa correlation, which the form does not show.
BAG_SIZES = {
    "10 L": "reactors/rocking_bag_10L",
    "50 L": "reactors/rocking_bag_50L",
}
FLASK_MODES = [OperatingMode.BATCH, OperatingMode.FEDBATCH,
               OperatingMode.BATCH_WITH_STARTUP_FEDBATCH]

ACTUATORS = {
    GasController.CASCADE_N_FG_XO2: "Stirring, then gas flow, then O2",
    GasController.CASCADE_N_FG: "Stirring, then gas flow",
    GasController.CASCADE_FG_N_XO2: "Gas flow, then stirring, then O2",
    GasController.CASCADE_XO2_N_FG: "O2, then stirring, then gas flow",
    GasController.CASCADE_FG_XO2: "Gas flow, then O2",
    GasController.CASCADE_XO2_FG: "O2, then gas flow",
    GasController.CASCADE_ROCK_ANGLE_XO2: "Rocking rate, then angle, then O2",
    GasController.FIXED: "No control (fixed settings)",
}

# Gas transfer model -> (gas_balance, gas_phase).
GAS_MODELS = {
    "Well-mixed gas": (1, "well_mixed"),
    "Plug-flow bubbles": (1, "plug_flow"),
    "Unlimited gas (inlet composition)": (0, "well_mixed"),
}

HORIZONS = {
    "One batch": {"number_of_batches": 1},
    "Full culture age, projected to a year": {},
}


def _quiet(function: Callable, *args: Any, **kwargs: Any) -> Any:
    """Call a package function without its console output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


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


class Setup(NamedTuple):
    """The main choices, which decide what else can be set."""

    mode: OperatingMode
    reactor: Optional[str]  # bundled reactor file
    growth_set: str
    stoich_set: str
    gas_controller: GasController
    gas_model: str
    feed: Optional[FeedStrategy]
    perfusion: Optional[PerfusionStrategy]
    horizon: str
    excess_set: str = DEFAULT_SET  # used when the stoichiometry follows excess kinetics


@st.cache_resource(show_spinner=False)
def load_defaults(growth_set: str, stoich_set: str, reactor: Optional[str],
                  mode_name: str, excess_set: str = DEFAULT_SET) -> SimulationParameters:
    """Load the bundled parameters for the two presets, reactor file, mode, and
    excess kinetics data. The last has no effect on other kinetics.

    The object is shared between reruns: read it, never change it.
    """
    mode = OperatingMode[mode_name]
    files = ["base_parameters", *STOICH_PRESETS[stoich_set], EXCESS_SETS[excess_set]]
    if reactor:
        files.append(reactor)
    if mode in FEED_MODES:
        files.append("operating_modes/fed_batch")
    if mode in PERFUSION_MODES:
        files.append("operating_modes/perfusion")
    if mode is OperatingMode.CHEMOSTAT:
        files.append("operating_modes/chemostat")
    parameters = _quiet(SimulationParameters.load_parameters, files)
    growth = _quiet(SimulationParameters.load_parameters,
                    ["base_parameters", GROWTH_PRESETS[growth_set]])
    for path in GROWTH_PATHS:
        parameters.set_parameter_value(path, growth.get_parameter_value(path))
    parameters.recompute_derived_parameters()
    return parameters


def _words(member) -> str:
    return member.value.replace("_", " ")


def select_setup() -> tuple[Setup, dict]:
    """Create the input tabs and render the main choices in them.

    Returns the choices and the tabs by name.
    """
    # The operating mode decides which tabs exist, and is itself chosen inside
    # a tab. Its value is therefore read before the tabs are made.
    state = st.session_state
    reactor = REACTORS[state.setdefault("reactor", next(iter(REACTORS)))]
    flask = reactor == "reactors/shake_flask"
    modes = FLASK_MODES if flask else list(OperatingMode)
    mode = state.get("operating_mode")
    if mode not in modes:
        mode = OperatingMode.FEDBATCH
    state.operating_mode = mode

    tabs = setup.open_tabs(mode in FEED_MODES, mode in PERFUSION_MODES)
    with tabs[setup.REACTOR_TAB]:
        section("Process")
        first, second, third = st.columns(3)
    first.selectbox("Reactor", list(REACTORS), key="reactor", help=CHOICES["reactor"])
    second.selectbox(
        "Operating mode", modes, key="operating_mode", help=CHOICES["mode"],
        format_func=lambda m: m.value.replace("-", " ").capitalize(),
    )
    horizon = third.selectbox("Duration", list(HORIZONS), help=CHOICES["duration"])
    if reactor in BAG_SIZES.values():
        reactor = BAG_SIZES[third.selectbox(
            "Bag size", list(BAG_SIZES),
            help=CHOICES["bag"])]
    # Each preset is chosen in the tab whose values it sets.
    growth_set = setup.base_preset("growth", list(GROWTH_PRESETS))
    stoich_set = setup.base_preset("stoich", list(STOICH_PRESETS))

    # Chosen on the stoichiometry tab, which is drawn later.
    excess_set = state.setdefault("excess_set", DEFAULT_SET)

    defaults = load_defaults(growth_set, stoich_set, reactor, mode.name, excess_set)
    reactor_type = defaults.reactor.reactor_type
    with tabs[setup.GAS_TAB]:
        section("Control and transfer model")
        control, transfer = st.columns(2)
    controllers = list(allowed_gas_controllers(reactor_type))
    gas_controller = control.selectbox(
        "Gas control cascade", controllers,
        index=controllers.index(default_gas_controller(defaults)),
        format_func=ACTUATORS.get, key=f"gas_controller:{reactor_type}",
        help=CHOICES["cascade"],
    )
    models = list(GAS_MODELS)
    if reactor_type == "shake_flask":
        models = models[:1]
    elif reactor_type == "rocking_bag":
        models = [models[0], models[2]]
    phase = defaults.gas_transfer.gas_phase
    plug = phase is not None and str(phase.value) == "plug_flow"
    gas_model = transfer.selectbox(
        "Gas transfer model", models, index=models.index(models[1] if plug else models[0]),
        key=f"gas_model:{reactor_type}", help=CHOICES["gas_model"],
    )
    feed = perfusion = None
    if mode in FEED_MODES:
        feed = tabs[setup.FEED_TAB].columns(2)[0].selectbox(
            "Feed strategy", list(FeedStrategy),
            index=list(FeedStrategy).index(FeedStrategy.EXPONENTIAL),
            format_func=_words, help=CHOICES["feed"],
        )
    if mode in PERFUSION_MODES:
        perfusion = tabs["Perfusion"].columns(2)[0].selectbox(
            "Perfusion strategy", list(PerfusionStrategy), format_func=_words,
            help=CHOICES["perfusion"])
    choice = Setup(mode, reactor, growth_set, stoich_set, gas_controller, gas_model, feed,
                   perfusion, horizon, excess_set)
    return choice, tabs


def build_parameters(choice: Setup, changes: dict
                     ) -> tuple[Optional[SimulationParameters], Optional[str]]:
    """Return the parameters for these inputs, and the problem if they conflict."""
    defaults = load_defaults(choice.growth_set, choice.stoich_set, choice.reactor,
                             choice.mode.name, choice.excess_set)
    balance, phase = GAS_MODELS[choice.gas_model]
    modifications = dict(changes)
    if defaults.gas_transfer.gas_balance is not None:
        modifications["gas_transfer.gas_balance"] = balance
    if defaults.gas_transfer.gas_phase is not None:
        modifications["gas_transfer.gas_phase"] = phase

    try:
        parameters = _quiet(defaults.create_modified_parameter_object, modifications)
        parameters.validate()
        return parameters, None
    except (ParameterValidationError, ValueError, ZeroDivisionError) as exc:
        problem = str(exc)
        for path, label in sorted(LABELS.items(), key=lambda item: -len(item[0])):
            problem = problem.replace(path, label.lower())
        return None, problem


def _state(choice: Setup, changes: dict, models: dict) -> tuple:
    """Everything that decides the outcome of a run."""
    return (choice, tuple(sorted(changes.items())), tuple(sorted(models.items())))


def results_are_outdated(choice: Setup, changes: dict, models: dict) -> bool:
    """Tell whether the settings changed after the results on the page were made."""
    result = st.session_state.get("run_result")
    return result is not None and result[0] != _state(choice, changes, models)


def render_run(choice: Setup, changes: dict, models: dict, n_changed: int,
               parameters: Optional[SimulationParameters],
               problem: Optional[str]) -> Optional[DashboardModel]:
    """Render the run button and return the latest result, if any."""
    if problem is not None:
        st.error(problem)
    st.caption(f"{n_changed} changed from the preset.")
    state = _state(choice, changes, models)
    if st.button("Run simulation", type="primary", disabled=problem is not None):
        st.session_state.pop("run_result", None)
        try:
            with st.spinner("Running the simulation"), \
                    warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                simulation = _quiet(
                    CellCultureSimulation,
                    parameters=parameters,
                    gas_controller=choice.gas_controller,
                    operating_mode=choice.mode,
                    feed_strategy=choice.feed,
                    perfusion_strategy=choice.perfusion,
                    **models,
                )
                _quiet(simulation.run_simulation, **HORIZONS[choice.horizon])
                model = PickleSource().from_object(simulation, name="New simulation")
                notes = list(dict.fromkeys(
                    str(w.message) for w in caught if w.category is UserWarning))
                st.session_state.run_result = (
                    state, model, _export_zip(simulation), notes)
        except Exception as exc:  # noqa: BLE001 - surface model errors clearly
            st.error(f"The simulation failed: {exc}")

    if "run_result" not in st.session_state:
        return None
    _, model, archive, notes = st.session_state.run_result
    if results_are_outdated(choice, changes, models):
        st.warning("The settings changed after this run. Run again to update the results.")
    for note in notes:
        st.warning(note)
    st.download_button("Download results (Excel, parameters, pickle)", archive,
                       "animakinetica_run.zip", "application/zip")
    return model
