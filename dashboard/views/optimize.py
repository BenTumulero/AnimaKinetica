"""Optimization form: search for better settings for the simulation just run."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st
import yaml

from animakinetica import CellCultureSimulation
from animakinetica.analysis.optimization import OptimizationManager

from sources import DashboardModel, PickleSource
from views._ui import number_slider
from views.run import _quiet
from views.setup import FEED_FIELDS, MEDIUM_FIELDS, PERFUSION_FIELDS

# Candidates that break one of the package's process criteria score 1000 or
# more; valid candidates score the negated objective.
INFEASIBLE_SCORE = 1000

GOALS = {
    "STY_kg_m3_day": "Highest space-time yield",
    "medium_conversion_efficiency_m3_kg": "Lowest medium use",
    "feed_conversion_efficiency_kg_kg": "Lowest feed use",
    "protein_conversion_efficiency_kg_kg": "Lowest protein use",
}


def _baseline(source: CellCultureSimulation) -> CellCultureSimulation:
    """Return a fresh, yearly-projected run of the same setup to optimize.

    Fast mode is tried first. The solver fails for a few setups in that mode,
    which then run in detailed mode.
    """
    for fast in (True, False):
        simulation = _quiet(
            CellCultureSimulation,
            parameters=source.parameters,
            kinetics=source.kinetics,
            gas_controller=source.gas_controller,
            operating_mode=source.operating_mode,
            feed_strategy=source.feed_strategy,
            perfusion_strategy=source.perfusion_strategy,
            performance_mode=fast,
            **{f"inhibition_model_{name}":
               getattr(source.kinetic_model, f"inhibition_model_{name}")
               for name in ("Lac", "Amm", "Osm", "O2", "CO2")},
        )
        try:
            _quiet(simulation.run_simulation)
            return simulation
        except ValueError:
            if not fast:
                raise


def _optimize(source: CellCultureSimulation, goal: str, bounds: dict, rounds: int):
    """Run the search and return the optimized simulation."""
    baseline = _baseline(source)
    config: dict = {}
    for path, (low, high) in bounds.items():
        section, name = path.split(".")
        config.setdefault(section, {})[name] = {"bounds": [low, high]}
    with tempfile.TemporaryDirectory() as folder:
        config_file = Path(folder) / "dashboard_bounds.yaml"
        config_file.write_text(yaml.safe_dump(config))
        manager = _quiet(OptimizationManager, baseline, config_file)

    progress = st.progress(0.0, "Searching")
    done = [0]

    def report(intermediate_result) -> None:
        done[0] += 1
        progress.progress(min(done[0] / rounds, 1.0),
                          f"Search round {done[0]} of at most {rounds}")

    start_is_inside = all(
        low <= float(baseline.parameters[path]) <= high
        for path, (low, high) in bounds.items()
    )
    _quiet(manager.optimize_parameters, objectives=[goal], maxiter=rounds,
           popsize=4, polish=False, seed=1, seed_baseline=start_is_inside,
           verbose=False, callback=report)
    progress.empty()
    baseline.optimized = True
    baseline.optimization_manager = manager
    return baseline


def render(model: DashboardModel) -> None:
    """Render the form, then keep the optimized result for this session."""
    source = model.simulation_object
    params = source.parameters
    fields = list(MEDIUM_FIELDS)
    if source.feed_strategy is not None:
        fields += FEED_FIELDS
    if source.perfusion_strategy is not None:
        fields += PERFUSION_FIELDS
    limits = {path: (low, high) for path, low, high in fields}
    labels = {path: f"{params[path].name} ({params[path].unit})" for path in limits}
    key = f"opt:{source.operating_mode.name}"

    with st.expander("Optimize this simulation", expanded=True):
        st.caption(
            "Searches your limits for better values, using yearly-projected "
            "results. The settings are those of the run shown here."
        )
        goal = st.selectbox("Goal", list(GOALS), format_func=GOALS.get)
        picked = st.multiselect("Settings to vary", list(limits), list(limits)[:2],
                                format_func=labels.get, key=f"{key}:picked")
        bounds = {}
        for path in picked:
            low, high = limits[path]
            value = float(params[path])
            left, right = st.columns(2)
            lower = left.number_input(f"Lowest {labels[path]}", low, high,
                                      max(low, value / 2), format="%.4g",
                                      key=f"{key}:{path}:low")
            upper = right.number_input(f"Highest {labels[path]}", low, high,
                                       min(high, value * 2), format="%.4g",
                                       key=f"{key}:{path}:high")
            bounds[path] = (lower, upper)
        rounds = number_slider(
            "Search rounds (more is slower and more thorough)", 1, 20, 4, 1,
            key=f"{key}:rounds")
        inverted = [labels[path] for path, (low, high) in bounds.items() if low >= high]
        if inverted:
            st.error("The lowest value must be below the highest: " + ", ".join(inverted))
        if st.button("Optimize", type="primary", disabled=not bounds or bool(inverted)):
            st.session_state.pop("optimize_result", None)
            try:
                optimized = _optimize(source, goal, bounds, rounds)
                st.session_state.optimize_result = (
                    model.metadata["timestamp"],
                    PickleSource().from_object(optimized, name="Optimized"),
                )
            except Exception as exc:  # noqa: BLE001 - surface model errors clearly
                st.error(f"The optimization failed: {exc}")

    stamp, result = st.session_state.get("optimize_result", (None, None))
    if stamp != model.metadata["timestamp"]:
        return None
    manager = result.simulation_object.optimization_manager
    if manager.optimization_result.fun >= INFEASIBLE_SCORE:
        st.error(
            "No tested combination met the package's process criteria, such as "
            "filling the reactor in the last batch. Do not use the values below "
            "as an optimum. Try wider limits, more rounds, or another operating mode."
        )
    return result
