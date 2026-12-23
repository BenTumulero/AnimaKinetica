"""AnimaKinetica Data Dashboard — Streamlit entry point.

Run from the repository root:

    streamlit run dashboard/app.py

The dashboard is a standalone consumer of the `animakinetica` package
(public API only). It runs new simulations and shows saved results from
pickle files.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import streamlit as st

# Make `sources` / `views` importable when launched as `streamlit run dashboard/app.py`.
DASHBOARD_DIR = Path(__file__).resolve().parent
REPO_ROOT = DASHBOARD_DIR.parent
sys.path.insert(0, str(DASHBOARD_DIR))

from sources import DashboardModel, PickleSource  # noqa: E402

st.set_page_config(page_title="AnimaKinetica Dashboard", layout="wide")

DEFAULT_SEARCH_DIR = REPO_ROOT


def browse_directory() -> str | None:
    """Open the OS folder-explorer dialog and return the chosen directory.

    Returns None if the dialog cannot be shown (e.g. no display available
    when running on a remote server) or the user cancels.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        st.warning("Folder picker unavailable: tkinter is not installed.")
        return None

    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update_idletasks()
        folder = filedialog.askdirectory(
            initialdir=st.session_state.get("search_dir", str(DEFAULT_SEARCH_DIR)),
            title="Select search directory",
        )
        root.destroy()
        return folder or None
    except tk.TclError as exc:
        st.warning(f"Folder picker unavailable: {exc}")
        return None


@st.cache_resource(show_spinner=False)
def load_model(path_str: str) -> DashboardModel:
    """Load a pickled result (cached per path)."""
    return PickleSource().load(Path(path_str))


def load_uploaded_pickle(uploaded) -> DashboardModel:
    """Load an uploaded pickle in the browser version."""
    obj = pickle.loads(uploaded.getvalue())
    return PickleSource().from_object(obj, name=Path(uploaded.name).stem)


def select_saved_result() -> DashboardModel:
    """Render the file selection and load the chosen result.

    Opening a pickle runs any code stored in it. Upload is therefore offered
    only in the browser version, where it runs on the visitor's own computer,
    and never on a server.
    """
    if sys.platform == "emscripten":
        uploaded = st.file_uploader(
            "Upload a result pickle", type="pkl",
            help="Only open files that you made yourself or trust.")
        if uploaded is None:
            st.info("Upload the .pkl file from a results download.", icon="ℹ️")
            st.stop()
        try:
            return load_uploaded_pickle(uploaded)
        except Exception as exc:  # noqa: BLE001 - surface load errors clearly
            st.error(f"Failed to load result file: {exc}")
            st.stop()

    # Directory selection: clickable "Browse…" button opens the OS
    # folder explorer; the chosen path is stored in session state and
    # displayed next to the button.
    if "search_dir" not in st.session_state:
        st.session_state.search_dir = str(DEFAULT_SEARCH_DIR)

    browse_col, dir_col = st.columns([1, 2])
    with browse_col:
        if st.button("📁 Browse…", help="Open the folder explorer to "
                     "choose the search directory"):
            chosen = browse_directory()
            if chosen:
                st.session_state.search_dir = chosen
                st.rerun()
    with dir_col:
        st.markdown(
            f"<div style='padding-top: 0.4rem; "
            "word-break: break-all; opacity: 0.8; font-size: 0.85em;'>"
            f"📂 {st.session_state.search_dir}</div>",
            unsafe_allow_html=True,
        )

    search_dir = Path(st.session_state.search_dir).expanduser()
    if not search_dir.exists():
        st.warning(f"Directory not found: {search_dir}")
        files: list[Path] = []
    else:
        files = PickleSource().discover(search_dir)

    if not files:
        st.warning(
            f"No .pkl files found "
            f"under {search_dir}. Run a simulation and export with "
            "`sim.data.save(...)` first."
        )
        st.stop()

    selected_file = st.selectbox(
        "Result file",
        files,
        format_func=lambda p: f"{p.relative_to(search_dir)}",
    )

    try:
        return load_model(str(selected_file))
    except Exception as exc:  # noqa: BLE001 - surface load errors clearly
        st.error(f"Failed to load result file: {exc}")
        st.stop()


def main() -> None:
    import views.reactor as pg_reactor
    import views.run as pg_run
    import views.setup as pg_setup

    with st.sidebar:
        st.title("AnimaKinetica Data Dashboard")
        st.header("Data source")
        source_kind = st.radio(
            "Source", ["run", "pickle"],
            format_func={"run": "New simulation",
                         "pickle": "Saved pickle"}.get)
        model = select_saved_result() if source_kind == "pickle" else None

    # The drawing sits above the tabs, but needs the inputs that they hold.
    reactor_panel = st.container()
    names = ["Overview", "Single Batch", "Full Cultivation", "Parameters",
             "Optimization"]
    if source_kind == "run":
        names.insert(0, "Setup")
    tabs = dict(zip(names, st.tabs(names)))

    if source_kind == "run":
        # The inputs are read first, so that the run button sees their values.
        with tabs["Setup"]:
            choice, setup_tabs = pg_run.select_setup()
            defaults = pg_run.load_defaults(
                choice.growth_set, choice.stoich_set, choice.reactor,
                choice.mode.name, choice.excess_set)
            changes, models, rows = pg_setup.render(
                defaults, choice.mode, (choice.growth_set, choice.stoich_set),
                choice.gas_controller, choice.feed, choice.perfusion,
                (list(pg_run.GROWTH_PRESETS), list(pg_run.STOICH_PRESETS)),
                str(choice.reactor), setup_tabs)
        parameters, problem = pg_run.build_parameters(choice, changes)
        with st.sidebar:
            model = pg_run.render_run(choice, changes, models, len(rows),
                                      parameters, problem)
        with reactor_panel:
            pg_reactor.render_choices(
                parameters, choice, changes,
                outdated=pg_run.results_are_outdated(choice, changes, models))
    else:
        with reactor_panel:
            pg_reactor.render_result(model)

    if model is None:
        for name, tab in tabs.items():
            if name != "Setup":
                tab.info("Choose the settings in the Setup tab, then select "
                         "**Run simulation** in the sidebar.", icon="ℹ️")
        st.stop()

    # Loaded-file info and metadata, pinned to the bottom of the sidebar.
    with st.sidebar:
        st.markdown("---")
        st.caption(
            f"Loaded **{model.name}** ({model.n_batches} batches)"
            + (f" from `{model.source_path}`" if model.source_path else "")
        )

        # Object type caption
        if model.source_path:
            obj_type = model.metadata.get("pickle_object_type")
            st.caption(
                f"Pickle object type: **{obj_type or 'unknown'}**. "
            )

        # Metadata line: date, operating mode/strategy, and optimization
        # status (only knowable for full simulation pickles).
        meta = model.metadata
        timestamp = meta.get("timestamp")
        date_str = timestamp[:16].replace("T", " ") if timestamp else "unknown date"
        parts = [f"📅 {date_str}", f"Mode: {meta.get('simulation_type') or 'Unknown'}"]
        if meta.get("feed_strategy", "NA") != "NA":
            parts.append(f"Feed: {meta['feed_strategy']}")
        if meta.get("perfusion_strategy", "NA") != "NA":
            parts.append(f"Perfusion: {meta['perfusion_strategy']}")
        st.caption("  ·  ".join(parts))

        # Capability summary: which gated tabs have data for this result.
        caps = model.capabilities
        cap_parts = []
        cap_parts.append("✅ Parameters" if caps.has_parameters
                         else "🚫 Parameters")
        cap_parts.append("✅ Optimization" if caps.has_optimization
                         else "🚫 Optimization")
        st.caption(" · ".join(cap_parts))


    import views.overview as pg_overview
    import views.batch_profiles as pg_profiles
    import views.gas_ph as pg_gas_ph
    import views.stoichiometry as pg_stoichiometry
    import views.response_curves as pg_response
    import views.process as pg_process
    import views.closure as pg_closure
    import views.parameters as pg_parameters
    import views.optimization as pg_optimization
    from views._ui import batch_selector

    tab_overview, tab_single_batch, tab_cumulative_batch, tab_params, tab_opt = (
        tabs[name] for name in ("Overview", "Single Batch", "Full Cultivation",
                                "Parameters", "Optimization"))

    with tab_overview:
        pg_overview.render(model)

    # ------------------------------------------------------------------
    # Single Batch: shared batch selector + per-topic sub-tabs
    # ------------------------------------------------------------------
    with tab_single_batch:
        st.subheader("Single Batch")
        batch_number = batch_selector(model, key_prefix="single_batch")

        subtabs = st.tabs(
            ["Cells and growth", "Nutrients and metabolites", "Volume and flows",
             "Oxygen, mixing and heat", "CO₂, pH and osmolality",
             "Stoichiometry", "Response curves"]
        )
        (sub_growth, sub_metabolism, sub_volume, sub_oxygen, sub_ph,
         sub_stoich, sub_response) = subtabs

        with sub_growth:
            pg_profiles.render_growth(model, batch_number)
        with sub_metabolism:
            pg_profiles.render_metabolism(model, batch_number)
        with sub_volume:
            pg_profiles.render_volume_flows(model, batch_number)
        with sub_oxygen:
            pg_gas_ph.render_gas(model, batch_number)
        with sub_ph:
            pg_gas_ph.render_ph(model, batch_number)
        with sub_stoich:
            pg_stoichiometry.render(model, batch_number)
        with sub_response:
            pg_response.render(model, batch_number)

    # ------------------------------------------------------------------
    # Full Cultivation: process-level sub-tabs
    # ------------------------------------------------------------------
    with tab_cumulative_batch:
        st.subheader("Full Cultivation")
        max_batches = pg_process.max_batches_selector(model)

        subtabs = st.tabs(
            ["Batch comparison", "Profiles", "Harvest and losses",
             "Resource use", "Balances", "CHON closure"]
        )
        (sub_compare, sub_profiles, sub_harvest, sub_resources, sub_balances,
         sub_closure) = subtabs

        with sub_compare:
            pg_process.render_batch_comparison(model)
        with sub_profiles:
            pg_process.render_concatenated_profiles(model, max_batches)
        with sub_harvest:
            pg_process.render_harvest(model, max_batches)
        with sub_resources:
            pg_process.render_resource_use(model, max_batches)
        with sub_balances:
            pg_process.render_balances(model, max_batches)
        with sub_closure:
            pg_closure.render(model)

    # ------------------------------------------------------------------
    # Parameters & Optimization: capability-gated views that degrade to
    # an explanatory message when the loaded result cannot provide them.
    # ------------------------------------------------------------------
    with tab_params:
        pg_parameters.render(model)

    with tab_opt:
        shown = model
        if source_kind == "run":
            import views.optimize as pg_optimize

            shown = pg_optimize.render(model)
        if shown is not None:
            pg_optimization.render(shown)


if __name__ == "__main__":
    main()
