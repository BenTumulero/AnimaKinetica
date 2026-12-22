"""Tests for the plotting API: signs, titles, phases, and reduced data."""

import copy

import numpy as np
import pytest

from animakinetica import (
    CellCultureSimulation,
    FeedStrategy,
    OperatingMode,
    PerfusionStrategy,
    SimulationParameters,
)

PARAMETER_FILES = [
    "base_parameters",
    "stoichiometry/anab_GFI",
    "stoichiometry/cata_GFI",
    "cell_properties/cell_GFI",
    "operating_modes/fed_batch",
    "operating_modes/perfusion",
]


def _run():
    simulation = CellCultureSimulation(
        parameters=SimulationParameters.load_parameters(PARAMETER_FILES),
        operating_mode=OperatingMode.CONCENTRATED_FEDBATCH,
        feed_strategy=FeedStrategy.EXPONENTIAL,
        perfusion_strategy=PerfusionStrategy.CONSTANT,
    )
    return simulation, simulation.run_simulation(number_of_batches=2)


@pytest.fixture(scope="module")
def run():
    return _run()


def _trace(fig, name):
    return next(np.asarray(t.y, dtype=float) for t in fig.data if t.name == name)


def test_plot_all_works_with_two_batches(run):
    figures = run[1].plot_all()
    assert len(figures) == 20
    assert {"batch_pH_control", "cumulative_base", "profile_ammonia"} <= set(figures)


def test_specific_rates_are_plotted_with_their_recorded_sign(run):
    batch = run[1].batches[0]
    fig = batch.plot_kinetic_rates()
    np.testing.assert_allclose(_trace(fig, "Glucose"), 1e9 * batch.q_Glc_list)
    assert np.all(_trace(fig, "O₂ uptake") > 0)


def test_batch_figures_name_their_own_batch(run):
    batch = run[1].batches[1]
    for plot in (batch.plot_growth, batch.plot_metabolism, batch.plot_volume_feed,
                 batch.plot_gas_transfer, batch.plot_pH_control, batch.plot_kinetics):
        assert plot().layout.title.text.startswith("Batch 2:")


def test_phases_are_contiguous_and_cover_the_batch(run):
    for batch in run[1].batches:
        names, starts, ends = zip(*batch.phases)
        assert names == ("BATCH", "FEDBATCH", "PERFUSION")
        assert starts[0] == 0 and starts[1:] == ends[:-1]
        assert ends[-1] == pytest.approx(batch.t_end)


def test_termination_reason_is_readable(run):
    assert run[1].batches[0].termination_reason == "Perfusion harvest stop"


def test_harvest_figure_matches_summary(run):
    fig = run[1].plot_cumulative_harvest()
    assert _trace(fig, "Dry biomass")[-1] == pytest.approx(
        run[1].simulated_window_totals_stats["total_DCM_harvested_kg"]
    )


def test_volume_figure_excludes_final_emptying(run):
    batch = run[1].batches[0]
    fig = batch.plot_volume_feed()
    # Volume is constant in perfusion, so permeate leaves as fast as feed enters.
    assert _trace(fig, "Permeate")[-1] == pytest.approx(_trace(fig, "Medium feed")[-1], rel=1e-3)
    assert "Harvest or bleed" not in [t.name for t in fig.data]


def test_simulation_and_data_give_the_same_reference_lines(run):
    from animakinetica.analysis import plot_batch_growth

    simulation, data = run
    assert len(plot_batch_growth(simulation).layout.shapes) == len(
        plot_batch_growth(data).layout.shapes
    )


def test_missing_traces_leave_out_panels(run):
    data = copy.deepcopy(run[1])
    for batch in data.batches:
        for name in vars(batch):
            if name.endswith("_list"):
                setattr(batch, name, None)
    assert [t.name for t in data.plot_growth().data] == ["Viable cells"]
    assert "Lactate" in [t.name for t in data.plot_metabolism().data]
    assert "Osmolality" not in [f.layout.meta for f in data.plot_profiles()]
    with pytest.raises(ValueError, match="not available"):
        data.plot_gas_transfer()


def test_results_without_recorded_phases_still_plot(run):
    batch = run[1].batches[0]
    phases, batch.phases = batch.phases, None
    try:
        assert "Perfusion" in run[1].plot_growth().layout.title.text
        assert batch.plot_growth().data
    finally:
        batch.phases = phases


def test_response_curves_plot(run):
    from animakinetica.analysis import plot_inhibition_profiles, plot_nutrient_factors

    model = run[0].kinetic_model
    assert plot_inhibition_profiles(model).data
    assert plot_nutrient_factors(model).data
