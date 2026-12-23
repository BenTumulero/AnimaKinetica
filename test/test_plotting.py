"""Tests for the plotting API: signs, titles, phases, and reduced data."""

import copy

import numpy as np
import pytest

from animakinetica import (
    Kinetics,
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
    assert len(figures) == 22
    assert {"batch_pH_control", "balances", "cumulative_heat"} <= set(figures)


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


def test_volume_figure_excludes_final_emptying(run):
    batch = run[1].batches[0]
    fig = batch.plot_volume_feed()
    # Volume is constant in perfusion, so permeate leaves as fast as liquid enters.
    added = sum(_trace(fig, t.name)[-1] for t in fig.data if t.name in ("Medium feed", "Base", "Acid"))
    assert _trace(fig, "Permeate")[-1] == pytest.approx(added, rel=1e-3)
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
    assert _trace_names(data.plot_growth()) == ["Viable cells"]
    assert "Lactate" in _trace_names(data.plot_metabolism())
    assert "Osmolality" not in [f.layout.meta for f in data.plot_profiles()]
    for plot in (data.plot_gas_transfer, data.plot_pH_control):
        with pytest.raises(ValueError, match="not available"):
            plot()


def test_results_without_recorded_phases_still_plot(run):
    batch = run[1].batches[0]
    phases, batch.phases = batch.phases, None
    try:
        assert "Perfusion" in run[1].plot_growth().layout.title.text
        assert batch.plot_growth().data
    finally:
        batch.phases = phases


def _trace_names(fig):
    return [t.name for t in fig.data]


def test_oxygen_figure_compares_transfer_with_demand(run):
    batch = run[1].batches[0]
    fig = batch.plot_gas_transfer()
    demand = _trace(fig, "Demand of the culture")
    np.testing.assert_allclose(demand, batch.q_O2_list * batch.y_points[0])
    assert {"kLa", "Heat"} <= set(_trace_names(fig))
    # The controller holds dissolved oxygen at the setpoint, so transfer follows demand.
    np.testing.assert_allclose(_trace(fig, "Transfer (OTR)"), demand, rtol=0.05)


def test_co2_panel_compares_production_with_removal(run):
    batch = run[1].batches[0]
    fig = batch.plot_pH_control()
    np.testing.assert_allclose(
        _trace(fig, "Production by the culture"), batch.q_CO2_list * batch.y_points[0]
    )
    np.testing.assert_allclose(_trace(fig, "Removal to the gas (CTR)"), -batch.CTR_list)


def test_amino_acid_uptake_is_plotted(run):
    batch = run[1].batches[0]
    np.testing.assert_allclose(
        _trace(batch.plot_kinetic_rates(), "Amino acids"), 1e9 * batch.q_AA_list
    )


def test_harvest_figure_separates_losses(run):
    fig = run[1].plot_cumulative_harvest()
    totals = run[1].simulated_window_totals_stats
    assert _trace(fig, "Dry mass")[-1] == pytest.approx(totals["total_DCM_harvested_kg"])
    assert _trace(fig, "Lost, not harvested")[-1] == pytest.approx(totals["total_DCM_lost_kg"])
    assert _trace(fig, "Permeate")[-1] == pytest.approx(totals["total_permeate_volume_L"])


def test_cumulative_heat_matches_summary(run):
    fig = run[1].plot_cumulative_heat()
    total = run[1].simulated_window_totals_stats["total_heat_generated"]
    assert 1000 * _trace(fig, "Heat")[-1] == pytest.approx(total)


def test_balances_match_summary(run):
    fig = run[1].plot_balances()
    totals = run[1].simulated_window_totals_stats
    labels = list(fig.data[0].x)
    for name, key in (("In", "in"), ("Out", "out"), ("Net", "net")):
        amounts = next(t.y for t in fig.data if t.name == name)
        value = amounts[labels.index("Glucose")]
        assert 1000 * value == pytest.approx(totals[f"total_glucose_{key}_mmol"])
    net = next(t.y for t in fig.data if t.name == "Net")
    assert net[labels.index("Oxygen")] < 0 < net[labels.index("Lactate")]


def test_response_curves_plot(run):
    from animakinetica.analysis import plot_inhibition_profiles, plot_nutrient_factors

    model = run[0].kinetic_model
    assert plot_inhibition_profiles(model).data
    assert plot_nutrient_factors(model).data


def test_amino_acid_factor_acid_and_water_are_shown(run):
    data = run[1]
    batch = data.batches[0]
    assert batch.NF_AA_list.shape == batch.t_points.shape
    figure = data.plot_balances()
    net = next(trace for trace in figure.data if trace.name == "Net")
    water = net.y[list(net.x).index("Water (metabolic)")]
    expected = sum(np.sum(b.water_produced) for b in data.batches) / 1000
    assert water == pytest.approx(expected)
    growth = batch.plot_growth()
    assert "Amino acids" in {trace.name for trace in growth.data}


def test_excess_rates_only_for_the_excess_model(run):
    with pytest.raises(ValueError):
        run[1].plot_excess_kinetic_rates(batch_number=1)
    simulation = CellCultureSimulation(
        parameters=SimulationParameters.load_parameters([
            "base_parameters", "stoichiometry/anab_GFI", "stoichiometry/cata_GFI",
            "cell_properties/cell_GFI", "excess_kinetics/excess_kinetics_adjusted",
            "operating_modes/fed_batch",
        ]),
        kinetics=Kinetics.EXCESS,
        operating_mode=OperatingMode.FEDBATCH,
        feed_strategy=FeedStrategy.GLUCOSE_SETPOINT,
    )
    batch = simulation.run_simulation(number_of_batches=1).batches[0]
    assert np.any(batch.q_Glc_exc_list > 0)
    figure = batch.plot_excess_kinetic_rates()
    assert "Excess" in {trace.name for trace in figure.data}

def test_cell_concentration_hover_gives_wet_and_dry_matter(run):
    data = run[1]
    cell = data.parameters.cell_properties
    campaign = next(f for f in data.plot_profiles() if f.layout.meta == "Cell density")
    for figure in (data.plot_growth(batch_number=1), campaign):
        trace = next(t for t in figure.data if t.customdata is not None)
        wet, dry = np.asarray(trace.customdata, dtype=float)[0]
        assert wet == pytest.approx(trace.y[0] * 1e9 * float(cell.wet_cell_mass))
        assert dry == pytest.approx(wet * float(cell.dry_mass_fraction))
        assert "WCM" in trace.hovertemplate and "DCM" in trace.hovertemplate
