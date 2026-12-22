"""Short simulation of every operating mode: KPIs, state arrays, and CHON closure."""

import numpy as np
import pytest

from animakinetica import (
    CellCultureSimulation,
    FeedStrategy,
    Kinetics,
    OperatingMode,
    PerfusionStrategy,
    SimulationParameters,
)

GFI_PARAMETERS = [
    "base_parameters",
    "stoichiometry/anab_GFI",
    "stoichiometry/cata_GFI",
    "cell_properties/cell_GFI",
]
FEED = {"feed_strategy": FeedStrategy.EXPONENTIAL}
PERFUSION = {"perfusion_strategy": PerfusionStrategy.CONSTANT}

# mode: (strategies, operating-mode files, reference KPIs)
# Reference KPIs are (STY_kg_m3_day, medium_conversion_efficiency_m3_kg,
# feed_conversion_efficiency_kg_kg) for one batch. They record the behaviour of
# v1.1.1, not experimental data. Update them only for an intended model change.
CASES = {
    OperatingMode.BATCH: ({}, [], (0.385307, 0.641815, 4.18964)),
    OperatingMode.BATCH_WITH_STARTUP_FEDBATCH: (
        FEED, ["fed_batch"], (0.276736, 0.54018, 3.39824)),
    OperatingMode.FEDBATCH: (FEED, ["fed_batch"], (0.245457, 0.679193, 4.27277)),
    OperatingMode.CHEMOSTAT: (
        FEED, ["fed_batch", "chemostat"], (0.543788, 0.796301, 4.38504)),
    OperatingMode.PERFUSION: (PERFUSION, ["perfusion"], (0.425994, 1.06138, 5.84431)),
    OperatingMode.CONCENTRATED_FEDBATCH: (
        FEED | PERFUSION, ["fed_batch", "perfusion"], (0.788304, 0.808337, 4.52345)),
    OperatingMode.CONTINUOUS_PERFUSION: (
        FEED | PERFUSION, ["fed_batch", "perfusion"], (1.55498, 0.803262, 4.39815)),
}


@pytest.fixture(scope="module", params=list(CASES), ids=lambda mode: mode.name)
def mode_run(request):
    strategies, mode_files, reference = CASES[request.param]
    params = SimulationParameters.load_parameters(
        GFI_PARAMETERS + [f"operating_modes/{name}" for name in mode_files]
    )
    sim = CellCultureSimulation(
        parameters=params, operating_mode=request.param, **strategies
    )
    return sim.run_simulation(number_of_batches=1), reference


def test_every_operating_mode_has_a_case():
    assert set(CASES) == set(OperatingMode)


def test_kpis_match_reference(mode_run):
    data, reference = mode_run
    actual = [
        data.summary_stats["STY_kg_m3_day"],
        data.summary_stats["medium_conversion_efficiency_m3_kg"],
        data.summary_stats["feed_conversion_efficiency_kg_kg"],
    ]
    assert actual == pytest.approx(reference, rel=5e-3)


def test_state_arrays_are_physical(mode_run):
    data, _ = mode_run
    batch = data.get_batch(1)
    assert batch.y_points.shape[0] >= 12
    assert np.all(np.isfinite(batch.y_points))
    assert np.all(batch.y_points[0] > 0)  # viable cells
    assert np.all(batch.y_points[5] > 0)  # volume


def test_chon_balances_close(mode_run):
    data, _ = mode_run
    for closure in (data.compute_stoichiometric_closure(), data.compute_boundary_closure()):
        for element, balance in closure["elements"].items():
            assert abs(balance["relative_residual_pct"]) < 0.1, (closure["basis"], element)


def test_excess_kinetics_fed_batch():
    params = SimulationParameters.load_parameters([
        "base_parameters",
        "stoichiometry/anab_GFI",
        "cell_properties/cell_GFI",
        "excess_kinetics/excess_kinetics_adjusted",
        "operating_modes/fed_batch",
    ])
    sim = CellCultureSimulation(
        parameters=params,
        kinetics=Kinetics.EXCESS,
        operating_mode=OperatingMode.FEDBATCH,
        feed_strategy=FeedStrategy.GLUCOSE_SETPOINT,
    )
    data = sim.run_simulation(number_of_batches=1)
    assert data.summary_stats["STY_kg_m3_day"] > 0
