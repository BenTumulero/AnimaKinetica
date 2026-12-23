"""Every stored trace has one value per time point, also when time runs out."""

import numpy as np
import pytest

from animakinetica import (
    CellCultureSimulation,
    FeedStrategy,
    OperatingMode,
    PerfusionStrategy,
    SimulationParameters,
)
from animakinetica.core.simulation_data import BatchDataAccumulator

FILES = [
    "base_parameters",
    "stoichiometry/anab_GFI",
    "stoichiometry/cata_GFI",
    "cell_properties/cell_GFI",
    "operating_modes/fed_batch",
    "operating_modes/chemostat",
    "operating_modes/perfusion",
]
MULTI_PHASE_MODES = [
    OperatingMode.BATCH_WITH_STARTUP_FEDBATCH,
    OperatingMode.FEDBATCH,
    OperatingMode.CHEMOSTAT,
    OperatingMode.CONCENTRATED_FEDBATCH,
    OperatingMode.CONTINUOUS_PERFUSION,
]
PERFUSION_MODES = {
    OperatingMode.CONCENTRATED_FEDBATCH,
    OperatingMode.CONTINUOUS_PERFUSION,
}


def simulation(mode, max_culture_age=None):
    params = SimulationParameters.load_parameters(FILES)
    sim = CellCultureSimulation(
        parameters=params,
        operating_mode=mode,
        feed_strategy=FeedStrategy.EXPONENTIAL,
        perfusion_strategy=PerfusionStrategy.CONSTANT if mode in PERFUSION_MODES else None,
    )
    if max_culture_age is not None:
        sim.max_culture_age = max_culture_age
    return sim


def assert_traces_match_time(batch):
    n = len(batch.t_points)
    assert batch.y_points.shape[1] == n
    for field in BatchDataAccumulator._1D_FIELDS:
        assert np.shape(getattr(batch, field)) == (n,), field
    if batch.C_buffer_list is not None:
        assert batch.C_buffer_list.shape[1] == n


@pytest.mark.parametrize("mode", MULTI_PHASE_MODES, ids=lambda mode: mode.name)
def test_time_runs_out_in_first_phase(mode):
    data = simulation(mode, max_culture_age=20.0).run_simulation(number_of_batches=1)
    batch = data.get_batch(1)
    assert_traces_match_time(batch)
    assert batch.t_end == pytest.approx(20.0)
    assert len(batch.phases) == 1  # the next phase never starts
    assert batch.harvest_volume.sum() == pytest.approx(batch.V_final)
    assert len(data.get_batch_df(1)) == len(batch.t_points)


def test_full_fed_batch_run_ends_in_batch_phase():
    # A window that leaves the last batch too little time to start feeding.
    data = simulation(OperatingMode.FEDBATCH, max_culture_age=920.0).run_simulation()
    assert len(data.batches[-1].phases) == 1  # otherwise this run tests nothing
    for batch in data.batches:
        assert_traces_match_time(batch)
        assert len(data.get_batch_df(batch.batch_number)) == len(batch.t_points)


@pytest.mark.parametrize("phase", ["BATCH", "FEDBATCH"])
def test_phase_without_time_still_has_values(phase):
    sim = simulation(OperatingMode.FEDBATCH)
    init_conds = simulation(OperatingMode.FEDBATCH).run_simulation(
        number_of_batches=1).get_batch(1).initial_conditions
    sim.active_ODE = sim.ode_systems[phase]
    result = sim._run_single_operation(
        init_conds, store_batch=False, t_limit=0.0,
        event_functions=sim._phase_events[phase])
    assert_traces_match_time(result)
    assert np.all(result.N_list > 0)
