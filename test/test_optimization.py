"""Optimization settings: search budget, solver step, and garbage collection."""

import pytest

from animakinetica import CellCultureSimulation, OperatingMode, SimulationParameters
from animakinetica.analysis import optimization
from animakinetica.analysis.optimization import OptimizationManager


@pytest.fixture(scope="module")
def baseline():
    params = SimulationParameters.load_parameters(["cell_GFI", "anab_GFI", "cata_GFI"])
    sim = CellCultureSimulation(parameters=params, operating_mode=OperatingMode.BATCH)
    sim.run_simulation()
    return sim


@pytest.fixture
def captured_budget(monkeypatch):
    """Record the arguments passed to SciPy and stop before the search starts."""
    captured = {}

    class SearchStopped(Exception):
        pass

    def fake_differential_evolution(*args, **kwargs):
        captured.update(kwargs)
        raise SearchStopped

    monkeypatch.setattr(optimization, "differential_evolution", fake_differential_evolution)

    def run(sim, **budget):
        manager = OptimizationManager(simulation=sim, opt_config_file="BSF_optimization")
        with pytest.raises(SearchStopped):
            manager.optimize_parameters(verbose=False, evaluate_baseline=False, **budget)
        assert manager.optimization_metadata["polish"] == captured["polish"]
        return captured["maxiter"], captured["popsize"], captured["tol"]

    run.captured = captured

    return run


@pytest.mark.parametrize(
    ("performance_mode", "expected"), [(True, (10, 3, 0.1)), (False, (35, 5, 0.01))]
)
def test_default_budget_follows_performance_mode(
    baseline, captured_budget, monkeypatch, performance_mode, expected
):
    monkeypatch.setattr(baseline, "performance_mode", performance_mode)
    assert captured_budget(baseline) == expected


def test_explicit_budget_overrides_defaults(baseline, captured_budget):
    assert captured_budget(baseline, maxiter=2, popsize=4, tol=0.5) == (2, 4, 0.5)
    assert captured_budget(baseline, maxiter=2) == (2, 5, 0.01)


def test_polish_is_on_by_default_and_optional(baseline, captured_budget):
    captured_budget(baseline)
    assert captured_budget.captured["polish"] is True
    captured_budget(baseline, polish=False)
    assert captured_budget.captured["polish"] is False


def test_summary_only_run_matches_stored_run(baseline):
    stored = baseline.run_simulation(project_yearly=True).summary_stats
    summary_only = baseline.run_simulation(store_batches=False, project_yearly=True).summary_stats
    for key in ("STY_kg_m3_day", "medium_conversion_efficiency_m3_kg", "feed_conversion_efficiency_kg_kg"):
        assert summary_only[key] == pytest.approx(stored[key], rel=1e-3)


def test_garbage_collection_runs_once_per_interval(monkeypatch):
    collections = []
    monkeypatch.setattr(optimization.gc, "collect", lambda: collections.append(1))
    monkeypatch.setattr(optimization, "_evaluations_since_gc", 0)
    for _ in range(2 * optimization._GC_INTERVAL):
        optimization._collect_garbage_periodically()
    assert len(collections) == 2
