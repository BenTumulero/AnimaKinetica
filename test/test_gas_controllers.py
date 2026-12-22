"""Cascade-boundary kLa values against direct evaluation of the correlation."""

import numpy as np
import pytest

from animakinetica import (
    CellCultureSimulation,
    GasController,
    OperatingMode,
    SimulationParameters,
)
from animakinetica.models.gas_controllers import create_gas_controller_model
from animakinetica.models.pH_controller import pHControllerModel


BASE_PARAMETERS = [
    "base_parameters",
    "stoichiometry/anab_GFI",
    "stoichiometry/cata_GFI",
    "cell_properties/cell_GFI",
]


@pytest.mark.parametrize("volume_factor", [0.01, 0.5, 1.0, 3.0, 100.0])
def test_kla_boundaries_match_correlation(volume_factor):
    params = SimulationParameters.load_parameters(BASE_PARAMETERS)
    model = create_gas_controller_model(GasController.CASCADE_N_FG_XO2, params)
    volume = model.V_current * volume_factor
    model.control_DO(V=volume, D=0.0, C_O2_in=0.0, C_O2=0.0, q_O2=0.0, Xv=0.0)

    assert model.V_current == volume
    for actual, N, Fg in [
        (model.klO2a_at_min_N_min_Fg, model.N_min, model.Fg_min),
        (model.klO2a_at_max_N_min_Fg, model.N_max, model.Fg_min),
        (model.klO2a_at_min_N_max_Fg, model.N_min, model.Fg_max),
        (model.klO2a_at_max_N_max_Fg, model.N_max, model.Fg_max),
    ]:
        expected = model._calculate_klO2a_from_correlation(N, Fg)
        assert actual == pytest.approx(expected, rel=1e-12)


def _quiescent_solve(pH_model, klO2a):
    """Run one pH solve against a prescribed oxygen kLa, with no reaction."""
    pH_model.gas_controller.klO2a_current = klO2a
    pH_model.solve_pH_control(
        V=pH_model.V_current, D_feed=0.0, C_H_in=0.0, C_CO2_in=0.0,
        C_HCO3_in=0.0, C_CO3_in=0.0, q_Lac=0.0, q_CO2=0.0, q_Amm=0.0, Xv=0.0,
    )
    return pH_model.kLCO2a_current


@pytest.mark.parametrize("klO2a", [0.5, 4.0, 11.25, 60.0])
def test_klCO2a_tracks_klO2a(klO2a):
    """CO2 transfer must follow the oxygen kLa, not a value frozen at startup.

    Both coefficients come from the same hydrodynamics, so kLCO2a is pinned to
    the current klO2a by the diffusivity ratio. The DO cascade re-selects klO2a
    on every evaluation, so kLCO2a has to be re-derived on every evaluation
    too; it was previously refreshed only when the culture volume changed,
    which froze it for the whole run in constant-volume modes.
    """
    params = SimulationParameters.load_parameters(BASE_PARAMETERS)
    gas_model = create_gas_controller_model(GasController.CASCADE_N_FG_XO2, params)
    pH_model = pHControllerModel(params, gas_model)

    ratio = np.sqrt(pH_model.D_L_CO2 / pH_model.D_L_O2)
    liquid = klO2a * ratio
    # In series with what the gas flow can carry (22.414 L/mol at 0 degC, 1 atm).
    supply = gas_model.Fg_current * 1000 / (22.414 * pH_model.H_CO2 * gas_model.P_avg)
    expected = liquid * supply / (liquid + supply)
    assert _quiescent_solve(pH_model, klO2a) == pytest.approx(expected, rel=1e-12)

    gas_model.gas_balance = False
    assert _quiescent_solve(pH_model, klO2a) == pytest.approx(liquid, rel=1e-12)


def test_klCO2a_is_not_frozen_at_constant_volume():
    """A constant-volume batch must still vary kLCO2a as the DO cascade moves."""
    params = SimulationParameters.load_parameters(BASE_PARAMETERS)
    gas_model = create_gas_controller_model(GasController.CASCADE_N_FG_XO2, params)
    pH_model = pHControllerModel(params, gas_model)
    volume = pH_model.V_current

    # Two different oxygen demands at the same volume must give different
    # CO2 transfer coefficients.
    low = _quiescent_solve(pH_model, gas_model.klO2a_at_min_N_min_Fg)
    assert pH_model.V_current == volume
    high = _quiescent_solve(pH_model, gas_model.klO2a_at_max_N_max_Fg)
    assert pH_model.V_current == volume

    assert high > low, (
        "kLCO2a did not respond to a change in the oxygen kLa at constant "
        f"volume (low={low:.6g}, high={high:.6g})"
    )


def test_batch_run_varies_klCO2a():
    """End to end: kLCO2a must move away from its startup value during a batch."""
    params = SimulationParameters.load_parameters(BASE_PARAMETERS)
    sim = CellCultureSimulation(parameters=params, operating_mode=OperatingMode.BATCH)
    system = sim.ode_systems[OperatingMode.BATCH.name]

    startup_kLCO2a = system.pH_controller.kLCO2a_current
    sim.run_simulation(number_of_batches=1)

    assert system.pH_controller.kLCO2a_current != startup_kLCO2a, (
        "kLCO2a is unchanged after a whole batch, so it is not following the "
        "oxygen kLa"
    )
