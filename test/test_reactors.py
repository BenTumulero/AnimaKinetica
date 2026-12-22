"""Gas transfer, control cascades and the non-stirred reactor types."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from animakinetica import (
    CellCultureSimulation,
    GasController,
    OperatingMode,
    SimulationParameters,
)
from animakinetica.core.parameters import Parameter
from animakinetica.models.gas_controllers import MOLAR_GAS_VOLUME, create_gas_controller_model
from animakinetica.models.mass_transfer import RockingBagTransfer

BASE = [
    "base_parameters",
    "stoichiometry/anab_GFI",
    "stoichiometry/cata_GFI",
    "cell_properties/cell_GFI",
]

CASCADES = [c for c in GasController
            if c not in (GasController.FIXED, GasController.CASCADE_ROCK_ANGLE_XO2)]


def _load(*extra, gas_balance=True, gas_phase="well_mixed"):
    params = SimulationParameters.load_parameters(BASE + list(extra))
    params.gas_transfer.gas_balance = Parameter(
        name="gas balance", value=int(gas_balance), unit="-")
    params.gas_transfer.gas_phase = Parameter(name="gas phase", value=gas_phase, unit="-")
    return params


@pytest.mark.parametrize("controller", CASCADES)
def test_plug_flow_cascade_meets_demand_until_its_limit(controller):
    model = create_gas_controller_model(controller, _load(gas_phase="plug_flow"))
    C_O2 = model.DO_setpoint
    for demand in np.linspace(0.05, 60.0, 80):
        model.control_DO(V=model.V_current, D=0.0, C_O2_in=0.0, C_O2=C_O2, q_O2=1.0, Xv=demand)
        overall = model._effective_kla(model.klO2a_current, model.Fg_current, model.H_O2)
        available = overall * (model.H_O2 * model.P_avg * model.y_O2_current - C_O2)
        assert model.OTR_current <= demand * (1 + 1e-9)
        assert model.OTR_current <= available * (1 + 1e-6)
    assert model.OTR_current < 60.0


@pytest.mark.parametrize("kla", [0.1, 5.0, 20.0, 200.0])
def test_plug_flow_matches_a_numerical_height_profile(kla):
    model = create_gas_controller_model(GasController.FIXED, _load(gas_phase="plug_flow"))
    Fg, H, P, y_in, C = 0.6, model.H_O2, model.P_avg, 0.8, 0.1
    supply = Fg * 1000 / (MOLAR_GAS_VOLUME * H * P)
    profile = solve_ivp(lambda z, y: -kla * (H * P * y - C) / (supply * H * P),
                        (0.0, 1.0), [y_in], rtol=1e-10, atol=1e-12)
    from_gas = supply * H * P * (y_in - profile.y[0, -1])
    assert model._effective_kla(kla, Fg, H) * (H * P * y_in - C) == pytest.approx(from_gas, rel=1e-6)


def test_plug_flow_transfers_more_than_well_mixed_but_no_more_than_the_gas_holds():
    mixed = create_gas_controller_model(GasController.FIXED, _load())
    plug = create_gas_controller_model(GasController.FIXED, _load(gas_phase="plug_flow"))
    for kla in (0.1, 5.0, 20.0, 2000.0):
        supply = 0.6 * 1000 / (MOLAR_GAS_VOLUME * plug.H_O2 * plug.P_avg)
        assert mixed._effective_kla(kla, 0.6, mixed.H_O2) <= plug._effective_kla(kla, 0.6, plug.H_O2)
        assert plug._effective_kla(kla, 0.6, plug.H_O2) <= min(kla, supply) * (1 + 1e-12)


def test_plug_flow_runs_a_batch():
    sim = CellCultureSimulation(parameters=_load(gas_phase="plug_flow"),
                                operating_mode=OperatingMode.BATCH)
    batch = sim.run_simulation(number_of_batches=1).batches[0]
    assert batch.Xv_final > 5 * float(sim.parameters.initial_conditions.X_inoc)


def test_plug_flow_is_only_for_the_stirred_tank():
    with pytest.raises(ValueError, match="plug_flow"):
        create_gas_controller_model(GasController.FIXED,
                                    _load("reactors/shake_flask", gas_phase="plug_flow"))


@pytest.mark.parametrize("gas_balance", [False, True])
@pytest.mark.parametrize("controller", CASCADES)
def test_cascade_meets_demand_until_its_limit(controller, gas_balance):
    model = create_gas_controller_model(controller, _load(gas_balance=gas_balance))
    C_O2 = model.DO_setpoint
    previous = 0.0
    for demand in np.linspace(0.05, 60.0, 80):
        model.control_DO(V=model.V_current, D=0.0, C_O2_in=0.0, C_O2=C_O2, q_O2=1.0, Xv=demand)
        # Met exactly, or capped below demand once the actuators run out.
        assert model.OTR_current <= demand * (1 + 1e-9)
        assert model.OTR_current >= previous - 1e-9
        previous = model.OTR_current
        # What the operating point can transfer is at least what is claimed.
        overall = model._effective_kla(model.klO2a_current, model.Fg_current, model.H_O2)
        available = overall * (model.H_O2 * model.P_avg * model.y_O2_current - C_O2)
        assert model.OTR_current <= available * (1 + 1e-6)
    assert model.OTR_current < 60.0


def test_cascade_without_enrichment_stays_on_air():
    model = create_gas_controller_model(GasController.CASCADE_N_FG, _load())
    model.control_DO(V=model.V_current, D=0.0, C_O2_in=0.0, C_O2=0.01, q_O2=1.0, Xv=1e3)
    assert model.y_O2_current == model.y_O2_min
    assert (model.N_current, model.Fg_current) == (model.N_max, model.Fg_max)


@pytest.mark.parametrize("controller", CASCADES)
def test_gas_balance_never_transfers_more_oxygen_than_the_gas_holds(controller):
    model = create_gas_controller_model(controller, _load(gas_balance=True))
    model.control_DO(V=model.V_current, D=0.0, C_O2_in=0.0, C_O2=0.01, q_O2=1.0, Xv=1e3)
    supplied = model.Fg_current * model.y_O2_current / MOLAR_GAS_VOLUME * 1000
    assert model.OTR_current < supplied


def test_gas_balance_is_on_by_default():
    params = SimulationParameters.load_parameters(BASE)
    assert create_gas_controller_model(GasController.CASCADE_N_FG_XO2, params).gas_balance
    params.gas_transfer.gas_balance = None
    assert create_gas_controller_model(GasController.CASCADE_N_FG_XO2, params).gas_balance


def test_rocking_bag_reproduces_published_point():
    transfer = RockingBagTransfer(0.0012, 3.89, 1.55, 2.26)
    assert transfer.kla({"N": 24, "angle": 7}, 20) == pytest.approx(6.6, rel=0.02)


def test_shake_flask_matches_check_point():
    model = create_gas_controller_model(GasController.FIXED, _load("reactors/shake_flask"))
    # 50 mL at 140 rpm: about 8.6 mmol/L/h at 0.21 atm oxygen, i.e. kLa near 39 1/h.
    assert model.klO2a_current == pytest.approx(39.5, rel=0.03)


@pytest.mark.parametrize("reactor", ["shake_flask", "rocking_bag_10L", "rocking_bag_50L"])
def test_new_reactors_run_a_batch_and_close_balances(reactor):
    sim = CellCultureSimulation(parameters=_load(f"reactors/{reactor}"),
                                operating_mode=OperatingMode.BATCH)
    data = sim.run_simulation(number_of_batches=1)
    batch = data.batches[0]
    assert batch.Xv_final > 5 * float(sim.parameters.initial_conditions.X_inoc)
    assert max(batch.P_over_V_list) == 0.0


def test_controller_and_reactor_must_fit():
    with pytest.raises(ValueError, match="does not fit"):
        create_gas_controller_model(GasController.CASCADE_N_FG_XO2, _load("reactors/shake_flask"))


def test_shake_flask_cannot_run_continuously():
    with pytest.raises(ValueError, match="cannot run"):
        CellCultureSimulation(parameters=_load("reactors/shake_flask"),
                              operating_mode=OperatingMode.CHEMOSTAT)
