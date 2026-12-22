"""The ODE right-hand side must be a pure function of ``(t, y)``.

``solve_ivp`` evaluates the derivative at trial points it later rejects, and
repeatedly at the same ``t`` within one implicit step. If the RHS carries
hidden state between calls, those evaluations leave residue behind: the
solver's error control stops being meaningful and the intermediate logs
acquire phantom entries.

These tests call ``rhs`` repeatedly with identical arguments, and in
shuffled order, and require bit-identical derivatives.
"""

import numpy as np
import pytest

from animakinetica import (
    CellCultureSimulation,
    FeedStrategy,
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

# mode: (strategy kwargs, extra operating-mode parameter files)
MODES = {
    OperatingMode.BATCH: ({}, []),
    OperatingMode.FEDBATCH: ({"feed_strategy": FeedStrategy.EXPONENTIAL}, ["fed_batch"]),
    OperatingMode.CHEMOSTAT: (
        {"feed_strategy": FeedStrategy.EXPONENTIAL}, ["fed_batch", "chemostat"]),
    OperatingMode.PERFUSION: (
        {"perfusion_strategy": PerfusionStrategy.CONSTANT}, ["perfusion"]),
}


def _ode_system(mode):
    """Build a simulation for ``mode`` and return its main ODE system and params.

    ``CellCultureSimulation.ode_systems`` maps phase names to systems; a mode
    with a startup phase contributes more than one. The system named after the
    mode is the one that carries the mode's own balances.
    """
    strategies, mode_files = MODES[mode]
    params = SimulationParameters.load_parameters(
        GFI_PARAMETERS + [f"operating_modes/{name}" for name in mode_files]
    )
    # Raise the chemical-addition caps well clear of the demand. At the default
    # caps the base rate saturates at D_base_max for almost every state, and a
    # saturated actuator hides the very coupling under test: the commanded rate
    # is then the cap regardless of what the solver did on the previous call.
    # The total inlet cap (D_max) would limit the addition in the same way.
    params = params.create_modified_parameter_object({
        "reactor.F_L_max_specific": 1.0,
        "acid_base_properties.D_base_max": 1.0,
        "acid_base_properties.D_acid_max": 1.0,
    })
    sim = CellCultureSimulation(
        parameters=params, operating_mode=mode, **strategies
    )
    systems = sim.ode_systems
    system = systems.get(mode.name)
    if system is None:  # pragma: no cover - defensive
        pytest.skip(f"no ODE system named {mode.name} in {sorted(systems)}")
    return system, params


def _state(params, scale=1.0):
    """Return a plausible mid-culture state vector for the configured buffers."""
    init = params.initial_conditions
    y = [
        3.0e12 * scale,                   # Xv (cells/L)
        18.0,                             # C_Glc (mmol/L)
        3.5,                              # C_Gln (mmol/L)
        12.0,                             # C_Lac (mmol/L)
        1.8,                              # C_Amm (mmol/L)
        float(params.reactor.V_batch_init),   # V (L)
        0.12,                             # C_O2 (mmol/L)
        float(init.C_CT_init),            # C_CT (mmol/L)
        float(init.C_H_init),             # C_H (mol/L)
        140.0,                            # C_Na (mmol/L)
        25.0,                             # C_AA (mmol/L)
        240.0,                            # C_Osm_bg (mmol/L)
    ]
    buffers = params.acid_base_properties.buffers or []
    y.extend(float(buf.C_init) for buf in buffers)
    return y


@pytest.mark.parametrize("mode", list(MODES), ids=lambda m: m.name)
def test_reference_state_exercises_chemical_addition(mode):
    """Guard that the fixture state actually engages the coupling under test.

    The base/acid demand feeds back into the total inlet rate only when some
    chemical addition is commanded, and only when it is below its cap. If a
    parameter change moved the reference state into the gas-only branch or onto
    the cap, the determinism tests below would still pass while testing
    nothing. This test fails first, and says so.
    """
    system, params = _ode_system(mode)
    system.rhs(40.0, _state(params), params)
    controller = system.pH_controller
    D_chem = controller.D_base + controller.D_acid

    assert D_chem > 0, (
        f"{mode.name}: reference state commands no base or acid "
        f"(y_CO2={controller.y_CO2_current:.5g} is inside the controllable "
        "range), so it does not exercise the flow coupling"
    )
    assert controller.D_base < controller.D_base_max, (
        f"{mode.name}: base addition is saturated at D_base_max, which hides "
        "the coupling"
    )


@pytest.mark.parametrize("mode", list(MODES), ids=lambda m: m.name)
def test_rhs_is_reproducible_for_repeated_calls(mode):
    """Evaluating the same (t, y) twice in a row must give the same derivative."""
    system, params = _ode_system(mode)
    t, y = 40.0, _state(params)

    first = np.asarray(system.rhs(t, list(y), params), dtype=float)
    second = np.asarray(system.rhs(t, list(y), params), dtype=float)

    np.testing.assert_array_equal(
        first, second,
        err_msg=f"{mode.name}: rhs(t, y) changed on a repeated call, so the "
                "derivative carries hidden state between evaluations",
    )


@pytest.mark.parametrize("mode", list(MODES), ids=lambda m: m.name)
def test_rhs_is_independent_of_evaluation_order(mode):
    """Interleaving other states must not change the derivative at a given state."""
    system, params = _ode_system(mode)
    t, y = 40.0, _state(params)

    reference = np.asarray(system.rhs(t, list(y), params), dtype=float)

    # Evaluate elsewhere, the way a rejected trial step would, then come back.
    for scale, t_other in [(5.0, 55.0), (0.2, 12.0), (3.0, 71.0)]:
        system.rhs(t_other, _state(params, scale=scale), params)
    repeated = np.asarray(system.rhs(t, list(y), params), dtype=float)

    np.testing.assert_array_equal(
        repeated, reference,
        err_msg=f"{mode.name}: rhs(t, y) depends on which states were "
                "evaluated before it",
    )


@pytest.mark.parametrize("mode", list(MODES), ids=lambda m: m.name)
def test_unsaturated_control_holds_the_ph_setpoint(mode):
    """An interior control action must drive dC_H/dt to zero.

    This checks the closed-form solve directly rather than through a
    trajectory. When neither the gas CO2 fraction nor the chemical addition
    rate is against a limit, the commanded base or acid exactly cancels the
    net proton flux, so the H+ derivative (state index 8) vanishes. Under the
    previous lagged update it only did so to the extent that the previous
    evaluation happened to have the right D_base.
    """
    system, params = _ode_system(mode)
    t, y = 40.0, _state(params)
    derivatives = np.asarray(system.rhs(t, list(y), params), dtype=float)

    controller = system.pH_controller
    assert 0 < controller.D_base < controller.D_base_max  # covered by the guard above

    dC_H_dt = derivatives[8]
    # Compare against the scale of the proton fluxes being balanced, in mol/L/h.
    flux_scale = max(
        abs(controller.dC_H_dt_from_Lac),
        abs(controller.dC_H_dt_from_carbonate),
        abs(controller.CTR_current * controller.H_per_CO2),
    ) / 1000
    assert abs(dC_H_dt) <= 1e-10 * flux_scale, (
        f"{mode.name}: pH is not held at setpoint with an interior control "
        f"action (dC_H/dt = {dC_H_dt:.6g} mol/L/h against a flux scale of "
        f"{flux_scale:.6g})"
    )


@pytest.mark.parametrize("mode", list(MODES), ids=lambda m: m.name)
def test_ph_controller_actions_are_reproducible(mode):
    """The commanded base, acid, and gas CO2 must themselves be state functions."""
    system, params = _ode_system(mode)
    t, y = 40.0, _state(params)

    def actions():
        system.rhs(t, list(y), params)
        controller = system.pH_controller
        return (controller.D_base, controller.D_acid,
                controller.y_CO2_current, controller.CTR_current,
                system.gas_controller.OTR_current)

    first = actions()
    system.rhs(70.0, _state(params, scale=4.0), params)
    second = actions()

    assert first == second, (
        f"{mode.name}: pH/gas control actions depend on the previous evaluation"
    )
