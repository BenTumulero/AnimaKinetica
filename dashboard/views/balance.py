"""Balance between the incubator CO2 and the carbonate in a shake flask medium.

Nothing is controlled in a shake flask, so CO2 moves between the incubator gas
and the medium until the dissolved CO2 matches the gas, and the pH moves with it.
This module uses the package's own carbonate and buffer equations to say where
the medium is in equilibrium with the gas before the cells change it, and compares that with the
pH range the user wants. The starting pH of the medium is not the target: a
bicarbonate medium is meant to move when it is put in the incubator.
"""

from __future__ import annotations

import contextlib
import io
from typing import NamedTuple, Optional

import numpy as np
import streamlit as st
from scipy.optimize import brentq

from animakinetica import SimulationParameters
from animakinetica.models.gas_controllers import (create_gas_controller_model,
                                                  default_gas_controller)
from animakinetica.models.pH_controller import pHControllerModel

PH_RANGE = (4.0, 11.0)  # the search range for the equilibrium pH
DEFAULT_WANTED = (7.0, 7.6)  # equilibrium pH that needs no warning


class Balance(NamedTuple):
    y_CO2: float  # incubator CO2 fraction
    C_CT: float  # total carbonate in the medium (mmol/L)
    pH_start: float
    pH_eq: Optional[float]  # None when it lies outside PH_RANGE
    y_CO2_range: tuple  # fractions with an equilibrium pH inside the wanted range, low to high
    C_CT_range: tuple  # carbonate for the wanted equilibrium pH (mmol/L)
    wanted: tuple  # the equilibrium pH the user wants, low to high
    pH_low: float  # the run stops outside pH_low to pH_high
    pH_high: float

    @property
    def in_range(self) -> bool:
        return (self.pH_eq is not None
                and self.wanted[0] <= self.pH_eq <= self.wanted[1])

    @property
    def stops(self) -> bool:
        return (self.pH_eq is None
                or not self.pH_low <= self.pH_eq <= self.pH_high)


def carbonate_balance(defaults: SimulationParameters, changes: dict,
                      wanted: tuple = DEFAULT_WANTED) -> Balance:
    """The CO2 and carbonate balance of a shake flask with these inputs."""
    with contextlib.redirect_stdout(io.StringIO()):
        parameters = defaults.create_modified_parameter_object(dict(changes))
        gas = create_gas_controller_model(default_gas_controller(parameters), parameters)
        model = pHControllerModel(parameters, gas)

    H_start = model.C_H_init  # mol/L
    C_start = model.C_CT_init  # mmol/L
    dissolved = model.C_CO2_sat_min  # dissolved CO2 in equilibrium with the gas
    buffers = [float(buffer.C_init) for buffer in model.buffers]

    def alpha(H: float) -> float:
        model._update_alpha_carbonate(H)
        return model.alpha_H2CO3

    def carbonate_per_H(H: float) -> float:
        # The model's proton balance for CO2 transfer in a batch:
        # dC_H = H_per_CO2 * dC_CT / 1000 / (1 + buffer capacity)
        model._update_alpha_carbonate(H)
        return 1000 * (1 + model.compute_buffer_capacity(buffers, H)) / model.H_per_CO2

    def taken_up(pH: float) -> float:
        """CO2 the medium takes up from the gas on the way to this pH (mmol/L)."""
        path = np.geomspace(H_start, 10.0 ** -pH, 200)
        return float(np.trapezoid([carbonate_per_H(value) for value in path], path))

    def excess(pH: float) -> float:
        """Carbonate in equilibrium at this pH, minus what the medium would hold."""
        return dissolved / alpha(10.0 ** -pH) - (C_start + taken_up(pH))

    def carbonate_for(pH: float) -> float:
        """Starting carbonate with this equilibrium pH in this incubator."""
        return max(dissolved / alpha(10.0 ** -pH) - taken_up(pH), 0.0)

    def fraction_for(pH: float) -> float:
        """Incubator CO2 fraction at which this medium has this equilibrium pH."""
        total = max(C_start + taken_up(pH), 0.0)
        return alpha(10.0 ** -pH) * total / (model.H_CO2 * gas.P_avg)

    try:
        pH_eq = brentq(excess, *PH_RANGE, xtol=1e-5)
    except ValueError:
        pH_eq = None

    low, high = wanted
    setpoint = float(parameters.reactor.pH_setpoint)
    tolerance = float(parameters.reactor.pH_tolerance)
    return Balance(
        y_CO2=model.y_CO2_min,
        C_CT=C_start,
        pH_start=float(-np.log10(H_start)),
        pH_eq=pH_eq,
        # More CO2 lowers the equilibrium pH and more carbonate raises it.
        y_CO2_range=(fraction_for(high), fraction_for(low)),
        C_CT_range=(carbonate_for(low), carbonate_for(high)),
        wanted=(low, high),
        pH_low=setpoint - tolerance,
        pH_high=setpoint + tolerance,
    )


def show(slot, balance: Balance, other_input: str) -> None:
    """Write the balance into ``slot``. ``other_input`` says where the other
    half of the balance is set."""
    if balance.pH_eq is None:
        above = balance.C_CT > balance.C_CT_range[1]
        value = f"above pH {PH_RANGE[1]:.0f}" if above else f"below pH {PH_RANGE[0]:.0f}"
    else:
        value = f"about pH {balance.pH_eq:.2f}"
    wanted = f"{balance.wanted[0]:.2f} to {balance.wanted[1]:.2f}"
    where = ("inside" if balance.in_range else "outside") + f" your range of {wanted}"
    text = (f"**The equilibrium pH of the medium is {value}**, {where}. This is with "
            f"{other_input}. The medium moves there from pH {balance.pH_start:.2f} early "
            "in the culture, before the cells change it.")
    if balance.stops:
        text += (f" That is outside the pH limits of {balance.pH_low:.2f} to "
                 f"{balance.pH_high:.2f}, so the run stops.")
    elif balance.in_range:
        slot.success(text)
        return
    if not balance.in_range:
        low, high = balance.y_CO2_range
        limit = " (partly above this form's 0.15)" if high > 0.15 else ""
        text += (f"\n\nFor an equilibrium pH inside your range, use an incubator CO2 fraction of "
                 f"**{low:.3f} to {high:.3f}**{limit}, or a total carbonate of "
                 f"**{balance.C_CT_range[0]:.1f} to {balance.C_CT_range[1]:.1f} mmol/L**.")
    slot.warning(text)
