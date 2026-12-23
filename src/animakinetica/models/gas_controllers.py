"""Algebraic dissolved-oxygen control and stirred-tank mass-transfer calculations.

The controllers in this module calculate the oxygen transfer rate (OTR) required
to maintain the configured dissolved-oxygen (DO) setpoint.  They then select
agitation speed, sparging rate, and—where enabled—inlet oxygen fraction within
their configured limits.  The ODE systems use the resulting ``OTR_current`` in
the dissolved-oxygen balance.

Stirred tanks, bubble columns, airlifts, rocking bags and shake flasks are supported. The liquid-side
``klO2a_current`` (1/h) comes from the reactor's model in
:mod:`animakinetica.models.mass_transfer`. Stirred tanks also expose power
input per liquid volume (W/m³) and superficial gas velocity (m/s) for logging.

Carbon-dioxide transfer is not controlled in this module.  ``pHControllerModel``
uses the current oxygen ``kLa`` to estimate CO2 transfer and to support its
separate pH-control calculation.
"""
from abc import ABC, abstractmethod
import warnings
import numpy as np
from enum import Enum
from scipy.optimize import brentq
from animakinetica.core.parameters import SimulationParameters
from animakinetica.models.mass_transfer import (
    AirliftTransfer, BubbleColumnTransfer, ReactorType, RockingBagTransfer,
    ShakeFlaskTransfer, StirredTankTransfer,
)

# Molar gas volume at 0 degC and 1 atm (L/mol), used for gas flows in L/L/h.
MOLAR_GAS_VOLUME = 22.414

__version__ = "1.0.0"

__all__ = [
    "GasController",
    "GasControllerModel",
    "OrderedCascadeControllerModel",
    "STRCascadeControllerModel",
    "RockingBagControllerModel",
    "ShakeFlaskControllerModel",
    "BubbleColumnControllerModel",
    "AirliftControllerModel",
    "create_gas_controller_model",
    "default_gas_controller",
    "allowed_gas_controllers",
    "cascade_order",
]


class GasController(Enum):
    """Gas-control strategies accepted by :func:`create_gas_controller_model`.

    A cascade uses its actuators in the order of its name. Actuators that are
    not listed stay at their minimum. ``N`` is the stirring or rocking rate,
    ``FG`` the gas flow, ``XO2`` the inlet oxygen fraction. ``FIXED`` controls
    nothing: the settings are held and dissolved oxygen follows from them.
    """
    CASCADE_N_FG_XO2 = "cascade_N_FG_XO2"
    CASCADE_N_FG = "cascade_N_FG"
    CASCADE_FG_N_XO2 = "cascade_FG_N_XO2"
    CASCADE_XO2_N_FG = "cascade_XO2_N_FG"
    CASCADE_FG_XO2 = "cascade_FG_XO2"
    CASCADE_XO2_FG = "cascade_XO2_FG"
    CASCADE_ROCK_ANGLE_XO2 = "cascade_ROCK_ANGLE_XO2"
    FIXED = "fixed"


_CASCADE_ORDERS = {
    GasController.CASCADE_N_FG_XO2: ("N", "Fg", "y_O2"),
    GasController.CASCADE_N_FG: ("N", "Fg"),
    GasController.CASCADE_FG_N_XO2: ("Fg", "N", "y_O2"),
    GasController.CASCADE_XO2_N_FG: ("y_O2", "N", "Fg"),
    GasController.CASCADE_FG_XO2: ("Fg", "y_O2"),
    GasController.CASCADE_XO2_FG: ("y_O2", "Fg"),
    GasController.CASCADE_ROCK_ANGLE_XO2: ("N", "angle", "y_O2"),
    GasController.FIXED: (),
}

_ALLOWED_CONTROLLERS = {
    ReactorType.STIRRED_TANK: tuple(
        c for c in GasController if c != GasController.CASCADE_ROCK_ANGLE_XO2),
    # No stirrer: only gas flow and inlet oxygen fraction can be controlled.
    ReactorType.BUBBLE_COLUMN: (
        GasController.CASCADE_FG_XO2, GasController.CASCADE_XO2_FG, GasController.FIXED),
    ReactorType.AIRLIFT: (
        GasController.CASCADE_FG_XO2, GasController.CASCADE_XO2_FG, GasController.FIXED),
    ReactorType.ROCKING_BAG: (GasController.CASCADE_ROCK_ANGLE_XO2, GasController.FIXED),
    ReactorType.SHAKE_FLASK: (GasController.FIXED,),
}

class GasControllerModel(ABC):
    """Abstract interface for algebraic dissolved-oxygen controllers.

    Subclasses update the public current operating-point attributes used by the
    ODE systems and result logger: ``OTR_current`` (mmol/L/h),
    ``klO2a_current`` (1/h), ``N_current`` (rpm), ``Fg_current`` (vvh),
    ``y_O2_current`` (-), ``P_over_V_current`` (W/m³), and ``v_s_current``
    (m/s).  Here, vvh is gas volume per liquid volume per hour.

    Parameters
    ----------
    params : SimulationParameters
        Simulation configuration providing reactor geometry, operating limits,
        medium density, oxygen Henry constant, and the DO setpoint.
    """

    def __init__(self, params: SimulationParameters):
        
        # Operating state variables
        self.klO2a_current = 0.0       # Current mass transfer coefficient (1/h)
        self.OTR_current = 0.0       # Current Oxygen Transfer Rate (mmol/L/h) # To be calculated using calculate_gas_transfer_rates()
        self.V_current = float(params.reactor.V_batch_init)  # Initial volume (L)

        self.N_current = 0.0         # Current agitation speed (rpm)
        self.Fg_current = 0.0        # Current gas flow rate (vvh)
        self.y_O2_current = 0.0      # Current O2 mole fraction in
        self.P_over_V_current = 0.0  # Current power input per liquid volume (W/m^3)
        self.v_s_current = 0.0       # Current superficial gas velocity (m/s)

        # Reactor geometry and physical properties
        self.D_reactor = float(params.reactor.D_reactor)  # Tank diameter (m)
        self.tank_crossarea = np.pi * (self.D_reactor / 2)**2  # Cross-sectional area of tank (m²)  
        self.P_operating = float(params.reactor.P_operating)  # Operating pressure (atm)
        self.density = float(params.shared_medium_properties.density)  # Density of the culture medium (kg/m³)
        # Pressure calculation
        self._update_P_avg()  # Sets P_avg based on initial volume

        # Gas transfer properties
        self.H_O2 = float(params.gas_transfer.H_O2)  # Henry's constant for O2 (mmol/L/atm)

        # Setpoint
        self.DO_setpoint = float(params.reactor.DO_setpoint) # Dissolved oxygen setpoint in mmol/L

        # Gas balance: transfer is limited to what the gas flow brings in. On
        # unless gas_transfer.gas_balance is 0. gas_transfer.gas_phase selects how
        # the gas composition behaves; the assumptions are in _effective_kla.
        self.H_CO2 = float(params.gas_transfer.H_CO2)
        switch = params.gas_transfer.gas_balance
        self.gas_balance = switch is None or float(switch) != 0.0
        phase = params.gas_transfer.gas_phase
        self.gas_phase = "well_mixed" if phase is None else str(getattr(phase, "value", phase))
        if self.gas_phase not in ("well_mixed", "plug_flow"):
            raise ValueError("gas_transfer.gas_phase must be 'well_mixed' or 'plug_flow', "
                             f"got '{self.gas_phase}'")

    def _effective_kla(self, kla: float, Fg: float, H: float) -> float:
        """Return the overall transfer coefficient (1/h) from gas inlet to liquid.

        The result ``kla_eff`` is used with the inlet gas composition:
        ``rate = kla_eff * (H * P * y_in - C)``. Without a gas balance it is the
        liquid-side ``kla``. With one, ``s = Fg / (Vm * H * P)`` (1/h) is the
        capacity of the gas flow, and ``kla_eff`` never exceeds it.

        Assumptions shared by both gas phase models:

        * The liquid is well mixed: ``C`` is the same at every height.
        * ``kla`` and the pressure (``P_avg``, at mid-height) do not vary with
          height. Bubble expansion, coalescence and break-up are not modelled.
        * The molar gas flow is the same at inlet and outlet (O2 taken up is
          replaced by about as much CO2), so O2 and CO2 are balanced separately.
        * The gas is quasi-steady: its holdup is not a state, because bubbles
          are replaced much faster than the liquid concentrations change.
        * ``Fg`` is a volume flow at 0 degC and 1 atm (``Vm`` = 22.414 L/mol).

        ``well_mixed``: the gas has the outlet composition everywhere, so liquid
        side and gas supply act in series, ``1/kla_eff = 1/kla + 1/s``.

        ``plug_flow``: bubbles rise without back-mixing and their mole fraction
        ``y`` changes with the relative height ``z`` (0 at the sparger, 1 at the
        surface)::

            s * H * P * dy/dz = -kla * (H * P * y - C)

        With the assumptions above, the driving force ``H * P * y - C`` decays
        as ``exp(-kla * z / s)``. Integrating the transfer over the height gives
        ``kla_eff = s * (1 - exp(-kla / s))``.

        Real vessels lie between the two. Both reduce to ``kla`` when ``s`` is
        much larger than ``kla`` and to ``s`` when it is much smaller.
        """
        if not self.gas_balance:
            return kla
        supply = Fg * 1000 / (MOLAR_GAS_VOLUME * H * self.P_avg)
        if kla <= 0 or supply <= 0:
            return 0.0
        if self.gas_phase == "plug_flow":
            return float(-supply * np.expm1(-kla / supply))
        return kla * supply / (kla + supply)

    def co2_transfer_coefficient(self, ratio_to_o2: float) -> float:
        """Return the CO2 transfer coefficient (1/h) at the current operating point."""
        return self._effective_kla(self.klO2a_current * ratio_to_o2, self.Fg_current, self.H_CO2)

    def _update_P_avg(self):
        """Update average liquid pressure from the current culture volume.

        The pressure is evaluated halfway down the liquid column and stored as
        ``P_avg`` in atm for Henry-law saturation calculations.

        Returns
        -------
        None
            Updates ``P_avg`` in place.
        """
        H_L_current = self.V_current / 1000 / self.tank_crossarea  # Current height of liquid column (m)
        self.P_avg = self.density * 9.81 * (H_L_current / 2) / 101325 + self.P_operating  # Pa (kg/m³ * m/s² * m) to atm

    @abstractmethod
    def control_DO(self, V: float, D: float, C_O2_in: float, C_O2: float, q_O2: float, Xv: float):  
        """Update the operating point needed to supply dissolved oxygen.

        Parameters
        ----------
        V : float
            Current culture volume (L).
        D : float
            Total inlet or dilution rate represented in the oxygen balance
            (1/h), including chemical-addition flow where applicable.
        C_O2_in : float
            Effective dissolved-oxygen concentration of incoming liquid
            (mmol/L).
        C_O2 : float
            Current dissolved-oxygen concentration (mmol/L).
        q_O2 : float
            Cell-specific oxygen uptake rate (mmol/cell/h).
        Xv : float
            Viable-cell concentration (cells/L).

        Returns
        -------
        None
            Implementations update their current OTR, ``kLa``, and gas
            operating-point attributes in place.
        """
        pass


class OrderedCascadeControllerModel(GasControllerModel):
    """Algebraic DO controller that uses its actuators one after another.

    The controller evaluates the OTR required by the oxygen balance at the DO
    setpoint. All actuators start at their minimum. In the given order, each is
    raised until the demand is met or it reaches its maximum. If demand exceeds
    the attainable OTR, the dissolved oxygen is allowed to fall below setpoint.
    With an empty order nothing is controlled and the OTR follows from the
    actual dissolved oxygen.
    """

    def __init__(self, params: SimulationParameters, transfer, order: tuple):
        super().__init__(params)
        self.transfer = transfer
        self.order = tuple(order)
        reactor = params.reactor
        self.N_min = float(reactor.N_min)
        self.N_max = float(reactor.N_max)
        self.Fg_min = float(reactor.Fg_min)
        self.Fg_max = float(reactor.Fg_max)
        self.y_O2_min = float(reactor.y_O2_min)
        self.y_O2_max = float(reactor.y_O2_max)
        self.angle_min = float(reactor.angle_min) if reactor.angle_min is not None else 0.0
        self.angle_max = float(reactor.angle_max) if reactor.angle_max is not None else 0.0

        self.N_current = self.N_min
        self.Fg_current = self.Fg_min
        self.y_O2_current = self.y_O2_min
        self.angle_current = self.angle_min

    def _finish_setup(self) -> None:
        """Set the initial transfer coefficient, saturation and logged values."""
        self.klO2a_current = self.transfer.kla(self._minimum_settings(), self.V_current)
        self._update_saturation_concentrations()
        self._update_hydrodynamics()

    def _minimum_settings(self) -> dict:
        return {"N": self.N_min, "Fg": self.Fg_min, "angle": self.angle_min}

    def _maximum(self, name: str) -> float:
        return {"N": self.N_max, "Fg": self.Fg_max, "angle": self.angle_max}[name]

    def _minimum(self, name: str) -> float:
        return {"N": self.N_min, "Fg": self.Fg_min, "angle": self.angle_min}[name]

    def _update_hydrodynamics(self) -> None:
        """Power input and gas velocity are only defined for stirred tanks."""
        self.P_over_V_current = 0.0
        self.v_s_current = 0.0

    def _on_volume_change(self) -> None:
        self._update_P_avg()

    def _update_saturation_concentrations(self):
        """Update oxygen saturation concentrations (mmol/L) from Henry's law."""
        self.C_O2_sat_min = self.H_O2 * self.P_avg * self.y_O2_min
        self.C_O2_sat_max = self.H_O2 * self.P_avg * self.y_O2_max
        self.C_O2_sat_current = self.H_O2 * self.P_avg * self.y_O2_current

    def _overall(self, settings: dict) -> float:
        return self._effective_kla(self.transfer.kla(settings, self.V_current),
                                   settings["Fg"], self.H_O2)

    def _driving_force(self, y_O2: float, C_O2: float) -> float:
        """Return saturation minus dissolved oxygen, never negative."""
        C_sat = self.H_O2 * self.P_avg * y_O2
        return C_sat - min(C_O2, C_sat)

    def _solve_actuator(self, name: str, settings: dict, target: float) -> float:
        """Return the actuator value giving an overall coefficient ``target``."""
        upper = self._maximum(name)
        if self.gas_balance and name == "Fg":
            # The gas flow changes both resistances, so there is no closed form.
            lower = self._minimum(name)
            def residual(value):
                return self._overall({**settings, name: value}) - target
            if residual(lower) >= 0:
                return lower
            if residual(upper) <= 0:
                return upper
            return brentq(residual, lower, upper, xtol=1e-12, rtol=1e-12)
        if self.gas_balance:
            supply = settings["Fg"] * 1000 / (MOLAR_GAS_VOLUME * self.H_O2 * self.P_avg)
            if self.gas_phase == "plug_flow":
                # Inverse of s * (1 - exp(-kla / s)), kept finite at target = s.
                target = -supply * np.log1p(-min(target / supply, 1.0 - 1e-15))
            else:
                target = target * supply / (supply - target)
        return self.transfer.solve(name, settings, self.V_current, target, upper)

    def control_DO(self, V: float, D: float, C_O2_in: float, C_O2: float, q_O2: float, Xv: float):
        """Update the oxygen cascade for the current process state.

        See :meth:`GasControllerModel.control_DO` for the arguments. The
        required transfer rate is ``D * (DO_setpoint - C_O2_in) + Xv * q_O2``.
        """
        if V != self.V_current:
            self.V_current = V
            self._on_volume_change()

        OTR_required = D * (-C_O2_in + self.DO_setpoint) + Xv * q_O2
        settings = self._minimum_settings()
        y_O2 = self.y_O2_min

        if not self.order:
            self._apply(settings, y_O2)
            self.OTR_current = self._overall(settings) * (self.H_O2 * self.P_avg * y_O2 - C_O2)
        elif np.isnan(OTR_required) or np.isinf(OTR_required):
            pass  # keep previous values, e.g. zero cell density and zero q_O2
        elif OTR_required <= self._overall(settings) * self._driving_force(y_O2, C_O2):
            self._apply(settings, y_O2)
            self.OTR_current = OTR_required
        else:
            for name in self.order:
                if name == "y_O2":
                    if OTR_required <= self._overall(settings) * self._driving_force(self.y_O2_max, C_O2):
                        C_sat = (OTR_required / self._overall(settings)
                                 + min(C_O2, self.H_O2 * self.P_avg * self.y_O2_max))
                        y_O2 = np.clip(C_sat / (self.H_O2 * self.P_avg),
                                       self.y_O2_min, self.y_O2_max)
                        self.OTR_current = OTR_required
                        break
                    y_O2 = self.y_O2_max
                else:
                    raised = {**settings, name: self._maximum(name)}
                    driving = self._driving_force(y_O2, C_O2)
                    if OTR_required <= self._overall(raised) * driving:
                        settings[name] = self._solve_actuator(name, settings, OTR_required / driving)
                        self.OTR_current = OTR_required
                        break
                    settings = raised
            else:
                # Demand exceeds the maximum capability. Let DO drop.
                self.OTR_current = self._overall(settings) * self._driving_force(y_O2, C_O2)
            self._apply(settings, y_O2)

        self._update_saturation_concentrations()
        self._update_hydrodynamics()
        self.klO2a_current = self.transfer.kla(
            {"N": self.N_current, "Fg": self.Fg_current, "angle": self.angle_current}, self.V_current)

    def _apply(self, settings: dict, y_O2: float) -> None:
        self.N_current = settings["N"]
        self.Fg_current = settings["Fg"]
        self.angle_current = settings["angle"]
        self.y_O2_current = y_O2


class STRCascadeControllerModel(OrderedCascadeControllerModel):
    """DO cascade for a stirred-tank reactor with a van 't Riet ``kLa``.

    Parameters
    ----------
    params : SimulationParameters
        Simulation configuration containing STR geometry, gas-control limits,
        operating pressure, medium density, Henry constants, and the DO
        setpoint. ``gas_transfer.kla_coefficient``, ``kla_power_exponent`` and
        ``kla_velocity_exponent`` replace the default correlation constants.
    order : tuple of str, optional
        Actuator order; defaults to stirring, gas flow, oxygen fraction.
    """

    def __init__(self, params: SimulationParameters, order: tuple = ("N", "Fg", "y_O2")):
        gas = params.gas_transfer
        constants = {
            key: float(value) for key, value in (
                ("coefficient", gas.kla_coefficient),
                ("power_exponent", gas.kla_power_exponent),
                ("velocity_exponent", gas.kla_velocity_exponent),
            ) if value is not None
        }
        area = np.pi * (float(params.reactor.D_reactor) / 2)**2
        transfer = StirredTankTransfer(
            float(params.reactor.power_number), float(params.shared_medium_properties.density),
            float(params.reactor.d_impeller), area, **constants)
        super().__init__(params, transfer, order)
        self.P_ex_N = transfer.P_ex_N
        self._calculate_klO2a_boundaries()
        self._finish_setup()

    def _calculate_klO2a_from_correlation(self, N: float, Fg: float) -> float:
        """Return liquid-side oxygen ``kLa`` (1/h) at the current volume."""
        return self.transfer.kla({"N": N, "Fg": Fg}, self.V_current)

    def _calculate_klO2a_boundaries(self):
        """Update the liquid-side ``kLa`` at the N and Fg limits."""
        self.klO2a_at_min_N_min_Fg = self._calculate_klO2a_from_correlation(self.N_min, self.Fg_min)
        self.klO2a_at_max_N_min_Fg = self._calculate_klO2a_from_correlation(self.N_max, self.Fg_min)
        self.klO2a_at_min_N_max_Fg = self._calculate_klO2a_from_correlation(self.N_min, self.Fg_max)
        self.klO2a_at_max_N_max_Fg = self._calculate_klO2a_from_correlation(self.N_max, self.Fg_max)

    def _on_volume_change(self) -> None:
        super()._on_volume_change()
        self._calculate_klO2a_boundaries()

    def _update_hydrodynamics(self) -> None:
        self.P_over_V_current = self.transfer.power_per_volume(self.N_current, self.V_current)
        self.v_s_current = self.transfer.superficial_gas_velocity(self.Fg_current, self.V_current)


def _require(section, names: tuple, reactor_type: str) -> None:
    missing = [name for name in names if getattr(section, name) is None]
    if missing:
        raise ValueError(f"Reactor type '{reactor_type}' needs: {', '.join(missing)}. "
                         "Load the matching file from parameter_sets/reactors.")


class RockingBagControllerModel(OrderedCascadeControllerModel):
    """Rocking bag: rocking rate (``N``), angle and inlet oxygen fraction.

    Gas flows through the headspace at ``Fg_min`` and is not a cascade
    actuator. A warning is raised if the culture volume can leave the range the
    correlation was fitted on.
    """

    def __init__(self, params: SimulationParameters, order: tuple):
        gas = params.gas_transfer
        _require(gas, ("kla_coefficient", "kla_rate_exponent", "kla_angle_exponent",
                       "kla_volume_exponent"), ReactorType.ROCKING_BAG)
        _require(params.reactor, ("angle_min", "angle_max"), ReactorType.ROCKING_BAG)
        transfer = RockingBagTransfer(
            float(gas.kla_coefficient), float(gas.kla_rate_exponent),
            float(gas.kla_angle_exponent), float(gas.kla_volume_exponent))
        super().__init__(params, transfer, order)
        low, high = params.reactor.kla_volume_min, params.reactor.kla_volume_max
        if low is not None and high is not None:
            volumes = (float(params.reactor.V_batch_init), float(params.reactor.V_max))
            if min(volumes) < float(low) - 1e-9 or max(volumes) > float(high) + 1e-9:
                warnings.warn(
                    f"Culture volume {min(volumes):g} to {max(volumes):g} L is outside the "
                    f"range of the rocking-bag kLa fit ({float(low):g} to {float(high):g} L).")
        self._finish_setup()


class ShakeFlaskControllerModel(OrderedCascadeControllerModel):
    """Shake flask with a permeable closure. Nothing is controlled.

    ``N_max`` is the shaking frequency (rpm). The closure is represented by the
    gas flow that would carry the same amount of gas, computed from its
    transfer coefficient ``reactor.closure_transfer_coefficient`` (mol/s per
    mole-fraction difference). The headspace is treated as quasi-steady.
    """

    def __init__(self, params: SimulationParameters):
        reactor = params.reactor
        _require(reactor, ("shaking_diameter", "closure_transfer_coefficient",
                           "medium_osmolality"), ReactorType.SHAKE_FLASK)
        transfer = ShakeFlaskTransfer(
            float(reactor.shaking_diameter), float(reactor.D_reactor) * 1000,
            float(reactor.medium_osmolality), float(params.gas_transfer.H_O2))
        super().__init__(params, transfer, ())
        self.gas_balance = True  # the closure always limits the exchange
        self.closure_coefficient = float(reactor.closure_transfer_coefficient)
        self.N_min = self.N_max
        self.N_current = self.N_max
        self._set_closure_flow()
        self._finish_setup()

    def _set_closure_flow(self) -> None:
        """Express the closure as a gas flow per culture volume (L/L/h)."""
        flow = self.closure_coefficient * 3600 * MOLAR_GAS_VOLUME / self.V_current
        self.Fg_min = self.Fg_max = self.Fg_current = flow

    def _on_volume_change(self) -> None:
        super()._on_volume_change()
        self._set_closure_flow()


class BubbleColumnControllerModel(OrderedCascadeControllerModel):
    """Bubble column: gas flow and inlet oxygen fraction.

    ``kLa`` comes from a bubble size model, see
    :class:`~animakinetica.models.mass_transfer.BubbleColumnTransfer`. There is
    no stirrer, so ``N_current`` and ``P_over_V_current`` stay zero.
    """

    reactor_name = ReactorType.BUBBLE_COLUMN

    def __init__(self, params: SimulationParameters, order: tuple):
        _require(params.gas_transfer, ("k_L_O2", "bubble_rise_velocity"), self.reactor_name)
        _require(params.reactor, ("bubble_diameter",), self.reactor_name)
        super().__init__(params, self._build_transfer(params), order)
        self.N_min = self.N_max = self.N_current = 0.0
        # The fullest vessel has the highest gas velocity at a given L/L/h.
        velocity = self._sparged_velocity(self.Fg_max, float(params.reactor.V_max))
        if velocity > 0.04:
            warnings.warn(
                f"Gas velocity reaches {velocity:.3f} m/s, above the bubbly flow regime "
                "(about 0.04 m/s) that the kLa model assumes.")
        self._finish_setup()

    def _transfer_arguments(self, params: SimulationParameters) -> tuple:
        area = np.pi * (float(params.reactor.D_reactor) / 2)**2
        return (float(params.gas_transfer.k_L_O2), float(params.reactor.bubble_diameter),
                float(params.gas_transfer.bubble_rise_velocity), area)

    def _build_transfer(self, params: SimulationParameters):
        return BubbleColumnTransfer(*self._transfer_arguments(params))

    def _sparged_velocity(self, Fg: float, V: float) -> float:
        return self.transfer.superficial_gas_velocity(Fg, V)

    def _update_hydrodynamics(self) -> None:
        self.P_over_V_current = 0.0
        self.v_s_current = self.transfer.superficial_gas_velocity(self.Fg_current, self.V_current)


class AirliftControllerModel(BubbleColumnControllerModel):
    """Airlift: as a bubble column, with liquid circulation.

    See :class:`~animakinetica.models.mass_transfer.AirliftTransfer`.
    ``v_s_current`` is the gas velocity over the whole cross-section.
    """

    reactor_name = ReactorType.AIRLIFT

    def _build_transfer(self, params: SimulationParameters):
        _require(params.reactor, ("riser_area_fraction", "loop_loss_coefficient"), self.reactor_name)
        fraction = float(params.reactor.riser_area_fraction)
        if not 0.0 < fraction < 1.0:
            raise ValueError(f"reactor.riser_area_fraction must be between 0 and 1, got {fraction}")
        return AirliftTransfer(*self._transfer_arguments(params), fraction,
                               float(params.reactor.loop_loss_coefficient))

    def _sparged_velocity(self, Fg: float, V: float) -> float:
        return self.transfer.riser_gas_velocity(Fg, V)


def allowed_gas_controllers(reactor_type: str) -> tuple:
    """Return the gas controllers that fit a reactor type."""
    return _ALLOWED_CONTROLLERS.get(reactor_type, ())


def cascade_order(controller_type: GasController) -> tuple:
    """Return the actuators a controller uses, in order.

    Names are ``"N"``, ``"Fg"``, ``"y_O2"``, and ``"angle"``. Actuators that are
    not listed stay at their minimum.
    """
    return _CASCADE_ORDERS[controller_type]


def default_gas_controller(params: SimulationParameters) -> GasController:
    """Return the gas controller used when none is chosen for this reactor."""
    return {
        ReactorType.STIRRED_TANK: GasController.CASCADE_N_FG_XO2,
        ReactorType.ROCKING_BAG: GasController.CASCADE_ROCK_ANGLE_XO2,
        ReactorType.SHAKE_FLASK: GasController.FIXED,
        ReactorType.BUBBLE_COLUMN: GasController.CASCADE_FG_XO2,
        ReactorType.AIRLIFT: GasController.CASCADE_FG_XO2,
    }[params.reactor.reactor_type]


def create_gas_controller_model(
    controller_type: GasController,
    params: SimulationParameters,
    reactor_type: str | None = None,
) -> GasControllerModel:
    """Create the gas controller for a selected strategy and reactor type.

    Parameters
    ----------
    controller_type : GasController
        Requested gas-control strategy.
    params : SimulationParameters
        Simulation configuration passed to the controller constructor.
    reactor_type : str, optional
        Defaults to ``reactor.type`` from the parameters. ``"STR"`` is accepted
        for ``"stirred_tank"``.

    Raises
    ------
    ValueError
        If the controller does not fit the reactor type.
    """
    if reactor_type is None:
        reactor_type = params.reactor.reactor_type
    elif reactor_type == "STR":
        reactor_type = ReactorType.STIRRED_TANK
    allowed = _ALLOWED_CONTROLLERS.get(reactor_type, ())
    if controller_type not in allowed:
        names = ", ".join(c.name for c in allowed) or "none (unknown reactor type)"
        raise ValueError(f"Gas controller {controller_type} does not fit reactor type "
                         f"'{reactor_type}'. Choose one of: {names}.")
    order = _CASCADE_ORDERS[controller_type]
    phase = params.gas_transfer.gas_phase
    if (reactor_type not in ReactorType.SPARGED and phase is not None
            and str(getattr(phase, "value", phase)) == "plug_flow"):
        # Bags and flasks exchange gas with a headspace, not with rising bubbles.
        raise ValueError(f"gas_transfer.gas_phase 'plug_flow' does not apply to reactor "
                         f"type '{reactor_type}'. Use 'well_mixed'.")
    if reactor_type == ReactorType.SHAKE_FLASK:
        return ShakeFlaskControllerModel(params)
    if reactor_type == ReactorType.ROCKING_BAG:
        return RockingBagControllerModel(params, order)
    if reactor_type == ReactorType.BUBBLE_COLUMN:
        return BubbleColumnControllerModel(params, order)
    if reactor_type == ReactorType.AIRLIFT:
        return AirliftControllerModel(params, order)
    return STRCascadeControllerModel(params, order)
