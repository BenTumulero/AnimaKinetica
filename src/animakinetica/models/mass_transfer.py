"""Oxygen mass-transfer models for the supported reactor types.

Each model returns the liquid-side oxygen ``kLa`` (1/h) for a set of actuator
settings and a culture volume. All of them except the airlift are power laws in
every actuator, so one expression inverts them for the cascade controller; the
airlift is inverted numerically.

Actuator names are ``"N"`` (stirring, rocking or shaking rate, rpm), ``"Fg"``
(gas flow, L/L/h) and ``"angle"`` (rocking angle, degrees).
"""
from abc import ABC, abstractmethod
import numpy as np
from scipy.optimize import brentq

__all__ = [
    "ReactorType",
    "PowerLawTransfer",
    "StirredTankTransfer",
    "RockingBagTransfer",
    "ShakeFlaskTransfer",
    "BubbleColumnTransfer",
    "AirliftTransfer",
]


class ReactorType:
    """Accepted values of ``reactor.type``."""
    STIRRED_TANK = "stirred_tank"
    SHAKE_FLASK = "shake_flask"
    ROCKING_BAG = "rocking_bag"
    BUBBLE_COLUMN = "bubble_column"
    AIRLIFT = "airlift"
    ALL = (STIRRED_TANK, SHAKE_FLASK, ROCKING_BAG, BUBBLE_COLUMN, AIRLIFT)
    #: Reactors in which gas rises through the liquid as bubbles.
    SPARGED = (STIRRED_TANK, BUBBLE_COLUMN, AIRLIFT)


class PowerLawTransfer(ABC):
    """``kLa`` correlation that is a power law in each actuator."""

    #: Exponent of ``kLa`` with respect to each actuator.
    exponents: dict = {}

    @abstractmethod
    def kla(self, settings: dict, V: float) -> float:
        """Return liquid-side oxygen ``kLa`` (1/h) at culture volume ``V`` (L)."""

    def solve(self, name: str, settings: dict, V: float, target: float, upper: float) -> float:
        """Return the value of actuator ``name`` that gives ``kLa = target``.

        The other actuators keep their values in ``settings``. ``upper`` is a
        positive reference value of the actuator, normally its maximum.
        """
        kla_upper = self.kla({**settings, name: upper}, V)
        return upper * np.power(target / kla_upper, 1.0 / self.exponents[name])


class StirredTankTransfer(PowerLawTransfer):
    """van 't Riet form ``kLa [1/s] = C (P/V)^a v_s^b``.

    The default constants (0.002, 0.7, 0.2) are those for non-coalescing media.
    For coalescing media van 't Riet gives 0.026, 0.4 and 0.5.
    """

    def __init__(self, power_number: float, density: float, d_impeller: float, cross_area: float,
                 coefficient: float = 0.002, power_exponent: float = 0.7,
                 velocity_exponent: float = 0.2):
        self.P_ex_N = density * power_number * np.power(d_impeller, 5)
        self.cross_area = cross_area
        self.coefficient = coefficient
        self.power_exponent = power_exponent
        self.velocity_exponent = velocity_exponent
        self.exponents = {"N": 3.0 * power_exponent, "Fg": velocity_exponent}

    def power_per_volume(self, N: float, V: float) -> float:
        """Return ungassed impeller power input per liquid volume (W/m3)."""
        return self.P_ex_N * np.power(N / 60, 3) / (V / 1000)

    def superficial_gas_velocity(self, Fg: float, V: float) -> float:
        """Return superficial gas velocity (m/s)."""
        return Fg / 3600 * (V / 1000) / self.cross_area

    def kla(self, settings: dict, V: float) -> float:
        P_over_V = self.power_per_volume(settings["N"], V)
        v_s = self.superficial_gas_velocity(settings["Fg"], V)
        return (self.coefficient * np.power(P_over_V, self.power_exponent)
                * np.power(v_s, self.velocity_exponent)) * 3600


class RockingBagTransfer(PowerLawTransfer):
    """``kLa [1/h] = C rate^a angle^b V^-c`` for one rocking bag.

    The constants are specific to one bag size and only hold inside the ranges
    they were fitted on.
    """

    def __init__(self, coefficient: float, rate_exponent: float, angle_exponent: float,
                 volume_exponent: float):
        self.coefficient = coefficient
        self.volume_exponent = volume_exponent
        self.exponents = {"N": rate_exponent, "angle": angle_exponent}

    def kla(self, settings: dict, V: float) -> float:
        return (self.coefficient
                * np.power(settings["N"], self.exponents["N"])
                * np.power(settings["angle"], self.exponents["angle"])
                * np.power(V, -self.volume_exponent))


class ShakeFlaskTransfer(PowerLawTransfer):
    """Meier et al. (2016) correlation for Erlenmeyer flasks.

    The correlation gives the maximum oxygen transfer capacity, which is
    proportional to the oxygen partial pressure. Dividing by the oxygen
    saturation concentration gives ``kLa``. The units of the shaking diameter
    (cm) and of the result (mol/L/h) were inferred from a secondary source that
    states them inconsistently; check them against the original paper.
    """

    def __init__(self, shaking_diameter_cm: float, flask_diameter_mm: float,
                 osmolality: float, H_O2: float):
        self.shaking_diameter_cm = shaking_diameter_cm
        self.flask_diameter_mm = flask_diameter_mm
        self.osmolality = osmolality
        self.H_O2 = H_O2
        self.exponents = {"N": 1.18 - osmolality / 10.1}

    def kla(self, settings: dict, V: float) -> float:
        # OTRmax in mmol/L/h per bar of oxygen partial pressure; V in mL.
        otr_per_bar = (3.72e-4 * np.power(self.osmolality, 0.05)
                       * np.power(settings["N"], self.exponents["N"])
                       * np.power(V * 1000, -0.74)
                       * np.power(self.shaking_diameter_cm, 0.33)
                       * np.power(self.flask_diameter_mm, 1.88))
        return otr_per_bar * 1.01325 / self.H_O2


class BubbleColumnTransfer(PowerLawTransfer):
    """Bubble column in the homogeneous (bubbly) flow regime.

    ``kLa = k_L * a`` with the interfacial area of spherical bubbles,
    ``a = 6 * holdup / d_b``, and the gas holdup ``holdup = v_g / v_rise``.
    This is used instead of the common ``kLa = 0.32 v_g^0.7`` correlation,
    which was measured in water at much higher gas velocities.

    Assumptions:

    * Bubbles of one size ``d_b`` rise at one speed ``v_rise``, without
      coalescence or break-up. This holds at low superficial gas velocity
      ``v_g`` (below about 0.04 m/s), as used for animal cells.
    * The holdup is small (a few percent), so it does not change the liquid
      volume and bubbles do not hinder each other.
    * ``k_L`` is a constant of the medium and bubble size. It depends strongly on
      surfactants such as Pluronic F68 and should be fitted to measurements.
    * ``v_g`` uses the gas flow at 0 degC and 1 atm, without correcting for the
      pressure in the column.
    """

    def __init__(self, k_L: float, bubble_diameter: float, rise_velocity: float,
                 cross_area: float):
        self.k_L = k_L
        self.bubble_diameter = bubble_diameter
        self.rise_velocity = rise_velocity
        self.cross_area = cross_area
        self.exponents = {"Fg": 1.0}

    def superficial_gas_velocity(self, Fg: float, V: float) -> float:
        """Return gas velocity over the whole cross-section (m/s)."""
        return Fg / 3600 * (V / 1000) / self.cross_area

    def holdup(self, Fg: float, V: float) -> float:
        """Return the gas volume fraction of the whole vessel."""
        return self.superficial_gas_velocity(Fg, V) / self.rise_velocity

    def kla(self, settings: dict, V: float) -> float:
        area = 6.0 * self.holdup(settings["Fg"], V) / self.bubble_diameter
        return self.k_L * area * 3600


class AirliftTransfer(BubbleColumnTransfer):
    """Airlift: gas sparged into the riser drives liquid around a loop.

    The circulating liquid carries the bubbles up faster, so they stay shorter
    than in a bubble column, and only the riser holds gas::

        v_gr  = v_g / riser_fraction
        eps_r = v_gr / (v_rise + U_L)          (riser holdup)
        U_L^2 = 2 g H eps_r / (K_B (A_r / A_d)^2)
        kLa   = k_L * 6 * riser_fraction * eps_r / d_b

    ``U_L`` is the superficial liquid velocity in the riser, from the balance of
    Chisti et al. between the density difference of riser and downcomer and the
    friction loss at the bottom of the loop. ``K_B`` is the loop loss
    coefficient; Chisti et al. give ``11.402 (A_d / A_b)^0.789``, with ``A_b``
    the free area under the baffle. ``H`` is the liquid height.

    Assumptions, in addition to those of :class:`BubbleColumnTransfer`:

    * All gas disengages at the top, so the downcomer holds no bubbles. This
      needs a large enough gas separator and overestimates the circulation
      otherwise.
    * Friction at the top of the loop and along the walls is neglected.
    * The liquid as a whole is well mixed, including riser and downcomer: the
      circulation time is much shorter than the time for concentrations to
      change. Oxygen depletion in a long downcomer is not modelled.
    * The liquid velocity carries bubbles up at ``U_L``, neglecting the factor
      ``1 / (1 - eps_r)`` between superficial and actual velocity.
    """

    def __init__(self, k_L: float, bubble_diameter: float, rise_velocity: float,
                 cross_area: float, riser_fraction: float, loss_coefficient: float):
        super().__init__(k_L, bubble_diameter, rise_velocity, cross_area)
        self.riser_fraction = riser_fraction
        self.loss_coefficient = loss_coefficient

    def riser_gas_velocity(self, Fg: float, V: float) -> float:
        """Return the superficial gas velocity in the riser (m/s)."""
        return self.superficial_gas_velocity(Fg, V) / self.riser_fraction

    def circulation_velocity(self, Fg: float, V: float) -> float:
        """Return the superficial liquid velocity in the riser (m/s)."""
        v_gr = self.riser_gas_velocity(Fg, V)
        if v_gr <= 0:
            return 0.0
        height = V / 1000 / self.cross_area
        ratio = self.riser_fraction / (1.0 - self.riser_fraction)  # A_r / A_d
        drive = 2.0 * 9.81 * height * v_gr / (self.loss_coefficient * ratio**2)
        # U^2 (v_rise + U) = drive has one positive root, below sqrt(drive / v_rise).
        return brentq(lambda U: U**2 * (self.rise_velocity + U) - drive,
                      0.0, np.sqrt(drive / self.rise_velocity), xtol=1e-12, rtol=1e-12)

    def holdup(self, Fg: float, V: float) -> float:
        """Return the gas volume fraction of the whole vessel."""
        riser = self.riser_gas_velocity(Fg, V) / (self.rise_velocity + self.circulation_velocity(Fg, V))
        return self.riser_fraction * riser

    def solve(self, name: str, settings: dict, V: float, target: float, upper: float) -> float:
        def residual(value):
            return self.kla({**settings, name: value}, V) - target
        if residual(upper) <= 0:
            return upper
        return brentq(residual, 0.0, upper, xtol=1e-12, rtol=1e-12)
