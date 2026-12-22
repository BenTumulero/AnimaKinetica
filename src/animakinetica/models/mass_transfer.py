"""Oxygen mass-transfer models for the supported reactor types.

Each model returns the liquid-side oxygen ``kLa`` (1/h) for a set of actuator
settings and a culture volume. All of them are power laws in every actuator, so
one expression inverts any of them for the cascade controller.

Actuator names are ``"N"`` (stirring, rocking or shaking rate, rpm), ``"Fg"``
(gas flow, L/L/h) and ``"angle"`` (rocking angle, degrees).
"""
from abc import ABC, abstractmethod
import numpy as np

__all__ = [
    "ReactorType",
    "PowerLawTransfer",
    "StirredTankTransfer",
    "RockingBagTransfer",
    "ShakeFlaskTransfer",
]


class ReactorType:
    """Accepted values of ``reactor.type``."""
    STIRRED_TANK = "stirred_tank"
    SHAKE_FLASK = "shake_flask"
    ROCKING_BAG = "rocking_bag"
    ALL = (STIRRED_TANK, SHAKE_FLASK, ROCKING_BAG)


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
