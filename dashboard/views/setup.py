"""Setup tab: the parameters that apply to the chosen process, and what changed."""

from __future__ import annotations

import math
from typing import Callable, NamedTuple, Optional

import streamlit as st

from animakinetica import (
    FeedStrategy,
    GasController,
    OperatingMode,
    PerfusionStrategy,
    SimulationParameters,
)
from animakinetica.models.gas_controllers import cascade_order

from views import balance, composition_tab, curves
from views._ui import number_slider, section
from views.help import CHOICES, HELP

STIRRED, FLASK, BAG, COLUMN, AIRLIFT = (
    "stirred_tank", "shake_flask", "rocking_bag", "bubble_column", "airlift")


class Field(NamedTuple):
    """One input. ``low`` and ``high`` keep the form away from values the model
    cannot handle; they are not validated ranges for any cell line or reactor.
    """

    path: str
    label: str
    low: float
    high: float
    slider: bool = True
    reactors: tuple = (STIRRED, FLASK, BAG, COLUMN, AIRLIFT)
    linked: tuple = ()  # further paths that always take the same value


SPARGED_VESSELS = (STIRRED, COLUMN, AIRLIFT)

GROWTH_FIELDS = [
    Field("cell_properties.td", "Maximum doubling time", 8, 120),
    Field("initial_conditions.X_inoc", "Inoculum concentration", 1e7, 1e10, False),
    Field("kinetics.t_lag", "Lag phase duration", 0, 72),
    Field("kinetics.K_Glc", "Glucose Monod constant", 0.01, 5),
    Field("kinetics.K_Gln", "Glutamine Monod constant", 0.01, 2),
    Field("kinetics.K_O2", "Oxygen Monod constant", 1e-7, 0.05, False),
]
INHIBITION_FIELDS = [
    Field("kinetics.IC50_Lac", "Lactate IC50", 5, 200),
    Field("kinetics.IC100_Lac", "Lactate IC100", 5, 400),
    Field("kinetics.phi_power_decay_Lac", "Lactate power-decay exponent", 0.05, 3),
    Field("kinetics.IC50_Amm", "Ammonia IC50", 0.5, 30),
    Field("kinetics.IC100_Amm", "Ammonia IC100", 0.5, 60),
    Field("kinetics.phi_power_decay_Amm", "Ammonia power-decay exponent", 0.05, 3),
    Field("kinetics.IC50_Osm", "Osmolality IC50", 300, 800),
    Field("kinetics.IC100_Osm", "Osmolality IC100", 300, 1000),
    Field("kinetics.phi_power_decay_Osm", "Osmolality power-decay exponent", 0.05, 3),
    Field("kinetics.Osm_baseline_inhibition", "Reference osmolality", 200, 400),
    Field("kinetics.IC50_O2", "Oxygen IC50", 0.02, 1),
    Field("kinetics.n_O2", "Oxygen inhibition exponent", 0.1, 5),
    Field("kinetics.C_O2_inh_min", "Oxygen inhibition threshold", 0.0, 0.05, False),
    Field("kinetics.IC100_CO2", "CO2 IC100", 1, 30),
    Field("kinetics.n_CO2", "CO2 inhibition exponent", 0.1, 5),
]
_INHIBITION_INPUTS = {field.path: field for field in INHIBITION_FIELDS}

# Inhibition model -> (name shown, growth factor in LaTeX, the constants it uses).
# The equations are those in models.kinetics.KineticModel.inhibition_factor;
# @C, @IC50, @IC100 and @PHI stand for the inhibitor's symbols.
INHIBITION_MODELS = {
    "none": ("No inhibition", "1", ()),
    "linear": ("Linear", r"1 - \frac{@C}{@IC100}", ("IC100",)),
    "exponential": ("Exponential", r"\exp\left(-\frac{@C}{@IC50}\right)", ("IC50",)),
    "hyperbolic": ("Hyperbolic", r"\frac{1}{1 + @C / @IC50}", ("IC50",)),
    "power_decay": ("Power decay", r"\max\left(1 - \frac{@C}{@IC100},\ 0\right)^{@PHI}",
                    ("IC100", "phi_power_decay")),
}

# Parameter-name suffix -> (name shown, what C is, model without a selector).
INHIBITORS = {
    "Lac": ("Lactate", r"$C_{Lac}$ is the lactate concentration.", "power_decay"),
    "Amm": ("Ammonia", r"$C_{Amm}$ is the ammonia concentration.", "power_decay"),
    "Osm": ("Osmolality",
            r"$\Delta\Pi = |\Pi - \Pi_{ref}|$ is the distance of the osmolality $\Pi$ "
            r"from the reference $\Pi_{ref}$, in either direction.",
            "linear"),
}


def _inhibition_equation(suffix: str, model: str) -> str:
    """LaTeX for one inhibitor's growth factor under the chosen model."""
    if suffix == "Osm":
        # The model measures the concentration and both ICs from the reference.
        symbols = {"@C": r"\Delta\Pi", "@IC50": r"(IC_{50,Osm} - \Pi_{ref})",
                   "@IC100": r"(IC_{100,Osm} - \Pi_{ref})"}
    else:
        symbols = {"@C": f"C_{{{suffix}}}", "@IC50": f"IC_{{50,{suffix}}}",
                   "@IC100": f"IC_{{100,{suffix}}}"}
    symbols["@PHI"] = rf"\varphi_{{{suffix}}}"
    equation = INHIBITION_MODELS[model][1]
    for token, symbol in symbols.items():
        equation = equation.replace(token, symbol)
    return rf"g_{{{suffix}}} = {equation}"


# Factor symbols in the order the growth equation lists them.
SYMBOL = {"Lac": "g_{Lac}", "Amm": "g_{Amm}", "Osm": "g_{Osm}",
          "O2": "g_{O_2}", "CO2": "g_{CO_2}"}

# Monod constant -> LaTeX for that nutrient's factor.
NUTRIENT_EQUATIONS = {
    "kinetics.K_Glc": r"f_{Glc} = \frac{C_{Glc}}{K_{Glc} + C_{Glc}}",
    "kinetics.K_Gln": r"f_{Gln} = \frac{C_{Gln}}{K_{Gln} + C_{Gln}}",
    "kinetics.K_O2": r"f_{O_2} = \frac{C_{O_2}}{K_{O_2} + C_{O_2}}",
}


def _growth_equation(models: dict) -> str:
    """The growth rate as a product of the factors that are switched on."""
    active = [symbol for suffix, symbol in SYMBOL.items()
              if models.get(f"inhibition_model_{suffix}") != "none"]
    inhibition = r" \cdot ".join(active) if active else "1"
    return (r"\begin{aligned}"
            r"\mu &= \max\left(\mu_{max} \cdot NF \cdot IF - \lambda(t),\ 0\right),"
            r"\qquad \mu_{max} = \frac{\ln 2}{t_d} \\"
            r"NF &= f_{Glc} \cdot f_{Gln} \cdot f_{AA} \cdot f_{O_2} \\"
            rf"IF &= {inhibition}"
            r"\end{aligned}")


# The lag deduction of models.kinetics.KineticModel.calculate_lag.
LAG_EQUATION = (r"\lambda(t) = \left(1 - \frac{t}{t_{lag}}\right) "
                r"\frac{q_0}{q_0 + e^{-\mu_{max} t}}\, \mu_{max}, \qquad "
                r"q_0 = \frac{1}{e^{\mu_{max} t_{lag}} - 1}")

# Oxygen and CO2 have one model each, which can be switched off:
# suffix -> (name shown, model name, growth factor in LaTeX, inputs).
ON_OFF_INHIBITION = {
    "O2": ("Oxygen", "hill",
           r"g_{O_2} = \frac{IC_{50,O_2}^{\,n}}{IC_{50,O_2}^{\,n} + "
           r"\max(C_{O_2} - C_{thr},\ 0)^{n}}",
           ("kinetics.IC50_O2", "kinetics.n_O2", "kinetics.C_O2_inh_min")),
    "CO2": ("Carbon dioxide", "power",
            r"g_{CO_2} = \max\left(1 - \left(\frac{C_{CO_2}}{IC_{100,CO_2}}\right)^{n},"
            r"\ 0\right)",
            ("kinetics.IC100_CO2", "kinetics.n_CO2")),
}
ON_OFF_NAMES = {"hill": "Hill", "power": "Power law", "none": "No inhibition"}
BODY_FIELDS = [
    Field("cell_properties.cell_diameter", "Cell diameter", 5, 40),
    Field("cell_properties.cell_density", "Cell density", 1.0, 1.2),
    Field("cell_properties.wet_cell_mass", "Wet cell mass", 1e-10, 1e-8, False),
    Field("cell_properties.dry_mass_fraction", "Dry mass fraction", 0.05, 0.6),
    Field("cell_properties.protein_fraction", "Protein fraction of dry mass", 0.0, 1.0),
    Field("cell_properties.lipid_fraction", "Lipid fraction of dry mass", 0.0, 1.0),
    Field("cell_properties.carbohydrate_fraction", "Carbohydrate fraction of dry mass", 0.0, 1.0),
    Field("cell_properties.nucleic_acid_fraction", "Nucleic acid fraction of dry mass", 0.0, 1.0),
    Field("cell_properties.Xv_min", "Lowest viable cell concentration", 1e7, 1e10, False),
    Field("cell_properties.X_viscosity_limit", "Highest cell concentration (viscosity)",
          1e10, 1e12, False),
    Field("cell_properties.max_cell_volume_fraction", "Highest cell volume fraction",
          0.05, 0.7),
]
VESSEL_FIELDS = [
    Field("reactor.V_reactor", "Reactor volume", 0.05, 100000, False),
    Field("reactor.D_reactor", "Vessel diameter", 0.03, 10, False),
    Field("reactor.d_impeller", "Impeller diameter", 0.01, 5, False, (STIRRED,)),
    Field("reactor.power_number", "Impeller power number", 0.1, 12, True, (STIRRED,)),
    Field("reactor.max_fill_fraction", "Maximum fill fraction", 0.05, 0.9),
    Field("reactor.batch_init_fraction", "Initial volume as fraction of maximum", 0.05, 1.0),
    Field("reactor.shaking_diameter", "Shaking diameter", 1, 10, True, (FLASK,)),
    Field("reactor.riser_area_fraction", "Riser area fraction", 0.1, 0.9, True, (AIRLIFT,)),
    Field("reactor.loop_loss_coefficient", "Loop loss coefficient", 1, 50, True, (AIRLIFT,)),
]
TRANSFER_FIELDS = [
    Field("reactor.P_operating", "Headspace pressure", 0.8, 3.0),
    Field("reactor.closure_transfer_coefficient", "Closure transfer coefficient",
          1e-7, 1e-3, False, (FLASK,)),
    Field("reactor.medium_osmolality", "Medium osmolality (for kLa)", 0.1, 1.0, True, (FLASK,)),
    Field("reactor.bubble_diameter", "Bubble diameter", 0.0005, 0.01, True, (COLUMN, AIRLIFT)),
    Field("gas_transfer.k_L_O2", "Liquid film coefficient k_L", 2e-5, 1e-3, False,
          (COLUMN, AIRLIFT)),
    Field("gas_transfer.bubble_rise_velocity", "Bubble rise velocity", 0.05, 0.5, True,
          (COLUMN, AIRLIFT)),
]
GAS_FIELDS = [
    Field("reactor.N_min", "Minimum stirrer speed", 0, 300, True, (STIRRED,)),
    Field("reactor.N_max", "Maximum stirrer speed", 5, 500, True, (STIRRED,)),
    Field("reactor.N_min", "Minimum rocking rate", 0, 45, True, (BAG,)),
    Field("reactor.N_max", "Maximum rocking rate", 2, 45, True, (BAG,)),
    Field("reactor.N_max", "Shaking frequency", 50, 400, True, (FLASK,), ("reactor.N_min",)),
    Field("reactor.angle_min", "Minimum rocking angle", 1, 15, True, (BAG,)),
    Field("reactor.angle_max", "Maximum rocking angle", 1, 15, True, (BAG,)),
    Field("reactor.Fg_min", "Minimum gas flow", 0.0, 10, True, SPARGED_VESSELS),
    Field("reactor.Fg_max", "Maximum gas flow", 0.01, 10, True, SPARGED_VESSELS),
    Field("reactor.Fg_min", "Headspace gas flow", 0.01, 10, True, (BAG,)),
    Field("reactor.y_O2_min", "Minimum inlet O2 fraction", 0.05, 1, True,
          (STIRRED, BAG, COLUMN, AIRLIFT)),
    Field("reactor.y_O2_max", "Maximum inlet O2 fraction", 0.05, 1, True,
          (STIRRED, BAG, COLUMN, AIRLIFT)),
    Field("reactor.y_CO2_min", "Minimum inlet CO2 fraction", 0.0, 0.3, True,
          (STIRRED, BAG, COLUMN, AIRLIFT)),
    Field("reactor.y_CO2_max", "Maximum inlet CO2 fraction", 0.0, 0.3, True,
          (STIRRED, BAG, COLUMN, AIRLIFT)),
    Field("reactor.y_CO2_min", "Incubator CO2 fraction", 0.0, 0.15, True, (FLASK,),
          ("reactor.y_CO2_max",)),
    Field("reactor.DO_setpoint", "Dissolved oxygen setpoint", 0.001, 0.2, True,
          (STIRRED, BAG, COLUMN, AIRLIFT)),
    Field("reactor.pH_setpoint", "pH setpoint", 6.0, 8.0),
    Field("reactor.pH_tolerance", "pH tolerance", 0.01, 1.0),
    Field("acid_base_properties.D_base_max", "Maximum base addition rate", 0.0, 0.05),
    Field("acid_base_properties.D_acid_max", "Maximum acid addition rate", 0.0, 0.05),
]
MEDIUM = [
    Field("initial_conditions.C_Glc_init", "Glucose", 0.1, 100),
    Field("initial_conditions.C_Gln_init", "Glutamine", 0.1, 50),
    Field("initial_conditions.C_AA_init", "Other amino acids", 0.1, 100),
    Field("initial_conditions.C_Lac_init", "Lactate", 0.0, 50),
    Field("initial_conditions.C_Amm_init", "Ammonia", 0.0, 10),
    Field("initial_conditions.C_CT_init", "Total carbonate", 0.0, 60),
    Field("initial_conditions.osm_bg_init", "Background osmolality", 100, 400),
]
SCHEDULE_FIELDS = [
    Field("process_schedule.max_culture_age", "Maximum culture age", 2, 120),
    Field("process_schedule.yearly_uptime", "Yearly uptime", 30, 365),
]
FEED_MEDIUM = [
    Field("fed_batch.C_Glc_feed", "Glucose in feed", 0.1, 500),
    Field("fed_batch.C_Gln_feed", "Glutamine in feed", 0.1, 200),
    Field("fed_batch.C_AA_feed", "Amino acids in feed", 0.1, 500),
    Field("fed_batch.osm_bg_feed", "Feed background osmolality", 100, 400),
    Field("chemostat.C_Glc_feed", "Glucose in chemostat feed", 0.1, 500),
    Field("chemostat.C_Gln_feed", "Glutamine in chemostat feed", 0.1, 200),
    Field("chemostat.C_AA_feed", "Amino acids in chemostat feed", 0.1, 500),
    Field("chemostat.osm_bg_feed", "Chemostat feed background osmolality", 100, 400),
]
FEED_OPERATION = [
    Field("fed_batch.F_L0_specific", "Initial specific feed rate", 0.0001, 0.2),
    Field("fed_batch.r", "Exponential feed rate", 0.0, 0.1),
    Field("fed_batch.feed_slope", "Linear feed increase", 0.0, 1.0),
    Field("fed_batch.CSFR", "Cell-specific feed rate", 1e-13, 1e-10, False),
    Field("fed_batch.C_Glc_setpoint", "Glucose setpoint", 0.1, 30),
    Field("fed_batch.C_Glc_setpoint_Kp", "Setpoint controller gain", 0.0, 2.0),
    Field("fed_batch.C_Glc_setpoint_deadband", "Setpoint deadband", 0.0, 1.0),
    Field("fed_batch.C_Glc_batch_trigger", "Glucose level that starts feeding", 0.1, 30),
    Field("reactor.F_L_max_specific", "Highest feed or perfusion rate", 0.01, 0.5),
    Field("chemostat.Xv_chemostat_trig", "Cell concentration that starts the chemostat",
          1e8, 1e11, False),
    Field("chemostat.D", "Dilution rate", 0.001, 0.1),
]
PERFUSION_MEDIUM = [
    Field("perfusion.C_Glc_feed", "Glucose in perfusion medium", 0.1, 500),
    Field("perfusion.C_Gln_feed", "Glutamine in perfusion medium", 0.1, 200),
    Field("perfusion.C_AA_feed", "Amino acids in perfusion medium", 0.1, 500),
    Field("perfusion.osm_bg_feed", "Perfusion medium background osmolality", 100, 400),
]
PERFUSION_OPERATION = [
    Field("reactor.F_L_max_specific", "Highest perfusion rate", 0.01, 0.5),
    Field("perfusion.D_baseline", "Baseline perfusion rate", 0.001, 0.2),
    Field("perfusion.D_1_multiplier", "First step, times baseline", 1.0, 10),
    Field("perfusion.D_2_multiplier", "Second step, times baseline", 1.0, 10),
    Field("perfusion.k_Lac", "Lactate controller gain", 0.0, 1.0),
    Field("perfusion.k_Amm", "Ammonia controller gain", 0.0, 1.0),
    Field("perfusion.C_Glc_setpoint", "Glucose setpoint in perfusion", 0.1, 30),
    Field("perfusion.C_Glc_setpoint_Kp", "Perfusion setpoint controller gain", 0.0, 2.0),
    Field("perfusion.C_Glc_setpoint_deadband", "Perfusion setpoint deadband", 0.0, 1.0),
    Field("perfusion.C_Lac_pf_trig", "Lactate level that starts perfusion", 1, 50),
    Field("perfusion.C_Amm_pf_trig", "Ammonia level that starts perfusion", 0.5, 20),
    Field("perfusion.Xv_pf_trig", "Cell concentration that starts perfusion", 1e8, 1e11, False),
    Field("perfusion.Xv_harvest_stop", "Cell concentration that ends perfusion",
          1e9, 5e11, False),
    Field("perfusion.min_perfusion_runtime_h", "Shortest perfusion time", 0, 240),
    Field("perfusion.B", "Bleed rate", 0.0, 0.1),
    Field("perfusion.eff_separator", "Cell retention efficiency", 0.5, 1.0),
    Field("perfusion.CSPR", "Cell-specific perfusion rate", 1e-12, 1e-10, False),
]

_F, _P = FeedStrategy, PerfusionStrategy
_RATE_BASED = (_F.CONSTANT, _F.EXPONENTIAL, _F.LINEAR)
_TOXICITY_BASED = (_P.TOXICITY_BASED_STEP, _P.TOXICITY_BASED_PROPORTIONAL)
_BASELINE_BASED = (_P.CONSTANT, _P.TOXICITY_BASED_STEP, _P.TOXICITY_BASED_PROPORTIONAL)

# Values that only act with these strategies or operating modes.
FEED_STRATEGY_ONLY = {
    "fed_batch.F_L0_specific": _RATE_BASED,
    "fed_batch.r": (_F.EXPONENTIAL,),
    "fed_batch.feed_slope": (_F.LINEAR,),
    "fed_batch.CSFR": (_F.CSFR,),
    **{f"fed_batch.C_Glc_setpoint{end}": (_F.GLUCOSE_SETPOINT,)
       for end in ("", "_Kp", "_deadband")},
}
PERFUSION_STRATEGY_ONLY = {
    "perfusion.D_baseline": _BASELINE_BASED,
    "perfusion.D_1_multiplier": (_P.TOXICITY_BASED_STEP,),
    "perfusion.D_2_multiplier": (_P.TOXICITY_BASED_STEP,),
    "perfusion.k_Lac": (_P.TOXICITY_BASED_PROPORTIONAL,),
    "perfusion.k_Amm": (_P.TOXICITY_BASED_PROPORTIONAL,),
    "perfusion.CSPR": (_P.CSPR,),
    **{f"perfusion.C_Glc_setpoint{end}": (_P.GLUCOSE_SETPOINT,)
       for end in ("", "_Kp", "_deadband")},
}
_FED_PERFUSION = (OperatingMode.CONCENTRATED_FEDBATCH, OperatingMode.CONTINUOUS_PERFUSION)
MODE_ONLY = {
    "perfusion.B": (OperatingMode.CONTINUOUS_PERFUSION,),
    "perfusion.C_Lac_pf_trig": _FED_PERFUSION,
    "perfusion.C_Amm_pf_trig": _FED_PERFUSION,
    "perfusion.Xv_pf_trig": _FED_PERFUSION,
    "perfusion.Xv_harvest_stop": (OperatingMode.CONCENTRATED_FEDBATCH,),
    "perfusion.min_perfusion_runtime_h": (OperatingMode.CONCENTRATED_FEDBATCH,),
}

# Stored in cells/L and shown in 10⁹ cells/L.
CELL_CONCENTRATIONS = (
    "initial_conditions.X_inoc", "cell_properties.Xv_min",
    "cell_properties.X_viscosity_limit", "chemostat.Xv_chemostat_trig",
    "perfusion.Xv_pf_trig", "perfusion.Xv_harvest_stop")

# Path -> (stored units in one shown unit, shown unit).
SHOWN_UNITS = {**{path: (1e9, "10⁹ cells/L") for path in CELL_CONCENTRATIONS},
               "cell_properties.wet_cell_mass": (1e-12, "pg")}

# Molar masses (g/mol) for showing concentrations in g/L as well.
MOLAR_MASS = {"Glc": 180.16, "Gln": 146.15, "Lac": 89.07}


def _hint(path: str, value: float, current, reactor: str,
          mode: OperatingMode) -> Optional[str]:
    """Return a derived number to show under an input, if it has one.

    ``current`` gives the present value of another parameter.
    """
    if path in ("reactor.DO_setpoint", "kinetics.K_O2", "kinetics.IC50_O2"):
        saturation = current("shared_medium_properties.C_O2")
        return f"{100 * value / saturation:.3g} % of air saturation at 1 atm"
    if path in ("reactor.max_fill_fraction", "reactor.batch_init_fraction"):
        volume = current("reactor.max_fill_fraction") * current("reactor.V_reactor")
        if path == "reactor.batch_init_fraction":
            return f"Initial volume: {value * volume:,.4g} L"
        area = math.pi * current("reactor.D_reactor") ** 2 / 4
        text = f"Maximum culture volume: {volume:,.4g} L"
        if mode is OperatingMode.BATCH:
            text += " (a batch starts at this volume)"
        if reactor in SPARGED_VESSELS:
            text += f", liquid height {volume / 1000 / area:.3g} m"
        return text
    if path in ("kinetics.IC50_Osm", "kinetics.IC100_Osm"):
        distance = value - current("kinetics.Osm_baseline_inhibition")
        return f"{distance:,.4g} mOsm/kg from the reference osmolality"
    if path == "cell_properties.td":
        return f"Maximum growth rate: {math.log(2) / value:.3g} 1/h"
    if path == "cell_properties.dry_mass_fraction":
        dry = value * current("cell_properties.wet_cell_mass")
        return f"Dry cell mass: {dry / 1e-12:,.4g} pg"
    if path in CELL_CONCENTRATIONS:
        wet = value * current("cell_properties.wet_cell_mass")
        dry = wet * current("cell_properties.dry_mass_fraction")
        filled = value * cell_volume_L(current("cell_properties.cell_diameter"))
        return (f"{wet:.3g} g/L WCM, {dry:.3g} g/L DCM; cells fill "
                f"{100 * filled:.3g}% of the volume")
    if path == "cell_properties.cell_density":
        implied = value * cell_volume_L(current("cell_properties.cell_diameter")) * 1e15
        wet = current("cell_properties.wet_cell_mass") / 1e-12
        return (f"Size and density imply {implied:,.4g} pg per cell; the wet cell mass "
                f"used is {wet:,.4g} pg")
    if path.startswith("initial_conditions.C_") and path.split("_")[-2] in MOLAR_MASS:
        return f"{value * MOLAR_MASS[path.split('_')[-2]] / 1000:.3g} g/L"
    if path == "reactor.N_max" and reactor == STIRRED:
        return f"Tip speed: {math.pi * current('reactor.d_impeller') * value / 60:.3g} m/s"
    volume = current("reactor.max_fill_fraction") * current("reactor.V_reactor")
    if path in ("reactor.Fg_min", "reactor.Fg_max"):
        return f"{value * volume / 60:.3g} L/min at the maximum culture volume"
    start = volume * (1.0 if mode is OperatingMode.BATCH
                      else current("reactor.batch_init_fraction"))
    if path == "fed_batch.F_L0_specific":
        return f"{value * start:.3g} L/h at the initial volume"
    if path in ("perfusion.D_baseline", "chemostat.D"):
        return f"{value * 24:.3g} culture volumes per day"
    return None


def _gas_fields(reactor: str, controller: GasController) -> list:
    """Gas inputs for a controller.

    A setting the controller does not vary is one held value, not a range.
    """
    if reactor == FLASK:
        return [f for f in GAS_FIELDS if f.path != "reactor.DO_setpoint"]
    used = cascade_order(controller)
    fields = []
    for field in GAS_FIELDS:
        section, name = field.path.split(".")
        actuator, _, end = name.rpartition("_")
        headspace = reactor == BAG and actuator == "Fg"
        if actuator in ("N", "Fg", "y_O2", "angle") and (actuator not in used or headspace):
            if end == "max":
                continue
            label = field.label.replace("Minimum ", "").capitalize()
            label = label.replace(" o2 ", " O2 ")
            if not headspace:
                label += " (held)"
            field = field._replace(label=label, linked=(f"{section}.{actuator}_max",))
        elif field.path == "reactor.DO_setpoint" and not used:
            field = field._replace(label="Starting dissolved oxygen (not controlled)")
        fields.append(field)
    return fields


# The bounds the optimization form offers, as (path, lowest, highest).
MEDIUM_FIELDS = [(f.path, float(f.low), float(f.high)) for f in MEDIUM[:3]]
FEED_FIELDS = [
    (f.path, float(f.low), float(f.high)) for f in FEED_MEDIUM + FEED_OPERATION
    if f.path in ("fed_batch.C_Glc_feed", "fed_batch.C_Gln_feed", "fed_batch.F_L0_specific")]
PERFUSION_FIELDS = [
    (f.path, float(f.low), float(f.high)) for f in PERFUSION_MEDIUM + PERFUSION_OPERATION
    if f.path in ("perfusion.C_Glc_feed", "perfusion.D_baseline")]

LABELS = {f.path: f.label for group in (
    GROWTH_FIELDS, INHIBITION_FIELDS, BODY_FIELDS, VESSEL_FIELDS, TRANSFER_FIELDS,
    GAS_FIELDS, MEDIUM, SCHEDULE_FIELDS, FEED_MEDIUM, FEED_OPERATION, PERFUSION_MEDIUM,
    PERFUSION_OPERATION) for f in group}
LABELS.update(composition_tab.LABELS)
LABELS["cell_properties.viscosity_limit_source"] = "Highest concentration from"
LIMIT_SOURCES = {"supplied": "Supplied value", "diameter": "Cell diameter"}

FRACTIONS = [f"cell_properties.{name}_fraction"
             for name in ("protein", "lipid", "carbohydrate", "nucleic_acid")]

# The two shake flask inputs that decide the pH together.
BALANCE_INPUTS = ("reactor.y_CO2_min", "initial_conditions.C_CT_init")

CELL_MASS = ["cell_properties.wet_cell_mass", "cell_properties.dry_mass_fraction"]

PREFIX = "set:"
CUSTOM = "Custom"

CELLS_TAB = "Growth and Inhibition"
COMPOSITION_TAB = "Cell Composition and stoichiometry"
FEED_TAB = "Fed-batch"
REACTOR_TAB = "Reactor & operation"
GAS_TAB = "Gas and pH"


def _value(params: SimulationParameters, path: str) -> Optional[float]:
    section, name = path.split(".")
    parameter = getattr(getattr(params, section, None), name, None)
    if parameter is None or parameter.value is None:
        return None
    return float(parameter.value)


def _model_inputs(suffix: str, model: str,
                  perfusion: Optional[PerfusionStrategy]) -> list:
    """The inputs that one inhibitor needs under the chosen model.

    Lactate and ammonia also keep their IC100 when the model does not use it
    but something else does: with any inhibition model it stops the run, and
    the toxicity-based perfusion strategies scale with it. Every osmolality
    model measures from the reference osmolality.
    """
    constants = list(INHIBITION_MODELS[model][2])
    scaled = perfusion in _TOXICITY_BASED
    if (suffix in ("Lac", "Amm") and "IC100" not in constants
            and (model != "none" or scaled)):
        constants.append("IC100")
    paths = [f"kinetics.{constant}_{suffix}" for constant in constants]
    if suffix == "Osm" and model != "none":
        paths.append("kinetics.Osm_baseline_inhibition")
    return [_INHIBITION_INPUTS[path] for path in paths if path in _INHIBITION_INPUTS]


def _step(low: float, high: float) -> float:
    return 10.0 ** math.floor(math.log10((high - low) / 200))


def base_preset(kind: str, presets: list) -> str:
    """The preset the values of one kind start from, also when they are custom.

    ``kind`` is "growth" or "stoich".
    """
    return st.session_state.setdefault(f"{kind}_base", presets[0])


def _generation(name: str) -> int:
    # Part of the input keys: a new generation gives fresh inputs at preset values.
    return st.session_state.get(f"generation:{name}", 0)


def _renew(name: str) -> None:
    st.session_state[f"generation:{name}"] = _generation(name) + 1


def _choose_preset(kind: str) -> None:
    choice = st.session_state[f"{kind}_preset"]
    if choice != CUSTOM:
        st.session_state[f"{kind}_base"] = choice
        _renew(kind)


def _mark_growth() -> None:
    st.session_state.growth_preset = CUSTOM


def _mark_stoich() -> None:
    st.session_state.stoich_preset = CUSTOM


def _preset_selector(kind: str, label: str, base: str, presets: list) -> str:
    """Selector for one preset. Returns the scope of the keys of its inputs."""
    key = f"{kind}_preset"
    st.session_state.setdefault(key, base)
    st.columns(3)[0].selectbox(
        label, [*presets, CUSTOM], key=key, on_change=_choose_preset, args=(kind,),
        help=CHOICES[key])
    start = ("Custom values, starting from"
             if st.session_state[key] == CUSTOM else "Starting values come from")
    st.caption(f"{start} the {base} preset.")
    return f"{base}:{_generation(kind)}"


def cell_volume_L(diameter: float) -> float:
    """Volume of a cell of ``diameter`` µm, in L."""
    return math.pi / 6 * diameter ** 3 * 1e-15


def _input(field: Field, default: float, unit: str, scale: float, scope: str,
           on_change: Optional[Callable] = None) -> float:
    """Render one input. ``default`` and the result are in the shown unit,
    which is ``scale`` times the stored one."""
    label = field.label if unit in ("", "-") else f"{field.label} ({unit})"
    low = min(field.low / scale, default)
    high = max(field.high / scale, default)
    key = f"{PREFIX}{_generation('all')}:{scope}:{field.path}"
    if field.slider:
        return number_slider(label, low, high, default, _step(low, high),
                             format="%.4g", key=key, on_change=on_change,
                             help=HELP.get(field.path))
    step = default / 20 if default else (high - low) / 100
    return st.number_input(label, low, high, default, step, format="%.4g", key=key,
                           on_change=on_change, help=HELP.get(field.path))


def _reset() -> None:
    _renew("all")
    for kind in ("growth", "stoich"):
        st.session_state[f"{kind}_preset"] = st.session_state[f"{kind}_base"]


def open_tabs(has_feed: bool, has_perfusion: bool) -> dict:
    """Create the tabs that the process needs, by name."""
    names = [CELLS_TAB, COMPOSITION_TAB, REACTOR_TAB, GAS_TAB, "Medium"]
    if has_feed:
        names.append(FEED_TAB)
    if has_perfusion:
        names.append("Perfusion")
    return dict(zip(names, st.tabs(names)))


def render(defaults: SimulationParameters, mode: OperatingMode, bases: tuple,
           controller: GasController, feed: Optional[FeedStrategy],
           perfusion: Optional[PerfusionStrategy], presets: tuple,
           reactor_set: str, tabs: dict) -> tuple[dict, dict, list]:
    """Render the inputs that apply to the chosen process.

    ``bases`` names the growth and stoichiometry presets the values start from,
    and ``presets`` lists the choices of each. ``reactor_set`` names the reactor preset, so that another preset gives fresh
    inputs. ``tabs`` comes from :func:`open_tabs`. The list of changes is drawn
    where this is called, below those tabs. Returns the changed values by parameter path, the
    chosen inhibition models as keyword arguments for the simulation, and one
    table row per changed input.
    """
    reactor = defaults.reactor.reactor_type
    changes: dict = {}
    models: dict = {}
    rows: list = []
    hints: list = []  # filled last, because they use values from other groups
    plots: list = []  # filled last too: the curves need all the inputs
    limits: list = []  # and the highest cell concentration, under the cell size
    balances: list = []  # and so does the shake flask CO2 and carbonate balance
    wanted = balance.DEFAULT_WANTED  # equilibrium pH range, chosen beside the CO2 input

    def current(path: str) -> float:
        return changes.get(path, _value(defaults, path))

    def applies(field: Field) -> bool:
        path = field.path
        if reactor not in field.reactors or _value(defaults, path) is None:
            return False
        if path in FEED_STRATEGY_ONLY and feed not in FEED_STRATEGY_ONLY[path]:
            return False
        if (path in PERFUSION_STRATEGY_ONLY
                and perfusion not in PERFUSION_STRATEGY_ONLY[path]):
            return False
        if path in MODE_ONLY and mode not in MODE_ONLY[path]:
            return False
        # A batch always starts full.
        return not (mode is OperatingMode.BATCH and path == "reactor.batch_init_fraction")

    def group(title: Optional[str], fields: list, scope: str,
              on_change: Optional[Callable] = None, width: int = 2) -> None:
        shown = [f for f in fields if applies(f)]
        if not shown:
            return
        if title:
            section(title)
        columns = st.columns(width) if width > 1 else [st.container()]
        for index, field in enumerate(shown):
            default = _value(defaults, field.path)
            scale, unit = SHOWN_UNITS.get(
                field.path, (1.0, defaults[field.path].unit or ""))
            default /= scale
            with columns[index % width]:
                value = _input(field, default, unit, scale, scope, on_change)
                if not math.isclose(value, default, rel_tol=1e-9, abs_tol=1e-15):
                    for path in (field.path, *field.linked):
                        changes[path] = value * scale
                    rows.append({"Parameter": field.label, "Preset": f"{default:.4g}",
                                 "Now": f"{value:.4g}", "Unit": unit})
                if _hint(field.path, value * scale, current, reactor, mode):
                    hints.append((st.empty(), field.path, value * scale))
                if reactor == FLASK and field.path == "reactor.y_CO2_min":
                    nonlocal wanted
                    wanted = number_slider(
                        "Wanted equilibrium pH of the medium", 6.0, 8.0,
                        balance.DEFAULT_WANTED, 0.05, format="%.2f",
                        key=f"{PREFIX}{_generation('all')}:{scope}:wanted_pH",
                        help="The message below warns when the equilibrium pH with the "
                             "incubator is outside this range. It does not change the simulation.")
                if reactor == FLASK and field.path in BALANCE_INPUTS:
                    balances.append((st.empty(), field.path))

    def inhibition(scope: str) -> None:
        """Render the inhibition models and the inputs each one needs."""
        section("Inhibition")
        st.caption("Each inhibitor gives a growth factor between 1 (no inhibition) "
                   "and 0 (growth stopped).")

        def select(suffix: str, title: str, names: list, preset: str,
                   shown: Callable, help_text: str) -> str:
            argument = f"inhibition_model_{suffix}"
            chosen = st.selectbox(
                f"{title} inhibition model", names, index=names.index(preset),
                format_func=shown, on_change=_mark_growth, help=help_text,
                key=f"{PREFIX}{_generation('all')}:{scope}:{argument}")
            if chosen != preset:
                models[argument] = chosen
                rows.append({"Parameter": f"{title} inhibition model",
                             "Preset": shown(preset), "Now": shown(chosen), "Unit": "-"})
            return chosen

        for suffix, (title, meaning, preset) in INHIBITORS.items():
            settings, curve = st.columns(2)
            plots.append((curve.empty(), curves.inhibition_curve, suffix))
            with settings:
                st.markdown(f"##### {title}")
                chosen = select(suffix, title, list(INHIBITION_MODELS), preset,
                                lambda name: INHIBITION_MODELS[name][0],
                                CHOICES["inhibition_model"])
                inputs = _model_inputs(suffix, chosen, perfusion)
                if chosen == "none":
                    text = f"{title} does not affect growth."
                    if suffix in ("Lac", "Amm"):
                        text += " It does not stop the run either."
                        if inputs:
                            text += (" The IC100 below only scales the toxicity-based "
                                     "perfusion strategy.")
                    st.caption(text)
                else:
                    st.latex(_inhibition_equation(suffix, chosen))
                    st.caption(meaning)
                    if suffix in ("Lac", "Amm") and "IC100" not in INHIBITION_MODELS[chosen][2]:
                        st.caption(f"The {title.lower()} IC100 below is not used by this "
                                   "model. It still stops the run when it is reached, and "
                                   "the toxicity-based perfusion strategies scale with it.")
                group(None, inputs, scope, _mark_growth, width=1)
        for suffix, (title, model, equation, paths) in ON_OFF_INHIBITION.items():
            settings, curve = st.columns(2)
            plots.append((curve.empty(), curves.inhibition_curve, suffix))
            with settings:
                st.markdown(f"##### {title}")
                chosen = select(suffix, title, [model, "none"], model, ON_OFF_NAMES.get,
                                CHOICES["inhibition_switch"])
                if chosen == "none":
                    st.caption(f"{title} does not inhibit growth.")
                    continue
                st.latex(equation)
                st.caption(f"$C$ is the dissolved {title.lower()} concentration"
                           + (r" and $C_{thr}$ the inhibition threshold." if suffix == "O2"
                              else "."))
                group(None, [_INHIBITION_INPUTS[path] for path in paths], scope,
                      _mark_growth, width=1)

    def size_and_limits(scope: str) -> None:
        """Cell size, and the lowest and highest cell concentration."""
        section("Cell size and limits")
        st.caption("Size is used for the volume the cells take up, never for their "
                   "mass, which it predicts poorly.")
        path = "cell_properties.viscosity_limit_source"
        preset = defaults.cell_properties.viscosity_limit_source.value
        source = st.columns(2)[0].selectbox(
            LABELS[path], list(LIMIT_SOURCES), index=list(LIMIT_SOURCES).index(preset),
            format_func=LIMIT_SOURCES.get, on_change=_mark_growth,
            help=CHOICES["viscosity_limit_source"],
            key=f"{PREFIX}{_generation('all')}:{scope}:{path}")
        if source != preset:
            changes[path] = source
            rows.append({"Parameter": LABELS[path], "Preset": LIMIT_SOURCES[preset],
                         "Now": LIMIT_SOURCES[source], "Unit": "-"})
        unused = ("cell_properties.max_cell_volume_fraction" if source == "supplied"
                  else "cell_properties.X_viscosity_limit")
        fields = [f for f in BODY_FIELDS
                  if f.path not in FRACTIONS + CELL_MASS and f.path != unused]
        group(None, fields, scope, _mark_growth)
        limits.append((st.empty(), source))

    with tabs[CELLS_TAB]:
        growth_set, stoich_set = bases
        scope = _preset_selector("growth", "Growth preset", growth_set, presets[0])
        section("Growth")
        # Filled at the end, when the inhibition models are known.
        overview = st.container()
        lag = "kinetics.t_lag"
        group(None, [f for f in GROWTH_FIELDS
                     if f.path not in curves.NUTRIENTS and f.path != lag],
              scope, _mark_growth)
        settings, curve = st.columns(2)
        plots.append((curve.empty(), curves.lag_curve, lag))
        with settings:
            group(None, [f for f in GROWTH_FIELDS if f.path == lag], scope,
                  _mark_growth, width=1)
            st.caption("The curve is the growth rate with no nutrient limitation or "
                       "inhibition: $\\mu_{max} - \\lambda(t)$.")
        section("Nutrient limitation")
        st.caption("Each nutrient gives a Monod factor between 0 and 1. $C$ is its "
                   "concentration and $K$ the concentration that halves growth. The "
                   "amino-acid factor $f_{AA}$ has a fixed $K$ of $10^{-6}$ mmol/L, "
                   "so it only acts at depletion.")
        for field in GROWTH_FIELDS:
            if field.path in curves.NUTRIENTS:
                settings, curve = st.columns(2)
                plots.append((curve.empty(), curves.nutrient_curve, field.path))
                with settings:
                    st.markdown(f"##### {curves.NUTRIENTS[field.path][0]}")
                    st.latex(NUTRIENT_EQUATIONS[field.path])
                    group(None, [field], scope, _mark_growth, width=1)
        inhibition(scope)
        size_and_limits(scope)
    with tabs[COMPOSITION_TAB]:
        stoich_scope = _preset_selector(
            "stoich", "Stoichiometry preset", stoich_set, presets[1])
        if stoich_set.split()[0] != growth_set:
            st.info(f"You are combining the {stoich_set} stoichiometry with the "
                    f"{growth_set} growth preset ({CELLS_TAB} tab).")

        def cell_inputs(paths: list) -> Callable[[], None]:
            fields = [f for f in BODY_FIELDS if f.path in paths]
            return lambda: group(None, fields, stoich_scope, _mark_stoich)

        fill_reactions = composition_tab.render(
            f"{PREFIX}{_generation('all')}:{stoich_scope}", defaults, changes, rows,
            models, _mark_stoich, cell_inputs(FRACTIONS), cell_inputs(CELL_MASS))
    with tabs[REACTOR_TAB]:
        # No title: these continue the Process section that the run page started.
        group(None, SCHEDULE_FIELDS, reactor_set)
        group("Vessel", VESSEL_FIELDS, reactor_set)
    with tabs[GAS_TAB]:
        group("Gas transfer", TRANSFER_FIELDS, reactor_set)
        if reactor == FLASK:
            st.caption("Nothing is controlled in a shake flask.")
        group("Gas supply and control", _gas_fields(reactor, controller), reactor_set)
    with tabs["Medium"]:
        group("Starting medium", MEDIUM, reactor_set)
    if FEED_TAB in tabs:
        with tabs[FEED_TAB]:
            group("Operation", FEED_OPERATION, reactor_set)
            group("Medium formulation", FEED_MEDIUM, reactor_set)
    if "Perfusion" in tabs:
        with tabs["Perfusion"]:
            # The highest rate also caps feeding; it is offered once.
            group("Operation",
                  [f for f in PERFUSION_OPERATION
                   if feed is None or f.path != "reactor.F_L_max_specific"], reactor_set)
            group("Medium formulation", PERFUSION_MEDIUM, reactor_set)

    fill_reactions()
    for slot, source in limits:
        fraction = current("cell_properties.max_cell_volume_fraction")
        volume = cell_volume_L(current("cell_properties.cell_diameter"))
        if source == "diameter":
            slot.caption(f"Highest cell concentration: {fraction / volume / 1e9:.4g} "
                         "10⁹ cells/L.")
        else:
            filled = current("cell_properties.X_viscosity_limit") * volume
            if filled > fraction * 1.01:
                slot.warning(
                    f"At the highest cell concentration the cells would fill "
                    f"{100 * filled:.3g}% of the culture volume, above "
                    f"{100 * fraction:.3g}%. Choose 'Cell diameter' to limit it "
                    f"to {fraction / volume / 1e9:.3g}×10⁹ cells/L.")
    for slot, path, value in hints:
        slot.caption(_hint(path, value, current, reactor, mode))
    if balances:
        try:
            result = balance.carbonate_balance(defaults, changes, wanted)
        except (ValueError, ZeroDivisionError) as error:
            for slot, _ in balances:
                slot.caption(f"No CO2 and carbonate balance for these values: {error}")
        else:
            others = {
                "reactor.y_CO2_min": (f"{result.C_CT:.3g} mmol/L total carbonate "
                                      "(Medium tab)"),
                "initial_conditions.C_CT_init": (
                    f"an incubator CO2 fraction of {result.y_CO2:.3g} ({GAS_TAB} tab)"),
            }
            for slot, path in balances:
                balance.show(slot, result, others[path])
    with overview:
        st.latex(_growth_equation(models))
        if current("kinetics.t_lag") > 0:
            st.caption(r"The lag term $\lambda(t)$ acts while $t < t_{lag}$ and is 0 after:")
            st.latex(LAG_EQUATION)
        else:
            st.caption(r"There is no lag phase, so $\lambda(t) = 0$.")
        st.caption("$t_d$ is the doubling time. A factor switched off under "
                   "Inhibition leaves the equation.")
    try:
        kinetics = curves.kinetic_model(defaults, changes, models)
        for slot, draw, name in plots:
            slot.plotly_chart(draw(kinetics, defaults, name), width="stretch",
                              key=f"curve:{name}")
    except (ValueError, ZeroDivisionError) as error:
        for slot, _, _ in plots:
            slot.caption(f"No curve for these values: {error}")

    # Below the input tabs, so that the list does not push the inputs down.
    st.divider()
    left, right = st.columns([4, 1])
    noun = "parameter" if len(rows) == 1 else "parameters"
    left.markdown(f"**{len(rows)} {noun} changed from the preset**")
    right.button("Reset all", on_click=_reset, disabled=not rows)
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True)
    return changes, models, rows
