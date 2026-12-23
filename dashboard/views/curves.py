"""Live response curves of the growth and inhibition settings on the Setup page."""

from __future__ import annotations

import contextlib
import io

import numpy as np
import plotly.graph_objects as go

from animakinetica import SimulationParameters
from animakinetica.analysis.kinetic_visualization import plot_single_inhibition
from animakinetica.models.kinetics import Kinetics, KineticModel, create_kinetic_model
from animakinetica.models.stoichiometry import StoichiometricModel, StoichiometryMode

HEIGHT = 260
LAYOUT = dict(height=HEIGHT, width=None, title=None, margin=dict(l=10, r=10, t=10, b=10),
              yaxis_title="Growth factor")

# Monod constant path -> (nutrient, concentration argument, factor returned).
NUTRIENTS = {
    "kinetics.K_Glc": ("Glucose", "C_Glc", "NF_glucose"),
    "kinetics.K_Gln": ("Glutamine", "C_Gln", "NF_glutamine"),
    "kinetics.K_O2": ("Oxygen", "C_O2", "NF_O2"),
}
# Inhibitor suffix -> name used by the package's inhibition plot.
INHIBITORS = {"Lac": "lactate", "Amm": "ammonia", "Osm": "osmolality",
              "O2": "o2", "CO2": "co2"}


def kinetic_model(defaults: SimulationParameters, changes: dict,
                  models: dict) -> KineticModel:
    """The kinetic model that a run with these inputs would use."""
    with contextlib.redirect_stdout(io.StringIO()):
        parameters = defaults.create_modified_parameter_object(
            # The curves do not depend on the reactions, so an impossible
            # stoichiometry choice does not remove them.
            {p: v for p, v in changes.items() if not p.startswith("stoichiometry.")})
        stoichiometry = StoichiometricModel(parameters, mode=StoichiometryMode.CONSTANT)
        # Growth is the same with excess kinetics, so only the inhibition
        # choices matter here.
        inhibition = {name: value for name, value in models.items() if name != "kinetics"}
        return create_kinetic_model(Kinetics.STOICHIOMETRIC, parameters,
                                    stoichiometry, **inhibition)


def _preset(defaults: SimulationParameters, name: str) -> float:
    return float(getattr(defaults.kinetics, name).value)


def nutrient_curve(model: KineticModel, defaults: SimulationParameters,
                   path: str) -> go.Figure:
    """Monod factor of one nutrient, the other nutrients not limiting.

    The concentration axis follows the preset constant, so that it stays put
    while the constant is lowered and the curve is seen to move. A constant
    above the preset widens the axis.
    """
    name, argument, factor = NUTRIENTS[path]
    constant_name = path.split(".")[1]
    constant = getattr(model, constant_name)
    values = np.linspace(0.0, 6 * max(_preset(defaults, constant_name), constant), 200)
    others = dict(C_Glc=25.0, C_Gln=4.0, C_AA=100.0, C_O2=0.2)
    factors = [model.calculate_nutrient_factors(**{**others, argument: value})[factor]
               for value in values]
    figure = go.Figure(go.Scatter(
        x=values, y=factors, mode="lines", line=dict(width=3),
        hovertemplate="%{x:.3g} mmol/L<br>factor %{y:.3f}<extra></extra>"))
    figure.add_vline(x=constant, line=dict(width=1, dash="dash"),
                     annotation_text="K")
    figure.update_layout(**{**LAYOUT, "width": None}, showlegend=False,
                         template="plotly_white",
                         xaxis_title=f"{name} (mmol/L)", yaxis_range=[0, 1.1])
    return figure


def lag_curve(model: KineticModel, defaults: SimulationParameters,
              path: str) -> go.Figure:
    """Growth rate over time with no nutrient limitation or inhibition.

    Only the lag phase changes it, so it follows from the doubling time and the
    lag duration alone. The arguments after ``model`` match the other curves.
    """
    end = max(48.0, 1.5 * model.t_lag)
    times = np.linspace(0.0, end, 300)
    rates = [max(model.mu_max - (model.calculate_lag(t) if t < model.t_lag else 0.0), 0.0)
             for t in times]
    figure = go.Figure(go.Scatter(
        x=times, y=rates, mode="lines", line=dict(width=3),
        hovertemplate="%{x:.3g} h<br>%{y:.4f} 1/h<extra></extra>"))
    if model.t_lag > 0:
        figure.add_vline(x=model.t_lag, line=dict(width=1, dash="dash"),
                         annotation_text="end of lag")
    figure.update_layout(**{**LAYOUT, "yaxis_title": "Growth rate (1/h)"},
                         showlegend=False, template="plotly_white",
                         xaxis_title="Time (h)", yaxis_range=[0, 1.1 * model.mu_max])
    return figure


def inhibition_curve(model: KineticModel, defaults: SimulationParameters,
                     suffix: str) -> go.Figure:
    """Growth factor of one inhibitor under the chosen model.

    As for nutrients, the concentration range follows the preset values, and
    widens when an inhibitory concentration is raised above them.
    """
    if suffix == "Osm":
        reference = model.Osm_baseline_inhibition
        constant = (model.IC50_Osm if model.inhibition_model_Osm
                    in ("exponential", "hyperbolic") else model.IC100_Osm)
        span = max(_preset(defaults, "IC100_Osm")
                   - _preset(defaults, "Osm_baseline_inhibition"),
                   constant - reference)
        # The plot widens other ranges by 20 %, but not this one.
        limits = (max(0.0, reference - 1.2 * span), reference + 1.2 * span)
    elif suffix == "O2":
        limits = (0.0, 3 * max(_preset(defaults, "IC50_O2"), model.IC50_O2))
    elif suffix == "CO2":
        limits = (0.0, max(_preset(defaults, "IC100_CO2"), model.IC100_CO2))
    else:
        chosen = getattr(model, f"inhibition_model_{suffix}")
        constant = getattr(model, f"IC50_{suffix}" if chosen in ("exponential", "hyperbolic")
                           else f"IC100_{suffix}")
        limits = (0.0, max(_preset(defaults, f"IC100_{suffix}"), constant or 0.0))
    return plot_single_inhibition(model, INHIBITORS[suffix], limits,
                                  layout_kwargs=LAYOUT)
