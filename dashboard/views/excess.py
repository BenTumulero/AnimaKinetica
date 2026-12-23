"""The excess kinetic model on the stoichiometry tab, a way to model overflow
metabolism: its data sets, its inputs
and the catabolic reaction it gives at chosen concentrations.

The model itself is :class:`animakinetica.models.kinetics.ExcessKineticModel`.
It sets the lactate and glutamine yields of the catabolic reaction from the
glucose and glutamine concentrations. How much catabolism goes with the cells
still follows from the maintenance power, as for the other options.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from animakinetica import SimulationParameters
from animakinetica.models.kinetics import Kinetics, create_kinetic_model
from animakinetica.models.stoichiometry import StoichiometricModel, StoichiometryMode

# Display label -> bundled file.
EXCESS_SETS = {
    "Murine myeloma, batch and fed-batch": "excess_kinetics/excess_kinetics_batch",
    "Mouse hybridoma, continuous": "excess_kinetics/excess_kinetics_continuous",
    "Optimised cell line (fictional)": "excess_kinetics/excess_kinetics_adjusted",
}
DEFAULT_SET = next(iter(EXCESS_SETS))

# The inputs the model uses, in groups:
# path -> (label, shown unit, stored value of one shown unit, highest shown value).
_PMOL = ("pmol/cell/h", 1e-9, 5.0)
PMOL = 1e9  # mmol -> pmol, for the rates per cell in the figures and tables
_CONC = ("mmol/L", 1.0, 100.0)
# Labels are the parameter names of the package's excess_kinetics files.
EXCESS_GROUPS = {
    "Uptake when the substrates are scarce": {
        "excess_kinetics.Y_Glc": ("Maximum Growth Yield on Glucose", "10⁹ cells/mmol",
                                  1e9, 50.0),
        "excess_kinetics.m_Glc": ("Glucose Maintenance Requirement", *_PMOL),
        "excess_kinetics.C_Glc_limit": ("Glucose Limitation Threshold", *_CONC),
        "excess_kinetics.C_Gln_limit": ("Glutamine Limitation Threshold", *_CONC),
    },
    "Excess glucose uptake": {
        "excess_kinetics.delta_q_Glc_Glc_max": ("Maximum Glucose Consumption Increment",
                                                *_PMOL),
        "excess_kinetics.K_Glc_Glc": ("Glucose Excess Saturation Constant", *_CONC),
        "excess_kinetics.delta_q_Gln_Glc_max": (
            "Maximum Glucose Consumption Change due to Glutamine", *_PMOL),
        "excess_kinetics.K_Gln_Glc": ("Glutamine Effect on Glucose Saturation Constant",
                                      *_CONC),
    },
    "Excess glutamine uptake": {
        "excess_kinetics.delta_q_Gln_Gln_max": ("Maximum Glutamine Consumption Increment",
                                                *_PMOL),
        "excess_kinetics.K_Gln_Gln": ("Glutamine Excess Saturation Constant", *_CONC),
        "excess_kinetics.delta_q_Glc_Gln_max": (
            "Maximum Glutamine Consumption Change due to Glucose", *_PMOL),
        "excess_kinetics.K_Glc_Gln": ("Glucose Effect on Glutamine Saturation Constant",
                                      *_CONC),
    },
}
# Changes by the other substrate may be negative.
SIGNED = {"excess_kinetics.delta_q_Gln_Glc_max", "excess_kinetics.delta_q_Glc_Gln_max"}
# A yield of zero has no meaning.
POSITIVE = {"excess_kinetics.Y_Glc"}

EXCESS_LABELS = {path: label for inputs in EXCESS_GROUPS.values()
                 for path, (label, *_) in inputs.items()}

# The short version, in the list of all the steps.
HOW = [
    (False, r"**3, with excess kinetics**, a way to model overflow metabolism. Uptake "
            r"data set how much glucose and "
            r"glutamine go to energy. Lactate is not taken from data but constructed. "
            r"The two ratios $L$ and $g$ then fix the catabolic reaction; the amount of "
            r"it, $n$, still follows from the maintenance power. See *How the two yields "
            r"are derived* in step 3."),
]

# The full derivation: (is it an equation, text). It follows
# ExcessKineticModel in animakinetica.models.kinetics.
DERIVATION = [
    (False, r"Excess kinetics is a way to model **overflow metabolism**: when glucose "
            r"or glutamine is plentiful, cells take up more than growth needs and burn "
            r"the excess incompletely, to lactate and ammonia. "
            r"The data describe how fast a cell takes up **glucose and glutamine**. "
            r"They contain **no lactate measurements**: the lactate formation is "
            r"constructed from the glucose values and two assumed yields. All rates are "
            r"per cell, and $\mu$ is the growth rate at that moment."),
    (False, r"**A. Glucose burned for energy.** $1/Y_{Glc}$ is all the glucose used per "
            r"new cell when glucose is scarce. Biomass synthesis takes $a$ of it (from "
            r"step 1), so $c$ is left for energy. Maintenance $m$ and the excess uptakes "
            r"$\Delta q$ are added:"),
    (True, r"c = \max\!\left(\tfrac{1}{Y_{Glc}} - a,\ 0\right), \qquad q_{Glc} = "
           r"c\,\mu + m + \Delta q_{Glc \to Glc} + \Delta q_{Gln \to Glc}"),
    (False, r"**B. Glutamine burned for energy** is only its excess uptake:"),
    (True, r"q_{Gln} = \Delta q_{Glc \to Gln} + \Delta q_{Gln \to Gln}"),
    (False, r"Each excess uptake is zero up to the threshold $C_{lim}$ and then "
            r"saturates, where $C$ is the concentration before the arrow:"),
    (True, r"\Delta q = \Delta q_{max}\, s(C), \qquad s(C) = "
           r"\frac{\max(C - C_{lim},\,0)}{K + \max(C - C_{lim},\,0)}"),
    (False, r"**C. Lactate when glucose is scarce.** *Assumption:* 0.5 mol of lactate "
            r"per mol of the glucose burned for growth, so a quarter of its carbon. "
            r"Maintenance glucose gives none."),
    (True, r"q_{Lac,scarce} = 0.5\, c\, \mu"),
    (False, r"**D. Lactate when glucose is plentiful.** *Assumption:* at most 2 mol of "
            r"lactate per mol of glucose, which is all of it through glycolysis. This is "
            r"applied to the largest glucose use that glucose itself drives, at the "
            r"maximum growth rate $\mu_{max}$. The excess that glutamine causes is left "
            r"out."),
    (True, r"q_{Lac,top} = 2\,\left(c\,\mu_{max} + m + "
           r"\Delta q_{max,\,Glc \to Glc}\right)"),
    (False, r"**E. In between**, the lactate above the scarce value rises with glucose "
            r"along the same curve as the excess glucose uptake (same $K$ and threshold):"),
    (True, r"q_{Lac} = 0.5\, c\, \mu + \left(q_{Lac,top} - 0.5\, c\, \mu_{max}\right) "
           r"s_{Glc \to Glc}(C_{Glc})"),
    (False, r"**F. The two yields** of the catabolic reaction. Its oxygen use is "
            r"$6 + 4.5g - 3L$, which cannot be negative, so $L$ is capped:"),
    (True, r"g = \frac{q_{Gln}}{q_{Glc}}, \qquad L = \min\!\left("
           r"\frac{q_{Lac}}{q_{Glc}},\ 2 + 1.5\,g\right)"),
    (False, r"**What follows from this.** With plenty of glucose at $\mu_{max}$, $L$ "
            r"approaches 2, less the share that glutamine adds to the glucose uptake. "
            r"The excess lactate in step E does not shrink when growth slows, while "
            r"$c\,\mu$ in $q_{Glc}$ does, so **$L$ rises as growth slows** and can reach "
            r"the cap. Only $L$ and $g$ enter the stoichiometry: the rates above do not "
            r"set how much glucose is used."),
    (False, "Uptake data: Ljunggren and Häggström (1992, 1994) and Kurokawa et al. "
            "(1993), as compiled by Zeng and Deckwer (1995), taken over from the "
            "parameter files. The package gives no source for the 0.5 in step C."),
]


def show_derivation(reaction: "ExcessReaction", C_Glc: float, C_Gln: float) -> None:
    """The derivation of the two yields, and its numbers at these concentrations."""
    for is_equation, text in DERIVATION:
        st.latex(text) if is_equation else st.markdown(text)

    st.markdown(f"**The numbers** at {C_Glc:.3g} mmol/L glucose and {C_Gln:.3g} mmol/L "
                "glutamine, in pmol per cell per hour")
    columns = {}
    for name, mu in (("At μmax", reaction.mu), ("At half of μmax", reaction.mu / 2)):
        reaction.kinetics.calculate_cat_yields_from_excess(mu, C_Glc, C_Gln)
        t = reaction.kinetics.get_cat_yield_terms()
        rates = [t["q_Glc_cat_lim"], t["delta_q_Glc_Glc"], t["delta_q_Gln_Glc"],
                 t["q_Glc_cat"], t["q_Gln_cat"], t["q_Lac_lim"], t["q_Lac_exc"],
                 t["q_Lac_cat"]]
        L = t["Y_Lac_Glc_cat_actual"]
        capped = " (capped)" if t["Y_Lac_Glc_cat"] > L else ""
        g = t["Y_Gln_Glc_cat"]
        columns[name] = [f"{PMOL * float(rate):.3g}" for rate in rates] + [
            f"{float(L):.3g}{capped}", f"{float(g):.3g}"]
    steps = ["A. Glucose for growth and maintenance, cμ + m",
             "A. Excess from glucose", "A. Excess from glutamine",
             "A. Glucose burned, q_Glc", "B. Glutamine burned, q_Gln",
             "C. Lactate when scarce, 0.5cμ", "E. Excess lactate from glucose",
             "E. Lactate made, q_Lac", "F. L, lactate per glucose",
             "F. g, glutamine per glucose"]
    st.dataframe([{"Step": step, **{name: values[i] for name, values in columns.items()}}
                  for i, step in enumerate(steps)], width="stretch", hide_index=True)
    c = reaction.kinetics.Y_Glc_cat_lim * 1e12 / reaction.kinetics.cells_per_mol
    st.caption(
        f"Here c = {c:.3g} mmol per 10⁹ cells and "
        f"q_Lac,top = {PMOL * float(reaction.kinetics.q_Lac_max):.3g} pmol per cell per hour.")


class ExcessReaction:
    """The excess model for one set of parameters."""

    def __init__(self, params: SimulationParameters):
        with contextlib.redirect_stdout(io.StringIO()):
            self.stoichiometry = StoichiometricModel(
                params, mode=StoichiometryMode.EXCESS_COUPLED)
            self.kinetics = create_kinetic_model(Kinetics.EXCESS, params, self.stoichiometry)
        self.mu = float(params.cell_properties.mu_max)

    def yields(self, C_Glc: float, C_Gln: float) -> tuple[float, float]:
        """Lactate and glutamine per catabolic glucose at ``mu_max`` [mol/mol]."""
        L, g = self.kinetics.calculate_cat_yields_from_excess(self.mu, C_Glc, C_Gln)
        return float(L), float(g)

    def set_concentrations(self, C_Glc: float, C_Gln: float) -> StoichiometricModel:
        """Return the stoichiometric model at these concentrations [mmol/L]."""
        self.stoichiometry.set_catabolic_yields(*self.yields(C_Glc, C_Gln))
        return self.stoichiometry


# Stacked parts of the three rates:
# panel column, term of get_cat_yield_terms, legend label, color.
_PARTS = (
    (1, "q_Glc_cat_lim", "Glucose: growth and maintenance", "#9ec5f4"),
    (1, "delta_q_Glc_Glc", "Glucose: excess from glucose", "#2a78d6"),
    (1, "delta_q_Gln_Glc", "Glucose: excess from glutamine", "#184f91"),
    (2, "q_Lac_lim", "Lactate: when scarce", "#a9e3cc"),
    (2, "q_Lac_exc", "Lactate: excess from glucose", "#1baf7a"),
    (3, "delta_q_Glc_Gln", "Glutamine: excess from glucose", "#8a5a00"),
    (3, "delta_q_Gln_Gln", "Glutamine: excess from glutamine", "#eda100"),
)


def _range(C_Glc: float, C_Gln: float, varied: str) -> tuple[float, np.ndarray]:
    """The concentration on the page and the range around it for one axis."""
    at = C_Glc if varied == "Glucose" else C_Gln
    highest = max(25.0 if varied == "Glucose" else 8.0, 1.25 * at)
    return at, np.linspace(0.0, highest, 200)


def rate_figure(reaction: ExcessReaction, C_Glc: float, C_Gln: float,
                varied: str) -> go.Figure:
    """The parts of the glucose, lactate and glutamine rates at ``mu_max``,
    stacked against one concentration, on one shared scale.

    These are the rates of the yield calculation. They set the ratios of the
    catabolic reaction and are not the uptake rates of a run.

    The dotted grey line in the lactate panel is twice the glucose burned, which
    is the lactate if all of it went through glycolysis. A dashed line shows the
    highest change each excess part approaches; a red dotted line and dot mark
    where it reaches half of that, at the threshold plus K.
    """
    at, values = _range(C_Glc, C_Gln, varied)
    terms = []
    for value in values:
        pair = (value, C_Gln) if varied == "Glucose" else (C_Glc, value)
        reaction.yields(*pair)
        terms.append(reaction.kinetics.get_cat_yield_terms())
    figure = make_subplots(
        rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.03,
        subplot_titles=("Glucose burned (apparent)", "Lactate made (apparent)",
                        "Glutamine burned (apparent)"))
    for column, term, name, color in _PARTS:
        rates = [PMOL * float(t[term]) for t in terms]
        # Parts that are zero throughout would only crowd the legend. A part
        # that lowers the uptake cannot be stacked and gets its own line.
        if not any(rates):
            continue
        stack = dict(stackgroup=str(column)) if min(rates) >= 0 else {}
        figure.add_scatter(
            x=values, y=rates, mode="lines", name=name,
            line=dict(width=0.5 if stack else 2, color=color), row=1, col=column,
            hovertemplate=f"{name}: %{{y:.3g}}<extra></extra>", **stack)
    for column, term, scale, name, dash in (
            (1, "q_Glc_cat", 1, "Total", "solid"),
            (2, "q_Glc_cat", 2, "2 × glucose burned", "dot")):
        figure.add_scatter(
            x=values, y=[scale * PMOL * float(t[term]) for t in terms], mode="lines",
            name=name, line=dict(width=2, color="#555555", dash=dash), row=1,
            col=column, hovertemplate=f"{name}: %{{y:.3g}}<extra></extra>")
    limit = getattr(reaction.kinetics, "C_Glc_limit" if varied == "Glucose"
                    else "C_Gln_limit")
    # For each excess part that the varied substrate drives: its highest change
    # (dashed, the top its band approaches), and its half-saturation constant
    # (red dotted line, with a dot where the band has reached half of that).
    # Lactate follows the constant of glucose on glucose.
    model = reaction.kinetics
    names = {path.split(".")[1]: label for path, label in EXCESS_LABELS.items()}
    if varied == "Glucose":
        marks = ((1, "delta_q_Glc_Glc", "K_Glc_Glc", "delta_q_Glc_Glc_max"),
                 (2, "q_Lac_exc", "K_Glc_Lac", "delta_q_Lac_max"),
                 (3, "delta_q_Glc_Gln", "K_Glc_Gln", "delta_q_Glc_Gln_max"))
    else:
        marks = ((1, "delta_q_Gln_Glc", "K_Gln_Glc", "delta_q_Gln_Glc_max"),
                 (3, "delta_q_Gln_Gln", "K_Gln_Gln", "delta_q_Gln_Gln_max"))
    for column, term, K_name, max_name in marks:
        K, highest = float(getattr(model, K_name)), float(getattr(model, max_name))
        if highest == 0:
            continue
        # What is stacked below this part in its panel.
        below = [p for p in _PARTS[:[p[1] for p in _PARTS].index(term)] if p[0] == column]
        base = np.array([sum(PMOL * float(t[p[1]]) for p in below) for t in terms])
        if highest < 0:
            base = np.zeros_like(base)  # a lowering part is drawn on its own
        color = next(p[3] for p in _PARTS if p[1] == term)
        max_label = names.get(max_name, "Maximum Lactate Production Increment (derived)")
        figure.add_scatter(
            x=values, y=base + PMOL * highest, mode="lines", row=1, col=column,
            name=f"{max_label}: {PMOL * highest:.3g} pmol/cell/h",
            line=dict(width=1.5, dash="dash", color=color),
            hovertemplate=f"{max_label}: %{{y:.3g}}<extra></extra>")
        x_K = limit + K
        if x_K > values[-1]:
            continue
        K_label = names.get(K_name, "Glucose Excess Saturation Constant (lactate follows it)")
        half = float(np.interp(x_K, values, base)) + PMOL * highest / 2
        figure.add_vline(x=x_K, line=dict(width=1.5, dash="dot", color="#c0392b"),
                         row=1, col=column)
        figure.add_scatter(
            x=[x_K], y=[half], mode="markers", row=1, col=column,
            marker=dict(size=9, color="#c0392b", line=dict(width=1, color="white")),
            name=f"{K_label}: {K:.3g} mmol/L (half of the maximum)",
            hovertemplate=f"{K_label} {K:.3g} mmol/L, above the threshold<extra></extra>")
    figure.add_vrect(x0=0, x1=limit, fillcolor="#999999", opacity=0.18, line_width=0)
    figure.add_vline(x=at, line=dict(width=1, dash="dash"))
    figure.update_xaxes(title_text=f"{varied} (mmol/L)")
    figure.update_yaxes(title_text="Apparent rate (pmol/cell/h)", row=1, col=1,
                        rangemode="tozero")
    figure.update_layout(height=500, margin=dict(l=10, r=10, t=30, b=10),
                         hovermode="x unified",
                         legend=dict(orientation="h", y=-0.22, traceorder="normal"))
    return figure


def yield_surfaces(reaction: ExcessReaction, C_Glc: float, C_Gln: float,
                   n_points: int = 41) -> list[go.Figure]:
    """The lactate and the glutamine yield as surfaces over both concentrations,
    at ``mu_max``, with the concentrations on the page marked.

    Returns one figure per yield, in that order.
    """
    _, glucose = _range(C_Glc, C_Gln, "Glucose")
    _, glutamine = _range(C_Glc, C_Gln, "Glutamine")
    glucose = np.linspace(0.0, glucose[-1], n_points)
    glutamine = np.linspace(0.0, glutamine[-1], n_points)
    # Rows follow glutamine and columns glucose, as plotly's surfaces expect.
    grid = np.array([[reaction.yields(c_glc, c_gln) for c_glc in glucose]
                     for c_gln in glutamine])
    here = reaction.yields(C_Glc, C_Gln)
    figures = []
    for index, (name, scale) in enumerate((("Lactate per glucose, L", "Blues"),
                                           ("Glutamine per glucose, g", "Oranges"))):
        z = grid[:, :, index]
        figure = go.Figure(go.Surface(
            x=glucose, y=glutamine, z=z, colorscale=scale, showscale=False, opacity=0.85,
            contours=dict(z=dict(show=True, usecolormap=True, project_z=True,
                                 width=1)),
            hovertemplate="Glucose %{x:.3g} mmol/L<br>Glutamine %{y:.3g} mmol/L<br>"
                          f"{name.split(',')[0]} %{{z:.3g}} mol/mol<extra></extra>"))
        # A pin through the surface, so that the mark stays visible from above.
        top = 1.15 * max(float(z.max()), here[index], 1e-9)
        figure.add_scatter3d(
            x=[C_Glc] * 3, y=[C_Gln] * 3, z=[0.0, here[index], top],
            mode="lines+markers", line=dict(color="#c0392b", width=5),
            marker=dict(size=[0, 7, 0], color="#c0392b"), showlegend=False,
            hovertemplate=f"On this page: {here[index]:.3g} mol/mol<extra></extra>")
        figure.update_layout(
            height=420, margin=dict(l=0, r=0, t=30, b=0),
            title=dict(text=name, x=0.5, font=dict(size=14)),
            scene=dict(xaxis_title="Glucose (mmol/L)", yaxis_title="Glutamine (mmol/L)",
                       zaxis_title="mol/mol", zaxis=dict(rangemode="tozero"),
                       camera=dict(eye=dict(x=-1.6, y=-1.6, z=1.0))))
        figures.append(figure)
    return figures
