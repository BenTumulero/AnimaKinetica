"""The "Cell Composition and stoichiometry" tab: builds the full reaction in the
order of its equations, showing only the inputs that the chosen options use.

1. Biomass synthesis, the anabolic reaction.
2. Cell mass and maintenance power.
3. Energy metabolism, the catabolic reaction.
4. The full reaction, anabolic plus n times catabolic.

The method and its sources are in :mod:`animakinetica.models.composition`.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import plotly.graph_objects as go
import streamlit as st

from animakinetica import SimulationParameters
from animakinetica.core.parameters import ParameterValidationError
from animakinetica.models import composition
from animakinetica.models.stoichiometry import StoichiometricModel

from views.help import CHOICES, HELP

ANABOLISM = {"supplied": "Supplied coefficients", "composition": "From composition"}
CATABOLISM = {"supplied": "Supplied coefficients",
              "fixed_yields": "Fixed lactate and glutamine yields",
              "measured_yields": "From measured biomass yields"}

FRACTION_NAMES = {"protein": "Protein", "lipid": "Lipid",
                  "carbohydrate": "Carbohydrate", "nucleic_acid": "Nucleic acid"}

# Inputs of each catabolism option: path -> (label, unit, highest value).
CATABOLISM_INPUTS = {
    "supplied": {},
    "fixed_yields": {
        "stoichiometry.Y_Lac_Glc": ("Lactate produced per glucose", "mol/mol", 3.0),
        "stoichiometry.Y_Gln_Glc": ("Glutamine used per glucose", "mol/mol", 10.0),
    },
    "measured_yields": {
        "stoichiometry.Y_X_Glc": ("Measured biomass yield on glucose", "g/g", 5.0),
        "stoichiometry.Y_X_Gln": ("Measured biomass yield on glutamine", "g/g", 50.0),
        "stoichiometry.td_measured": ("Doubling time assumed for the yields", "h", 500.0),
    },
}

LABELS = {
    "stoichiometry.anabolism": "Biomass synthesis",
    "stoichiometry.catabolism": "Energy metabolism",
    **{path: spec[0] for inputs in CATABOLISM_INPUTS.values()
       for path, spec in inputs.items()},
}

# Explanation in the order of the four steps: (is it an equation, text).
HOW = [
    (False, r"**1. Biomass synthesis.** The four fractions are divided by their sum, "
            r"$w_i = f_i / \sum f_j$. Ash and small molecules are assumed to have the "
            r"same composition as the whole cell. Each fraction is one model compound: "
            r"palmitate (lipid), CH$_2$O (carbohydrate), C$_{9.5}$H$_{10.75}$O$_7$N$_{3.75}$ "
            r"(nucleic acid) and 20 amino acids in fixed mole fractions (protein). Together "
            r"they give the biomass formula and its molar mass $M_X$. One reaction per "
            r"macronutrient is balanced and the four are added. Lipid and carbohydrate come "
            r"from glucose. Each nitrogen of the nucleic acids comes from a glutamine that "
            r"leaves as glutamate. Amino acids are built into protein with the release of "
            r"one water each."),
    (False, r"**2. Maintenance power**, per cell, from West's relation, converted to one "
            r"C-mol of biomass:"),
    (True, r"P = 0.148\, m_{wet}^{0.75}\ \mathrm{pW\ per\ cell}\ (m_{wet}\ \mathrm{in\ pg})"),
    (False, r"**3. Energy metabolism**, per glucose, with the lactate yield $L$ and "
            r"glutamine yield $g$:"),
    (True, r"\mathrm{Glc} + g\,\mathrm{Gln} + (6 + 4.5g - 3L)\,\mathrm{O_2} \rightarrow "
           r"L\,\mathrm{Lac} + 2g\,\mathrm{NH_3} + (6 + 5g - 3L)\,\mathrm{CO_2} + "
           r"(6 + 2g - 3L)\,\mathrm{H_2O}"),
    (False, r"From measured biomass yields, the catabolic use is the total use, "
            r"$M_X / (Y_{X/S} M_S)$, minus the use for biomass synthesis. For glucose this "
            r"is $r$ and for glutamine $g r$, per C-mol biomass. That catabolism must "
            r"deliver $P$ at the growth rate of the measurement, which fixes $L$:"),
    (True, r"\Delta H_{cat}(L, g) = -\frac{P}{\mu\, r}, \qquad \mu = \frac{\ln 2}{t_d}"),
    (False, r"**4. Full reaction**, per C-mol biomass, at the maximum growth rate "
            r"$\mu_{max}$. The simulation uses these yields throughout a run."),
    (True, r"\mathrm{full} = \mathrm{anabolic} + n \cdot \mathrm{catabolic}, \qquad "
           r"n = \frac{P}{\mu_{max}\,(-\Delta H_{cat})}"),
    (False, "**Sources.** Humbird (2021), *Scale-up economics for cultured meat*, "
            "Biotechnology and Bioengineering "
            "([open text](https://pmc.ncbi.nlm.nih.gov/articles/PMC8362201)). GFI "
            "composition and biomass yields: Frohlich, Harsini and Swartz (2025), "
            "*Optimizing cultivated meat techno-economics*, Good Food Institute "
            "([10.62468/xcjx6040](https://doi.org/10.62468/xcjx6040)). Its yields are "
            "averages over several animal cell lines (Tables 3.5a and 3.5b); the 18 h "
            "doubling time used with them is an assumption. Amino-acid profile: Xie and "
            "Zhou, in Ozturk and Hu. Nucleic-acid formula: Xiu et al. (1999). Biomass "
            "enthalpy and entropy: Burnham (2010), Battley (1998). Small molecules: "
            "Alberty, eQuilibrator, Atkins."),
]

# Options and inputs that only change the catabolic side.
_CATABOLIC_PATHS = {"stoichiometry.catabolism",
                    *(path for inputs in CATABOLISM_INPUTS.values() for path in inputs)}

_AMINO_ACIDS = [aa for aa in composition.PROTEIN_AMINO_ACIDS if aa not in ("Gln", "Glu")]

# Species in the order they are written, with their LaTeX names. "AA" is the
# other amino acids together and "DCM" the cells.
_SPECIES_NAMES = {"Glc": "Glc", "Gln": "Gln", "AA": "AA", "O2": "O_2", "DCM": "cells",
                  "Glu": "Glu", "Lac": "Lac", "NH3": "NH_3", "CO2": "CO_2", "H2O": "H_2O"}


def render(prefix: str, defaults: SimulationParameters, changes: dict, rows: list,
           on_change: Callable, fraction_inputs: Callable, mass_inputs: Callable,
           other_inputs: Callable) -> Callable[[], None]:
    """Lay out the four steps and their inputs.

    ``fraction_inputs``, ``mass_inputs`` and ``other_inputs`` draw the cell
    inputs where they are called. ``prefix`` starts the widget keys; changed
    values are added to ``changes`` and ``rows``. Call the returned function once
    all inputs of the page are read: it fills in the reactions.
    """
    def select(path: str, names: dict, help_text: str) -> str:
        preset = getattr(defaults.stoichiometry, path.split(".")[1]).value
        chosen = st.selectbox(
            LABELS[path], list(names), index=list(names).index(preset),
            format_func=names.get, help=help_text, on_change=on_change,
            key=f"{prefix}:{path}")
        if chosen != preset:
            changes[path] = chosen
            rows.append({"Parameter": LABELS[path], "Preset": names[preset],
                         "Now": names[chosen], "Unit": "-"})
        return chosen

    st.markdown("The model uses one reaction per C-mol of cells grown. It is built in "
                "four steps:")
    st.latex(r"\underbrace{\mathrm{full}}_{4} = \underbrace{\mathrm{anabolic}}_{1} + "
             r"\underbrace{n}_{2,\,3} \cdot \underbrace{\mathrm{catabolic}}_{3}")

    st.subheader("1. Biomass synthesis (anabolic reaction)", divider="gray")
    if select("stoichiometry.anabolism", ANABOLISM, CHOICES["anabolism"]) == "composition":
        st.markdown("**Composition, as shares of dry mass**")
        fraction_inputs()
        show_composition({name: _current(defaults, changes, name)
                          for name in FRACTION_NAMES})
    else:
        st.caption("The preset's coefficients are used, so no inputs are needed.")
    anabolic_box = st.container()

    st.subheader("2. Cell mass and maintenance power", divider="gray")
    st.caption("The maintenance power sets how much catabolism goes with each C-mol "
               "of cells.")
    mass_inputs()
    power_box = st.container()

    st.subheader("3. Energy metabolism (catabolic reaction)", divider="gray")
    option = select("stoichiometry.catabolism", CATABOLISM, CHOICES["catabolism"])
    if option == "supplied":
        st.caption("The preset's coefficients are used, so no inputs are needed.")
    elif option == "measured_yields":
        st.caption("Also uses the anabolic reaction of step 1 and the maintenance "
                   "power of step 2.")
    columns = st.columns(2)
    for index, (path, (label, unit, highest)) in enumerate(
            CATABOLISM_INPUTS[option].items()):
        preset = _preset(defaults, path)
        value = columns[index % 2].number_input(
            f"{label} ({unit})", 0.0, highest, preset, format="%.4g",
            help=HELP[path], on_change=on_change, key=f"{prefix}:{path}")
        if value is not None and (preset is None or not math.isclose(value, preset)):
            changes[path] = value
            rows.append({"Parameter": label,
                         "Preset": "-" if preset is None else f"{preset:.4g}",
                         "Now": f"{value:.4g}", "Unit": unit})
    catabolic_box = st.container()

    st.subheader("4. Full reaction", divider="gray")
    full_box = st.container()

    with st.expander("How this is calculated"):
        for is_equation, text in HOW:
            st.latex(text) if is_equation else st.markdown(text)
    with st.expander("Other cell properties (not part of the reaction)"):
        other_inputs()

    def fill() -> None:
        _fill(defaults, changes, anabolic_box, power_box, catabolic_box, full_box)

    return fill


def _current(defaults: SimulationParameters, changes: dict, name: str) -> float:
    path = f"cell_properties.{name}_fraction"
    return changes.get(path, float(getattr(defaults.cell_properties, f"{name}_fraction")))


def _preset(defaults: SimulationParameters, path: str) -> Optional[float]:
    """The value an input starts at, or ``None`` if the preset has none."""
    name = path.split(".")[1]
    value = getattr(defaults.stoichiometry, name).value
    reaction = defaults.catabolic_reaction
    if value is None and name in ("Y_Lac_Glc", "Y_Gln_Glc") and reaction is not None:
        given = getattr(reaction, name)
        if given is not None:
            value = given.value
        elif reaction.Glc is not None:
            species = reaction.Lac if name == "Y_Lac_Glc" else reaction.Gln
            value = abs(float(species) / float(reaction.Glc))
    return None if value is None else float(value)


def composition_figure(fractions: dict) -> go.Figure:
    """Stacked bar of the dry mass: the four macronutrients and the remainder."""
    figure = go.Figure()
    colors = ["#2a78d6", "#eda100", "#1baf7a", "#4a3aa7", "#c9c8c2"]
    parts = {FRACTION_NAMES[name]: value for name, value in fractions.items()}
    parts["Remainder"] = max(1 - sum(fractions.values()), 0)
    for (name, value), color in zip(parts.items(), colors):
        figure.add_bar(y=["Dry mass"], x=[100 * value], name=name, orientation="h",
                       marker_color=color, text=f"{100 * value:.3g}%" if value else "",
                       textposition="inside",
                       hovertemplate=f"{name}: %{{x:.3g}}%<extra></extra>")
    figure.update_layout(barmode="stack", height=150, margin=dict(l=0, r=0, t=0, b=0),
                         xaxis=dict(range=[0, max(100, 100 * sum(parts.values()))],
                                    ticksuffix="%"),
                         yaxis=dict(visible=False),
                         legend=dict(orientation="h", y=1.35, traceorder="normal"))
    return figure


def show_composition(fractions: dict, anabolism: str, changed: bool) -> None:
    """The bar, the normalised values, and what the fractions act on."""
    st.plotly_chart(composition_figure(fractions), width="stretch",
                    key="composition_bar")
    total = sum(fractions.values())
    if total > 1 + 1e-6:
        st.error(f"The four fractions add up to {100 * total:.3g}% of dry mass. "
                 "They cannot exceed 100%.")
    elif total <= 0:
        st.error("At least one fraction must be above 0.")
    else:
        normalised = ", ".join(f"{FRACTION_NAMES[n].lower()} {100 * v / total:.3g}%"
                               for n, v in fractions.items())
        text = f"Used in the model (divided by their sum of {100 * total:.3g}%): {normalised}."
        st.caption(text)
    if changed and anabolism == "supplied":
        st.info("The composition has no effect on the reactions while biomass synthesis "
                "uses supplied coefficients. Choose 'From composition' below to use it.")


def composition_figure(fractions: dict) -> go.Figure:
    """Stacked bar of the dry mass: the four macronutrients and the remainder."""
    figure = go.Figure()
    colors = ["#2a78d6", "#eda100", "#1baf7a", "#4a3aa7", "#c9c8c2"]
    parts = {FRACTION_NAMES[name]: value for name, value in fractions.items()}
    parts["Remainder"] = max(1 - sum(fractions.values()), 0)
    for (name, value), color in zip(parts.items(), colors):
        figure.add_bar(y=["Dry mass"], x=[100 * value], name=name, orientation="h",
                       marker_color=color, text=f"{100 * value:.3g}%" if value else "",
                       textposition="inside",
                       hovertemplate=f"{name}: %{{x:.3g}}%<extra></extra>")
    figure.update_layout(barmode="stack", height=150, margin=dict(l=0, r=0, t=0, b=0),
                         xaxis=dict(range=[0, max(100, 100 * sum(parts.values()))],
                                    ticksuffix="%"),
                         yaxis=dict(visible=False),
                         legend=dict(orientation="h", y=1.35, traceorder="normal"))
    return figure


def show_composition(fractions: dict) -> None:
    """The stacked bar and the normalised values."""
    st.plotly_chart(composition_figure(fractions), width="stretch",
                    key="composition_bar")
    total = sum(fractions.values())
    if total > 1 + 1e-6:
        st.error(f"The four fractions add up to {100 * total:.3g}% of dry mass. "
                 "They cannot exceed 100%.")
    elif total <= 0:
        st.error("At least one fraction must be above 0.")
    else:
        normalised = ", ".join(f"{FRACTION_NAMES[n].lower()} {100 * v / total:.3g}%"
                               for n, v in fractions.items())
        st.caption(f"Used in the model (divided by their sum of {100 * total:.3g}%): "
                   f"{normalised}.")


def _formula(params: SimulationParameters) -> str:
    cell = params.cell_properties
    return (f"\\mathrm{{CH}}_{{{float(cell.biomass_H):.3f}}}"
            f"\\mathrm{{O}}_{{{float(cell.biomass_O):.3f}}}"
            f"\\mathrm{{N}}_{{{float(cell.biomass_N):.3f}}}")


def _lumped(coefficients: dict) -> dict:
    """Coefficients by the species that are written, amino acids taken together."""
    values = {s: float(coefficients.get(s, 0.0)) for s in _SPECIES_NAMES if s != "AA"}
    values["AA"] = sum(float(coefficients.get(aa, 0.0)) for aa in _AMINO_ACIDS)
    return {s: values[s] for s in _SPECIES_NAMES}


def _anabolic(params: SimulationParameters) -> dict:
    """All anabolic coefficients of the parameters, by species."""
    return {name: float(value) for name, value in vars(params.anabolic_reaction).items()
            if not name.startswith("delta")}


def full_reaction(params: SimulationParameters) -> tuple[dict, float, dict, dict]:
    """The reaction per C-mol of cells at the maximum growth rate.

    Returns the anabolic coefficients, ``n`` (mol glucose catabolised per C-mol),
    the catabolic coefficients per glucose and the full reaction, which is
    ``anabolic + n * catabolic``.
    """
    model = StoichiometricModel(params)
    mu = float(params.cell_properties.mu_max)
    full = model._get_reaction_coefficients(mu)
    return (_lumped(model.anabolic_dict), model.cat_extent / mu,
            _lumped(model.catabolic_dict), _lumped(full))


def _equation(values: dict, biomass: str = "") -> str:
    """LaTeX reaction, reactants on the first line and products on the second."""
    def side(sign: int) -> str:
        terms = []
        for species, name in _SPECIES_NAMES.items():
            if sign * values.get(species, 0.0) > 1e-9:
                label = biomass if species == "DCM" else f"\\mathrm{{{name}}}"
                terms.append(f"{abs(values[species]):.3g}\\,{label}")
        return " + ".join(terms)

    return (r"\begin{aligned} &" + side(-1) + r" \\ &\quad \rightarrow " + side(1)
            + r"\end{aligned}")


_AA_NOTE = "AA stands for the 18 amino acids other than glutamine and glutamate."


def _fill(defaults: SimulationParameters, changes: dict, anabolic_box, power_box,
          catabolic_box, full_box) -> None:
    """Fill the reactions of the four steps into their places."""
    # Steps 1 and 2 do not depend on the catabolic choice, so they are shown
    # also when that choice gives no reaction.
    try:
        anabolic = defaults.create_modified_parameter_object(
            {p: v for p, v in changes.items() if p not in _CATABOLIC_PATHS})
        anabolic.validate()
    except (ParameterValidationError, ValueError, ZeroDivisionError) as error:
        anabolic_box.error(f"No anabolic reaction for these values: {error}")
        full_box.caption("Needs a reaction in step 1.")
        return
    M_X = float(anabolic.cell_properties.M_biomass)

    with anabolic_box:
        st.markdown("Anabolic reaction, per C-mol of cells")
        st.latex(_equation(_lumped(_anabolic(anabolic)), _formula(anabolic)))
        st.caption(f"Biomass molar mass {M_X:.4g} g/C-mol. {_AA_NOTE}")
        with st.expander("All anabolic coefficients"):
            before, now = _anabolic(defaults), _anabolic(anabolic)
            st.dataframe(
                [{"Species (mol per C-mol cells)": name, "Preset": f"{before[name]:.4g}",
                  "Now": f"{now[name]:.4g}"} for name in now if name != "DCM"],
                width="stretch", hide_index=True)

    cell = anabolic.cell_properties
    wet, dry = float(cell.wet_cell_mass), float(cell.dry_cell_mass)
    power = composition.maintenance_power(wet, dry, M_X)  # J/h per C-mol
    with power_box:
        st.latex(rf"P = 0.148 \cdot {wet * 1e12:.4g}^{{0.75}} = "
                 rf"{0.148 * (wet * 1e12) ** 0.75:.3g}\ \mathrm{{pW\ per\ cell}} = "
                 rf"{power / 1000:.3g}\ \mathrm{{kJ\,h^{{-1}}\ per\ C\text{{-}}mol}}")

    try:
        current = defaults.create_modified_parameter_object(changes)
        current.validate()
        anabolic_part, n, catabolic, full = full_reaction(current)
    except (ParameterValidationError, ValueError, ZeroDivisionError) as error:
        catabolic_box.error(f"No catabolic reaction for these values: {error}")
        full_box.caption("Needs a reaction in step 3.")
        return
    enthalpy = _enthalpy(current)

    with catabolic_box:
        if current.stoichiometry.catabolism.value == "measured_yields":
            _show_inference(current, catabolic)
        st.markdown("Catabolic reaction, per mol of glucose")
        st.latex(_equation(catabolic))
        st.caption(f"Reaction enthalpy {enthalpy:.4g} kJ per mol glucose.")

    mu = float(current.cell_properties.mu_max)
    with full_box:
        st.markdown("Catabolism that goes with one C-mol of cells, at the maximum growth "
                    "rate (set by the doubling time on the Growth and Inhibition tab)")
        st.latex(rf"n = \frac{{P}}{{\mu_{{max}}\,(-\Delta H_{{cat}})}} = "
                 rf"\frac{{{power / 1000:.3g}}}{{{mu:.3g} \cdot {-enthalpy:.4g}}} = "
                 rf"{n:.3g}\ \mathrm{{mol\ Glc\ per\ C\text{{-}}mol}}")
        st.markdown(f"Full reaction = anabolic + {n:.3g} × catabolic")
        st.latex(_equation(full, _formula(current)))
        st.dataframe(
            [{"Species (mol per C-mol cells)": "Cells" if s == "DCM" else s,
              "Anabolic": f"{anabolic_part[s]:.4g}",
              "n × catabolic": f"{n * catabolic[s]:.4g}",
              "Full": f"{full[s]:.4g}"} for s in _SPECIES_NAMES],
            width="stretch", hide_index=True)
        st.caption("Negative is used, positive is made. " + _AA_NOTE)
        before, now = _yields(defaults), _yields(current)
        st.markdown("Yields that follow, compared with the preset")
        st.dataframe(
            [{"Yield": name, "Preset": f"{before[name]:.4g}", "Now": f"{now[name]:.4g}"}
             for name in now], width="stretch", hide_index=True)


def _show_inference(params: SimulationParameters, catabolic: dict) -> None:
    """How the measured yields split into biomass synthesis and catabolism."""
    options = params.stoichiometry
    M_X = float(params.cell_properties.M_biomass)
    table = []
    for species, name, yield_ in (("Glc", "Glucose", options.Y_X_Glc),
                                  ("Gln", "Glutamine", options.Y_X_Gln)):
        total = M_X / (float(yield_) * composition.molar_mass(species))
        anabolic = -float(getattr(params.anabolic_reaction, species))
        table.append({"Use (mol per C-mol cells)": name, "Total, from the yield": f"{total:.4g}",
                      "Biomass synthesis": f"{anabolic:.4g}",
                      "Left for energy": f"{total - anabolic:.4g}"})
    st.dataframe(table, width="stretch", hide_index=True)
    st.caption(
        f"The ratio of the two rest amounts gives g = {-catabolic['Gln']:.3g} mol "
        f"glutamine per glucose. The energy balance then gives L = {catabolic['Lac']:.3g} "
        "mol lactate per glucose.")


def _enthalpy(params: SimulationParameters) -> float:
    model = StoichiometricModel(params)
    given = params.catabolic_reaction.delta_Hf
    if given is not None:
        return float(given)
    return model._calculate_dhf_from_stoich(model.catabolic_dict)


def _yields(params: SimulationParameters) -> dict:
    """Overall yields at the maximum growth rate."""
    model = StoichiometricModel(params)
    overall = model._get_reaction_coefficients(float(params.cell_properties.mu_max))
    M_X = float(params.cell_properties.M_biomass)
    glc = -overall["Glc"]
    return {
        "Dry cells per glucose (g/g)": M_X / (glc * composition.molar_mass("Glc")),
        "Dry cells per glutamine (g/g)": M_X / (-overall["Gln"] * composition.molar_mass("Gln")),
        "Lactate per glucose (mol/mol)": overall["Lac"] / glc,
        "Oxygen per glucose (mol/mol)": -overall["O2"] / glc,
        "Ammonia per glutamine (mol/mol)": overall["NH3"] / -overall["Gln"],
        "Glucose per 10⁹ cells (mmol)":
            glc / float(params.cell_properties.cells_per_mol) * 1e12,
    }
