"""Derive metabolic stoichiometry from the macronutrient composition of a cell.

Everything here is per C-mol of dry cell mass, on a C, H, O, N basis.

Anabolism (biomass synthesis)
-----------------------------
1. The protein, lipid, carbohydrate and nucleic-acid mass fractions are divided
   by their sum, ``w_i = f_i / sum(f_j)``. What is left of the dry mass (ash,
   minerals, small molecules) is assumed to have the same composition as the
   whole, so it does not dilute the biomass formula.
2. Each macronutrient is represented by one model compound
   (:data:`MACRONUTRIENT_FORMULAS`; protein from :data:`PROTEIN_AMINO_ACIDS`).
   The mass-weighted elemental composition gives the biomass formula and its
   C-mol mass ``M_X``. A macronutrient needs ``w_i * M_X / M_i`` C-mol per
   C-mol biomass.
3. One reaction is balanced per macronutrient and the four are added:

   - lipid and carbohydrate: glucose follows from the degree-of-reduction
     (electron) balance, CO2 and H2O close the carbon and hydrogen balances;
   - nucleic acid: every nitrogen atom is taken from a glutamine, which leaves
     as glutamate; glucose covers the electrons, CO2 and H2O close the rest;
   - protein: each amino acid is taken up in its mole fraction and one water is
     released per residue.

Catabolism (energy metabolism), per mol glucose
-----------------------------------------------
The lactate and glutamine yields ``Y_Lac/Glc`` and ``Y_Gln/Glc`` fix the
reaction through the C, H, O and N balances
(:meth:`~animakinetica.models.stoichiometry.StoichiometricModel._atom_balance_catabolic`).
They are either given, or derived from measured biomass yields
(:func:`catabolic_yields_from_measured`):

1. overall glucose and glutamine use per C-mol biomass is ``M_X / (Y * M_substrate)``;
2. subtracting the anabolic use leaves the catabolic use; glucose gives the
   catabolic requirement ``r`` and the ratio gives ``Y_Gln/Glc``;
3. ``r`` must deliver the maintenance power ``P`` at the growth rate ``mu`` of
   the measurement, so ``dH_cat = -P / (mu * r)``;
4. ``dH_cat`` is linear in ``Y_Lac/Glc``, which is therefore solved directly.

``P`` follows West's allometric relation, ``P = 0.148 * WCM**0.75`` (pW per cell,
wet cell mass in pg).

References
----------
The method follows Humbird (2021), with the data sources named in the
AnimaKinetica composition-stoichiometry workbook.

- Humbird, D. (2021). Scale-up economics for cultured meat. Biotechnology and
  Bioengineering. https://pmc.ncbi.nlm.nih.gov/articles/PMC8362201
- Frohlich, B., Harsini, F., and Swartz, E. (2025). Optimizing cultivated meat
  techno-economics: Cell growth modeling review and recommendations. Washington
  D.C.: Good Food Institute. https://doi.org/10.62468/xcjx6040. The GFI preset
  takes from it the composition (46 % protein, 14 % lipid, 12 % nucleic acids,
  2 % carbohydrate of dry mass; CHO data of Szeliova et al. 2020) and the biomass
  yields on glucose (0.471 g/g, Table 3.5a) and glutamine (1.979 g/g, Table 3.5b).
  Both yields are averages over studies on several animal cell lines, not one
  measurement at one growth rate, so the doubling time used with them (18 h, the
  middle of the report's 12-24 h range) is an assumption.
- Xie and Zhou, in Ozturk and Hu: amino-acid profile of 207 proteins.
- Xiu et al. (1999): nucleic-acid formula.
- Burnham, A. K. (2010). Estimating the heat of formation of foodstuffs and
  biomass.
- Battley, E. H. (1998). Thermochimica Acta 326, 7-15: entropy of formation.
- Formation enthalpies and Gibbs energies of the small molecules: Alberty,
  eQuilibrator, Atkins and Burnham, as selected in the workbook.

Limits
------
Sulfur is not counted, so the molar masses of cysteine and methionine are low.
The amino-acid profile and the four model compounds are the same for every cell.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

from .stoichiometry import StoichiometricModel

__all__ = [
    "normalise_composition",
    "derive_anabolism",
    "catabolic_reaction_from_yields",
    "catabolic_yields_from_measured",
    "maintenance_power",
    "molar_mass",
]

_ELEMENTS = ("C", "H", "O", "N")

# Atomic masses [g/mol], as in the workbook.
_ATOMIC_MASS = {"C": 12.011, "H": 1.0079, "O": 15.9994, "N": 14.0067}


def _formula(C: float, H: float, O: float, N: float) -> Dict[str, float]:
    return {"C": C, "H": H, "O": O, "N": N}


def _molar_mass(formula: Dict[str, float]) -> float:
    return sum(formula[e] * _ATOMIC_MASS[e] for e in _ELEMENTS)


def _reduction_degree(formula: Dict[str, float]) -> float:
    return 4 * formula["C"] + formula["H"] - 2 * formula["O"] - 3 * formula["N"]


def _per_cmol(formula: Dict[str, float]) -> Dict[str, float]:
    return {e: formula[e] / formula["C"] for e in _ELEMENTS}


# Model compounds, written per C-mol.
MACRONUTRIENT_FORMULAS = {
    "lipid": _per_cmol(_formula(16, 32, 2, 0)),             # palmitate (Humbird)
    "carbohydrate": _per_cmol(_formula(1, 2, 1, 0)),        # glucose unit, CH2O (Humbird)
    "nucleic_acid": _per_cmol(_formula(9.5, 10.75, 7, 3.75)),  # Xiu et al. (1999)
}

# Small molecules: formula, formation enthalpy and Gibbs energy [kJ/mol].
_SPECIES: Dict[str, Tuple[Dict[str, float], float, float]] = {
    "Glc": (_formula(6, 12, 6, 0), -1262.19, -915.9),       # Alberty
    "O2": (_formula(0, 0, 2, 0), -11.7, 16.4),              # Alberty
    "NH3": (_formula(0, 3, 0, 1), -80.29, -26.5),           # Alberty
    "CO2": (_formula(1, 0, 2, 0), -413.8, -385.98),         # Atkins
    "H2O": (_formula(0, 2, 1, 0), -285.83, -237.19),        # Alberty
    "Lac": (_formula(3, 6, 3, 0), -686.64, -516.72),        # Alberty
    # Amino acids. dHf: Alberty or the Burnham correlation; dGf: Alberty or eQuilibrator.
    "Ala": (_formula(3, 7, 2, 1), -554.8, -371.0),
    "Arg": (_formula(6, 14, 2, 4), -433.7113072, -229.2),
    "Asn": (_formula(4, 8, 3, 2), -766.09, -525.93),
    "Asp": (_formula(4, 7, 4, 1), -943.41, -695.88),
    "Cys": (_formula(3, 7, 2, 1), -430.2687196, -338.82),
    "Gln": (_formula(5, 10, 3, 2), -805.0, -528.02),
    "Glu": (_formula(5, 9, 4, 1), -979.89, -697.47),
    "Gly": (_formula(2, 5, 2, 1), -523.0, -379.91),
    "His": (_formula(6, 9, 2, 3), -334.1263992, -179.8),
    "Ile": (_formula(6, 13, 2, 1), -527.5290544, -343.9),
    "Leu": (_formula(6, 13, 2, 1), -643.37, -352.25),
    "Lys": (_formula(6, 14, 2, 2), -514.9503992, -303.8),
    "Met": (_formula(5, 11, 2, 1), -495.1089428, -502.92),
    "Phe": (_formula(9, 11, 2, 1), -400.4622628, -207.1),
    "Pro": (_formula(5, 9, 2, 1), -439.0271612, -285.6),
    "Ser": (_formula(3, 7, 3, 1), -603.0622396, -510.87),
    "Thr": (_formula(4, 9, 3, 1), -635.4823512, -529.3),
    "Trp": (_formula(11, 12, 2, 2), -405.2, -114.7),
    "Tyr": (_formula(9, 11, 3, 1), -573.2557828, -370.7),
    "Val": (_formula(5, 11, 2, 1), -611.99, -358.65),
}

# Mole fraction of each amino acid in cell protein (Xie and Zhou, 207 proteins).
PROTEIN_AMINO_ACIDS = {
    "Arg": 0.047188755020080325, "Cys": 0.028112449799196786,
    "Gln": 0.0391566265060241, "His": 0.021084337349397592,
    "Ile": 0.04618473895582329, "Lys": 0.07028112449799197,
    "Met": 0.01706827309236948, "Phe": 0.035140562248995984,
    "Thr": 0.06024096385542169, "Trp": 0.011044176706827311,
    "Tyr": 0.035140562248995984, "Val": 0.06927710843373494,
    "Ala": 0.09036144578313253, "Asn": 0.044176706827309245,
    "Asp": 0.055220883534136546, "Glu": 0.06224899598393575,
    "Gly": 0.07530120481927711, "Leu": 0.07530120481927711,
    "Pro": 0.04618473895582329, "Ser": 0.071285140562249,
}


def _protein_residue() -> Dict[str, float]:
    """Formula of the average amino-acid residue in protein (water removed)."""
    residue = {e: sum(x * _SPECIES[aa][0][e] for aa, x in PROTEIN_AMINO_ACIDS.items())
               for e in _ELEMENTS}
    residue["H"] -= 2
    residue["O"] -= 1
    return residue


def molar_mass(species: str) -> float:
    """Molar mass [g/mol] of a small molecule or amino acid (sulfur not counted)."""
    return _molar_mass(_SPECIES[species][0])


def _biomass_formation(formula: Dict[str, float]) -> Tuple[float, float]:
    """Formation enthalpy and Gibbs energy of biomass [kJ/C-mol].

    Enthalpy from the Burnham (2010) mass correlation, entropy from
    Battley (1998).
    """
    C, H, O, N = (formula[e] for e in _ELEMENTS)
    enthalpy = (19.7 * C * 12.011 / 10 - 278.2 * H * 1.00794 / 10
                - 108 * O * 15.9994 / 10 + 29 * N * 14.00674 / 10)
    entropy = -0.813 * (C * 5.74 + H * 65.342 + O * 102.569 + N * 95.805)  # J/K
    return enthalpy, enthalpy - 298.15 * entropy / 1000


def normalise_composition(protein: float, lipid: float, carbohydrate: float,
                          nucleic_acid: float) -> Dict[str, float]:
    """Divide the four dry-mass fractions by their sum.

    Raises
    ------
    ValueError
        If a fraction is negative, all are zero, or they add up to more than 1.
    """
    fractions = {"protein": float(protein), "lipid": float(lipid),
                 "carbohydrate": float(carbohydrate),
                 "nucleic_acid": float(nucleic_acid)}
    if any(not math.isfinite(f) or f < 0 for f in fractions.values()):
        raise ValueError("Composition fractions must be 0 or larger.")
    total = sum(fractions.values())
    if total <= 0:
        raise ValueError("At least one composition fraction must be larger than 0.")
    if total > 1 + 1e-6:
        raise ValueError(f"Protein, lipid, carbohydrate and nucleic acid fractions add "
                         f"up to {total:.4g}; they cannot exceed 1.")
    return {name: value / total for name, value in fractions.items()}


def derive_anabolism(protein: float, lipid: float, carbohydrate: float,
                     nucleic_acid: float) -> Dict[str, object]:
    """Anabolic reaction and biomass properties for a macronutrient composition.

    Parameters
    ----------
    protein, lipid, carbohydrate, nucleic_acid : float
        Mass fractions of dry cell mass. Their sum may be below 1.

    Returns
    -------
    dict
        ``reaction``: coefficients [mol per C-mol biomass] with negative values
        consumed, including ``DCM`` = 1; ``biomass``: C, H, O, N per C-mol;
        ``M_biomass``, ``M_protein``: C-mol masses [g/C-mol];
        ``M_AAs_ex_glutamine``: lumped amino-acid mass [g/mol], used in mass
        balances only; ``delta_Hf``, ``delta_Gf``: reaction values [kJ/C-mol].
    """
    w = normalise_composition(protein, lipid, carbohydrate, nucleic_acid)
    residue = _protein_residue()
    compounds = dict(MACRONUTRIENT_FORMULAS, protein=_per_cmol(residue))

    element_mass = {
        e: sum(w[name] * compounds[name][e] * _ATOMIC_MASS[e] / _molar_mass(compounds[name])
               for name in w)
        for e in _ELEMENTS}
    moles = {e: element_mass[e] / _ATOMIC_MASS[e] for e in _ELEMENTS}
    biomass = {e: moles[e] / moles["C"] for e in _ELEMENTS}
    M_biomass = _molar_mass(biomass)
    # C-mol of each macronutrient per C-mol biomass.
    amount = {name: w[name] * M_biomass / _molar_mass(compounds[name]) for name in w}

    reaction = {name: 0.0 for name in _SPECIES if name not in ("O2", "NH3", "Lac")}
    glucose = _SPECIES["Glc"][0]
    gamma_glc = _reduction_degree(glucose)

    for name in ("lipid", "carbohydrate"):
        formula, n = compounds[name], amount[name]
        glc = n * _reduction_degree(formula) / gamma_glc
        co2 = glc * glucose["C"] - n * formula["C"]
        reaction["Glc"] -= glc
        reaction["CO2"] += co2
        reaction["H2O"] += (glc * glucose["H"] - n * formula["H"]) / 2

    # Nucleic acid: one glutamine per N, returned as glutamate.
    formula, n = compounds["nucleic_acid"], amount["nucleic_acid"]
    gln = n * formula["N"]
    glc = n * _reduction_degree(formula) / gamma_glc  # Gln and Glu have equal reduction degree
    reaction["Glc"] -= glc
    reaction["Gln"] -= gln
    reaction["Glu"] += gln
    exchanged = {e: (glc * glucose[e] + gln * _SPECIES["Gln"][0][e]
                     - gln * _SPECIES["Glu"][0][e] - n * formula[e]) for e in _ELEMENTS}
    reaction["CO2"] += exchanged["C"]
    reaction["H2O"] += exchanged["H"] / 2

    residues = amount["protein"] / residue["C"]
    for amino_acid, fraction in PROTEIN_AMINO_ACIDS.items():
        reaction[amino_acid] -= fraction * residues
    reaction["H2O"] += residues

    lumped = [aa for aa in PROTEIN_AMINO_ACIDS if aa != "Gln" and reaction[aa] != 0]
    lumped_total = sum(reaction[aa] for aa in lumped)
    if lumped_total != 0:
        M_AAs = sum(reaction[aa] * _molar_mass(_SPECIES[aa][0]) for aa in lumped) / lumped_total
    else:  # no protein and no nucleic acid: fall back to the protein profile
        M_AAs = (sum(x * _molar_mass(_SPECIES[aa][0]) for aa, x in PROTEIN_AMINO_ACIDS.items()
                     if aa != "Gln") / (1 - PROTEIN_AMINO_ACIDS["Gln"]))

    biomass_Hf, biomass_Gf = _biomass_formation(biomass)
    delta_Hf = biomass_Hf + sum(nu * _SPECIES[s][1] for s, nu in reaction.items())
    delta_Gf = biomass_Gf + sum(nu * _SPECIES[s][2] for s, nu in reaction.items())
    reaction["DCM"] = 1.0

    return {
        "reaction": reaction,
        "biomass": biomass,
        "M_biomass": M_biomass,
        "M_protein": _molar_mass(compounds["protein"]),
        "M_AAs_ex_glutamine": M_AAs,
        "delta_Hf": delta_Hf,
        "delta_Gf": delta_Gf,
    }


def catabolic_reaction_from_yields(Y_Lac_Glc: float, Y_Gln_Glc: float) -> Dict[str, float]:
    """Balanced catabolic reaction per mol glucose, with its dHf and dGf [kJ/mol].

    Raises
    ------
    ValueError
        If a yield is negative or the balance would need O2 production or CO2,
        NH3 or water uptake.
    """
    if Y_Lac_Glc < 0 or Y_Gln_Glc < 0:
        raise ValueError("Catabolic lactate and glutamine yields must be 0 or larger.")
    reaction = StoichiometricModel._atom_balance_catabolic(float(Y_Lac_Glc), float(Y_Gln_Glc))
    tolerance = 1e-9
    if reaction["O2"] > tolerance or min(reaction["CO2"], reaction["H2O"]) < -tolerance:
        raise ValueError(
            f"Catabolic yields Y_Lac/Glc = {Y_Lac_Glc:.3g} and Y_Gln/Glc = {Y_Gln_Glc:.3g} "
            "give a negative O2 uptake or CO2 or water production.")
    for index, key in ((1, "delta_Hf"), (2, "delta_Gf")):
        reaction[key] = sum(nu * _SPECIES[s][index] for s, nu in reaction.items()
                            if s in _SPECIES)
    return reaction


def maintenance_power(wet_cell_mass: float, dry_cell_mass: float, M_biomass: float) -> float:
    """Maintenance power per C-mol biomass [J/h], from West's relation.

    Parameters
    ----------
    wet_cell_mass, dry_cell_mass : float
        Cell masses [g/cell].
    M_biomass : float
        C-mol mass of biomass [g/C-mol].
    """
    power_per_cell = 0.148 * (wet_cell_mass * 1e12) ** 0.75  # pW
    return power_per_cell * 3600 / (dry_cell_mass * 1e12) * M_biomass


def catabolic_yields_from_measured(
    Y_X_Glc: float, Y_X_Gln: float, td: float, *,
    anabolic_Glc: float, anabolic_Gln: float, M_biomass: float, power: float,
) -> Tuple[float, float]:
    """Catabolic ``(Y_Lac/Glc, Y_Gln/Glc)`` from measured biomass yields.

    Parameters
    ----------
    Y_X_Glc, Y_X_Gln : float
        Measured dry biomass yields on glucose and glutamine [g/g].
    td : float
        Doubling time at which the yields were measured [h].
    anabolic_Glc, anabolic_Gln : float
        Anabolic uptake [mol per C-mol biomass], positive numbers.
    M_biomass : float
        C-mol mass of biomass [g/C-mol].
    power : float
        Maintenance power [J/h per C-mol], see :func:`maintenance_power`.

    Raises
    ------
    ValueError
        If the data leave no catabolic glucose or glutamine use, or would need a
        lactate yield that no balanced reaction can have.
    """
    if min(Y_X_Glc, Y_X_Gln, td) <= 0:
        raise ValueError("Measured biomass yields and their doubling time must be larger than 0.")
    catabolic_glc = M_biomass / (Y_X_Glc * _molar_mass(_SPECIES["Glc"][0])) - anabolic_Glc
    catabolic_gln = M_biomass / (Y_X_Gln * _molar_mass(_SPECIES["Gln"][0])) - anabolic_Gln
    if catabolic_glc <= 0:
        raise ValueError(f"The biomass yield on glucose ({Y_X_Glc:.3g} g/g) is higher than "
                         "biosynthesis alone allows, which leaves no glucose for energy.")
    if catabolic_gln < 0:
        raise ValueError(f"The biomass yield on glutamine ({Y_X_Gln:.3g} g/g) is higher than "
                         "biosynthesis alone allows.")
    Y_Gln_Glc = catabolic_gln / catabolic_glc
    target = -power / (math.log(2) / td * catabolic_glc) / 1000  # kJ per mol glucose

    def enthalpy(Y_Lac_Glc: float) -> float:
        reaction = StoichiometricModel._atom_balance_catabolic(Y_Lac_Glc, Y_Gln_Glc)
        return StoichiometricModel._calculate_dhf_from_stoich(reaction)

    at_zero = enthalpy(0.0)
    Y_Lac_Glc = (target - at_zero) / (enthalpy(1.0) - at_zero)
    highest = 2 + 5 * Y_Gln_Glc / 3
    if not 0 <= Y_Lac_Glc <= highest:
        raise ValueError(
            f"These measured yields and doubling time would need a lactate yield of "
            f"{Y_Lac_Glc:.3g} mol/mol glucose; it must lie between 0 and {highest:.3g}.")
    return Y_Lac_Glc, Y_Gln_Glc
