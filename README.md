# AnimaKinetica

AnimaKinetica is a Python framework for mechanistic simulation of animal-cell-culture processes in stirred-tank, bubble-column, airlift, rocking-bag and shake-flask bioreactors. It models viable-cell growth, substrate uptake, lactate and ammonia formation, stoichiometric closure, gas transfer, pH control, feed and perfusion control, repeated cultivations, and process-level key performance indicators (KPIs).

The package is intended for bioprocess engineers and researchers who need reproducible, YAML-configured simulations of batch, fed-batch, chemostat, and perfusion operations.

> **Scope.** AnimaKinetica is a simulation and process-analysis tool. Model predictions depend on the selected kinetic, stoichiometric, control, and parameter assumptions; validate a configuration against relevant experimental data before using it for process decisions.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Simulation workflow](#simulation-workflow)
- [Process configurations](#process-configurations)
- [Kinetic and stoichiometric models](#kinetic-and-stoichiometric-models)
- [Parameters and YAML configuration](#parameters-and-yaml-configuration)
- [Results, KPIs, and exports](#results-kpis-and-exports)
- [Visualization](#visualization)
- [Optimization and sensitivity analysis](#optimization-and-sensitivity-analysis)
- [State variables and units](#state-variables-and-units)
- [Project layout](#project-layout)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [License](#license)

## Installation

AnimaKinetica requires Python 3.13 or later (supported up to Python 3.14.7).

The setup consists of two steps:
1. **Setting up an environment** (using Conda or Python `venv`)
2. **Installing the `animakinetica` package** (in standard or editable mode)

---

### Step 1: Create & Activate an Environment

Choose one of the two options below:

#### Option A: Conda Environment (Recommended)

Create an isolated environment with all third-party dependencies using the provided `environment.yml`:

```bash
# Clone the repository
git clone <repository-url>
cd animakinetica

# Create the conda environment
conda env create -f environment.yml

# Activate the environment
conda activate animakinetica_env
```

> **Note on automatic package installation in Conda**:
> By default, `environment.yml` includes `-e .` under the `pip:` section to install `animakinetica` automatically in editable mode upon creation. If you prefer a standard (non-editable) install or want to install the package manually, you can edit or remove that line in `environment.yml` before running `conda env create`.

#### Option B: Python Virtual Environment (`venv`)

Alternatively, create a standard Python virtual environment and install dependencies:

```bash
# Clone the repository
git clone <repository-url>
cd animakinetica

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # On Linux/macOS
# .venv\\Scripts\\Activate.ps1   # On Windows (PowerShell)

# Install third-party dependencies
pip install -r requirements.txt
```

---

### Step 2: Install `animakinetica`

If you did not have `environment.yml` install the package automatically (or if you are using `venv`), install `animakinetica` into your active environment in your preferred mode:

- **Standard Installation (Recommended for users):**
  Installs the package as a regular library.
  ```bash
  pip install .
  ```

- **Editable Installation (Recommended for developers/contributors):**
  Links directly to the local source code, allowing changes in `src/animakinetica/` to take effect immediately without reinstalling.
  ```bash
  pip install -e .
  ```

## Quick start

The following example runs a detailed stoichiometric fed-batch simulation. It composes a complete configuration from the base parameters, GFI cell and reaction definitions, and fed-batch settings.

```python
from animakinetica import (
    CellCultureSimulation,
    FeedStrategy,
    Kinetics,
    OperatingMode,
    SimulationParameters,
    StoichiometryMode,
)

params = SimulationParameters.load_parameters([
    "base_parameters",
    "stoichiometry/anab_GFI",
    "stoichiometry/cata_GFI",
    "cell_properties/cell_GFI",
    "operating_modes/fed_batch",
])

sim = CellCultureSimulation(
    parameters=params,
    kinetics=Kinetics.STOICHIOMETRIC,
    operating_mode=OperatingMode.FEDBATCH,
    feed_strategy=FeedStrategy.EXPONENTIAL,
    stoichiometry_mode=StoichiometryMode.CONSTANT,
)
data = sim.run_simulation(number_of_batches=1)

print(data.summary_stats["STY_kg_m3_day"])
data.plot_biomass_metabolites(batch_number=1).show()
```

`number_of_batches=1` reports literal totals for one logical batch. Without an explicit batch count or time limit, `run_simulation()` simulates a maximum-culture-age window and projects additive totals to the configured yearly uptime; see [Simulation workflow](#simulation-workflow).

## Simulation workflow

A simulation has five stages:

1. **Compose parameters.** Load `base_parameters` plus cell, stoichiometry, kinetic, and operating-mode YAML sections in order.
2. **Configure models.** Select a kinetic formulation, operating mode, compatible feed/perfusion strategies, gas controller, and stoichiometry policy.
3. **Integrate phases.** The engine solves the applicable ODE phases with `scipy.integrate.solve_ivp`, applying terminal depletion, safety, and transition events.
4. **Accumulate results.** Each logical batch is stored as `BatchData`; the full run is represented by `SimulationData`.
5. **Analyze outputs.** Inspect KPIs, detailed trajectories, CHON closure diagnostics, Plotly figures, and Excel/CSV/pickle exports.

### Repeated batches and yearly projection

`CellCultureSimulation.run_simulation()` supports repeated logical batches and inoculum carryover. For the default call, it runs for `min(max_culture_age, yearly_uptime)` and scales additive totals to the configured yearly uptime. Ratio KPIs, including STY and resource efficiencies, are unchanged by this projection.

Use an explicit horizon when literal rather than projected totals are required:

```python
# One explicitly requested logical batch.
data = sim.run_simulation(number_of_batches=1)

# A literal 30-day window (time is in hours).
data = sim.run_simulation(t_max_simulation=30 * 24)

# Simulate the entire configured yearly uptime rather than projecting.
data = sim.run_simulation(project_yearly=False)
```

The result contains both `projected_totals_stats` and `simulated_window_totals_stats`. `summary_stats` contains the reported KPI set derived from projected totals when projection is active.

### Detailed and performance modes

Use the default `performance_mode=False` for final studies, exports, mass-balance diagnostics, and detailed plots. It retains kinetic, controller, gas-transfer, pH, and yield histories.

Use `performance_mode=True` for high-throughput optimization and sensitivity studies. It relaxes solver tolerances and omits most detailed traces; batch-level kinetic, gas, pH, and stoichiometric-yield figures are consequently unavailable. Detailed results also require `store_batches=True`, which is the default for `run_simulation()`.

## Process configurations

The `OperatingMode` enum selects the phase sequence and material balances. Some modes require a feed and/or perfusion strategy.

| Operating mode | Description | Required settings |
| --- | --- | --- |
| `OperatingMode.BATCH` | Closed culture with no culture-medium feed or harvest. Acid/base pH additions can change volume. | None |
| `OperatingMode.BATCH_WITH_STARTUP_FEDBATCH` | A fresh vessel lifetime starts with a fed-batch fill, followed by batch-only cycles. | `FeedStrategy` |
| `OperatingMode.FEDBATCH` | Feed without harvest; working volume increases with culture-medium and pH-control additions. | `FeedStrategy` |
| `OperatingMode.CHEMOSTAT` | Fed-batch startup followed by constant-volume continuous operation. | `FeedStrategy`; `chemostat` parameters |
| `OperatingMode.PERFUSION` | Constant-volume medium exchange with cell retention. | `PerfusionStrategy`; `perfusion` parameters |
| `OperatingMode.CONCENTRATED_FEDBATCH` | Fed-batch phase followed by event-triggered perfusion. | `FeedStrategy`, `PerfusionStrategy` |
| `OperatingMode.CONTINUOUS_PERFUSION` | Fed-batch startup followed by continuous perfusion with configured bleed. | `FeedStrategy`, `PerfusionStrategy` |

### Phase transitions and terminal events

The engine automatically attaches relevant terminal events to each ODE phase. Standard safety and depletion events include glucose, glutamine, amino-acid, and oxygen depletion; pH deviation; minimum viable-cell density; viscosity limit; lactate and ammonia IC100 ceilings (not for a metabolite whose inhibition model is `"none"`); and, for fed-batch-derived phases, maximum reactor volume.

Optional process transitions are configured through YAML:

- `fed_batch.C_Glc_batch_trigger` prepends a batch phase and starts fed-batch when glucose falls to the trigger.
- `chemostat.Xv_chemostat_trig` switches the fed-batch startup to chemostat when viable-cell density rises to the trigger.
- `perfusion.C_Lac_pf_trig`, `perfusion.C_Amm_pf_trig`, or `perfusion.Xv_pf_trig` switch a concentrated fed-batch to perfusion.
- `perfusion.Xv_harvest_stop` can terminate concentrated-fed-batch perfusion after `perfusion.min_perfusion_runtime_h`.

### Feed strategies

`FeedStrategy` controls liquid feed for fed-batch-derived phases. All strategies cap the feed flow at `reactor.F_L_max`.

| Strategy | Control law | Key parameters |
| --- | --- | --- |
| `CONSTANT` | $F_L = F_{L0}$ | `fed_batch.F_L0_specific` |
| `EXPONENTIAL` | $F_L(t) = F_{L0}\exp(rt)$ | `fed_batch.F_L0_specific`, `fed_batch.r` |
| `LINEAR` | $F_L(t) = F_{L0} + \mathrm{feed\_slope}t$ | `fed_batch.F_L0_specific`, `fed_batch.feed_slope` |
| `CSFR` | $F_L = \mathrm{CSFR} X_v V$ | `fed_batch.CSFR` |
| `GLUCOSE_SETPOINT` | Algebraic glucose-balance control with optional proportional correction | `fed_batch.C_Glc_setpoint` and optional tuning fields |

For glucose-setpoint feed control, the nominal dilution rate is

$$
D_{\mathrm{alg}} = \frac{X_v q_{\mathrm{Glc}} + C_{\mathrm{Glc,set}}D_{\mathrm{base}}}
{C_{\mathrm{Glc,feed}} - C_{\mathrm{Glc,set}}}.
$$

The implementation applies a deadband, optional proportional correction, flow bounds, and optional slew-rate limit. The commanded feed is zero when the feed-to-setpoint denominator is too small.

### Perfusion strategies

`PerfusionStrategy` controls the culture-medium dilution rate for perfusion phases. Each strategy limits its command to `reactor.D_max`.

| Strategy | Description | Key parameters |
| --- | --- | --- |
| `CONSTANT` | Constant dilution rate. | `perfusion.D_baseline` |
| `TOXICITY_BASED_STEP` | One-way dilution-rate ratchet based on lactate/ammonia fractions of IC100. | `D_baseline`, `D_1_multiplier`, `D_2_multiplier` |
| `TOXICITY_BASED_PROPORTIONAL` | Baseline rate plus lactate and ammonia proportional terms. | `D_baseline`, `k_Lac`, `k_Amm` |
| `CSPR` | Cell-specific perfusion rate: $D = \mathrm{CSPR}X_v$. | `perfusion.CSPR` |
| `GLUCOSE_SETPOINT` | Algebraic glucose-balance dilution control with optional correction and slew limit. | `perfusion.C_Glc_setpoint` and optional tuning fields |

The toxicity step strategy only moves to higher steps during a phase. This ratchet behavior avoids rapid threshold switching near a toxicity limit.

### Cell size

Cell diameter is used for volume, never for mass: size predicts dry mass poorly and changes with growth rate (Frohlich, Harsini and Swartz, 2025), so `wet_cell_mass` and `dry_mass_fraction` are separate inputs.

- With `cell_properties.viscosity_limit_source` set to `"diameter"`, the run stops at `max_cell_volume_fraction / (π d³ / 6)` cells per litre instead of `X_viscosity_limit`. The default is `"supplied"`. The value in use is `cell_properties.Xv_limit`.
- `summary_stats["peak_cell_volume_fraction"]` reports the highest cell concentration times the volume of one cell. It changes no result.
- `cell_density` is only used in the dashboard, to compare the mass implied by size with the wet cell mass.

The supplied Humbird limit (350×10⁹ cells/L) with its 20 µm diameter corresponds to cells filling 147% of the volume, which is not possible. From the diameter, at 0.25, the limit is 60×10⁹ cells/L.

### Gas transfer and pH control

The oxygen controller calculates the oxygen-transfer rate needed for the dissolved-oxygen setpoint and raises one actuator after another until it is met. Actuators that are not in the cascade stay at their minimum. If demand exceeds the maximum, dissolved oxygen is allowed to fall.

| `GasController` | Order | Reactor types |
| --- | --- | --- |
| `CASCADE_N_FG_XO2` (default) | stirring, gas flow, O2 fraction | stirred tank |
| `CASCADE_N_FG` | stirring, gas flow | stirred tank |
| `CASCADE_FG_N_XO2` | gas flow, stirring, O2 fraction | stirred tank |
| `CASCADE_XO2_N_FG` | O2 fraction, stirring, gas flow | stirred tank |
| `CASCADE_FG_XO2`, `CASCADE_XO2_FG` | fixed stirring | stirred tank |
| `CASCADE_ROCK_ANGLE_XO2` (default) | rocking rate, angle, O2 fraction | rocking bag |
| `CASCADE_FG_XO2` (default), `CASCADE_XO2_FG` | gas flow and O2 fraction | bubble column, airlift |
| `FIXED` | nothing controlled | all; the only choice for a shake flask |

#### Reactor types

`reactor.type` is `stirred_tank` (default), `shake_flask`, `rocking_bag`, `bubble_column` or `airlift`. Load a file from `parameter_sets/reactors` after `base_parameters`:

```python
params = SimulationParameters.load_parameters([
    "base_parameters", "stoichiometry/anab_GFI", "stoichiometry/cata_GFI",
    "cell_properties/cell_GFI", "reactors/shake_flask",
])
sim = CellCultureSimulation(parameters=params)
```

| File | `kLa` model | Valid for |
| --- | --- | --- |
| (stirred tank) | van 't Riet; constants can be set with `gas_transfer.kla_coefficient`, `kla_power_exponent`, `kla_velocity_exponent` | see the note below |
| `shake_flask` | Meier et al. (2016), with the closure in series | batch and fed-batch, below 450 rpm |
| `rocking_bag_10L` | power law ([Frontiers 2025](https://doi.org/10.3389/fbioe.2025.1688774)) | 3 to 5 L, 17 to 31 rpm, 4 to 10 degrees |
| `rocking_bag_50L` | power law (same source) | 15 to 25 L, same rates and angles |
| `bubble_column` | bubble size model, `kLa = k_L 6 holdup / d_b` | bubbly flow, gas velocity below about 0.04 m/s |
| `airlift` | bubble size model with liquid circulation (Chisti et al.) | same, gas fully disengaging at the top |

Check before relying on results:

- The units of the Meier correlation were inferred from a secondary source. Verify them against the original paper.
- The rocking-bag headspace gas flow, the flask diameter, osmolality and pH tolerance are assumptions in the YAML files.
- The default stirred-tank settings lie below the power input and gas velocity of the data behind the van 't Riet correlation.

#### Gas balance

The gas phase is treated as well mixed, so O2 and CO2 transfer are limited by what the gas flow can carry, and the CO2 fraction is at most `1 - y_O2`. This applies to all reactor types. Setting `gas_transfer.gas_balance` to 0 uses the assumption that the gas keeps its inlet composition; a shake flask always uses the balance.

`gas_transfer.gas_phase` selects the gas composition used in the balance. With `well_mixed` (default) the gas has its outlet composition everywhere. With `plug_flow` (stirred tank, bubble column, airlift; the default in the last two) the mole fraction in the bubbles changes with height, which transfers more when the gas flow is limiting: `kla_eff = s * (1 - exp(-kla / s))`, where `s` is the capacity of the gas flow. Both assume a well-mixed liquid and a kLa and pressure that do not vary with height.

`pHControllerModel` regulates pH algebraically through gas-phase CO2, base addition, and acid addition within configured limits. Carbonate species are equilibrated algebraically; optional monoprotic non-carbonate buffers, such as phosphate or HEPES, are configured in `acid_base_properties.buffers` and tracked as additional ODE states.

## Kinetic and stoichiometric models

### Stoichiometric kinetics

`Kinetics.STOICHIOMETRIC` computes the specific growth rate from Monod limitation, inhibition, and optional lag, then derives substrate uptake and product formation from the yield vector supplied by `StoichiometricModel`.

The growth-rate framework uses the combined nutrient factor and inhibition factor:

$$
\mu = \max\left(\mu_{\max} \cdot NF \cdot IF - \mathrm{lag\_term}, 0\right).
$$

The nutrient factor combines glucose, glutamine, total amino acids excluding glutamine, and dissolved oxygen. The inhibition factor combines lactate, ammonia, oxygen, dissolved CO2, and osmolality. Lactate, ammonia, and osmolality inhibition selections can be supplied when constructing the simulation:

```python
sim = CellCultureSimulation(
    parameters=params,
    kinetics=Kinetics.STOICHIOMETRIC,
    inhibition_model_Lac="power_decay",
    inhibition_model_Amm="power_decay",
    inhibition_model_Osm="linear",
)
```

Supported forms are `"linear"`, `"exponential"`, `"hyperbolic"`, `"power_decay"`, and `"none"`. Each form uses its own constants, and only those:

| Form | Growth factor | Constants used |
| --- | --- | --- |
| `none` | $1$ (no inhibition) | none |
| `linear` | $1 - C/IC_{100}$ | `IC100_*` |
| `exponential` | $\exp(-C/IC_{50})$ | `IC50_*` |
| `hyperbolic` | $1/(1 + C/IC_{50})$ | `IC50_*` |
| `power_decay` | $\max(1 - C/IC_{100}, 0)^{\varphi}$ | `IC100_*`, `phi_power_decay_*` |

For osmolality, $C$ is the distance from `Osm_baseline_inhibition`, in either direction, and the IC values are absolute osmolalities. Ensure that the selected form's constants are present in the `kinetics` section.

Oxygen and dissolved CO2 have one form each, which can be switched off: `inhibition_model_O2` is `"hill"` (default) or `"none"`, and uses $IC_{50}^{n}/(IC_{50}^{n} + (C - C_{O_2,inh,min})^{n})$; `inhibition_model_CO2` is `"power"` (default) or `"none"`, and uses $1 - (C/IC_{100})^{n}$, so `IC50_CO2` is not used by the model.

Lactate and ammonia `IC100` values are terminal-event ceilings with every form except `"none"`, which also removes that stop condition. They scale the toxicity-based perfusion strategies with every form, `"none"` included.

### Stoichiometry modes

`StoichiometryMode` controls how yield coefficients are updated for stoichiometric kinetics.

| Mode | Behavior |
| --- | --- |
| `CONSTANT` | Calculates and caches yields at `cell_properties.mu_max`. |
| `DYNAMIC` | Recalculates yields at the current growth rate. |
| `EXCESS_COUPLED` | Updates catabolic stoichiometry from apparent catabolic yields provided by excess kinetics. |

The anabolic reaction contains biomass-growth stoichiometry. The catabolic reaction can be supplied as explicit coefficients or in yield-based form using `Y_Lac_Glc` and `Y_Gln_Glc`, from which a CHON-balanced catabolic reaction is derived.

### Stoichiometry from cell composition

The `stoichiometry` parameter section decides whether the two reactions are used as supplied or derived. The choices are independent, and the default for both is `"supplied"`.

| Parameter | Value | Meaning |
| --- | --- | --- |
| `anabolism` | `"supplied"` | `anabolic_reaction` as given. |
| | `"composition"` | Reaction, biomass formula and molar masses from the protein, lipid, carbohydrate and nucleic-acid fractions in `cell_properties`. |
| `catabolism` | `"supplied"` | `catabolic_reaction` as given. |
| | `"fixed_yields"` | Balanced from `Y_Lac_Glc` and `Y_Gln_Glc` (mol per mol glucose). Left out, they are taken from the supplied reaction. |
| | `"measured_yields"` | Both yields inferred from `Y_X_Glc`, `Y_X_Gln` (g dry cells per g) and `td_measured` (h). |

```python
params = SimulationParameters.load_parameters([
    "base_parameters", "cell_properties/cell_GFI",
    "stoichiometry/anab_GFI", "stoichiometry/cata_GFI",
])
derived = params.create_modified_parameter_object({
    "stoichiometry.anabolism": "composition",
    "stoichiometry.catabolism": "measured_yields",
    "cell_properties.lipid_fraction": 0.20,
})
```

With a derived option, `anabolic_reaction`, `catabolic_reaction` and the biomass values in `cell_properties` hold the derived numbers, so exports and pickles record what was simulated. Changing an option back to `"supplied"` on the same object restores the supplied values. A file saved from a derived object keeps the derived numbers, not the earlier supplied ones.

#### Method

Everything is per C-mol of dry cells, counting C, H, O and N.

1. **Composition.** The four fractions are divided by their sum, `w_i = f_i / Σf_j`. Ash, minerals and small molecules are assumed to have the same composition as the whole cell.
2. **Model compounds.** Lipid is palmitate (C16H32O2), carbohydrate CH2O, nucleic acid C9.5H10.75O7N3.75, and protein 20 amino acids in fixed mole fractions, minus one water per residue. Their mass-weighted elements give the biomass formula and its molar mass `M_X`.
3. **Biomass synthesis.** One reaction per macronutrient, added together. Lipid and carbohydrate come from glucose. Each nitrogen of the nucleic acid comes from a glutamine that leaves as glutamate. Protein takes up its amino acids and releases water. Glucose follows from the electron balance; CO2 and water close the element balances.
4. **Energy metabolism.** Per mol glucose, with lactate yield `L` and glutamine yield `g`:
   `Glc + g Gln + (6 + 4.5g − 3L) O2 → L Lac + 2g NH3 + (6 + 5g − 3L) CO2 + (6 + 2g − 3L) H2O`
5. **Measured yields.** The measured total use per C-mol biomass is `M_X / (Y_X · M_substrate)`. Subtracting the use for biomass synthesis leaves the catabolic use of glucose (`r`) and glutamine (`g·r`). `L` then follows from the energy balance `ΔH_cat(L, g) = −P / (μ r)`, with `μ = ln 2 / td_measured` and the maintenance power `P = 0.148 · WCM^0.75` pW per cell (wet mass in pg).

**Worked example (GFI).** `Y_X_Glc = 0.471`, `Y_X_Gln = 1.979`, `td_measured = 18` with the GFI composition give `g = 0.137` and `L = 0.832`, the reaction in `stoichiometry/cata_GFI.yaml`.

#### Limits

- The GFI yields are averages over studies on several animal cell lines, not one measurement at one growth rate. The 18 h used with them is an assumption (the middle of the report's 12–24 h range).
- The inferred lactate yield depends strongly on `td_measured`: the same GFI yields give about 1.07 at 15 h, 0.83 at 18 h and 0.35 at 24 h, and no possible reaction at 36 h. `td_measured` is therefore separate from the culture's `cell_properties.td`.
- Inputs that leave no substrate for energy, or need a lactate yield outside `0 … 2 + 5g/3`, raise `ParameterValidationError`.
- The amino-acid profile and model compounds are the same for every cell. Sulfur is not counted.
- Excess kinetics takes its catabolism from the kinetics, so `catabolism` does not apply to it.

#### Sources

The method follows Humbird (2021), with data sources as named in the composition-stoichiometry workbook.

- Humbird, D. (2021). Scale-up economics for cultured meat. *Biotechnology and Bioengineering*. <https://pmc.ncbi.nlm.nih.gov/articles/PMC8362201>
- Frohlich, B., Harsini, F., and Swartz, E. (2025). *Optimizing cultivated meat techno-economics: Cell growth modeling review and recommendations.* Washington D.C.: Good Food Institute. <https://doi.org/10.62468/xcjx6040>. Source of the GFI composition (CHO data of Széliová et al. 2020) and biomass yields (Tables 3.5a and 3.5b).
- Xie and Zhou, in Ozturk and Hu: amino-acid profile of 207 proteins.
- Xiu et al. (1999): nucleic-acid formula.
- Burnham, A. K. (2010). Estimating the heat of formation of foodstuffs and biomass.
- Battley, E. H. (1998). *Thermochimica Acta* 326, 7–15.
- Formation enthalpies and Gibbs energies of small molecules: Alberty, eQuilibrator, Atkins.

### Excess kinetics

`Kinetics.EXCESS` models overflow metabolism: when glucose or glutamine is plentiful, cells take up more than growth needs and burn the excess incompletely, to lactate and ammonia. It uses empirical glucose and glutamine excess-rate terms to derive apparent catabolic glucose, glutamine, and lactate fluxes. Lactate has no data of its own. Under glucose limitation it is 0.5 mol per mol of the glucose burned for growth (an assumption), at glucose saturation 2 mol per mol of the glucose-driven catabolic uptake at the maximum growth rate, and in between it follows the saturation curve of the excess glucose uptake. The full derivation is in the `ExcessKineticModel` docstring and on the dashboard. These terms are feasibility-clamped and passed to the stoichiometric model, which reconstructs a full atom-balanced rate set including oxygen, carbon dioxide, amino acids, ammonia, metabolic water, and heat.

Excess kinetics requires an `excess_kinetics` parameter section and an anabolic reaction. The simulation automatically forces `StoichiometryMode.EXCESS_COUPLED`; a separate catabolic-reaction file is not required for this mode. The two apparent yields set only the composition of the catabolic reaction. How much catabolism goes with the cells still follows from the maintenance power, with the enthalpy of the current reaction; a `delta_Hf` in a loaded catabolic file is not used.

In the dashboard, choose *Excess kinetics* under *Energy metabolism* on the *Cell Composition and stoichiometry* tab.

```python
params = SimulationParameters.load_parameters([
    "base_parameters",
    "stoichiometry/anab_GFI",
    "cell_properties/cell_GFI",
    "excess_kinetics/excess_kinetics_adjusted",
    "operating_modes/fed_batch",
])

sim = CellCultureSimulation(
    parameters=params,
    kinetics=Kinetics.EXCESS,
    operating_mode=OperatingMode.FEDBATCH,
    feed_strategy=FeedStrategy.GLUCOSE_SETPOINT,
)
```

## Parameters and YAML configuration

`SimulationParameters` is the configuration root. It stores each scalar as a `Parameter` object containing a display name, raw value, and unit. Numeric operations are supported, but use `float(parameter)` or `parameter.value` when an explicit scalar is preferred.

### Parameter-file composition

`SimulationParameters` provides modular loading using bundled standard configurations, user-defined custom YAML files, or a mix of both. Files in a list are merged in sequence, with later files overwriting matching sections or individual parameter fields. If no file in the list provides all core mandatory sections, the bundled `base_parameters` template is automatically prepended.

- **Standard bundled configurations**: Names without directory prefixes or `.yaml` extensions (e.g. `"base_parameters"`, `"cell_properties/cell_GFI"`, `"operating_modes/fed_batch"`) resolve automatically from the package's internal `config/parameter_sets/` directory.
- **Custom configurations**: User-defined YAML files can be supplied as `pathlib.Path` objects, relative paths (`"./my_params.yaml"`), or absolute paths (`"/path/to/my_params.yaml"`).
- **Mixed configurations**: You can compose a baseline using standard bundled modules and selectively patch or override specific sections with custom YAML files.

```python
from pathlib import Path
from animakinetica import SimulationParameters

# Mixing standard bundled templates with custom user parameter files:
params = SimulationParameters.load_parameters([
    "base_parameters",                        # Standard bundled base template
    "stoichiometry/anab_GFI",                 # Standard bundled anabolic stoichiometry
    "cell_properties/cell_GFI",               # Standard bundled cell properties
    Path("./custom_feed_strategy.yaml"),      # Custom user file (overwrites fed_batch section)
    "/absolute/path/to/custom_reactor.yaml",  # Custom user file (overwrites reactor section)
])
```

Common standard bundled sources include:

| Directory or file | Content |
| --- | --- |
| `base_parameters.yaml` | Required shared medium, acid/base, kinetics, reactor, initial-condition, schedule, and gas-transfer settings. |
| `stoichiometry/` | Anabolic and catabolic reaction parameter sets. |
| `cell_properties/` | Cell-line composition, mass, doubling time, and viability settings. |
| `excess_kinetics/` | EXCESS-model parameter sets. |
| `operating_modes/fed_batch.yaml` | Feed composition and feed-strategy settings. |
| `operating_modes/chemostat.yaml` | Chemostat dilution, feed composition, and transition setting. |
| `operating_modes/perfusion.yaml` | Separator, perfusion feed, strategy, bleed, and trigger settings. |
| `buffers/` | Optional parameter updates for non-carbonate buffers. |

### Accessing and modifying values

Use dotted paths to retrieve parameter objects and raw values:

```python
parameter = params["reactor.DO_setpoint"]
do_setpoint = params.get_parameter_value("reactor.DO_setpoint")

trial_params = params.create_modified_parameter_object({
    "reactor.DO_setpoint": 0.015,
    "fed_batch.C_Glc_setpoint": 6.0,
})
```

`create_modified_parameter_object()` creates an independent deep copy and recomputes dependent fields. Construct a new `CellCultureSimulation` from that copy because models cache parameter values during initialization. This is the recommended route for scenario analysis, optimization, and sensitivity studies. Direct assignment through `set_parameter_value()` does not recompute derived quantities; call `recompute_derived_parameters()` afterward if direct mutation is necessary.

Derived values include `cell_properties.mu_max`, cell dry mass, reactor working volumes, `reactor.F_L_max`, `reactor.D_max`, and `fed_batch.F_L0`.

Save a complete parameter configuration under the default parameter-set directory with:

```python
params.save_parameters(
    "my_parameter_set",
    description="Adjusted glucose setpoint scenario",
    overwrite=True,
)
```

## Results, KPIs, and exports

`run_simulation()` returns a `SimulationData` object and also assigns it to `sim.data`.

- `SimulationData.batches` contains one `BatchData` object per logical batch.
- `SimulationData.summary_stats` contains principal KPIs.
- `SimulationData.projected_totals_stats` contains additive totals at the reported projection horizon.
- `SimulationData.simulated_window_totals_stats` contains unprojected totals from the literal integration window.

Use one-based batch identifiers in public methods:

```python
batch = data.get_batch(1)
summary = data.get_summary_stats_df()
batch_table = data.get_batch_df(1)
cultivation_table = data.get_cultivation_summary_df()
```

### Key performance indicators

| Summary key | Meaning |
| --- | --- |
| `total_DCM_harvested_kg` | Productive dry cell mass harvested, excluding non-harvested cell losses. |
| `total_WCM_harvested_kg` | Productive wet cell mass harvested, excluding non-harvested cell losses. |
| `STY_kg_m3_day` | Harvested dry biomass per reactor volume and cultivation time. |
| `STY_WCM_kg_m3_day` | Harvested wet cell mass per reactor volume and cultivation time. |
| `medium_conversion_efficiency_m3_kg` | Total culture-medium input per harvested dry biomass (m³/kg DCM; lower is better). |
| `medium_conversion_efficiency_m3_kg_WCM` | Total culture-medium input per harvested wet cell mass (m³/kg WCM; lower is better). |
| `protein_conversion_efficiency_kg_kg` | Glutamine plus amino-acid input per harvested biomass protein (kg/kg; lower is better). |
| `feed_conversion_efficiency_kg_kg` | Glucose, glutamine, and amino-acid input per harvested dry biomass (kg/kg; lower is better). |
| `feed_conversion_efficiency_kg_kg_WCM` | Glucose, glutamine, and amino-acid input per harvested wet cell mass (kg/kg; lower is better). |
| `batch_time_range_h` | Difference between the longest and shortest batch duration. |

Additional totals include medium, base and acid additions; inlet, outlet, and net amounts for glucose, glutamine, amino acids, lactate, ammonium, oxygen, and total dissolved carbon; metabolic water and heat; cultivation time; batch count; and termination diagnostics.

WCM metrics supplement the DCM-based process metrics; they do not alter the
DCM basis used by kinetic, stoichiometric, and CHON-balance calculations. WCM
is calculated from `cell_properties.wet_cell_mass`. For a fixed
`dry_mass_fraction`, WCM mass and WCM STY are DCM values divided by that
fraction, while WCM conversion costs are DCM conversion costs multiplied by
it. No WCM protein-conversion KPI is reported because `protein_fraction` is
defined on a dry-mass basis; reconstructing protein through WCM would give the
same value as `protein_conversion_efficiency_kg_kg`.

### CHON closure diagnostics

`SimulationData` provides complementary CHON elemental-balance diagnostics:

- integrated stoichiometric closure from simulated reaction rates;
- external process-boundary closure from input and output streams;
- the difference between these two bases.

These reports require stored detailed traces and the parameter set used for the simulation. They are included in Excel export by default when available.

### Export data and parameter files

Export Excel or CSV data with optional parameter and pickle companions:

```python
from animakinetica.core.simulation_data import get_script_export_dir

output = sim.data.save(
    "fedbatch_results",
    file_format="excel",
    include_parameters=True,
    include_pickle=True,
    overwrite=True,
)

# Store a campaign result next to the calling script.
output = sim.data.save(
    "fedbatch_results",
    export_dir=get_script_export_dir(),
    overwrite=True,
)
```

With timestamps enabled (the default), exports are grouped in `export/simulations/<name>_<timestamp>/`. Excel exports can include metadata, summary statistics, projected and simulated-window totals, CHON closure reports, cultivation summaries, and time-series batch sheets. CSV export produces the corresponding tables as individual files.

`sim.save(...)` delegates the tabular export and, by default, serializes the complete `CellCultureSimulation` object. Use it when the saved object should later support optimization or sensitivity analysis without reinitialization.

### Pickle persistence

Pickles preserve nested objects and NumPy arrays. Load only files from trusted sources.

```python
from animakinetica.core.simulation import CellCultureSimulation
from animakinetica.core.simulation_data import SimulationData

# Complete simulation: models, configuration, and data.
sim.save_pickle("fedbatch_simulation", overwrite=True)
loaded_sim = CellCultureSimulation.load_pickle("fedbatch_simulation")

# Results only: batches, data tables, and parameter configuration.
sim.data.save_pickle("fedbatch_results", overwrite=True)
loaded_data = SimulationData.load_pickle("fedbatch_results")
```

Bare pickle names are searched recursively below the default export directory; if multiple names match, the newest file is selected.

## Visualization

Plot functions return Plotly `Figure` objects. Call `.show()` to display a figure or `.write_html(...)` to create an interactive HTML file.

```python
data.plot_biomass_metabolites(batch_number=1).show()
data.plot_growth(batch_number=1).show()
data.plot_metabolism(batch_number=1).show()
data.plot_volume_feed(batch_number=1).show()
data.plot_gas_transfer(batch_number=1).show()
data.plot_pH_control(batch_number=1).show()
data.plot_kinetics(batch_number=1).show()
data.plot_stoichiometric_yields(batch_number=1).show()
data.plot_response_curves(batch_number=1).show()
data.plot_excess_kinetic_rates(batch_number=1).show()  # Kinetics.EXCESS only

data.plot_cumulative_harvest(max_batches=5).show()
data.plot_cumulative_medium_use(max_batches=5).show()
data.plot_cumulative_base_use(max_batches=5).show()
data.plot_cumulative_gas_use(max_batches=5).show()
data.plot_cumulative_heat(max_batches=5).show()
data.plot_balances(max_batches=5).show()
```

`plot_response_curves` shades the range each batch visited on the curves of the kinetic model. `plot_excess_kinetic_rates` shows the empirical excess-kinetics rates that set the catabolic yield ratios; they need not add up to the uptake rates the model used.

`SimulationData.plot_all(individual_batch=1, max_batches_to_plot=5)` returns the standard collection of available batch-level and campaign-level figures. `BatchData` also exposes direct batch plotting shortcuts, for example `batch.plot_kinetic_rates()`.

### Reactor schematic

`draw_reactor_setup` draws the modelled reactor, its flows, and its control order as an SVG image. It accepts a simulation, a result, or a parameter set with an operating mode, and shows only the parts that the model uses. Cylindrical vessels keep their proportions, except very slim or wide ones.

```python
from pathlib import Path
from animakinetica.analysis import draw_reactor_setup

Path("reactor.svg").write_text(draw_reactor_setup(sim), encoding="utf-8")
```

Detailed controller and kinetic figures require stored batches (`store_batches=True`). Plots can also be imported directly from `animakinetica.analysis` when a functional rather than object-oriented interface is preferred.

## Optimization and sensitivity analysis

### Parameter optimization

`OptimizationManager` optimizes one or more `summary_stats` keys using `scipy.optimize.differential_evolution`. Productivity KPIs are maximized, while registered input-per-product conversion ratios are minimized. The search bounds are read from `config/optimization_config/`.

Run the baseline simulation before using baseline objective normalization:

```python
from pathlib import Path
from animakinetica.analysis import OptimizationManager

sim = CellCultureSimulation(
    parameters=params,
    kinetics=Kinetics.STOICHIOMETRIC,
    operating_mode=OperatingMode.FEDBATCH,
    feed_strategy=FeedStrategy.EXPONENTIAL,
    performance_mode=True,
)
sim.run_simulation()

optimizer = OptimizationManager(sim, opt_config_file="default_optimization")
optimizer.optimize_parameters(
    objectives=["STY_kg_m3_day", "feed_conversion_efficiency_kg_kg"],
    weights=[0.7, 0.3],
    workers=1,
    normalize_objectives=True,
)

comparison = optimizer.compare_performance()
optimizer.save_opt_parameters(
    Path("config/parameter_sets/optimized_fedbatch.yaml"),
    overwrite=True,
)
```

Optimization candidates are evaluated as temporary simulations. Failed integrations, invalid objective values, and hard operational validity violations receive penalties. `optimize_parameters()` accepts `maxiter`, `popsize`, and `tol` to set the search budget. When omitted, they follow the baseline's `performance_mode`: a small budget for `True`, a larger one for `False`. Set `polish=False` to skip the final local refinement, which can take much of the run time in small optimizations.

On Windows, use the usual `if __name__ == "__main__":` guard when invoking parallel optimization from a script. `workers=-1` requests available CPUs; unsafe nested multiprocessing contexts fall back to serial evaluation.

### One-at-a-time sensitivity analysis

`SensitivityAnalyzer` perturbs each selected dotted parameter path independently around a completed baseline.

```python
from animakinetica.analysis import SensitivityAnalyzer

analyzer = SensitivityAnalyzer(
    simulation=sim,
    sensitivity_params=[
        "cell_properties.td",
        "kinetics.K_Glc",
        "reactor.DO_setpoint",
    ],
)

# Validity-only sweep.
analyzer.run_sensitivity_analysis(
    perturbation=0.2,
    n_points=11,
    create_plots=False,
)

# Optional objective aggregation.
analyzer.run_sensitivity_analysis(
    objectives=["STY_kg_m3_day", "feed_conversion_efficiency_kg_kg"],
    obj_weights=[0.7, 0.3],
    perturbation=0.2,
    n_points=11,
    create_plots=False,
)

individual, normalized, tornado = analyzer.create_sensitivity_plots(
    summary_stat="STY_kg_m3_day"
)
```

`n_points` must be odd and at least three so that the unmodified baseline factor is included. Failed temporary runs remain identifiable in stored sweep results and sensitivity plots.

## State variables and units

The core ODE state order is:

| Index | Symbol | Meaning | Unit |
| ---: | --- | --- | --- |
| 0 | `Xv` | Viable cell density | cells/L |
| 1 | `C_Glc` | Glucose concentration | mmol/L |
| 2 | `C_Gln` | Glutamine concentration | mmol/L |
| 3 | `C_Lac` | Lactate concentration | mmol/L |
| 4 | `C_Amm` | Ammonia concentration | mmol/L |
| 5 | `V` | Culture volume | L |
| 6 | `C_O2` | Dissolved oxygen concentration | mmol/L |
| 7 | `C_CT` | Total dissolved carbon concentration | mmol/L |
| 8 | `C_H` | Hydrogen-ion concentration | mol/L |
| 9 | `C_Na` | Sodium concentration from chemical addition | mmol/L |
| 10 | `C_AA` | Total amino acids excluding glutamine | mmol/L |
| 11 | `C_Osm_bg` | Background osmolality | mOsm |
| 12+ | `C_buffer_i` | Optional non-carbonate buffer total concentrations | mmol/L |

Specific rates use `1/h` for `mu` and `mmol/(cell h)` for substrate uptake and product formation. Gas transfer uses `1/h` for $k_La$, `mmol/(L h)` for OTR/CTR, rpm for agitation, and vvh for gas flow. Internal time is hours.

## Project layout

```text
animakinetica/
├── export/
│   └── simulations/               # Default simulation export location
├── src/animakinetica/
│   ├── config/                    # Bundled optimization & parameter sets
│   │   ├── optimization_config/   # Differential-evolution bounds
│   │   └── parameter_sets/        # Base and modular YAML parameter sets
│   ├── core/                      # Simulation orchestration, parameters, results, I/O
│   ├── models/                    # Kinetics, stoichiometry, ODEs, controllers, events
│   └── analysis/                  # Optimization, sensitivity, Plotly visualization
└── test/                          # Automated tests (test_*.py) and validation notebooks
```

The notebooks in `test/` exercise stoichiometry, buffer behavior, each operating mode, visualizations, persistence, export, mass balance, and optimization. They are practical references for additional workflows.

## Limitations

- The liquid is well mixed in all reactors. The bubble-column and airlift `k_L`, bubble size and geometry are uncalibrated assumptions.
- The non-carbonate buffer model supports monoprotic equilibria. Model multiprotic buffers as separate relevant equilibria if appropriate.
- Temperature effects and cell-death mechanisms beyond configured viability events are not represented by the current kinetic framework.
- Schema validation infrastructure exists, but detailed schema validation is not currently invoked by parameter loading.
- The automated tests cover a short run of each operating mode; validate scientific changes against the relevant test or literature-validation notebooks as well.

## Contributing

1. Create a feature branch.
2. Keep YAML parameter paths, units, and public APIs consistent with package conventions.
3. Run the automated tests with `pip install -e ".[test]"` and `pytest`.
4. Run relevant notebooks in `test/` and verify affected exports, closures, or figures.
5. Submit a pull request that describes the scientific and software impact of the change.

## Authors and affiliation

**Ben Tumulero**  
Delft University of Technology, Bioprocess Engineering Section

## Zenodo Snapshots
1. **v1.1.1** -[![DOI](https://zenodo.org/badge/1363731709.svg)](https://doi.org/10.5281/zenodo.23339283)


## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
