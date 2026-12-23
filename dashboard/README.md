# AnimaKinetica Data Dashboard

A standalone [Streamlit](https://streamlit.io) app for running cell-culture
simulations and exploring their results. The dashboard is a **pure consumer** of the
`animakinetica` package — it uses only the public API and contains no library
code. Pages live in `dashboard/views/` (rendered as in-app tabs by `app.py`).

## Features

- **Optimization**: after a new simulation, the Optimization tab can vary medium,
  feed, and perfusion settings within limits you set. It warns when no tested
  combination met the package's process criteria.
- **New simulation**: set up the process in the Setup tab, select **Run
  simulation** in the sidebar, and download the Excel, parameter, and pickle
  export as a zip file.
- **Setup tab**: choose the reactor, operating mode, and duration under
  Reactor & operation, the gas control cascade and gas transfer model under
  Gas and pH, and the strategies under Fed-batch and Perfusion. Choosing a reactor sets its values to
  the defaults for that type; a rocking bag also asks for the bag size, which
  selects the kLa correlation. Only the parameters
  that act in that process are offered, with sliders for bounded values, each
  with a number box beside it that holds the same value, and
  derived numbers such as volumes and % air saturation. In a shake flask, the incubator CO2
  and the total carbonate of the medium each carry a message with its equilibrium pH with the gas. It
  warns when that falls outside a range you choose (7.0 to 7.6 at first) and gives the CO2 and
  carbonate ranges that would put it inside (`views/balance.py`). A table lists what
  differs from the preset. There are two independent
  presets. The growth preset (Growth and Inhibition tab) sets the doubling time, cell size
  and density, and the lowest and highest cell concentration. The stoichiometry preset
  (composition tab) sets the composition, biomass formula, cell mass and both reactions.
  Each changes to "Custom" when one of its values is edited. The growth tab selects
  the inhibition model for lactate, ammonia and osmolality, or "No
  inhibition", and can switch oxygen and CO2 inhibition off. Each
  Monod constant and inhibitor has a response curve beside it that follows the
  inputs without running a simulation. The growth-rate
  equation and each factor are shown as LaTeX; a factor that is switched off
  leaves the equation: each selector shows
  the growth-factor equation and offers only the constants that model uses. The limits of the form are not validated ranges. The
  package rejects physically impossible values.
- **Excess kinetics**: one of the choices under *Energy metabolism*, a way to model
  overflow metabolism. It makes the
  lactate and glutamine yields follow the glucose and glutamine concentrations
  during a run, with a choice of measured data sets, and shows both yields and the
  full reaction at chosen concentrations. A stacked chart splits the apparent
  glucose, lactate and glutamine rates into their limited and excess parts, with
  each half-saturation constant marked.
- **Reactor view**: a collapsible panel above the tabs draws the modelled reactor
  with its flows, gas supply, and control order. For a new simulation it follows
  the Setup choices and marks changed values in red; for a saved result it shows
  the settings of that result. The drawing can be downloaded as SVG.
- **Saved results**: loads `SimulationData` pickles produced by
  `sim.data.save(...)` / `sim.data.save_pickle(...)` (also accepts full
  `CellCultureSimulation` pickles) and delegates all plotting to the
  package's Plotly visualizations.
- **Graceful degradation**: pages check capability flags, so
  pickles without detailed traces render placeholders instead of
  crashing.

### Pages

The Overview, Single Batch, and Full Cultivation tabs separate single-batch
(intra-batch) views from cumulative, process-level (multi-batch) views.

| Tab | Sub-tab | Content |
|---|---|---|
| Setup | Growth and Inhibition | Growth preset, growth, nutrient limitation, inhibition, cell size and limits |
| Setup | Cell Composition and stoichiometry | The full reaction built in four steps: biomass synthesis (anabolic), cell mass and maintenance power, energy metabolism (catabolic), and the sum of the two. Only the inputs of the chosen options are shown |
| | Reactor & operation | Reactor, operating mode, duration, schedule, vessel |
| | Gas and pH | Gas control cascade, gas transfer model and values, gas supply, pH |
| | Medium | Starting medium |
| | Feed, Perfusion | Strategy, operation, and medium formulation, when the operating mode uses them |
| Overview | — | KPI cards, summary statistics table |
| Single Batch | Cells and growth | Cell density, growth rate, nutrient and inhibition factors |
| | Nutrients and metabolites | Concentrations with specific uptake, production, and gas-exchange rates |
| | Volume and flows | Volume, inflows, and continuous outflows |
| | Oxygen, mixing and heat | Dissolved O₂, transfer against demand, kLa, stirring, power, gas supply, heat |
| | CO₂, pH and osmolality | pH, CO₂ production against removal, dissolved carbon, osmolality, base/acid |
| | Stoichiometry | Yields, as a table when constant |
| | Response curves | Kinetic response curves, shaded over the range the batch visited |
| Full Cultivation | Batch comparison | Bars per batch and summary table |
| | Profiles | Campaign profiles with a variable picker |
| | Harvest and losses | Harvested and lost biomass, outlet volumes |
| | Resource use | Cumulative medium, base, gas, and heat |
| | Balances | Inlet, outlet, and net amount per compound |
| | CHON closure | Interactive CHON closure computation |

Every input has hover text (the ? icon) saying what the value does in the
model; the texts are in `views/help.py`.

Cell concentrations are shown in 10⁹ cells/L, with the equivalent wet (WCM) and
dry (DCM) cell matter in g/L.

Shaded backgrounds in the Single Batch figures mark the cultivation phases.
Dotted lines in the Full Cultivation figures mark batch ends.

## Setup

```bash
# 1. Using conda 
conda install streamlit

# 2. Using pip
pip install streamlit

```

## Usage

From the repository root:

```bash
streamlit run dashboard/app.py
```

To run a simulation, keep **New simulation** selected in the sidebar, adjust the
settings in the Setup tab, and select **Run simulation**. The results fill the same tabs as a
saved file.

To open a saved result:

1. In the sidebar, select **Saved pickle**.
2. Set the search directory and pick a result file. Pickles saved by
   `sim.data.save()` or `save_pickle()` are found recursively.

The browser version (`build_web.py`) offers a file upload instead. A server does
not, because opening a pickle can run code.

## Notes

- Detailed controller/kinetic traces require a simulation run with
  `store_batches=True` (the default); pickles without them show placeholders on
  the Oxygen, mixing and heat, CO₂, pH and osmolality, Stoichiometry, and CHON
  closure sub-tabs, and leave out the rate and factor panels elsewhere.
- CHON closure additionally requires the parameter set on the loaded data
  (`include_parameters=True` during export, the default).
