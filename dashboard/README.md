# AnimaKinetica Data Dashboard

A standalone [Streamlit](https://streamlit.io) app for running cell-culture
simulations and exploring their results. The dashboard is a **pure consumer** of the
`animakinetica` package — it uses only the public API and contains no library
code. Pages live in `dashboard/views/` (rendered as in-app tabs by `app.py`).

## Features

- **Optimization**: after a new simulation, the Optimization tab can vary medium,
  feed, and perfusion settings within limits you set. It warns when no tested
  combination met the package's process criteria.
- **New simulation**: set the operating mode, cell parameter set, strategies, and
  key cell, reactor, medium, feed, and perfusion parameters in the sidebar, run
  the simulation, and download the Excel, parameter, and pickle export as a zip
  file. The form limits its inputs to values the model can handle; these limits
  are not validated ranges. The package itself does not check parameter values.
- **Pickle backend**: loads `SimulationData` pickles produced by
  `sim.data.save(...)` / `sim.data.save_pickle(...)` (also accepts full
  `CellCultureSimulation` pickles) and delegates all plotting to the
  package's Plotly visualizations.
- **Excel backend**: loads `.xlsx` workbooks produced by
  `sim.data.save(file_format="excel")`. Provides KPI cards (metric labels
  are mapped back to canonical summary-stat keys), cultivation summary,
  per-batch state trajectories (Plotly Express), and the raw CHON closure
  report sheets. Controller/kinetic panels degrade gracefully with
  informative placeholders.
- **Graceful degradation**: pages check capability flags, so
  pickles without detailed traces and Excel exports render
  placeholders instead of crashing.

### Pages

The Overview, Single Batch, and Full Cultivation tabs separate single-batch
(intra-batch) views from cumulative, process-level (multi-batch) views.

| Tab | Sub-tab | Pickle backend | Excel backend |
|---|---|---|---|
| Overview | — | KPI cards, summary statistics table | KPI cards (label→key mapped), summary table |
| Single Batch | Cells and growth | Cell density, growth rate, nutrient and inhibition factors | Cell density |
| | Nutrients and metabolites | Concentrations with specific uptake, production, and gas-exchange rates | Concentrations |
| | Volume and flows | Volume, inflows, and continuous outflows | Volume |
| | Oxygen, mixing and heat | Dissolved O₂, transfer against demand, kLa, stirring, power, gas supply, heat | Placeholder (traces not in export) |
| | CO₂, pH and osmolality | pH, CO₂ production against removal, dissolved carbon, osmolality, base/acid | Placeholder (traces not in export) |
| | Stoichiometry | Yields, as a table when constant | Placeholder (traces not in export) |
| | Response curves | Kinetic response curves, shaded over the range the batch visited | Placeholder (needs pickle) |
| Full Cultivation | Batch comparison | Bars per batch and summary table | Bars per batch and summary table |
| | Profiles | Campaign profiles with a variable picker | Placeholder (figure needs pickle) |
| | Harvest and losses | Harvested and lost biomass, outlet volumes | Placeholder (figure needs pickle) |
| | Resource use | Cumulative medium, base, gas, and heat | Placeholder (figure needs pickle) |
| | Balances | Inlet, outlet, and net amount per compound | Placeholder (figure needs pickle) |
| | CHON closure | Interactive CHON closure computation | Raw closure report sheets |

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
settings, and select **Run simulation**. The results fill the same tabs as a
saved file.

To open a saved result:

1. In the sidebar, select **Saved pickle** or **Saved Excel**. Excel workbooks
   can also be uploaded; pickles cannot, because opening one can run code.
2. Set the search directory (defaults to `export/simulations/`).
3. Pick a result file — pickles saved by `sim.data.save()` (inside
   timestamped export folders) or `save_pickle()` are found recursively.

## Notes

- Detailed controller/kinetic traces require a simulation run with
  `store_batches=True` (the default); pickles without them show placeholders on
  the Oxygen, mixing and heat, CO₂, pH and osmolality, Stoichiometry, and CHON
  closure sub-tabs, and leave out the rate and factor panels elsewhere.
- CHON closure additionally requires the parameter set on the loaded data
  (`include_parameters=True` during export, the default).
