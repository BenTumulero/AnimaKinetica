# AnimaKinetica Data Dashboard

A standalone [Streamlit](https://streamlit.io) app for exploring exported
cell-culture simulation results. The dashboard is a **pure consumer** of the
`animakinetica` package — it uses only the public API and contains no library
code. Pages live in `dashboard/views/` (rendered as in-app tabs by `app.py`).

## Features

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
| | Oxygen and mixing | Dissolved O₂, stirring, power, gas supply | Placeholder (traces not in export) |
| | CO₂, pH and osmolality | pH, CO₂, dissolved carbon, osmolality, base/acid | Placeholder (traces not in export) |
| | Stoichiometry | Yields, as a table when constant | Placeholder (traces not in export) |
| Full Cultivation | Batch comparison | Bars per batch and summary table | Bars per batch and summary table |
| | Profiles | Campaign profiles with a variable picker | Placeholder (figure needs pickle) |
| | Harvest | Cumulative harvest figure | Placeholder (figure needs pickle) |
| | Resource use | Cumulative medium, base, and gas use | Placeholder (figure needs pickle) |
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

1. In the sidebar, keep the **Pickle** backend.
2. Set the search directory (defaults to `export/simulations/`).
3. Pick a result file — pickles saved by `sim.data.save()` (inside
   timestamped export folders) or `save_pickle()` are found recursively.

## Notes

- Detailed controller/kinetic traces require a simulation run with
  `store_batches=True` (the default); pickles without them show placeholders on
  the Oxygen and mixing, CO₂, pH and osmolality, Stoichiometry, and CHON
  closure sub-tabs, and leave out the rate and factor panels elsewhere.
- CHON closure additionally requires the parameter set on the loaded data
  (`include_parameters=True` during export, the default).
