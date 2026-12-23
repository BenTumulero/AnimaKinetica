# AnimaKinetica: instructions for AI agents

AnimaKinetica simulates animal-cell cultivation in stirred-tank bioreactors (TU Delft, Bioprocess Engineering). It covers proliferation only; differentiation and further cell-culture stages are possible later extensions. Shake flasks, rocking bags, bubble columns and airlifts are selected with `reactor.type`.

`README.md` is the reference for the public API, parameters, KPIs, units and state variables. Check names against the source before you use them. Do not copy API details into this file.

## Set up and test

```bash
pip install -e ".[test]"   # Python 3.13; conda users: environment.yml
pytest                      # a few seconds; runs every operating mode
```

- The notebooks in `test/` are the detailed validation. Run the ones that cover your change. `4.1_optimization_test.ipynb` takes much longer than the others.
- Notebook outputs and `dist/` are committed on purpose. Do not strip or delete them, and do not re-save a notebook unless its content should change.
- `test_operating_modes.py` holds reference KPIs. If a change moves them, say so and explain why; update them only when the model change is intended.

## Where things are (`src/animakinetica/`)

| Path | Content |
| --- | --- |
| `core/simulation.py` | `CellCultureSimulation`: phases, events, repeated batches, KPIs |
| `core/simulation_data.py` | `BatchData`, `SimulationData`: results, CHON closure, export |
| `core/parameters.py` | `SimulationParameters`, YAML loading, derived parameters |
| `models/` | Kinetics, stoichiometry, ODE systems, feed, perfusion, gas and pH control, events |
| `analysis/` | Optimization, sensitivity, Plotly figures |
| `config/` | Bundled parameter sets and optimization bounds (YAML) |

`dashboard/` is a separate Streamlit app that reads saved results; it holds no simulation code.

## Rules that are easy to break

- **Pass arguments to `CellCultureSimulation` by keyword.** The third positional argument is `gas_controller`, not `operating_mode`.
- **Match file-name case in parameter names** (`cell_GFI`, not `Cell_GFI`). Windows ignores case; Linux does not.
- **Do not change parameters of an existing simulation.** Models cache values at construction. Use `params.create_modified_parameter_object({...})` and build a new simulation.
- **Set the source parameter, not the derived one:** `cell_properties.td` rather than `mu_max`, `fed_batch.F_L0_specific` rather than `F_L0`.
- **The ODE state order is fixed and indexed by number in many files.** Append new states; do not reorder. Buffer states start at index 12.
- **Units are h, L, cells/L and mmol/L.** The exception is `C_H`, in mol/L.
- **`Kinetics.EXCESS` always uses `StoichiometryMode.EXCESS_COUPLED`,** whatever mode you pass.
- **`performance_mode=True` drops the detailed traces** that most plots and the CHON closure need.
- **Keep the CHON balances closed.** After changing kinetics, stoichiometry or flows, check both `compute_stoichiometric_closure()` and `compute_boundary_closure()`.

## Adding an operating mode

Update `OperatingMode` and `create_ode_systems()` in `models/odesystems.py`; the mode sets, `_build_phase_events()` and `_get_phase_names_for_current_batch()` in `core/simulation.py`; a YAML file in `config/parameter_sets/operating_modes/` if it needs parameters; a case in `test/test_operating_modes.py`; and the README table.

## Conventions

- NumPy-style docstrings that state units.
- The package version is set only in `src/animakinetica/__init__.py`; `pyproject.toml` reads it from there.
- Check `git status` before editing, and leave uncommitted work intact.
