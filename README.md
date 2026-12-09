# SiteModel

Operational and investment model of a renewable fuel plant (electrolyser + Haber-Bosch
ammonia) in Portugal. A plant is defined by a layout workbook, and agents in a
Gymnasium environment operate it day by day against historical or simulated
prices and wind/solar availability.

## Setup

Python 3.12+ (developed on 3.14).

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; source .venv/bin/activate elsewhere
pip install -r requirements-dev.txt
```

The optimisation models use SCIP (bundled with `pyscipopt`) by default. Gurobi is
optional, see `requirements.txt`. Downloading new ENTSO-E data needs an API token in
the `ENTSOE_API_TOKEN` environment variable. The cached data in
`historical_data/clean_dataframes/` is enough to run everything else.

Run scripts from the repository root, since paths are resolved relative to the working directory:

```bash
python backcasting_scripts/run_receding_horizon_agent.py
```

## Layout

| Folder | Contents |
|---|---|
| `common_scripts/` | Plant definition (`RFP_initialization.py`), agent base class and `train()` loop, solver setup, utilities |
| `model_scripts/` | Environments (`environment.py`), hourly Pyomo models (`hourly_models.py`), heuristic and RL agents, capacity planning |
| `data_scripts/` | ENTSO-E data loader and the stochastic forecaster/simulator (`data_generator_v3.py`; `v2` is still used by the environment) |
| `create_scripts/` | Fitting the plant models and forecasters, and generating forecasts and scenarios into `scenario_data/` |
| `main_scripts/`, `backcasting_scripts/`, `contract_design/` | Experiment entry points |
| `evaluation_scripts/` | Experiment summaries and plots |
| `setup_files/` | Plant layout workbooks (`article.xlsx`, ...) and capacity-planning results per layout |
| `historical_data/` | Input data; see `historical_data/readme.md` |
| `models/` | Fitted plant models (`plant_models/`) and trained agents (`rl_models/`) |
| `tests/` | Regression tests |
| `scraps/` | Files no script currently reads, kept at their original relative path until reviewed |
| `*_old/` | Legacy code, still imported by a few evaluation scripts |

Not tracked: `scenario_data/` (generated forecasts and scenarios), `simulations/` and
`experiments/` (run outputs), `run_profiles/`, `docs/` (papers, posters, meeting notes).

## Generated data

Backcasting experiments read daily forecasts from `scenario_data/Historicals/<forecaster>/`:

1. `create_scripts/create_plant_sim_models.py` and `create_emissions_intensity_mapper.py`
   fit the system-to-asset and emission-factor models into `models/plant_models/`.
2. `create_scripts/forecast_2025.py` trains the forecaster and writes `forecast_<day>.csv`
   and `long-term-sim_<day>.csv` for 2025.

## Tests

```bash
pytest -m regression                     # about 30 s
pytest -m regression --update-baselines  # accept new results, then review the diff
```

The regression test refits the plant models, generates three days of seeded forecasts with
`forecast_2025.py`, and runs four agents on them. It compares the results with the baselines
in `tests/regression/baselines/`. Run it before and after every refactoring step.
