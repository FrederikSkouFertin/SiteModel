"""End-to-end regression test of the backcasting pipeline on a short window.

1. Refit the plant models with the create_scripts/ fitting code and check they match the
   committed pickles in models/plant_models/.
2. Generate forecasts and a long-term simulation with create_scripts/forecast_2025.py
   (seeded, 3 days in January 2025) and compare them with the committed baselines.
3. Run each agent in the backcast environment on those forecasts and compare its
   per-step rewards and actions with the committed baselines.

Run all:            pytest -m regression
Accept new results: pytest -m regression --update-baselines   (then review the diff in git)
"""
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.regression

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = Path(__file__).parent / "baselines"
FORECAST_BASELINE_DIR = BASELINE_DIR / "forecasts"
AGENT_BASELINE_DIR = BASELINE_DIR / "agents"

SEED = 0
START = pd.Timestamp("2025-01-01 00:00", tz="UTC")
N_DAYS = 3
FORECAST_HORIZON = 96             # as in forecast_2025.py
SIMULATION_HORIZON = 7 * 24       # forecast_2025.py uses 8760; a week covers the test episode
TRAINING_HORIZON = 0              # hours on top of one year of training data
PLANNING_HORIZON = 48
FORECASTER_TYPE = "_regression_test"
# Env and agents read forecasts from scenario_data/Historicals/<forecaster_type>/ relative
# to the working directory; scenario_data/ is git-ignored.
FORECAST_DIR = REPO_ROOT / "scenario_data" / "Historicals" / FORECASTER_TYPE

FORECAST_ATOL = 2e-3              # CSVs are written with 3 decimals
AGENT_RTOL, AGENT_ATOL = 1e-6, 1e-6


def _seed():
    np.random.seed(SEED)
    random.seed(SEED)


def _update(request) -> bool:
    return request.config.getoption("--update-baselines")


# --------------------------------------------------------------------------- fixtures

@pytest.fixture(scope="session")
def historical_data():
    from data_scripts.data_loader import HistoricalData
    return HistoricalData(start=pd.Timestamp("20150101", tz="UTC"), end=pd.Timestamp("20251231", tz="UTC"),
                          country_code="PT", server="ENTSOE")


@pytest.fixture(scope="session")
def generated_forecasts(historical_data):
    from create_scripts.forecast_2025 import run_online_forecasting

    shutil.rmtree(FORECAST_DIR, ignore_errors=True)
    end = START + pd.Timedelta(hours=N_DAYS * 24 - 1)
    df_online = historical_data.data.loc[START:end]
    _seed()
    run_online_forecasting(historical_data,
                           output_dirs=[FORECAST_DIR.as_posix()],
                           training_horizon=TRAINING_HORIZON,
                           last_insample_time=START - pd.Timedelta(hours=1),
                           df_online=df_online,
                           forecast_horizon=FORECAST_HORIZON,
                           simulation_horizon=SIMULATION_HORIZON,
                           verbose=False)
    yield FORECAST_DIR
    shutil.rmtree(FORECAST_DIR, ignore_errors=True)
    for parent in (FORECAST_DIR.parent, FORECAST_DIR.parent.parent):  # only if the test created them
        try:
            parent.rmdir()
        except OSError:
            break


@pytest.fixture(scope="session")
def short_history(tmp_path_factory):
    """backcasting_timeseries.csv cut to the test window, so the episode ends after N_DAYS."""
    df = pd.read_csv(REPO_ROOT / "historical_data/clean_dataframes/backcasting_timeseries.csv",
                     index_col=0, parse_dates=True)
    df.index = df.index.tz_localize(None)
    start = START.tz_localize(None)
    path = tmp_path_factory.mktemp("history") / "backcasting_timeseries.csv"
    df.loc[start:start + pd.Timedelta(hours=N_DAYS * 24 - 1)].to_csv(path)
    return path


# --------------------------------------------------------------------------- 1. plant models

def test_plant_models_match_committed():
    from common_scripts.utils import cache_read
    from create_scripts.create_plant_sim_models import fit_vre_mappers
    from create_scripts.create_emissions_intensity_mapper import fit_emission_factor_model

    wind, solar = fit_vre_mappers()
    for name, fitted in [("wind", wind), ("solar", solar)]:
        committed = cache_read(f"models/plant_models/{name}.pkl")
        np.testing.assert_allclose(fitted.coef, committed.coef, atol=1e-12, err_msg=name)
        np.testing.assert_allclose(fitted.domain, committed.domain, atol=1e-12, err_msg=name)
        np.testing.assert_allclose(fitted.window, committed.window, atol=1e-12, err_msg=name)

    fitted = fit_emission_factor_model()
    committed = cache_read("models/plant_models/emission_factor.pkl")
    np.testing.assert_allclose(fitted.coef_, committed.coef_, atol=1e-12)
    np.testing.assert_allclose(fitted.intercept_, committed.intercept_, atol=1e-12)
    assert list(fitted.feature_names_in_) == list(committed.feature_names_in_)


# --------------------------------------------------------------------------- 2. forecasts

def test_forecasts_match_baseline(generated_forecasts, request):
    generated = sorted(p.name for p in generated_forecasts.glob("*.csv"))
    assert generated, "forecast pipeline wrote no files"

    if _update(request):
        shutil.rmtree(FORECAST_BASELINE_DIR, ignore_errors=True)
        FORECAST_BASELINE_DIR.mkdir(parents=True)
        for name in generated:
            shutil.copy(generated_forecasts / name, FORECAST_BASELINE_DIR / name)
        return

    expected = sorted(p.name for p in FORECAST_BASELINE_DIR.glob("*.csv"))
    assert expected, f"No baselines in {FORECAST_BASELINE_DIR}; run with --update-baselines"
    assert generated == expected
    for name in generated:
        got = pd.read_csv(generated_forecasts / name, index_col=0)
        exp = pd.read_csv(FORECAST_BASELINE_DIR / name, index_col=0)
        pd.testing.assert_index_equal(got.index, exp.index)
        pd.testing.assert_index_equal(got.columns, exp.columns)
        np.testing.assert_allclose(got.values, exp.values, rtol=0, atol=FORECAST_ATOL, err_msg=name)


# --------------------------------------------------------------------------- 3. agents

def _make_agent(name, env):
    from model_scripts import agent_hierarchical_heuristic as ah
    kw = dict(env=env, solver="scip", planning_horizon=PLANNING_HORIZON, documentation=False)
    return {
        "deterministic": lambda: ah.DeterministicHA(guideline="production_value", **kw),
        "receding_horizon": lambda: ah.RecedingHorizonAgent(**kw),
        "aggregate_full_horizon": lambda: ah.AggregateFullHorizonAgent(**kw),
        "recourse": lambda: ah.RecourseAgent(guideline="production_value", **kw),
    }[name]()


AGENTS = ["deterministic", "receding_horizon", "aggregate_full_horizon", "recourse"]


@pytest.mark.parametrize("agent_name", AGENTS)
def test_agent_matches_baseline(agent_name, generated_forecasts, short_history, request):
    from common_scripts import train
    from model_scripts.environment import RFPBackcastEnv, RFPBackcastRecourseEnv, get_env

    env_class = RFPBackcastRecourseEnv if agent_name == "recourse" else RFPBackcastEnv
    env_config = {"allow_spot_buy": True, "balancing_market": False, "verbose": False,
                  "load_data": True, "inflexible": True}
    env = get_env(env_class, env_config=env_config, layout_file="article.xlsx",
                  use_optimized_capacities=True, scenario_name="100")
    agent = _make_agent(agent_name, env)
    options = {"episode_start": START.tz_localize(None), "forecaster_type": FORECASTER_TYPE,
               "historical_data_path": str(short_history)}
    _seed()
    try:
        stats, trajectories = train(env, agent, num_episodes=1, verbose=False, options=options)
    finally:
        agent.close()

    traj = trajectories[0]
    result = {
        "episode_length": int(stats[0]["Length"]),
        "accumulated_reward": float(stats[0]["Accumulated Reward"]),
        "rewards": [float(r) for r in traj.reward],
        "actions": [np.asarray(a, dtype=float).tolist() for a in traj.action],
    }
    assert result["episode_length"] == N_DAYS, "episode did not run to the end of the test window"

    baseline = AGENT_BASELINE_DIR / f"{agent_name}.json"
    if _update(request):
        AGENT_BASELINE_DIR.mkdir(parents=True, exist_ok=True)
        baseline.write_text(json.dumps(result, indent=1))
        return

    assert baseline.exists(), f"No baseline {baseline}; run with --update-baselines"
    expected = json.loads(baseline.read_text())
    assert result["episode_length"] == expected["episode_length"]
    np.testing.assert_allclose(result["rewards"], expected["rewards"], rtol=AGENT_RTOL, atol=AGENT_ATOL,
                               err_msg="per-step rewards")
    for k, (got, exp) in enumerate(zip(result["actions"], expected["actions"])):
        np.testing.assert_allclose(got, exp, rtol=AGENT_RTOL, atol=AGENT_ATOL, err_msg=f"actions at step {k}")
