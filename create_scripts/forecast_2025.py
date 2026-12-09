""" Necessary path addendum if we want to run this script not from the root.
    To run from root call:
    python -m test_scripts.SCRIPTNAME """
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
from data_scripts.data_loader import HistoricalData
from create_scripts.cross_validate_forecaster import train_forecaster, get_data_loader

from time import time

DATE_FORMAT = "%Y-%m-%d %H"
FLOAT_FORMAT = '%.3f'
FORECASTER_KWARGS = {"other_exog_tags": ["gas_with_ets"], "stochastic_price_model": "GARCH", "weather_years":False}


def model_name(train_years: float, perfect_forecasting: bool = False, perfect_forecasting_horizon: int = 24) -> str:
    return (f"SOTA{str(round(float(train_years),2)).replace('.','_')}year"
            + (f"perfect{perfect_forecasting_horizon}hours" if perfect_forecasting else ""))


def run_online_forecasting(data_object,
                           output_dirs: list,
                           training_horizon: float,
                           last_insample_time: pd.Timestamp,
                           df_online: pd.DataFrame,
                           forecast_horizon: int = 96,
                           simulation_horizon: int = 8760,
                           longterm_every_n_days: int = 7,
                           forecaster_kwargs: dict = FORECASTER_KWARGS,
                           perfect_forecasting: bool = False,
                           perfect_forecasting_horizon: int = 24,
                           verbose: bool = True,
                           ):
    """ Walk the online period day by day: forecast `forecast_horizon` hours ahead, simulate
    `simulation_horizon` hours every `longterm_every_n_days` days, write
    forecast_<day>.csv / long-term-sim_<day>.csv to every directory in `output_dirs`,
    then observe the day and retrain. """
    dataloader = get_data_loader(data_object, last_insample_time, training_horizon)
    forecaster = train_forecaster(dataloader, **forecaster_kwargs)

    online_days = df_online.resample("D").first().index
    if verbose:
        print(f"Starting online learning loop over {len(online_days)} days...\n")
    for output_dir in output_dirs:
        os.makedirs(output_dir, exist_ok=True)

    for day_idx, current_day in enumerate(online_days):
        day_str = current_day.strftime("%Y-%m-%d")

        # ── 1. Forecast next 24 hours ─────────────────────────────────────────
        last_known_ts = dataloader.data.index[-1]
        if verbose:
            print("Current time: ", last_known_ts)

        start = last_known_ts + pd.Timedelta(hours=1)
        end = last_known_ts + pd.Timedelta(hours=forecast_horizon)

        # Own Model:
        fc_24h = forecaster.forecast(start=start,end=end,n_forecasts=1)[0]
        df_forecast = fc_24h.astype(float)
        if perfect_forecasting:
            l = min(sum(df_online.index > last_known_ts), perfect_forecasting_horizon) # Get up to 'perfect_forecasting_horizon' hours of perfect information.
            hourly_index = df_forecast.index[:l]
            perfect_foresight = df_online.loc[hourly_index, df_forecast.columns]
            ym = hourly_index.tz_localize(None).to_period('M')
            solar_caps = ym.map(forecaster.database.caps[forecaster.solar_tag])
            wind_caps  = ym.map(forecaster.database.caps[forecaster.wind_tag])
            real_values = pd.DataFrame(index=hourly_index,
                            data={  forecaster.solar_tag: perfect_foresight[forecaster.solar_tag] / solar_caps.values,
                                    forecaster.wind_tag: perfect_foresight[forecaster.wind_tag] / wind_caps.values,
                                    forecaster.price_tag: perfect_foresight[forecaster.price_tag]})
            df_forecast.loc[hourly_index] = real_values[df_forecast.columns].values

        # ── 1. Simulate next 13 months ────────────────────────────────────────
        if day_idx % longterm_every_n_days == 0:
            # Own Model:
            end = last_known_ts + pd.Timedelta(hours=simulation_horizon)
            fc_year = forecaster.simulate_period(start=start,end=end)[0]
            df_simulation = fc_year.astype(float)

        # ── Save forecasts and simulations, then repeat ───────────────────────
        for output_dir in output_dirs:
            df_forecast.to_csv(f"{output_dir}/forecast_{day_str}.csv", date_format=DATE_FORMAT, float_format=FLOAT_FORMAT)
            if day_idx % longterm_every_n_days == 0:
                df_simulation.to_csv(f"{output_dir}/long-term-sim_{day_str}.csv", date_format=DATE_FORMAT, float_format=FLOAT_FORMAT)
        if verbose:
            print("  Forecasts and simulations saved for this day.\n")

        # ── 2. Observe actuals for this day ───────────────────────────────────
        dataloader = get_data_loader(data_object, last_known_ts + pd.Timedelta(24,'h'), training_horizon)

        # ── 3. Retrain models on new history ──────────────────────────────────
        forecaster = train_forecaster(dataloader, old_forecaster = forecaster, **forecaster_kwargs)


if __name__ == "__main__":
    OUTPUT_DIR = "scenario_data/Historicals"
    TRAIN_YEARS = np.linspace(4.5,10,12)[6:]
    train_hours = TRAIN_YEARS * 8760 - 8760
    FORECAST_HORIZON = 96
    SIMULATION_HORIZON = 8760#13*31*24
    LONGTERM_SIMULATION_EVERY_N_DAYS = 7
    LAST_INSAMPLE_TIME = pd.Timestamp('20241231 230000', tz='UTC')
    perfect_forecasting = False
    perfect_forecasting_horizon = 24

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    #%% Data retrieval - There is only data from 2015 and forward for Portugal
    t_s = time()
    start   = pd.Timestamp('20150101', tz='UTC')
    end     = pd.Timestamp('20251231', tz='UTC')
    data_object = HistoricalData(start=start, end=end, country_code='PT', server='ENTSOE')
    t_e = time()
    print(f"Data retrieval and preprocessing took {t_e-t_s:.2f} seconds.")

    # The online period is walked day-by-day
    df_online = data_object.data.loc[data_object.data.index.year == 2025]

    for train_ix, training_horizon in enumerate(train_hours):
        print(f"\n\n{'='*10} TRAINING FORECASTER WITH {TRAIN_YEARS[train_ix]:.2f} YEARS OF TRAINING DATA {'='*10}\n")
        models = [model_name(TRAIN_YEARS[train_ix], perfect_forecasting, perfect_forecasting_horizon)]
        run_online_forecasting(data_object,
                               output_dirs=[f"{OUTPUT_DIR}/{m}" for m in models],
                               training_horizon=training_horizon,
                               last_insample_time=LAST_INSAMPLE_TIME,
                               df_online=df_online,
                               forecast_horizon=FORECAST_HORIZON,
                               simulation_horizon=SIMULATION_HORIZON,
                               longterm_every_n_days=LONGTERM_SIMULATION_EVERY_N_DAYS,
                               perfect_forecasting=perfect_forecasting,
                               perfect_forecasting_horizon=perfect_forecasting_horizon,
                               )
