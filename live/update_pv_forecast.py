#!/usr/bin/env python3
"""Predict the PV generation from every stored ICON-D2 run that has no
prediction yet, add the real generation, and write
live/pv_forecast/pv_forecast.parquet.

  1. For each run in live/icon_runs/ (from update_icon_runs.py) that is not
     predicted yet, feeds its weather and the sun's position to the model
     from training/train_model.py. The predicted fraction times the capacity
     stored with the run gives the generation in MW.
  2. Adds the run's hours to live/pv_forecast/pv_forecast.parquet: run +
     22..24 h in the column pv_24h_mw, run + 46..48 h in pv_48h_mw, and in
     capacity_mw the installed capacity they were computed with. ICON-D2 runs every 3 hours,
     so the windows of consecutive runs join into one timeline per column. The
     file has a row for every hour, and a forecast cell that has a value is
     never changed. The workflow also publishes the file as CSV.
  3. Downloads the real generation of the last REAL_GENERATION_WINDOW from
     Energy-Charts into the column pv_real_mw. It replaces what the file had
     for those hours, as Energy-Charts can still correct recent hours.
  4. Checks the file and prints the gaps in each column.

Timestamps are UTC and label the END of each hour, as in the training table.

Usage, from the project folder:
  python -m live.update_pv_forecast
"""
import joblib
import pandas as pd
import requests

from live.settings import (CAPACITY, COLUMNS, FILE_COLUMNS, FORECAST_FILE, FORECAST_HORIZONS, HOUR,
                           ICON_RUNS_DIR, KEPT_HOURS, PV_FORECAST_DIR, REAL_GENERATION, run_of)
from shared import MODEL_FILE, VARIABLES, add_sun, get_json

REAL_GENERATION_API = "https://api.energy-charts.info/public_power"
REAL_GENERATION_WINDOW = pd.Timedelta(days=10)      # every start downloads the real generation this far back


def predicted(forecast, run):
    """Whether the forecast table has the run: a run is the only one with a
    forecast for its own last hour, run + 48 h."""
    last = max(FORECAST_HORIZONS)
    return forecast is not None and forecast.loc[
        forecast["valid_time"] == run + last * HOUR, COLUMNS[last]].notna().any()


def predict(weather, saved):
    """The forecast in MW from one run's weather, in the shape of the forecast
    file: one row per hour, the value in the column of its horizon, and the
    capacity it was computed with. saved is the model and its feature list."""
    run = weather["run"].iloc[0]
    capacity = weather[CAPACITY].iloc[0]
    # the layout the model was trained on (icon_d2_hist.parquet): one row per
    # hour, one column per variable and point
    wide = weather.pivot(index="valid_time", columns="point", values=VARIABLES)
    wide.columns = [f"{variable}_{point}" for variable, point in wide.columns]
    wide = wide.reset_index()
    mw = pd.Series(saved["model"].predict(add_sun(wide)[saved["features"]]) * capacity)
    horizon = ((wide["valid_time"] - run) // HOUR).map(KEPT_HOURS)
    return pd.DataFrame({"valid_time": wide["valid_time"],
                         **{column: mw.where(horizon == h) for h, column in COLUMNS.items()},
                         CAPACITY: capacity})


def append(new, forecast):
    """The forecast table (None if there is none yet) with the new forecasts
    added. A cell that already has a value keeps it. The table gets a row for
    every hour from its first to its last, so an hour without a forecast is an
    empty cell, not a missing row."""
    table = new.set_index("valid_time")
    if forecast is not None:
        table = forecast.set_index("valid_time").combine_first(table)
    hours = pd.date_range(table.index.min(), table.index.max(), freq="h", name="valid_time")
    return table.reindex(index=hours, columns=FILE_COLUMNS).reset_index()


def download_real(start, end):
    """Real PV generation in Germany from Energy-Charts, hourly, MW. The API gives
    quarter hours labelled with their start, and their hourly means are SMARD's
    values, which the model was trained on. Hours without all four quarters are
    left out, and each hour is labelled with its end, like the forecast."""
    j = get_json(REAL_GENERATION_API, {"country": "de", "start": f"{start:%Y-%m-%dT%H:%MZ}",
                                       "end": f"{end:%Y-%m-%dT%H:%MZ}"})
    solar = next(p["data"] for p in j["production_types"] if p["name"] == "Solar")
    quarters = pd.Series(solar, index=pd.to_datetime(j["unix_seconds"], unit="s", utc=True),
                         dtype=float)
    hours = quarters.resample("h").agg(["mean", "count"])
    real = hours.loc[hours["count"] == 4, "mean"]
    real.index = real.index + HOUR
    return real


def add_real(forecast, now):
    """The forecast table with the real generation of the last
    REAL_GENERATION_WINDOW in its column, for the hours the table has.
    Energy-Charts can still correct recent hours, so these replace the values
    the table had for them. If Energy-Charts cannot be reached, the table keeps
    what it had, and the next start tries again."""
    table = forecast.set_index("valid_time").reindex(columns=FILE_COLUMNS)
    try:
        real = download_real(now - REAL_GENERATION_WINDOW, now)
    except requests.RequestException as error:
        print(f"real generation not updated, next time ({error})")
        return table.reset_index()
    real = real[real.index.isin(table.index)]
    table.loc[real.index, REAL_GENERATION] = real
    if real.empty:
        print("Energy-Charts has no real generation for these hours yet")
    else:
        print(f"real generation up to {real.index.max():%Y-%m-%d %H:%M} UTC")
    return table.reset_index()


def check(table):
    """Fail if the rows of the forecast table are not exactly one hour apart, and
    print the gaps in each column: the hours between its first and its last
    value that have none. Before the first value and after the last there is
    nothing to miss: the 48 h column starts a day after the 24 h one, the 24 h
    one ends a day before it, and the real one ends at the newest hour
    Energy-Charts has."""
    if not (table["valid_time"].diff().iloc[1:] == HOUR).all():
        raise RuntimeError(f"the rows of {FORECAST_FILE.name} are not one hour apart")
    for column in [REAL_GENERATION, *COLUMNS.values()]:
        values = table.set_index("valid_time")[column]
        inside = values.loc[values.first_valid_index():values.last_valid_index()]
        missing = inside.index[inside.isna()].to_series()
        gaps = missing.groupby((missing.diff() != HOUR).cumsum())   # consecutive hours: one gap
        print(f"  {column}: {gaps.ngroups or 'no'} gap{'' if gaps.ngroups == 1 else 's'}")
        for _, hours in gaps:
            print(f"    {hours.iloc[0]:%Y-%m-%d %H:%M} to {hours.iloc[-1]:%Y-%m-%d %H:%M} UTC, "
                  f"{len(hours)} h")


def save(table):
    """Check the forecast table and write it to the forecast file, through a
    temporary file, so an interrupted start cannot damage it."""
    check(table)
    tmp = FORECAST_FILE.with_suffix(".tmp")
    table.to_parquet(tmp, index=False)
    tmp.replace(FORECAST_FILE)


def main():
    PV_FORECAST_DIR.mkdir(exist_ok=True)
    now = pd.Timestamp.now(tz="UTC")
    forecast = pd.read_parquet(FORECAST_FILE) if FORECAST_FILE.exists() else None
    saved = None                        # the model, loaded once there is a run to predict
    for path in sorted(ICON_RUNS_DIR.glob("*.parquet")):
        run = run_of(path)
        if predicted(forecast, run):
            continue
        if saved is None:
            saved = joblib.load(MODEL_FILE)
        forecast = append(predict(pd.read_parquet(path), saved), forecast)
        print(f"ICON-D2 run {run:%Y-%m-%d %H} UTC predicted")
    if forecast is None:
        print("no ICON-D2 run stored yet")
        return
    forecast = add_real(forecast, now)
    save(forecast)


if __name__ == "__main__":
    main()
