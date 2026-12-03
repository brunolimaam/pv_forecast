#!/usr/bin/env python3
"""Forecast Germany's PV generation from the newest ICON-D2 run, keep the
forecast and plot it against the real generation.

  1. Finds the newest ICON-D2 run on Open-Meteo and downloads it for the
     forecast points. The weather is not saved.
  2. Feeds it to the model from train_model.py. The predicted fraction times
     the installed capacity from Energy-Charts gives the generation in MW.
  3. Adds to forecast/pv_forecast.parquet the three hours that end at each
     horizon: run + 22..24 h in the column pv_24h_mw, run + 46..48 h in
     pv_48h_mw, and in capacity_mw the installed capacity they were computed
     with. ICON-D2 runs every 3 hours, so the windows of consecutive runs
     join into one timeline per column. The file has a row for every hour,
     and a forecast cell that has a value is never changed. The workflow also
     publishes the file as CSV.
  4. Downloads the real generation of the last 10 days from Energy-Charts into
     the column pv_real_mw. It replaces what the file had for those hours, as
     Energy-Charts can still correct recent hours.
  5. Plots each timeline from three days ago to its last hour, with the real
     generation for comparison, to forecast/pv_forecast_24h.png and
     forecast/pv_forecast_48h.png.

ICON-D2 forecasts reach 48 h, so that is the longest horizon. A run that is
already in the file is not downloaded again, so the script can run every hour:
that way it gets every run, even when a start is late. A run it misses leaves
3 empty hours in each forecast column; every run prints the gaps.

Timestamps are UTC and label the END of each hour, as in the training table.

Usage:
  python forecast.py
"""
from pathlib import Path

import joblib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from download_data import POINTS, VARIABLES, download_capacity, get_json
from train_model import MODEL_FILE, add_sun

FORECAST_API        =   "https://api.open-meteo.com/v1/forecast"
REAL_GENERATION_API =   "https://api.energy-charts.info/public_power"
FORECAST_META_API   =   "https://api.open-meteo.com/data/dwd_icon_d2_native/static/meta.json"
# since 2026-12-01 Open-Meteo keeps ICON-D2 on its native grid under this name;
# the old dwd_icon_d2 metadata stopped at the run of 2026-11-30 15 UTC

FORECAST_HORIZONS   = [24, 48]  # hours after the run start; ICON-D2 ends at +48 h
FORECAST_WINDOW     = 3         # hours kept per run and horizon: a new run comes every 3 hours
PLOT_WINDOW = pd.Timedelta(days=3)                  # the plots start this long before now
REAL_GENERATION_WINDOW = pd.Timedelta(days=10)      # every run downloads the real generation this far back
HOUR = pd.Timedelta(hours=1)

# The forecast is kept as two timelines (FORECAST_HORIZONS): one made 24h (HORIZON 1) 
# ahead and one made 48h (HORIZON 2) ahead. ICON-D2 starts a new run every 
# 3 hours (FORECAST_WINDOW), so each run fills the 3 hours that end at each horizon.
# This table says, for each lead time kept (hours after the run start), 
# which timeline it goes to:
# 22, 23, 24 -> 24 and 46, 47, 48 -> 48.
KEPT_HOURS = {lead: h for h in FORECAST_HORIZONS for lead in range(h - FORECAST_WINDOW + 1, h + 1)}

# the columns of the forecast file, besides valid_time
REAL_GENERATION = "pv_real_mw"                              # real generation from Energy-Charts, MW
COLUMNS = {h: f"pv_{h}h_mw" for h in FORECAST_HORIZONS}     # forecast per horizon, MW
CAPACITY = "capacity_mw"                                    # installed capacity the forecast used, MW
FILE_COLUMNS = [REAL_GENERATION, *COLUMNS.values(), CAPACITY]   # all of them, in the file's order

# the forecasts of past runs cannot be downloaded again
OUT = Path(__file__).parent / "forecast"
FORECAST_FILE = OUT / "pv_forecast.parquet"


def newest_run():
    """Start time of the newest ICON-D2 run that Open-Meteo serves."""
    meta = get_json(FORECAST_META_API)
    return pd.Timestamp(meta["last_run_initialisation_time"], unit="s", tz="UTC")


def download_run(run):
    """Download one ICON-D2 run. A run forecasts the next 48 hours; only the
    hours from the first in KEPT_HOURS to the last (22 to 48) are downloaded.
    Returns a DataFrame with the same layout as the training df in 
    icon_d2_hist.parquet."""
    names, lats, lons = zip(*POINTS)
    data = get_json(FORECAST_API, {
        "latitude": ",".join(map(str, lats)),
        "longitude": ",".join(map(str, lons)),
        "hourly": ",".join(VARIABLES),
        "models": "icon_d2",
        "timezone": "GMT",
        "start_hour": f"{run + min(KEPT_HOURS) * HOUR:%Y-%m-%dT%H:%M}",
        "end_hour": f"{run + max(KEPT_HOURS) * HOUR:%Y-%m-%dT%H:%M}",
    })
    if isinstance(data, dict):        # a single point comes back as one object
        data = [data]
    df = pd.DataFrame({f"{v}_{name}": loc["hourly"][v]
                       for name, loc in zip(names, data)
                       for v in VARIABLES})
    df.insert(0, "valid_time", pd.to_datetime(data[0]["hourly"]["time"], utc=True))
    return df


def capacity_mw(run):
    """Installed PV capacity in the month of the run, in MW, or in the newest
    month Energy-Charts has if that month is not published yet."""
    capacity = download_capacity().dropna(subset=["solar_ac_gw"])
    return capacity.loc[capacity["valid_time"] <= run, "solar_ac_gw"].iloc[-1] * 1000


def predict(run, weather, capacity):
    """The forecast in MW for the kept hours of the run, in the shape of the
    forecast file: one row per hour, the value in the column of its horizon,
    and the capacity it was computed with."""
    kept = weather[((weather["valid_time"] - run) // HOUR).isin(list(KEPT_HOURS))].reset_index(drop=True)
    if kept.isna().any().any():
        raise RuntimeError(f"the ICON-D2 run of {run:%Y-%m-%d %H} UTC has missing values")
    saved = joblib.load(MODEL_FILE)             # the model and the columns it expects
    mw = pd.Series(saved["model"].predict(add_sun(kept)[saved["features"]]) * capacity)
    horizon = ((kept["valid_time"] - run) // HOUR).map(KEPT_HOURS)
    return pd.DataFrame({"valid_time": kept["valid_time"],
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


def add_real(forecast, now):
    """The forecast table with the real generation of the last
    REAL_GENERATION_WINDOW in its column, for the hours the table has. Energy-Charts can still correct recent
    hours, so these replace the values the table had for them."""
    table = forecast.set_index("valid_time").reindex(columns=FILE_COLUMNS)
    real = download_real(now - REAL_GENERATION_WINDOW, now)
    real = real[real.index.isin(table.index)]
    table.loc[real.index, REAL_GENERATION] = real
    print(f"real generation up to {real.index.max():%Y-%m-%d %H:%M} UTC")
    return table.reset_index()


def save(table):
    """Check the forecast table and write it to the forecast file, through a
    temporary file, so an interrupted run cannot damage it."""
    check(table)
    tmp = FORECAST_FILE.with_suffix(".tmp")
    table.to_parquet(tmp, index=False)
    tmp.replace(FORECAST_FILE)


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


def add_newest_run(forecast):
    """The forecast table with the newest run added, unless it is already in it,
    or None if there is no table yet and no run could be added."""
    run = newest_run()
    # a run is the only one with a forecast for its own last hour, run + 48 h
    last = max(FORECAST_HORIZONS)
    stored = forecast is not None and forecast.loc[
        forecast["valid_time"] == run + last * HOUR, COLUMNS[last]].notna().any()
    if stored:
        print(f"ICON-D2 run {run:%Y-%m-%d %H} UTC is already in {FORECAST_FILE.name}")
        return forecast
    print(f"ICON-D2 run {run:%Y-%m-%d %H} UTC, {len(POINTS)} points")
    weather = download_run(run)
    if newest_run() != run:
        # the download may mix the two runs: leave it, the next start gets the new run
        print("  a new run came out during the download, nothing added")
        return forecast
    capacity = capacity_mw(run)
    new = predict(run, weather, capacity)
    print(f"  capacity {capacity:,.0f} MW; added:")
    print(new.to_string(index=False))
    return append(new, forecast)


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


def plot(forecast, now):
    """One timeline per horizon, from PLOT_WINDOW before now to its last forecast hour,
    with the real generation."""
    start = (now - PLOT_WINDOW).floor("h")
    forecast = forecast.set_index("valid_time")
    # the newest run in the file: the last hour of the longest horizon is its own
    newest = forecast[COLUMNS[max(FORECAST_HORIZONS)]].last_valid_index() - max(FORECAST_HORIZONS) * HOUR
    for h, column in COLUMNS.items():
        end = forecast[column].last_valid_index()
        # on the full hourly range an hour without a value breaks the line instead of being bridged
        hours = pd.date_range(start, end, freq="h")
        predicted = forecast[column].reindex(hours)
        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.plot(hours, forecast[REAL_GENERATION].reindex(hours), lw=1.5, label="real (Energy-Charts)")
        ax.plot(hours, predicted, lw=1.5, label=f"predicted {h} h ahead")
        ax.axvline(now, color="gray", ls="--", lw=1)
        ax.set(title=f"PV generation in Germany, ICON-D2 forecast {h} h ahead "
                     f"(newest run {newest:%d %b %Y, %H} UTC)",
               xlabel="UTC", ylabel="PV generation [MW]", xlim=(start, end))
        # a long tick at midnight with the date below the hours, a short one
        # with the hour every 3 hours in between
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m."))
        ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=range(3, 24, 3)))
        ax.xaxis.set_minor_formatter(mdates.DateFormatter("%H"))
        ax.tick_params(axis="x", which="minor", length=4, labelsize=8)
        ax.tick_params(axis="x", which="major", length=18, width=1.2)
        ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(OUT / f"pv_forecast_{h}h.png", dpi=150)
        plt.close(fig)
    print(f"plots written to {OUT}")


def main():
    OUT.mkdir(exist_ok=True)
    now = pd.Timestamp.now(tz="UTC")
    forecast = add_newest_run(pd.read_parquet(FORECAST_FILE) if FORECAST_FILE.exists() else None)
    if forecast is None:
        return
    forecast = add_real(forecast, now)
    save(forecast)
    plot(forecast, now)


if __name__ == "__main__":
    main()
