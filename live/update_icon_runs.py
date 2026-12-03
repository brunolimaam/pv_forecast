#!/usr/bin/env python3
"""Download the ICON-D2 runs that are not stored yet, and save the hours the
forecast uses.

ICON-D2 starts a new run every 3 hours. This looks at the newest run Open-Meteo
has and at every run of the BACKFILL_WINDOW before it, and downloads the ones
that have no file in live/icon_runs/ yet, newest first. They come from
Open-Meteo's Single Runs API, which serves any past run as it was: a run
missed by an earlier start (a late or failed start, an API outage) is filled
in later. A run that Open-Meteo does not have complete yet, or whose download
fails, is left for the next start. At most MAX_RUNS runs are downloaded per
start, to stay within Open-Meteo's limits: a run counts as one API call per
point.

Each run is saved to live/icon_runs/<run start>.parquet, e.g.
live/icon_runs/2026-12-03_09.parquet, with one row per hour of KEPT_HOURS and
point:
  run          start (initialisation) of the run, UTC
  valid_time   end of the hour, UTC
  point        name of the forecast point, as in points.csv
  ...          the six weather variables of shared.VARIABLES
  capacity_mw  the installed PV capacity Energy-Charts gave for the run's month

Usage, from the project folder:
  python -m live.update_icon_runs
"""
import pandas as pd
import requests

from live.settings import CAPACITY, HOUR, ICON_RUNS_DIR, KEPT_HOURS, icon_run_file
from shared import POINTS, VARIABLES, download_capacity, get_json

SINGLE_RUNS_API     =   "https://single-runs-api.open-meteo.com/v1/forecast"
FORECAST_META_API   =   "https://api.open-meteo.com/data/dwd_icon_d2_native/static/meta.json"
# since 2026-12-01 Open-Meteo keeps ICON-D2 on its native grid under this name;
# the old dwd_icon_d2 metadata stopped at the run of 2026-11-30 15 UTC

RUN_INTERVAL    = pd.Timedelta(hours=3)     # ICON-D2 starts a run every 3 hours
BACKFILL_WINDOW = pd.Timedelta(days=14)     # missing runs are looked for this far back
MAX_RUNS        = 6                         # runs downloaded per start at most


def newest_run():
    """Start time of the newest ICON-D2 run that Open-Meteo serves."""
    meta = get_json(FORECAST_META_API)
    return pd.Timestamp(meta["last_run_initialisation_time"], unit="s", tz="UTC")


def download_run(run):
    """The weather of one ICON-D2 run at the forecast points, for the hours of
    KEPT_HOURS: one row per hour and point, one column per variable. None if
    Open-Meteo does not have all of it yet."""
    names, lats, lons = zip(*POINTS)
    data = get_json(SINGLE_RUNS_API, {
        "latitude": ",".join(map(str, lats)),
        "longitude": ",".join(map(str, lons)),
        "hourly": ",".join(VARIABLES),
        "models": "icon_d2",
        "timezone": "GMT",
        "run": f"{run:%Y-%m-%dT%H:%M}",
        "forecast_hours": max(KEPT_HOURS) + 1,    # hours 0 to 48: this API has no start_hour
    })
    if isinstance(data, dict):        # a single point comes back as one object
        data = [data]
    weather = pd.concat([pd.DataFrame({"valid_time": pd.to_datetime(loc["hourly"]["time"], utc=True),
                                       "point": name,
                                       **{v: loc["hourly"][v] for v in VARIABLES}})
                         for name, loc in zip(names, data)], ignore_index=True)
    weather = weather[((weather["valid_time"] - run) // HOUR).isin(list(KEPT_HOURS))].reset_index(drop=True)
    weather[VARIABLES] = weather[VARIABLES].astype(float)     # a missing value (None) becomes NaN
    if len(weather) < len(KEPT_HOURS) * len(POINTS) or weather[VARIABLES].isna().any().any():
        return None
    weather.insert(0, "run", run)
    return weather.sort_values(["valid_time", "point"], ignore_index=True)


def capacity_mw(capacity, run):
    """Installed PV capacity in the month of the run, in MW, or in the newest
    month Energy-Charts has if that month is not published yet."""
    return capacity.loc[capacity["valid_time"] <= run, "solar_ac_gw"].iloc[-1] * 1000


def main():
    ICON_RUNS_DIR.mkdir(exist_ok=True)
    newest = newest_run()
    runs = pd.date_range(newest - BACKFILL_WINDOW, newest, freq=RUN_INTERVAL)[::-1]
    missing = [run for run in runs if not icon_run_file(run).exists()]
    print(f"newest ICON-D2 run {newest:%Y-%m-%d %H} UTC; {len(missing)} of the {len(runs)} runs "
          f"of the last {BACKFILL_WINDOW.days} days not stored")
    if not missing:
        return
    capacity = download_capacity().dropna(subset=["solar_ac_gw"])
    for run in missing[:MAX_RUNS]:
        try:
            weather = download_run(run)
        except requests.RequestException as error:
            print(f"  {run:%Y-%m-%d %H} UTC: download failed, next time ({error})")
            continue
        if weather is None:
            print(f"  {run:%Y-%m-%d %H} UTC: not complete on Open-Meteo yet, next time")
            continue
        weather[CAPACITY] = capacity_mw(capacity, run)
        # through a temporary file, so an interrupted start leaves no half-written run
        tmp = icon_run_file(run).with_suffix(".tmp")
        weather.to_parquet(tmp, index=False)
        tmp.replace(icon_run_file(run))
        print(f"  {run:%Y-%m-%d %H} UTC: saved, capacity {weather[CAPACITY].iloc[0]:,.0f} MW")


if __name__ == "__main__":
    main()
