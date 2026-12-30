#!/usr/bin/env python3
"""Download the real PV generation in Germany of the last REAL_GENERATION_WINDOW
from Energy-Charts and add it to live/energy_charts/real_generation.parquet, with
one row for every hour that has a value:
  valid_time   end of the hour, UTC
  pv_real_mw   real PV generation, MW

The downloaded hours replace what the file had for them, as Energy-Charts can
still correct recent hours; older hours are kept. If the download fails the file
stays as it was, and the next start tries again.

Usage, from the project folder:
  python -m live.update_real_generation
"""
import pandas as pd

from live.settings import ENERGY_CHARTS_DIR, HOUR, REAL_GENERATION, REAL_GENERATION_FILE
from shared import get_json

REAL_GENERATION_API = "https://api.energy-charts.info/public_power"
REAL_GENERATION_WINDOW = pd.Timedelta(days=10)      # every start downloads the real generation this far back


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


def main():
    ENERGY_CHARTS_DIR.mkdir(exist_ok=True)
    now = pd.Timestamp.now(tz="UTC")
    real = download_real(now - REAL_GENERATION_WINDOW, now)
    if real.empty:
        print("Energy-Charts has no real generation for these hours yet")
        return
    if REAL_GENERATION_FILE.exists():
        stored = pd.read_parquet(REAL_GENERATION_FILE).set_index("valid_time")[REAL_GENERATION]
        real = real.combine_first(stored)       # the downloaded value wins
    # through a temporary file, so an interrupted start cannot damage it
    tmp = REAL_GENERATION_FILE.with_suffix(".tmp")
    real.rename(REAL_GENERATION).rename_axis("valid_time").reset_index().to_parquet(tmp, index=False)
    tmp.replace(REAL_GENERATION_FILE)
    print(f"real generation up to {real.index.max():%Y-%m-%d %H:%M} UTC")


if __name__ == "__main__":
    main()
