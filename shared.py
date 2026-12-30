"""What training/ and live/ share: the forecast points, the weather variables,
the model file, and the functions both use to download data and to compute the
sun's position."""
import time
from pathlib import Path

import pandas as pd
import requests
from pvlib.location import Location

ROOT = Path(__file__).parent

# random points inside Germany as (name, lat, lon)
N_POINTS = 100
POINTS = list(pd.read_csv(ROOT / "points.csv")
                .head(N_POINTS).itertuples(index=False, name=None))

# the ICON-D2 variables taken at every point
VARIABLES = ["shortwave_radiation", "direct_radiation", "diffuse_radiation",
             "temperature_2m", "cloud_cover", "wind_speed_10m"]

# the model is saved together with its feature list: it needs these columns, in this order
MODEL_FILE = ROOT / "models" / "pv_model.joblib"

CAPACITY_API = "https://api.energy-charts.info/installed_power"


def get_json(url, params=None):
    """GET with a wait-and-retry on HTTP 429 (Open-Meteo's per-minute limit)."""
    for _ in range(5):
        r = requests.get(url, params=params, timeout=120)
        if r.status_code != 429:
            break
        print("  rate limited, waiting 60 s")
        time.sleep(60)
    r.raise_for_status()
    return r.json()


def download_monthly_capacity():
    """Installed PV capacity in Germany from Energy-Charts, GW (AC and DC), one
    row per month."""
    j = get_json(CAPACITY_API, {"country": "de", "time_step": "monthly"})
    series = {p["name"]: p["data"] for p in j["production_types"]}
    return pd.DataFrame({
        "month": pd.to_datetime(j["time"], format="%m.%Y", utc=True),
        "solar_ac_gw": series["Solar AC"],
        "solar_dc_gw": series["Solar DC"],
    })


def download_capacity():
    """The capacity of download_monthly_capacity with one row per hour, for the
    training table."""
    monthly = download_monthly_capacity().set_index("month")
    # the API has nothing finer than monthly: every hour gets the value of its month
    hours = pd.date_range(monthly.index[0], monthly.index[-1] + pd.offsets.MonthBegin(1),
                          freq="h", inclusive="left", name="valid_time")
    return monthly.reindex(hours, method="ffill").reset_index()


def add_sun(df):
    """Add two variables per point, computed with pvlib for the middle of each
    hour (Open-Meteo labels each hour with its end):
      1. clear-sky GHI [W/m2]
      2. day or night (1/0)"""
    times = pd.DatetimeIndex(df["valid_time"]) - pd.Timedelta(minutes=30)
    ghi = pd.DataFrame({f"GHI_{name}": Location(lat, lon).get_clearsky(times)["ghi"].to_numpy()
                        for name, lat, lon in POINTS}, index=df.index)
    is_day = pd.DataFrame({f"is_day_{name}":
                           (Location(lat, lon).get_solarposition(times)["apparent_elevation"] > 0)
                           .astype(int).to_numpy()
                           for name, lat, lon in POINTS}, index=df.index)
    return pd.concat([df, ghi, is_day], axis=1)
