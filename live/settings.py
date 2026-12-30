"""Settings shared by the live scripts."""
from pathlib import Path

import pandas as pd

FORECAST_HORIZONS   = [24, 48]  # hours after the run start; ICON-D2 ends at +48 h
FORECAST_WINDOW     = 3         # hours kept per run and horizon: a new run comes every 3 hours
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

# in the repository: the workflow commits them
LIVE = Path(__file__).parent
ICON_RUNS_DIR = LIVE / "icon_runs"                      # one file per ICON-D2 run, from update_icon_runs.py
ENERGY_CHARTS_DIR = LIVE / "energy_charts"              # what is downloaded from Energy-Charts:
CAPACITY_FILE = ENERGY_CHARTS_DIR / "capacity.parquet"                  # from update_capacity.py
REAL_GENERATION_FILE = ENERGY_CHARTS_DIR / "real_generation.parquet"    # from update_real_generation.py
PV_FORECAST_DIR = LIVE / "pv_forecast"                  # the forecast and its plots
FORECAST_FILE = PV_FORECAST_DIR / "pv_forecast.parquet" # the forecast, from update_pv_forecast.py


def icon_run_file(run):
    """The file of one ICON-D2 run, named after the run's start, e.g.
    live/icon_runs/2026-12-03_09.parquet for the run of 3 Dec 2026, 09 UTC."""
    return ICON_RUNS_DIR / f"{run:%Y-%m-%d_%H}.parquet"


def run_of(path):
    """The start of the ICON-D2 run in the file at path."""
    return pd.to_datetime(path.stem, format="%Y-%m-%d_%H", utc=True)
