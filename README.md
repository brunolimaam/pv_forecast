# pv_forecast

A machine learning project that predicts Germany's solar (PV) power generation
24 hours in advance. It learns from ICON-D2 weather forecasts fetched from
Open-Meteo, the realised PV generation published on SMARD, and the installed
PV capacity from the Energy-Charts API.

The forecast is shown, with an explanation of the model and its verification,
at [brunolima.de/projects/pv-icon-d2/](https://brunolima.de/projects/pv-icon-d2/).

## Data

Training and the live forecast need the same three kinds of data, but do not get
all of them from the same place:

| Data | Training | Live forecast |
| --- | --- | --- |
| **Weather forecast** (ICON-D2, hourly) | [Open-Meteo Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api) | Open-Meteo Single Runs API |
| **Real PV generation** in Germany (MW, hourly) | [SMARD](https://www.smard.de/) (Bundesnetzagentur) | [Energy-Charts API](https://api.energy-charts.info/) (Fraunhofer ISE), 15-minute values averaged to hours |
| **Installed PV capacity** in Germany (monthly) | [Energy-Charts API](https://api.energy-charts.info/) | [Energy-Charts API](https://api.energy-charts.info/) |

- **Weather.** ICON-D2 is the German Weather Service's (DWD) high-resolution
  model for Central Europe. Six variables are taken at 100 points across
  Germany: shortwave, direct and diffuse radiation, 2 m temperature, cloud cover
  and 10 m wind speed.
- **Real generation.** In training it is what the model learns from. In the live
  forecast it is only shown next to the forecast for comparison; the model does
  not use it.
- **Period.** The training data starts on 1 January 2024. The live data starts
  in November 2026.

All timestamps are UTC.

## How the model works

- **Points.** The weather is taken at random points inside Germany, listed in
  `points.csv`. The file holds 1000 points; the first `N_POINTS` (100) in
  `shared.py` are used, so the set can grow later.
- **Features.** For every point: the six ICON-D2 variables, plus two computed
  with [pvlib](https://pvlib-python.readthedocs.io/): the clear-sky irradiance
  (GHI) and whether the sun is up. With 100 points that is 800 features.
- **Model.** A gradient boosting regressor
  (scikit-learn's `HistGradientBoostingRegressor`). The forecast model is
  trained on all the data. For the verification, the same model is trained on
  the data up to 2026-01-19 and tested on the data from 2026-01-20 on.
- **Target.** The fraction of the installed capacity
  that is producing. This does not grow with the fleet, so the model never has
  to predict beyond what it saw in training (a difficulty from decision trees). The predicted fraction times the
  installed capacity gives the generation in MW.

## Files

The project has two parts: `training/` makes and tests the model, `live/`
runs it on every new ICON-D2 run. What both use is at the top.

| File | What it does |
| --- | --- |
| `shared.py` | What both parts use: the forecast points, the weather variables, the model file, the download helpers and the sun's position (`add_sun`) |
| `points.csv` | The forecast points: name, latitude, longitude |
| `models/` | The trained model, with the list of features it expects |
| **`training/`** | |
| `training/download_data.py` | Downloads the three data sources into `training/data/raw/`. The weather file is only updated if already exists |
| `training/train_model.py` | Builds the feature table, trains the model on all the data and saves it to `models/pv_model.joblib` |
| `training/verify_model.py` | Trains the same model on the earlier data, tests it on the rest, and plots the results to `training/data/plots/` |
| `training/model.ipynb` | The explanation of the model and its verification, shown on the website |
| **`live/`** | |
| `live/settings.py` | The settings the live scripts share |
| `live/update_icon_runs.py` | Downloads the newest ICON-D2 run and any missed run of the last 14 days from Open-Meteo, and saves the hours the forecast uses (22–24 h and 46–48 h ahead) to `live/icon_runs/` |
| `live/update_capacity.py` | Downloads the installed PV capacity from Energy-Charts to `live/energy_charts/capacity.parquet` |
| `live/update_real_generation.py` | Downloads the real PV generation of the last 10 days from Energy-Charts and adds it to `live/energy_charts/real_generation.parquet` |
| `live/update_pv_forecast.py` | Runs the model on every stored run not predicted yet, adds the stored real generation, and writes `live/pv_forecast/pv_forecast.parquet` |
| `live/update_plots.py` | Plots both timelines with the real generation of the last three days |
| `live/icon_runs/` | The weather of every ICON-D2 run used, one file per run |
| `live/energy_charts/` | The installed capacity, one row per month, and the real generation, one row per hour |
| `live/pv_forecast/` | The forecast of all past runs and the real generation, one row per hour. The plots are written here too, but not committed |
| `.github/workflows/forecast.yml` | Runs the live scripts on GitHub, commits the downloaded data and the forecast, and publishes the plots, the forecast as CSV and the Datawrapper chart range to GitHub Pages |

`training/data/` is not in the repository; `training/download_data.py` creates it.

## Running it

This project uses Python 3.13 with multiple libraries. The exact version can be easily syncd with [uv](https://docs.astral.sh/uv/), which installs Python 3.13 and the
exact package versions documented in `uv.lock`. The scripts run as modules,
from the project folder:

```bash
uv sync
uv run python -m training.download_data     # training/data/raw/
uv run python -m training.train_model       # models/pv_model.joblib
uv run python -m training.verify_model      # training/data/plots/
uv run python -m live.update_icon_runs      # live/icon_runs/
uv run python -m live.update_capacity       # live/energy_charts/capacity.parquet
uv run python -m live.update_real_generation # live/energy_charts/real_generation.parquet
uv run python -m live.update_pv_forecast    # live/pv_forecast/pv_forecast.parquet
uv run python -m live.update_plots          # live/pv_forecast/*.png
```

The live scripts are meant to run after each ICON-D2 run, every 3 hours. The three
downloads do not depend on each other: if one fails, the forecast uses what it stored last. A run that
is already stored is skipped, and one that was missed, by a late or failed
start, is downloaded later from Open-Meteo's Single Runs API (at most 6 per
start, within the last 14 days).

`verify_model.py` also trains a model for every number of points and for 1000
random sets of 10 points, so it takes a while. `train_model.py` trains only
the forecast model.
