#!/usr/bin/env python3
"""Plot the forecast in live/pv_forecast/pv_forecast.parquet (from
update_pv_forecast.py): one timeline per horizon, from PLOT_WINDOW before now
to its last forecast hour, with the real generation for comparison, to
live/pv_forecast/pv_forecast_24h.png and live/pv_forecast/pv_forecast_48h.png.
An hour without a value breaks the line.

Usage, from the project folder:
  python -m live.update_plots
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from live.settings import (COLUMNS, FORECAST_FILE, FORECAST_HORIZONS, HOUR, PV_FORECAST_DIR,
                           REAL_GENERATION)

PLOT_WINDOW = pd.Timedelta(days=3)                  # the plots start this long before now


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
        fig.savefig(PV_FORECAST_DIR / f"pv_forecast_{h}h.png", dpi=150)
        plt.close(fig)
    print(f"plots written to {PV_FORECAST_DIR}")


def main():
    if not FORECAST_FILE.exists():
        print(f"no {FORECAST_FILE.name} yet, nothing to plot")
        return
    plot(pd.read_parquet(FORECAST_FILE), pd.Timestamp.now(tz="UTC"))


if __name__ == "__main__":
    main()
