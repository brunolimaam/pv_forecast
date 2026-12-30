#!/usr/bin/env python3
"""Download the installed PV capacity in Germany from Energy-Charts and save it to
live/energy_charts/capacity.parquet, with one row per month:
  month        start of the month, UTC
  capacity_mw  installed PV capacity (AC), MW

Every start replaces the file with all the months Energy-Charts has, as it still
updates the newest one. If the download fails the file stays as it was, and
update_pv_forecast.py uses the last stored capacity.

Usage, from the project folder:
  python -m live.update_capacity
"""
from live.settings import CAPACITY, CAPACITY_FILE, ENERGY_CHARTS_DIR
from shared import download_monthly_capacity


def main():
    ENERGY_CHARTS_DIR.mkdir(exist_ok=True)
    monthly = download_monthly_capacity().dropna(subset=["solar_ac_gw"])
    if monthly.empty:
        raise RuntimeError("Energy-Charts returned no installed PV capacity")
    capacity = monthly[["month"]].assign(**{CAPACITY: monthly["solar_ac_gw"] * 1000})
    # through a temporary file, so an interrupted start cannot damage it
    tmp = CAPACITY_FILE.with_suffix(".tmp")
    capacity.to_parquet(tmp, index=False)
    tmp.replace(CAPACITY_FILE)
    newest = capacity.iloc[-1]
    print(f"installed PV capacity up to {newest['month']:%Y-%m}: {newest[CAPACITY]:,.0f} MW")


if __name__ == "__main__":
    main()
