import sys

sys.path.insert(0, "src/bias_correction")
import os

import config
import core
import pandas as pd
import xarray as xr

PERIOD = {"2000-01-01", "2024-12-31"}

station_df = core.load_stations(config.STATION_CSV)
core.validate_stations(station_df)
station_df = station_df[
    (station_df["date"] >= PERIOD[0]) & (station_df["date"] <= PERIOD[1])
]
coords = core.get_station_coords(station_df)

candidates = {
    "CHIRPS": config.CHIRPS_DATA,
    "IMERG": config.IMERG_DATA,
}
