import sys

sys.path.insert(0, "src/bias_correction")
import config  # type: ignore
import numpy as np
import pandas as pd
import xarray as xr
from regrid import make_target, regrid  # type: ignore

g = make_target(
    lat_min=config.DOMAIN["lat_min"],
    lat_max=config.DOMAIN["lat_max"],
    lon_min=config.DOMAIN["lon_min"],
    lon_max=config.DOMAIN["lon_max"],
    res=config.TARGET_RES,
)


def on_target(da, method):
    if method == "nearest":
        return da.interp(lat=g.lat, lon=g.lon, method="nearest").values.ravel()
    return regrid(da, g, method).values.ravel()


period = slice("2000-01-01", "2024-12-31")
chirps = xr.open_dataset(config.CHIRPS_DATA)["precip_month"].sel(time=period)
products = {
    "IMERG raw": (config.IMERG_DATA, "nearest"),
    "ERA5 raw": (config.ERA5_DATA, "linear"),
}

rows = []
for name, (path, method) in products.items():
    prod = xr.open_dataset(path)["precip_month"].sel(time=period)
    for t in chirps.time.values:
        c = on_target(chirps.sel(time=t), "block_mean")
        r = on_target(prod.sel(time=t), method)
        ok = np.isfinite(c) & np.isfinite(r) & (c > 0.5)
        ts = pd.Timestamp(t)
        rows.append((name, ts.year, ts.month, np.median(r[ok] / c[ok])))

df = pd.DataFrame(rows, columns=["product", "year", "month", "ratio"])
print(
    df.groupby(["product", "month"])["ratio"]
    .agg(["mean", "std", "min", "max"])
    .round(3)
    .to_string()
)
