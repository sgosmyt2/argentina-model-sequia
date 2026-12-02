import sys

sys.path.insert(0, "src/bias_correction")
import os

import config  # type: ignore
import core  # type: ignore
import pandas as pd
import xarray as xr

PERIOD = ("2000-01-01", "2024-12-31")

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

# 1. Parejas (estacion, fecha, obs, modelo) por cada producto
pairs_by = {}
for name, path in candidates.items():
    ds = xr.open_dataset(path)["precip_month"].to_dataset().sel(time=slice(*PERIOD))
    model = core.extract_product_at_station(ds, "precip_month", coords)
    pairs_by[name] = core.build_pairs(station_df, model, "precip")
    print(f"{name}: {len(pairs_by[name])} pairs")

# 2. Mantener solo las claves (estacion, fecha) que estan en cada producto
keys = None
for p in pairs_by.values():
    k = set(zip(p["station_id"], p["date"]))
    keys = k if keys is None else keys & k
key_index = pd.MultiIndex.from_tuples(list(keys))
for name, p in pairs_by.items():
    mask = p.set_index(["station_id", "date"]).index.isin(key_index)
    pairs_by[name] = p[mask].reset_index(drop=True)

n_stations = len({s for s, _ in keys})
print(f"\ncommon station-months: {len(keys)}, stations: {n_stations}\n")

# 3. LOO en las mismas estaciónes por cada producto (crudo y corregido)
rows = []
for name, p in pairs_by.items():
    res = core.cross_valid_loo(
        p,
        "ratio",
        config.MIN_OVERLAP_MONTHS,
        config.KRIGING_CONFIG,
        config.PRECIP_RATIO_MIN,
        config.PRECIP_RATIO_MAX,
    )
    rows.append({"product": name, **res})
    print(
        f"{name}: RMSE raw {res['rmse_raw']:.2f} -> corr {res['rmse_corrected']:.2f} | "
        f"bias raw {res['bias_raw']:.2f} -> corr {res['bias_corrected']:.2f} | "
        f"n_obs {res['n_obs']}"
    )

out = pd.DataFrame(rows)
os.makedirs("results/bias_correction", exist_ok=True)
out.to_csv("results/bias_correction/common_station_loo.csv", index=False)
print("\nSaved -> results/bias_correction/common_station_loo.csv")
