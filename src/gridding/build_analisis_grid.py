from pathlib import Path

import numpy as np
import xarray as xr

from src import config
from src.gridding.regrid import make_target, regrid


def build_analisis_grid():
    """
    Regrilla IMERG (corregido), CHIRPS (crudo) y ERA5 t2m al grid objetivo
    para el periodo de análisis, y guarda un único NetCDF alineado.
    Correr desde la raíz del repo: python -m src.gridding.build_analysis_grid
    """
    period = slice(config.ANALYSIS_START, config.ANALYSIS_END)
    grid = make_target(
        lat_min=config.DOMAIN["lat_min"],
        lat_max=config.DOMAIN["lat_max"],
        lon_min=config.DOMAIN["lon_min"],
        lon_max=config.DOMAIN["lon_max"],
        res=config.TARGET_RES,
    )
    print(f"target {config.TARGET_RES}: {len(grid.lat)} x {len(grid.lon)} cells")

    imerg = (
        xr.open_dataset(config.IMERG_OUTPUT_NC)["precip_month"].sel(time=period).load()
    )
    era5 = xr.open_dataset(config.ERA5_OUTPUT_NC)["t2m"].sel(time=period).load()
    chirps = xr.open_dataset(config.CHIRPS_DATA)["precip_month"].sel(time=period).load()

    assert np.array_equal(
        imerg.time.values, chirps.time.values
    ), "IMERG/CHIRPS fechas son diferentes"
    assert np.array_equal(
        imerg.time.values, era5.time.values
    ), "IMERG/ERA5 fechas son diferentes"

    imerg_method = "nearest" if np.isclose(config.TARGET_RES, 0.1) else "block_mean"
    fields = {
        "precip_imerg": regrid(imerg, grid, imerg_method),
        "precip_chirps": regrid(chirps, grid, "block_mean"),
        "t2m": regrid(era5, grid, "linear"),
    }

    if imerg_method == "nearest":
        ref = imerg.sel(lat=grid.lat, lon=grid.lon, method="nearest")
        print(
            f"IMERG max abs dif contra nativo: {np.nanmax(np.abs(fields['precip_imerg'].values - ref.values)):.3e}"
        )
    for k, v in fields.items():
        print(f"{k:14s} forma {v.shape} NaN fracción {float(v.isnull().mean()):.3f}")

    out = xr.Dataset({k: v.astype("float32") for k, v in fields.items()})
    tag = str(config.TARGET_RES).replace(".", "p")
    path = config.PROCESSED_DIR / f"analisis_{tag}deg.nc"
    out.to_netcdf(path)
    print(f"Guardar {path} ({path.stat().st_size / 1e6:.0f} MB)")
    return path


if __name__ == "__main__":
    build_analisis_grid()
