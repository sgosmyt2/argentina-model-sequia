import numpy as np
import xarray as xr

from src import config
from src.gridding.regrid import make_target, regrid


def main():
    mask = xr.open_dataarray(
        config.PROCESSED_DIR / f"mask_{str(config.TARGET_RES).replace('.', 'p')}deg.nc"
    ).values.astype(bool)

    grid = make_target(
        lat_min=config.DOMAIN["lat_min"],
        lat_max=config.DOMAIN["lat_max"],
        lon_min=config.DOMAIN["lon_min"],
        lon_max=config.DOMAIN["lon_max"],
        res=config.TARGET_RES,
    )

    chirps = xr.open_dataset(config.CHIRPS_DATA)["precip_month"].sel(time="2015-01-01")
    chirps_t = regrid(chirps, grid, "block_mean").values
    chirps_valid = np.isfinite(chirps_t)

    era5 = xr.open_dataset(config.ERA5_OUTPUT_NC)["t2m"].sel(time="2015-01-01")
    era5_t = regrid(era5, grid, "linear").values
    era5_valid = np.isfinite(era5_t)

    print(f"máscara dentro:       {mask.sum()} celdas ({mask.mean():.1%})")
    print(
        f"CHIRPS valido:      {chirps_valid.sum()} celdas ({chirps_valid.mean():.1%})"
    )
    print(f"t2m valido:         {era5_valid.sum()} celdas ({era5_valid.mean():.1%})")
    print(
        f"máscara contra CHIRPS:    {np.sum(mask != chirps_valid)} celdas no de acuerdo"
    )
    print(
        f"máscara contra t2m:       {np.sum(mask != era5_valid)} celdas no de acuerdo"
    )
    print(
        f"CHIRPS contra t2m:     {np.sum(chirps_valid != era5_valid)} celdas no de acuerdo"
    )
    print(f"valido en los tres: {np.sum(mask & chirps_valid & era5_valid)} celdas")


if __name__ == "__main__":
    main()
