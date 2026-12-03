import geopandas as gpd
import numpy as np
import regionmask
import xarray as xr

from src import config
from src.gridding.regrid import make_target


def build_mask():
    """
    Máscara de Argentina en el grid objetivo. Guarda data/processed/mask_{res}deg.nc
    con una variable booleana Argentina. Correr desde la raíz: python -m src.gridding.build_mask
    """
    grid = make_target(
        lat_min=config.DOMAIN["lat_min"],
        lat_max=config.DOMAIN["lat_max"],
        lon_min=config.DOMAIN["lon_min"],
        lon_max=config.DOMAIN["lon_max"],
        res=config.TARGET_RES,
    )

    gdf = gpd.read_file(
        config.PROJECT_ROOT / "data" / "json" / "ne_50m_admin_0_countries.json"
    )
    arg = gdf[gdf["ADMIN"] == "Argentina"]
    geom = arg.geometry.iloc[0]

    regions = regionmask.Regions([geom])
    mask = regions.mask(grid.lon, grid.lat, lon_name="lon", lat_name="lat")
    inside = ~np.isnan(mask.values)

    da = xr.DataArray(
        inside,
        dims=["lat", "lon"],
        coords={"lat": grid.lat, "lon": grid.lon},
        name="argentina",
    )
    path = (
        config.PROCESSED_DIR / f"mask_{str(config.TARGET_RES).replace('.', 'p')}deg.nc"
    )
    print(
        f"cells inside Argentina: {int(inside.sum())} of {inside.size} ({inside.mean():.1%})"
    )
    print(f"saved {path}")
    return da


if __name__ == "__main__":
    build_mask()
