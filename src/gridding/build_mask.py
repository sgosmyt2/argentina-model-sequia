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
    pass


if __name__ == "__main__":
    build_mask()
