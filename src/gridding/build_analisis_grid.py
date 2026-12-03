from pathlib import Path

import numpy as np
import xarray as xr
from regrid import make_target, regrid

import src.config


def build_analisis_grid():
    """
    Regrilla IMERG (corregido), CHIRPS (crudo) y ERA5 t2m al grid objetivo
    para el periodo de análisis, y guarda un único NetCDF alineado.
    Correr desde la raíz del repo: python src.gridding.build_analysis_grid
    """
    pass


if __name__ == "__main__":
    build_analisis_grid()
