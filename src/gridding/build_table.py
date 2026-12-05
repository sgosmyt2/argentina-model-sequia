import numpy as np
import pandas as pd
import xarray as xr

from src import config


def build_table():
    """
    Table larga para el modelo: una fila por la fecha y celda, solo celdas validos
    en las tres variables dentro de Argentina.
    Salidas: data/processed/table_{res}deg.parquet
    Correr desde la raíz: python -m src.gridding.build_table
    """
    pass


if __name__ == "__main__":
    build_table()
