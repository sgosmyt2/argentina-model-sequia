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
    tag = str(config.TARGET_RES).replace(".", "p")
    ds = xr.open_dataset(config.PROCESSED_DIR / f"analisis_{tag}deg.nc")
    mask = xr.open_dataarray(config.PROCESSED_DIR / f"mask_{tag}deg.nc").astype(bool)

    # una celda entra solo si es válida en las tres variables y dentro del polígono
    valid = (
        mask
        & ds["precip_imerg"].notnull().any("time")
        & ds["precip_chirps"].notnull().any("time")
        & ds["t2m"].notnull().any("time")
    )
    ds = ds.where(valid)

    df = ds.to_dataframe().dropna(how="all", subset=list(ds.data_vars)).reset_index()
    df = df.rename(columns={"time": "date"})
    df["date"] = pd.to_datetime(df["date"])
    df["chirps_ok"] = df["precip_chirps"].notna()

    # Cuando implemento ndvi usamos estes
    df["ndvi_persistence"] = np.nan
    df["sepa_label"] = np.nan

    df = df[
        [
            "date",
            "lat",
            "lon",
            "precip_imerg",
            "precip_chirps",
            "chirps_ok",
            "t2m",
            "ndvi_persistence",
            "sepa_label",
        ]
    ]

    path = config.PROCESSED_DIR / f"table_{tag}deg.parquet"
    df.to_parquet(path, index=False)
    print(
        f"filas: {len(df):,}  cells: {df[['lat','lon']].drop_duplicates().shape[0]:,}  "
        f"fechas: {df['date'].nunique()}"
    )
    print(f"Guardar {path} ({path.stat().st_size / 1e6:.0f} MB)")
    return df


if __name__ == "__main__":
    build_table()
