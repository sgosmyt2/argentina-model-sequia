import pandas as pd
import xarray as xr

from src import config

CLIMATE = ["precip_imerg", "precip_chirps", "t2m"]


def main():
    """
    Comprobaciones de la tabla de unicidad, valores contra el NetCDF, rangos, NaN y medias mensuales.
    Correr desde la raíz: python -m src.tests.table_check
    """
    tag = str(config.TARGET_RES).replace(".", "p")
    df = pd.read_parquet(config.PROCESSED_DIR / f"table_{tag}deg.parquet")
    ds = xr.open_dataset(config.PROCESSED_DIR / f"analisis_{tag}deg.nc")

    # 1. Unicidad de la llave (fecha, lat, lon)
    dup = df.duplicated(subset=["date", "lat", "lon"]).sum()
    print(
        f"1. duplicado (date, lat, lon): {dup}  -> {'OK' if dup == 0 else 'SUSPENSO'}"
    )

    # 2. Muestra aleatoria contra el NetCDF
    sample = df.sample(20, random_state=0)
    max_err = 0.0
    for _, r in sample.iterrows():
        for var in CLIMATE:
            ref = ds[var].sel(time=r["date"], lat=r["lat"], lon=r["lon"]).item()
            max_err = max(max_err, abs(ref - r[var]))
    print(
        f"2. max diff de abs contra NetCDF (20 filas x 3 vars): {max_err:.2e}  "
        f"-> {'OK' if max_err < 1e-4 else 'FAIL'}"
    )

    # 3. Rangos por variable
    print("3. rangos:")
    print(df[CLIMATE].describe().round(2).to_string())
    frac_t2m = df["t2m"].between(0, 35).mean()
    print(f"   t2m entre 0 y 35 C: {frac_t2m:.1%} of rows")

    # 4. NaN en columnas climáticas
    nan_counts = df[CLIMATE].isna().sum()
    print(f"4. NaN de columnos climaticos:\n{nan_counts.to_string()}")
    print(f"   -> {'OK' if nan_counts.sum() == 0 else 'SUSPENSO'}")

    # 5. Medias mensuales de precipitación por mes calendario
    monthly = (
        df.assign(month=df["date"].dt.month)
        .groupby("month")[["precip_imerg", "precip_chirps"]]
        .mean()
    )
    print("5. la media de precipitacion por mes (mm/mes):")
    print(monthly.round(1).to_string())


if __name__ == "__main__":
    main()
