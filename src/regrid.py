from dataclasses import dataclass

import numpy as np
import xarray as xr


@dataclass
class GridSpec:
    res: float
    lat: np.ndarray  # centros, ascendantes
    lon: np.ndarray  # centros, ascendantes
    lat_edges: np.ndarray  # bordes, ascendantes, len = len(lat) + 1
    lon_edges: np.ndarray


def make_target(lat_min, lat_max, lon_min, lon_max, res):
    """Grid objetivo cuyos bordes son multiplos del res"""
    lat_edges = np.round(
        np.arange(np.floor(lat_min / res), np.ceil(lat_max / res) + 1) * res, 10
    )
    lon_edges = np.round(
        np.arange(np.floor(lon_min / res), np.ceil(lon_max / res) + 1) * res, 10
    )
    lat = (lat_edges[:-1] + lat_edges[1:]) / 2
    lon = (lon_edges[:-1] + lon_edges[1:]) / 2
    return GridSpec(res, lat, lon, lat_edges, lon_edges)


def edges_from_centres(c):
    """Bordes a partir de centro ascendentes, asumiendo paso uniforme"""
    d = c[1] - c[0]
    return np.concatenate([[c[0] - d / 2], (c[:-1] + c[1:]) / 2, [c[-1] + d / 2]])


def overlap(tgt_edges, src_edges):
    """Matriz W[i, j] es longitud de solapomiento entre celda objetivo i y fuente j"""
    lo = np.maximum(tgt_edges[:-1, None], src_edges[None, :-1])
    hi = np.minimum(tgt_edges[1:, None], src_edges[None, 1:])
    return np.clip(hi - lo, 0.0, None)


def block_mean(da, grid):
    src_lat = da["lat"].values
    src_lon = da["lon"].values
    Wlat = overlap(grid.lat_edges, edges_from_centres(src_lat))
    Wlon = overlap(grid.lon_edges, edges_from_centres(src_lon))

    X = da.transpose(..., "lat", "lon").values
    valid = np.isfinite(X).astype("float")
    Xz = np.where(valid > 0, X, 0.0)

    # Promedio ponderado por solapamiento, ignorando NaN.
    # El cociente cancela los pesos normalizantes, así que no hace falta normalizar W.
    num = np.einsum("il,...lm,jm->...ij", Wlat, Xz, Wlon)
    den = np.einsum("il,...lm,jm->...ij", Wlat, valid, Wlon)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out = np.where(den > 0, out, np.nan)

    dims = [d for d in da.dims if d not in ("lat", "lon")] + ["lat", "lon"]
    coords = {d: da[d] for d in da.dims if d not in ("lat", "lon")}
    coords["lat"] = grid.lat
    coords["lon"] = grid.lon
    return xr.DataArray(out, dims=dims, coords=coords, name=da.name, attrs=da.attrs)


def regrid(da, grid, method):
    """
    da: dataarray con dims que incluyen lat y lon
    grid: gridspec de make_target
    method: block_mean, linear, nearest
    """
    da = da.sortby("lat").sortby("lon")
    if method == "block_mean":
        return block_mean(da, grid)
    if method in ("linear", "nearest"):
        return da.interp(lat=grid.lat, lon=grid.lon, method=method)
    raise ValueError(f"metodo desconocido: {method}")
