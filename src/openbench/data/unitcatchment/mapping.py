"""Strict same-grid reference mapping and spatial-support diagnostics."""

from __future__ import annotations

import numpy as np
import xarray as xr

from .network import UnitCatchmentNetwork


def _axis_order(values, target, *, longitude: bool, atol: float = 1e-6) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size != len(target) or not np.all(np.isfinite(values)):
        raise ValueError("Reference axis does not match the full CoLM input grid")
    if longitude:
        values = (values + 180.0) % 360.0 - 180.0
    order = np.argsort(values)
    if target[0] > target[-1]:
        order = order[::-1]
    if not np.allclose(values[order], target, rtol=0.0, atol=atol):
        raise ValueError("Reference and CoLM input grid centres differ; a verified overlap map is required")
    return order


def _check_bounds(ds, axis: str, target, order, *, longitude: bool) -> None:
    name = ds[axis].attrs.get("bounds")
    if not name:
        return  # Global regular centres uniquely determine the rectangular bounds.
    if name not in ds.variables:
        raise ValueError(f"{axis}: missing declared cell bounds {name}")
    bounds = ds[name]
    if bounds.ndim != 2 or axis not in bounds.dims:
        raise ValueError(f"{axis}: unsupported bounds dimensions")
    other = next(d for d in bounds.dims if d != axis)
    if bounds.sizes[other] != 2:
        raise ValueError(f"{axis}: expected two cell edges")
    vals = np.asarray(bounds.transpose(axis, other).values, dtype=np.float64)[order]
    delta = vals - np.asarray(target)[:, None]
    if longitude:
        delta = (delta + 180.0) % 360.0 - 180.0
    half_width = abs(target[1] - target[0]) / 2
    if not np.allclose(np.sort(delta, axis=1), [-half_width, half_width], rtol=0.0, atol=1e-6):
        raise ValueError(f"{axis}: reference cell boundaries differ from CoLM")


def reference_on_input_grid(
    ds: xr.Dataset,
    varname: str,
    network: UnitCatchmentNetwork,
    *,
    lat_name: str = "lat",
    lon_name: str = "lon",
) -> xr.DataArray:
    """Reorder identical global grids; never interpolate or infer UC geometry.

    This initial implementation intentionally rejects different resolutions,
    shifted grids, and regional subsets. A verified UC/reference overlap
    matrix is needed before extending it to those cases.
    """
    for axis in (lat_name, lon_name):
        if axis not in ds.coords or ds[axis].dims != (axis,):
            raise ValueError(f"{axis}: expected a one-dimensional coordinate")
    lat_order = _axis_order(ds[lat_name].values, network.lat, longitude=False)
    lon_order = _axis_order(ds[lon_name].values, network.lon, longitude=True)
    _check_bounds(ds, lat_name, network.lat, lat_order, longitude=False)
    _check_bounds(ds, lon_name, network.lon, lon_order, longitude=True)
    da = ds[varname]
    if set(da.dims) != {"time", lat_name, lon_name} or da.ndim != 3:
        raise ValueError("Reference fraction must have time and two rectangular grid dimensions")
    return da.isel({lat_name: lat_order, lon_name: lon_order}).transpose("time", lat_name, lon_name)


def support_diagnostics(network: UnitCatchmentNetwork, *, area_rtol: float = 1e-3) -> xr.Dataset:
    """Flag units whose mapped geographic area matches the model denominator.

    Numerical agreement is necessary, not sufficient, for physical support
    agreement; the caller must independently confirm parameter definitions.
    """
    if not np.isfinite(area_rtol) or not 0 <= area_rtol <= 0.01:
        raise ValueError("area_rtol must be between 0 and 0.01")
    mapped = network.mapped_area_m2
    topo = network.topo_area_m2
    valid = np.isfinite(topo) & (topo > 0) & (mapped > 0)
    ratio = np.divide(mapped, topo, out=np.full_like(mapped, np.nan), where=valid)
    compatible = valid & (np.abs(mapped - topo) <= area_rtol * topo)
    result = xr.Dataset(
        {
            "topo_area": ("unitcatchment", topo),
            "mapped_area": ("unitcatchment", mapped),
            "mapped_to_topo_ratio": ("unitcatchment", ratio),
            "area_support_eligible": ("unitcatchment", compatible.astype(np.int8)),
            "downstream_id": ("unitcatchment", network.downstream_id),
        },
        coords=network.coordinates(),
        attrs={
            "network_sha256": network.fingerprint,
            "area_rtol": area_rtol,
            "mapping_method": "CoLM native inpmat_area on identical rectangular input grid",
            "support_note": "Area agreement alone does not prove identical geographic/physical support.",
        },
    )
    for name in ("topo_area", "mapped_area"):
        result[name].attrs["units"] = "m2"
    return result
