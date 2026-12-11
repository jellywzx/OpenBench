"""Read native (unsharded) CoLM history without treating outlets as grid means."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import xarray as xr

from openbench.data.time_utils import resample_time

from .network import UnitCatchmentNetwork, _area_values
from .temporal import (
    NATIVE_FRACTION_MAX,
    audit_history_windows,
    check_fraction,
    checked_fraction_values,
    history_windows,
    reject_zero_fill,
    requested_months,
)


def _check_history_grid(ds: xr.Dataset, network: UnitCatchmentNetwork) -> None:
    for name, target in (("lat_ucat", network.lat), ("lon_ucat", network.lon)):
        if name not in ds.coords or ds[name].dims != (name,):
            raise ValueError(f"{name}: expected the native unsharded Unitcatchment axis")
        values = np.asarray(ds[name].values)
        if values.shape != target.shape or not np.allclose(values, target, atol=1e-6, rtol=0.0):
            raise ValueError(f"{name}: history grid/order does not match CoLM network")


# Limit intermediate dense reads to four consecutive records and about
# 32 MiB of decoded values (at least one complete plane must fit in memory).
_MAX_READ_RECORDS = 4
_READ_BLOCK_BYTES = 32 * 1024**2


def _extract(da: xr.DataArray, network: UnitCatchmentNetwork, indices) -> xr.DataArray:
    """Read contiguous dense time slabs, then gather paired slots in NumPy.

    Avoid backend vectorized point indexing over hundreds of thousands of
    unit-catchments. Preserve requested record order, original unit ID order,
    decoded masks, numeric values, and variable attributes. Never average or
    remap the rectangular output slots.
    """
    if set(da.dims) != {"time", "lat_ucat", "lon_ucat"} or da.ndim != 3:
        raise ValueError(f"{da.name}: expected native (time, lat_ucat, lon_ucat) history")
    take = np.asarray(indices)
    if take.ndim != 1 or not np.issubdtype(take.dtype, np.integer):
        raise ValueError("Native history indices must be one-dimensional integers")
    if np.any((take < 0) | (take >= da.sizes["time"])):
        raise ValueError("Native history record index outside file")
    take = take.astype(np.int64, copy=False)
    plane_bytes = da.sizes["lat_ucat"] * da.sizes["lon_ucat"] * max(8, da.dtype.itemsize)
    block_records = max(1, min(_MAX_READ_RECORDS, _READ_BLOCK_BYTES // max(1, plane_bytes)))
    values = np.empty((len(take), len(network.ids)), dtype=da.dtype)
    pos = 0
    while pos < len(take):
        stop = pos + 1
        while stop < len(take) and stop - pos < block_records and take[stop] == take[stop - 1] + 1:
            stop += 1
        # Use basic slicing on the file backend; NumPy does paired (y, x)
        # indexing only after CF decoding and materialization of the slab.
        slab = (
            da.isel(time=slice(int(take[pos]), int(take[stop - 1]) + 1))
            .transpose("time", "lat_ucat", "lon_ucat")
            .to_numpy()
        )
        values[pos:stop] = slab[:, network.outlet_y, network.outlet_x]
        del slab
        pos = stop
    return xr.DataArray(
        values,
        dims=("time", "unitcatchment"),
        coords={"time": da["time"].values[take], "unitcatchment": network.ids},
        name=da.name,
        attrs=da.attrs,
    )


def _read_native_records(
    path: str,
    records,
    network: UnitCatchmentNetwork,
    *,
    frequency: str,
    area_var: str,
    fraction_var: str,
) -> tuple[xr.DataArray, float, int, float]:
    """Extract and validate paired records and report raw fraction roundoff."""
    topo = network.topo_area_m2
    valid_topo = np.isfinite(topo) & (topo > 0)
    records = records.reset_index(drop=True)
    take = records["record_index"].to_numpy(dtype=np.int64)
    with xr.open_dataset(path, mask_and_scale=True, decode_timedelta=False) as ds:
        _check_history_grid(ds, network)
        # Recheck time metadata in the same open file used for extraction.
        current = history_windows(ds, frequency=frequency, source=path).iloc[take].reset_index(drop=True)
        if not current.equals(records):
            raise ValueError(f"{path}: history time metadata changed after audit")
        for name in (area_var, fraction_var):
            if name not in ds:
                raise ValueError(f"{path}: missing {name}")
        reject_zero_fill(ds[area_var])
        check_fraction(ds[fraction_var], native=True)
        areas = _area_values(_extract(ds[area_var], network, take), "m2")
        fractions = checked_fraction_values(
            _extract(ds[fraction_var], network, take).values, fraction_var, native=True
        )
        # Retain the source values for the identity check; no clipping here.
        above_one = fractions > 1.0
        above_one_count = int(np.count_nonzero(above_one))
        max_excess = float(np.max(fractions[above_one] - 1.0)) if above_one_count else 0.0
        if np.any(np.isinf(areas) | (areas < 0)):
            raise ValueError(f"{path}: invalid native flood area")
        area_valid = np.isfinite(areas)
        frac_valid = np.isfinite(fractions)
        if np.any((area_valid != frac_valid) & valid_topo[None, :]):
            raise ValueError(f"{path}: inconsistent area/fraction masks on positive topo_area")
        if np.any((areas > 0) & ~valid_topo[None, :]):
            raise ValueError(f"{path}: positive flood area with no positive topo_area")
        paired = area_valid & frac_valid & valid_topo[None, :]
        ratio = np.divide(areas, topo[None, :], out=np.full_like(areas, np.nan), where=paired)
        if not np.allclose(ratio[paired], fractions[paired], rtol=1e-5, atol=1e-8):
            raise ValueError(f"{path}: f_floodarea / topo_area disagrees with f_floodfrc")
        if np.any(ratio[paired] > 1.0 + 1e-7):
            raise ValueError(f"{path}: reconstructed native fraction exceeds 1")
        max_error = float(np.max(np.abs(ratio[paired] - fractions[paired]))) if paired.any() else 0.0
    data = xr.DataArray(
        np.where(paired, areas, np.nan),
        dims=("time", "unitcatchment"),
        coords={"time": records["window_start"].to_numpy(), "unitcatchment": network.ids},
        name="inundation_area",
        attrs={"units": "m2"},
    )
    return data, max_error, above_one_count, max_excess


def read_colm_history(
    history_files: Iterable[str | Path],
    network: UnitCatchmentNetwork,
    *,
    start: str,
    end: str,
    frequency: str,
    area_var: str = "f_floodarea",
    fraction_var: str = "f_floodfrc",
) -> xr.Dataset:
    """Extract UC time series and compute complete-calendar-month means.

    Require actual window-end and elapsed-second metadata, verified against
    complete Gregorian natural days/months. Reject gaps, overlaps and short
    windows before reading any flood values. Reuse OpenBench's shared time
    resampler after validation (equal-duration days, one record per month).
    Incomplete per-unit coverage remains missing. File-level window length
    cannot prove internal substep coverage for each unit. No interpolation,
    area redistribution or missing-value filling is used.
    """
    if frequency not in {"day", "month"}:
        raise ValueError("frequency must be day or month")
    months = requested_months(start, end)
    n = len(network.ids)
    counts = np.zeros((len(months), n), dtype=np.uint16)
    expected = months.days_in_month.to_numpy() if frequency == "day" else np.ones(len(months), dtype=int)
    expected_seconds = months.days_in_month.to_numpy(dtype=np.int64) * 86400
    month_lookup = {month: i for i, month in enumerate(months)}
    paths = sorted({Path(path).resolve() for path in history_files})
    windows = audit_history_windows(paths, start=start, end=end, frequency=frequency)
    topo = network.topo_area_m2
    valid_topo = np.isfinite(topo) & (topo > 0)
    max_error = 0.0
    native_above_one_count = 0
    max_native_excess = 0.0
    areas = np.full((len(months), n), np.nan, dtype=np.float64)
    # Keep at most one calendar month of native daily records in memory.
    # Window validation guarantees equal-duration days (or one monthly mean),
    # so the original OpenBench arithmetic mean is the correct reduction.
    for month, monthly_records in windows.groupby(windows["window_start"].dt.to_period("M"), sort=True):
        i = month_lookup[month]
        chunks = []
        for path, records in monthly_records.groupby("source_file", sort=False):
            data, error, above_one_count, max_excess = _read_native_records(
                path,
                records,
                network,
                frequency=frequency,
                area_var=area_var,
                fraction_var=fraction_var,
            )
            chunks.append(data)
            max_error = max(max_error, error)
            native_above_one_count += above_one_count
            max_native_excess = max(max_native_excess, max_excess)
        values = xr.concat(chunks, dim="time").sortby("time") if len(chunks) > 1 else chunks[0].sortby("time")
        if values.sizes["time"] != expected[i]:
            raise ValueError(f"Incomplete native calendar month: {month}")
        monthly = resample_time(values, "MS", "mean")
        if monthly.sizes["time"] != 1 or monthly.time.values[0] != month.start_time.to_datetime64():
            raise ValueError(f"Unexpected resampled calendar month: {month}")
        counts[i] = values.count("time").values
        # Preserve the existing native strict completeness policy; do not
        # change the general OpenBench default for ordinary resampling.
        complete_month = (counts[i] == expected[i]) & valid_topo
        areas[i] = np.where(complete_month, monthly.isel(time=0).values, np.nan)
    complete = (counts == expected[:, None]) & valid_topo[None, :]
    # Nominal time represented by finite records, not a per-unit substep audit.
    record_seconds = np.full(len(months), 86400, dtype=np.int64) if frequency == "day" else expected_seconds
    valid_seconds = counts.astype(np.int64) * record_seconds[:, None]
    fractions = np.divide(areas, topo[None, :], out=np.full_like(areas, np.nan), where=complete)
    # Retain the existing reconstructed-ratio check (1e-7 in the daily
    # reader). Bound only the derived monthly fraction, never the area.
    # Report the correction explicitly.
    monthly_above_one = fractions > 1.0
    monthly_above_one_count = int(np.count_nonzero(monthly_above_one))
    max_monthly_excess = float(np.max(fractions[monthly_above_one] - 1.0)) if monthly_above_one_count else 0.0
    fractions = np.minimum(fractions, 1.0)
    result = xr.Dataset(
        {
            "inundation_area": (("time", "unitcatchment"), areas),
            "inundation_fraction": (("time", "unitcatchment"), fractions),
            "history_valid_count": (("time", "unitcatchment"), counts),
            "history_expected_count": ("time", expected),
            "history_expected_seconds": ("time", expected_seconds, {"units": "s"}),
            "history_valid_seconds": (
                ("time", "unitcatchment"),
                valid_seconds,
                {"units": "s", "long_name": "nominal calendar duration of finite paired native records"},
            ),
        },
        coords={"time": months.to_timestamp(), **network.coordinates()},
        attrs={
            "network_sha256": network.fingerprint,
            "native_history_frequency": frequency,
            "time_assumption": "verified Gregorian natural day/month windows; shared OpenBench mean",
            "history_resampling_method": "openbench.data.time_utils.resample_time(time=MS, how=mean)",
            "history_window_metadata_policy": "required elapsed seconds and actual end minutes; no inferred windows",
            "history_window_coverage_note": "file-level duration does not establish per-unit internal substep coverage",
            "history_window_max_duration_error_seconds": float(
                np.abs(windows["history_window_seconds"] - windows["calendar_window_seconds"]).max()
            ),
            "source_file_count": len(paths),
            "selected_source_file_count": int(windows["source_file"].nunique()),
            "max_native_fraction_identity_error": max_error,
            "native_fraction_upper_bound": NATIVE_FRACTION_MAX,
            "native_fraction_raw_above_one_count": native_above_one_count,
            "max_native_fraction_raw_excess": max_native_excess,
            "monthly_fraction_clipped_above_one_count": monthly_above_one_count,
            "max_monthly_fraction_excess_before_clipping": max_monthly_excess,
            "history_extraction_method": "contiguous time slabs; numpy paired outlet indices",
            "history_max_dense_read_records": _MAX_READ_RECORDS,
            "history_dense_read_target_bytes": _READ_BLOCK_BYTES,
            "fraction_definition": "monthly native area / topo_area, verified against native fraction",
        },
    )
    result["inundation_area"].attrs["units"] = "m2"
    result["inundation_fraction"].attrs["units"] = "1"
    return result
