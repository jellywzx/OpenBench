"""Read native (unsharded) CoLM history without treating outlets as grid means."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import xarray as xr

from .network import UnitCatchmentNetwork, _area_values
from .temporal import (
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


def _extract(da: xr.DataArray, network: UnitCatchmentNetwork, indices) -> xr.DataArray:
    if set(da.dims) != {"time", "lat_ucat", "lon_ucat"} or da.ndim != 3:
        raise ValueError(f"{da.name}: expected native (time, lat_ucat, lon_ucat) history")
    return da.isel(
        time=indices,
        lat_ucat=xr.DataArray(network.outlet_y, dims="unitcatchment"),
        lon_ucat=xr.DataArray(network.outlet_x, dims="unitcatchment"),
    ).transpose("time", "unitcatchment")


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
    windows before reading any flood values. Use canonical calendar duration
    weights after validation (equal daily weights, one record per month).
    Incomplete per-unit coverage remains missing. File-level window length
    cannot prove internal substep coverage for each unit. No interpolation,
    area redistribution or missing-value filling is used.
    """
    if frequency not in {"day", "month"}:
        raise ValueError("frequency must be day or month")
    months = requested_months(start, end)
    n = len(network.ids)
    sums = np.zeros((len(months), n), dtype=np.float64)
    counts = np.zeros((len(months), n), dtype=np.uint16)
    observed = np.zeros(len(months), dtype=np.int64)
    expected = months.days_in_month.to_numpy() if frequency == "day" else np.ones(len(months), dtype=int)
    expected_seconds = months.days_in_month.to_numpy(dtype=np.int64) * 86400
    month_lookup = {month: i for i, month in enumerate(months)}
    paths = sorted({Path(path).resolve() for path in history_files})
    windows = audit_history_windows(paths, start=start, end=end, frequency=frequency)
    topo = network.topo_area_m2
    valid_topo = np.isfinite(topo) & (topo > 0)
    max_error = 0.0
    for path, records in windows.groupby("source_file", sort=False):
        records = records.reset_index(drop=True)
        take = records["record_index"].to_numpy(dtype=np.int64)
        with xr.open_dataset(path, mask_and_scale=True, decode_timedelta=False) as ds:
            _check_history_grid(ds, network)
            # Recheck time metadata in the same open file used for extraction.
            current = history_windows(ds, frequency=frequency, source=path).iloc[take].reset_index(drop=True)
            if not current.equals(records):
                raise ValueError(f"{path}: history time metadata changed after audit")
            periods = records["window_start"].dt.to_period("M")
            durations = records["calendar_window_seconds"].to_numpy()
            for name in (area_var, fraction_var):
                if name not in ds:
                    raise ValueError(f"{path}: missing {name}")
            reject_zero_fill(ds[area_var])
            check_fraction(ds[fraction_var], native=True)
            areas = _area_values(_extract(ds[area_var], network, take), "m2")
            fractions = checked_fraction_values(_extract(ds[fraction_var], network, take).values, fraction_var)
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
            if paired.any():
                max_error = max(max_error, float(np.max(np.abs(ratio[paired] - fractions[paired]))))
            for j, month in enumerate(periods):
                i = month_lookup[month]
                observed[i] += 1
                sums[i] += np.where(paired[j], areas[j] * durations[j], 0.0)
                counts[i] += paired[j].astype(np.uint16)
    if not np.array_equal(observed, expected):
        bad = [str(months[i]) for i in np.flatnonzero(observed != expected)]
        raise ValueError(f"Incomplete native calendar months: {bad}")
    complete = (counts == expected[:, None]) & valid_topo[None, :]
    areas = np.divide(sums, expected_seconds[:, None], out=np.full_like(sums, np.nan), where=complete)
    # Nominal time represented by finite records, not a per-unit substep audit.
    record_seconds = np.full(len(months), 86400, dtype=np.int64) if frequency == "day" else expected_seconds
    valid_seconds = counts.astype(np.int64) * record_seconds[:, None]
    fractions = np.divide(areas, topo[None, :], out=np.full_like(areas, np.nan), where=complete)
    # Only roundoff-sized overshoots validated above are bounded.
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
            "time_assumption": "verified Gregorian natural day/month windows; canonical calendar duration weights",
            "history_window_metadata_policy": "required elapsed seconds and actual end minutes; no inferred windows",
            "history_window_coverage_note": "file-level duration does not establish per-unit internal substep coverage",
            "history_window_max_duration_error_seconds": float(
                np.abs(windows["history_window_seconds"] - windows["calendar_window_seconds"]).max()
            ),
            "source_file_count": len(paths),
            "selected_source_file_count": int(windows["source_file"].nunique()),
            "max_native_fraction_identity_error": max_error,
            "fraction_definition": "monthly native area / topo_area, verified against native fraction",
        },
    )
    result["inundation_area"].attrs["units"] = "m2"
    result["inundation_fraction"].attrs["units"] = "1"
    return result
