"""Explicit Gregorian calendar-month and native history-window validation."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def requested_months(start: str, end: str) -> pd.PeriodIndex:
    first = pd.Period(start, freq="M")
    last = pd.Period(end, freq="M")
    if last < first:
        raise ValueError("End month precedes start month")
    return pd.period_range(first, last, freq="M")


def gregorian_times(data) -> pd.DatetimeIndex:
    values = np.asarray(data.values)
    if data.dims != ("time",) or not np.issubdtype(values.dtype, np.datetime64):
        raise ValueError("The prototype requires decoded Gregorian datetime64 time coordinates")
    times = pd.DatetimeIndex(values)
    if times.hasnans or not times.is_unique:
        raise ValueError("Missing or duplicate time labels")
    return times


def reject_zero_fill(da) -> None:
    """A declared zero fill value cannot safely distinguish dry and missing."""
    for key in ("_FillValue", "missing_value"):
        for source in (da.encoding, da.attrs):
            if key in source and np.any(np.asarray(source[key]) == 0):
                raise ValueError(f"{da.name}: zero is declared missing; recover independent quality flags first")


def check_fraction(da, *, native: bool = False) -> None:
    reject_zero_fill(da)
    unit = str(da.attrs.get("units", "")).strip().lower()
    valid_units = {"", "1", "-", "fraction", "unitless", "dimensionless", "m2 m-2", "m2/m2", "m^2/m^2"}
    # Legacy CoLM output label is tolerated only with the native area identity check.
    if native:
        valid_units.add("100%")
    if unit not in valid_units:
        raise ValueError(f"{da.name}: expected a 0–1 fraction, not {unit!r}")


# The actual CTL native binary64 output contains 1.0000000000000002.
# Permit exactly one representable float64 step above 1, only for native
# history whose area/fraction identity is checked by the caller.
NATIVE_FRACTION_MAX = float(np.nextafter(1.0, np.inf))


def checked_fraction_values(values, label: str, *, native: bool = False) -> np.ndarray:
    """Check ranges without changing values or missing-value masks.

    Reference fractions retain the strict [0, 1] contract. Native history
    alone may exceed 1 by one binary64 ULP; return that raw value unchanged
    for the subsequent area/topo_area identity check. No negative or infinite
    values, or larger positive excursions, are accepted.
    """
    values = np.asarray(values, dtype=np.float64)
    upper = NATIVE_FRACTION_MAX if native else 1.0
    if np.any(np.isinf(values) | (values < 0) | (values > upper)):
        raise ValueError(f"{label}: fraction outside [0, 1]; check units and missing-value metadata")
    return values


# CoLM records elapsed seconds as a floating-point accumulation. Permit only
# millisecond roundoff, not shortened windows or a shifted calendar boundary.
WINDOW_SECONDS_ATOL = 1e-3
GREGORIAN_CALENDARS = {"standard", "gregorian", "proleptic_gregorian"}


def _window_error(source, bad, message: str) -> None:
    indices = np.flatnonzero(bad)
    if indices.size:
        first = ", ".join(str(i + 1) for i in indices[:5])
        raise ValueError(f"{source}: {message}; record(s) {first} (one-based)")


def history_windows(ds: xr.Dataset, *, frequency: str, source: str = "<dataset>") -> pd.DataFrame:
    """Validate every supplied record against a complete natural day/month.

    CoLM writes actual elapsed seconds and end minutes, separately from time
    labels. The monthly label can be end minus 15 days (not a true midpoint).
    We also accept an exact calendar-window midpoint. Missing metadata is
    never inferred. Open the dataset with decode_timedelta=False so elapsed
    seconds stay numeric. The file-level window is not evidence that every
    unit had valid internal time steps.
    """
    if frequency not in {"day", "month"}:
        raise ValueError("frequency must be day or month")
    required = {"time", "history_window_seconds", "history_window_end_minutes"}
    missing = required - set(ds.variables)
    if missing:
        raise ValueError(f"{source}: required history window metadata missing: {sorted(missing)}")
    for name in ("time", "history_window_end_minutes"):
        da = ds[name]
        calendar = str(da.encoding.get("calendar", da.attrs.get("calendar", "standard"))).lower()
        if calendar not in GREGORIAN_CALENDARS:
            raise ValueError(f"{source}: {name} has unsupported calendar {calendar!r}")
    try:
        labels = gregorian_times(ds["time"])
    except ValueError as exc:
        raise ValueError(f"{source}: invalid time coordinate: {exc}") from exc
    end_var = ds["history_window_end_minutes"]
    end_units = str(end_var.encoding.get("units", end_var.attrs.get("units", ""))).lower()
    if not end_units.startswith("minutes since "):
        raise ValueError(f"{source}: history_window_end_minutes must declare CF minutes since an epoch")
    try:
        ends = gregorian_times(end_var)
    except ValueError as exc:
        raise ValueError(f"{source}: invalid history_window_end_minutes: {exc}") from exc
    elapsed_var = ds["history_window_seconds"]
    units = str(elapsed_var.attrs.get("units", "")).strip().lower()
    if elapsed_var.dims != ("time",) or units not in {"s", "sec", "second", "seconds"}:
        raise ValueError(f"{source}: history_window_seconds must be one-dimensional seconds")
    if not np.issubdtype(elapsed_var.dtype, np.number):
        raise ValueError(f"{source}: history_window_seconds must be numeric (decode_timedelta=False)")
    seconds = np.asarray(elapsed_var.values, dtype=np.float64)
    _window_error(source, ~np.isfinite(seconds) | (seconds <= 0), "invalid elapsed seconds")
    if not len(labels):
        raise ValueError(f"{source}: empty history time axis")
    if frequency == "day":
        starts = labels.normalize()
        expected_ends = starts + pd.Timedelta(days=1)
    else:
        periods = labels.to_period("M")
        starts = periods.to_timestamp()
        expected_ends = (periods + 1).to_timestamp()
    expected_seconds = np.asarray((expected_ends - starts).total_seconds(), dtype=np.float64)
    _window_error(
        source,
        np.abs(seconds - expected_seconds) > WINDOW_SECONDS_ATOL,
        "history averaging window is not a complete calendar day/month",
    )
    # The actual endpoint must be midnight at the correct day/month boundary.
    # An equal-length but shifted window must fail.
    _window_error(source, ends != expected_ends, "history window end is not the expected calendar boundary")
    midpoints = starts + (expected_ends - starts) / 2
    label_ok = labels == midpoints
    if frequency == "month":
        label_ok |= labels == expected_ends - pd.Timedelta(days=15)
    _window_error(source, ~label_ok, "history label does not match the verified CoLM window")
    return pd.DataFrame(
        {
            "source_file": source,
            "record_index": np.arange(len(labels), dtype=np.int64),
            "time_label": labels,
            "window_start": starts,
            "window_end": ends,
            "recorded_window_start": ends - pd.to_timedelta(seconds, unit="s"),
            "history_window_seconds": seconds,
            "calendar_window_seconds": expected_seconds,
        }
    )


def audit_history_windows(
    history_files: Iterable[str | Path],
    *,
    start: str,
    end: str,
    frequency: str,
) -> pd.DataFrame:
    """Read only time metadata; prove exact requested-calendar coverage.

    All records in matched files must have valid window metadata, including
    records outside the selected months. Only requested months enter the
    returned table. File order is irrelevant. Overlaps/duplicates or missing
    calendar intervals fail; do not choose between restart records silently.
    """
    if frequency not in {"day", "month"}:
        raise ValueError("frequency must be day or month")
    months = requested_months(start, end)
    paths = sorted({Path(path).resolve() for path in history_files})
    if not paths:
        raise ValueError("No history files")
    tables = []
    for path in paths:
        with xr.open_dataset(path, mask_and_scale=True, decode_timedelta=False) as ds:
            tables.append(history_windows(ds, frequency=frequency, source=str(path)))
    table = pd.concat(tables, ignore_index=True)
    first = months[0].start_time
    last = (months[-1] + 1).start_time
    table = table.loc[(table.window_start >= first) & (table.window_start < last)].copy()
    table = table.sort_values("window_start").reset_index(drop=True)
    duplicates = table.window_start.duplicated(keep=False)
    if duplicates.any():
        examples = table.loc[duplicates, ["window_start", "source_file"]].head(6).to_dict("records")
        raise ValueError(f"Duplicate/overlapping native history windows (possible restart overlap): {examples}")
    # Both endpoints are exact boundaries; dropping the last also supports
    # the project's minimum pandas 1.3 (before inclusive= was introduced).
    expected = pd.date_range(first, last, freq="D" if frequency == "day" else "MS")[:-1]
    actual = pd.DatetimeIndex(table.window_start)
    absent = expected.difference(actual)
    if len(absent) or len(actual) != len(expected):
        raise ValueError(f"Incomplete native calendar months; missing window starts: {list(absent[:8])}")
    return table
