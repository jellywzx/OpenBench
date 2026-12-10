"""Explicit Gregorian calendar-month handling for the initial prototype."""

from __future__ import annotations

import numpy as np
import pandas as pd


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


def checked_fraction_values(values, label: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if np.any(np.isinf(values) | (values < 0) | (values > 1)):
        raise ValueError(f"{label}: fraction outside [0, 1]; check units and missing-value metadata")
    return values
