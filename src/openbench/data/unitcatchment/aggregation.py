"""Aggregate monthly reference fractions with native unnormalised areas."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from .mapping import reference_on_input_grid, support_diagnostics
from .network import UnitCatchmentNetwork
from .temporal import check_fraction, checked_fraction_values, gregorian_times, requested_months


def aggregate_reference(
    reference_file: str | Path,
    network: UnitCatchmentNetwork,
    *,
    fraction_var: str,
    start: str,
    end: str,
    lat_name: str = "lat",
    lon_name: str = "lon",
    area_rtol: float = 1e-3,
    experimental_reference_only: bool = False,
) -> xr.Dataset:
    """Estimate UC reference area assuming uniform fraction within each cell.

    Fraction must use full geographic cell area as its denominator. The
    supplied overlap matrix describes actual geographic overlap on the same
    grid. No division by landfraction and no missing-coverage extrapolation.
    The strict path retains the numerical topo_area support gate. The
    experimental reference-only path estimates area on mapped support,
    without a common denominator or any assertion of physical comparability.
    Its distinct variable name is intentionally incompatible with scoring.
    """
    months = requested_months(start, end)
    support = support_diagnostics(network, area_rtol=area_rtol)
    strict_eligible = support["area_support_eligible"].values.astype(bool)
    eligible = (
        support["mapped_support_present"].values.astype(bool)
        if experimental_reference_only
        else strict_eligible
    )
    mapped = network.mapped_area_m2
    topo = network.topo_area_m2
    shape = (len(months), len(network.ids))
    known = np.full(shape, np.nan)
    valid_area = np.zeros(shape)
    coverage = np.full(shape, np.nan)
    area = np.full(shape, np.nan)
    fraction = np.full(shape, np.nan)
    outside = np.zeros(shape, dtype=np.int8)
    with xr.open_dataset(reference_file, mask_and_scale=True) as ds:
        ref = reference_on_input_grid(ds, fraction_var, network, lat_name=lat_name, lon_name=lon_name)
        check_fraction(ref)
        periods = gregorian_times(ref["time"]).to_period("M")
        for i, month in enumerate(months):
            indices = np.flatnonzero(periods == month)
            if indices.size != 1:
                raise ValueError(f"Expected exactly one monthly reference sample for {month}")
            values = checked_fraction_values(ref.isel(time=int(indices[0])).values, fraction_var).ravel()
            valid = np.isfinite(values)
            # Zero here is only the additive identity of the sparse operation.
            # Missing coverage is accounted for separately and never scored as zero.
            total = network.overlap @ np.where(valid, values, 0.0)
            observed = network.overlap @ valid.astype(float)
            known[i] = np.where(observed > 0, total, np.nan)
            valid_area[i] = observed
            coverage[i] = np.divide(observed, mapped, out=np.full_like(mapped, np.nan), where=mapped > 0)
            complete = eligible & (np.abs(observed - mapped) <= 1e-10 * mapped)
            if experimental_reference_only:
                area[i] = np.where(complete, total, np.nan)
                continue
            candidate = np.divide(total, topo, out=np.full_like(total, np.nan), where=complete)
            # If an approximately equal denominator produces >1, do not force
            # the physical value to fit by renormalising the area matrix.
            outside[i] = (complete & (candidate > 1.0 + 1e-10)).astype(np.int8)
            good = complete & (outside[i] == 0)
            area[i] = np.where(good, total, np.nan)
            fraction[i] = np.where(good, np.minimum(candidate, 1.0), np.nan)
    result = xr.Dataset(
        {
            "inundation_area": (("time", "unitcatchment"), area),
            "inundation_fraction": (("time", "unitcatchment"), fraction),
            "known_reference_area": (("time", "unitcatchment"), known),
            "valid_reference_area": (("time", "unitcatchment"), valid_area),
            "valid_coverage": (("time", "unitcatchment"), coverage),
            "reference_fraction_outside_support": (("time", "unitcatchment"), outside),
        },
        coords={"time": months.to_timestamp(), **network.coordinates()},
        attrs={
            **support.attrs,
            "reference_variable": fraction_var,
            "reference_denominator": "full geographic input grid cell area (user verified)",
            "allocation_assumption": "uniform reference fraction within each geographic cell",
            "coverage_policy": "complete mapped support only (1e-10 relative arithmetic tolerance)",
            "fraction_definition": "reference area / model topo_area on numerically eligible supports",
        },
    )
    for name in ("inundation_area", "known_reference_area", "valid_reference_area"):
        result[name].attrs["units"] = "m2"
    for name in ("inundation_fraction", "valid_coverage"):
        result[name].attrs["units"] = "1"
    if experimental_reference_only:
        result = result.drop_vars(["inundation_fraction", "reference_fraction_outside_support"])
        result = result.rename({"inundation_area": "experimental_reference_area"})
        result.attrs.update(
            evaluation_mode="experimental_reference_only",
            reference_denominator="assumed full geographic input grid cell area",
            fraction_definition="not calculated; model and mapped area supports are unresolved",
            support_note=(
                "Mapped-area estimate only; includes flagged within-tolerance column excess. "
                "Not an evaluation or verified physical support."
            ),
        )
    return xr.merge([result, support], compat="equals")
