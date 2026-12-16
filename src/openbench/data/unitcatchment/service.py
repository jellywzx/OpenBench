"""Reusable, non-scoring native unit-catchment preprocessing and area matching.

This module deliberately has no dependency on evaluation, metrics or scores.
Reference estimates and simulated flood areas retain their distinct supports.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr

from openbench.util.netcdf import write_file_atomic, write_netcdf_atomic

from .aggregation import aggregate_reference
from .alignment import canonicalize_native_dataset
from .colm_reader import read_colm_history
from .mapping import grid_support_diagnostics, reference_on_input_grid, support_diagnostics
from .network import UnitCatchmentNetwork, read_colm_network
from .temporal import check_fraction, gregorian_times, requested_months


@dataclass(frozen=True)
class SpatialInputs:
    network: UnitCatchmentNetwork
    support: xr.Dataset
    grid_support: xr.Dataset


@dataclass(frozen=True)
class ExperimentalAreaMatch:
    """In-memory products; no evaluation or score fields."""

    spatial: SpatialInputs
    simulation: xr.Dataset
    reference: xr.Dataset
    matched: xr.Dataset
    summary: dict


def prepare_spatial_inputs(
    *,
    network_file: str | Path,
    reference_file: str | Path,
    fraction_var: str,
    overlap_area_unit: str,
    lat_name: str = "lat",
    lon_name: str = "lon",
    grid_area_basis: str = "colm_sphere",
    area_rtol: float = 1e-3,
    overlap_unit_override_reason: str | None = None,
) -> SpatialInputs:
    """Shared spatial preflight for legacy standalone modes and area matching."""
    network = read_colm_network(
        network_file,
        overlap_area_unit=overlap_area_unit,
        area_rtol=area_rtol,
        grid_area_basis=grid_area_basis,
        overlap_unit_override_reason=overlap_unit_override_reason,
    )
    support = support_diagnostics(network, area_rtol=area_rtol)
    grid_support = grid_support_diagnostics(network)
    with xr.open_dataset(reference_file, mask_and_scale=True) as ds:
        ref = reference_on_input_grid(ds, fraction_var, network, lat_name=lat_name, lon_name=lon_name)
        check_fraction(ref)
    return SpatialInputs(network, support, grid_support)


def _require_variable(ds: xr.Dataset, name: str, dims: tuple[str, ...], units: str | None = None) -> xr.DataArray:
    if name not in ds or set(ds[name].dims) != set(dims) or ds[name].ndim != len(dims):
        raise ValueError(f"{name}: expected dimensions {dims}")
    if units is not None and ds[name].attrs.get("units") != units:
        raise ValueError(f"{name}: expected units {units}")
    return ds[name].transpose(*dims)


def match_experimental_area(
    simulation: xr.Dataset,
    reference: xr.Dataset,
    network: UnitCatchmentNetwork,
    *,
    start: str,
    end: str,
    area_rtol: float = 1e-3,
) -> xr.Dataset:
    """Match products of read_colm_history and experimental reference aggregation.

    Accept reordered unique IDs, but reject missing/extra IDs, different
    fingerprints, noncanonical/incomplete monthly labels and incompatible
    reference provenance. Numeric support eligibility is a diagnostic only.
    Keep separate, unmasked source areas and an explicit finite-pair mask.
    Empty paired monthly totals are NaN, never zero.
    """
    sim = canonicalize_native_dataset(simulation, network)
    ref = canonicalize_native_dataset(reference, network)
    expected = requested_months(start, end).to_timestamp()
    for label, ds in (("simulation", sim), ("reference", ref)):
        if not gregorian_times(ds["time"]).equals(expected):
            raise ValueError(f"{label}: expected exact requested calendar-month starts")
        for name in ("representative_lat", "representative_lon"):
            _, values = network.coordinates()[name]
            if name not in ds.coords or ds[name].dims != ("unitcatchment",):
                raise ValueError(f"{label}: missing representative coordinate {name}")
            if not np.array_equal(ds[name].values, values):
                raise ValueError(f"{label}: representative coordinate {name} differs from network")
    sim, ref = xr.align(sim, ref, join="exact")
    if ref.attrs.get("evaluation_mode") != "experimental_reference_only" or any(
        name in ref for name in ("inundation_area", "inundation_fraction")
    ):
        raise ValueError("Expected experimental_reference_only area product, not a scoring reference")

    support = support_diagnostics(network, area_rtol=area_rtol)
    for key, value in support.attrs.items():
        # The experimental reference replaces support_note with a stronger warning.
        if key != "support_note" and ref.attrs.get(key) != value:
            raise ValueError(f"Reference support metadata differs: {key}")
    for name in support.data_vars:
        if name not in ref or not ref[name].identical(support[name]):
            raise ValueError(f"Reference support diagnostic differs: {name}")

    dims = ("time", "unitcatchment")
    sim_area = _require_variable(sim, "inundation_area", dims, "m2")
    ref_area = _require_variable(ref, "experimental_reference_area", dims, "m2")
    for name, area in (("simulation", sim_area), ("reference", ref_area)):
        if bool((np.isinf(area) | (area < 0)).any()):
            raise ValueError(f"{name}: invalid area")
    paired = np.isfinite(sim_area) & np.isfinite(ref_area)
    result = support.copy(deep=False)
    result["simulation_area"] = sim_area
    result["experimental_reference_area"] = ref_area
    result["paired_valid"] = paired.astype(np.int8)
    result["paired_valid"].attrs["long_name"] = "both source areas finite; not physical support confirmation"
    for name, var_dims, units in (
        ("history_valid_count", dims, None),
        ("history_expected_count", ("time",), None),
        ("history_valid_seconds", dims, "s"),
        ("history_expected_seconds", ("time",), "s"),
    ):
        result[name] = _require_variable(sim, name, var_dims, units)
    for name, units in (("valid_coverage", "1"), ("known_reference_area", "m2"), ("valid_reference_area", "m2")):
        result[name] = _require_variable(ref, name, dims, units)
    result["paired_unit_count"] = paired.sum("unitcatchment")
    for name, area in (("paired_simulation_area_total", sim_area), ("paired_reference_area_total", ref_area)):
        result[name] = area.where(paired).sum("unitcatchment", skipna=True, min_count=1)
        result[name].attrs["units"] = "m2"
    result.attrs.update(
        evaluation_mode="experimental_area_match",
        physical_support_user_confirmed=0,
        scoring_performed=0,
        simulation_area_definition="monthly native CoLM flood area on model topo_area support",
        reference_area_definition="experimental uniform-within-cell area on mapped overlap support",
        reference_denominator=ref.attrs.get("reference_denominator", "assumed full geographic input grid cell area"),
        allocation_assumption=ref.attrs.get(
            "allocation_assumption", "uniform reference fraction within each geographic cell"
        ),
        coverage_policy=ref.attrs.get("coverage_policy", ""),
        pairing_policy="finite simulation and reference areas; numerical area eligibility remains a separate flag",
        support_note="Experimental area comparison only; physical support and variable definitions are unresolved.",
    )
    return result


def prepare_experimental_area_match(
    *,
    network_file: str | Path,
    history_files: Iterable[str | Path],
    reference_file: str | Path,
    fraction_var: str,
    start: str,
    end: str,
    history_frequency: str,
    overlap_area_unit: str,
    lat_name: str = "lat",
    lon_name: str = "lon",
    grid_area_basis: str = "colm_sphere",
    area_rtol: float = 1e-3,
    overlap_unit_override_reason: str | None = None,
) -> ExperimentalAreaMatch:
    """Run the validated native readers and return an experimental matched product.

    The caller supplies the actual network and reference-fraction definition.
    This function never asserts physical support or calls an evaluator.
    """
    paths = sorted({Path(path).resolve() for path in history_files})
    spatial = prepare_spatial_inputs(
        network_file=network_file,
        reference_file=reference_file,
        fraction_var=fraction_var,
        overlap_area_unit=overlap_area_unit,
        lat_name=lat_name,
        lon_name=lon_name,
        grid_area_basis=grid_area_basis,
        area_rtol=area_rtol,
        overlap_unit_override_reason=overlap_unit_override_reason,
    )
    network = spatial.network
    sim = read_colm_history(paths, network, start=start, end=end, frequency=history_frequency)
    ref = aggregate_reference(
        reference_file,
        network,
        fraction_var=fraction_var,
        start=start,
        end=end,
        lat_name=lat_name,
        lon_name=lon_name,
        area_rtol=area_rtol,
        experimental_reference_only=True,
    )
    matched = match_experimental_area(sim, ref, network, start=start, end=end, area_rtol=area_rtol)
    paired = matched["paired_valid"] == 1
    summary = {
        "mode": "experimental_area_match",
        "network_sha256": network.fingerprint,
        "network_file": str(Path(network_file).resolve()),
        "reference_file": str(Path(reference_file).resolve()),
        "reference_var": fraction_var,
        "reference_lat": lat_name,
        "reference_lon": lon_name,
        "history_files": [str(path) for path in paths],
        "history_frequency": history_frequency,
        "start": start,
        "end": end,
        "unitcatchment_count": len(network.ids),
        "paired_unit_month_count": int(paired.sum()),
        "units_with_paired_months": int(paired.any("time").sum()),
        "paired_unit_months_outside_strict_support": int((paired & (matched["area_support_eligible"] == 0)).sum()),
        "paired_unit_months_touching_strict_column_excess": int(
            (paired & (matched["touches_strict_column_excess"] == 1)).sum()
        ),
        "area_rtol": area_rtol,
        "grid_area_basis": network.grid_area_basis,
        "column_area_rtol": network.column_area_rtol,
        "overlap_area_unit": network.overlap_area_unit,
        "declared_overlap_area_unit": network.declared_overlap_area_unit,
        "overlap_unit_override_reason": network.overlap_unit_override_reason,
        "physical_support_user_confirmed": False,
        "scoring_performed": False,
        "reference_denominator": matched.attrs["reference_denominator"],
        "allocation_assumption": matched.attrs["allocation_assumption"],
        "note": matched.attrs["support_note"],
    }
    return ExperimentalAreaMatch(spatial, sim, ref, matched, summary)


def write_experimental_area_match(products: ExperimentalAreaMatch, output_dir: str | Path) -> dict:
    """Write experiment-only products atomically per file; complete manifest last.

    A failure may leave already written products, but never a complete
    manifest. Refuse existing directories; resume is not supported.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    summary = {**products.summary, "status": "started"}
    manifest = output / "summary.json"

    def write_summary():
        write_file_atomic(manifest, lambda path: path.write_text(json.dumps(summary, indent=2), encoding="utf-8"))

    write_summary()
    for filename, dataset in (
        ("network_support.nc", products.spatial.support),
        ("grid_support.nc", products.spatial.grid_support),
        ("simulation_monthly.nc", products.simulation),
        ("experimental_reference_monthly.nc", products.reference),
        ("matched_area.nc", products.matched),
    ):
        encoding = {name: {"zlib": True, "complevel": 2} for name in dataset.data_vars if dataset[name].ndim}
        write_netcdf_atomic(dataset, output / filename, engine="netcdf4", encoding=encoding)
    summary["status"] = "complete"
    write_summary()
    return summary
