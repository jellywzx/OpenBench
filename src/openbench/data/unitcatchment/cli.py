"""Independent command-line prototype for CoLM/GIEMS UC evaluation."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import xarray as xr

from .aggregation import aggregate_reference
from .colm_reader import read_colm_history
from .network import GRID_AREA_BASES
from .service import prepare_experimental_area_match, prepare_spatial_inputs, write_experimental_area_match
from .temporal import audit_history_windows


def _write(ds: xr.Dataset, path: Path) -> None:
    encoding = {name: {"zlib": True, "complevel": 2} for name in ds.data_vars if ds[name].ndim}
    ds.to_netcdf(path, engine="netcdf4", encoding=encoding)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", help="Actual CoLM unit-catchment parameter NetCDF")
    parser.add_argument("--overlap-area-unit", choices=("m2", "km2"))
    parser.add_argument(
        "--overlap-unit-override-reason",
        help="Explicit evidence/assumption for interpreting legacy units='1' as m2; recorded in outputs",
    )
    parser.add_argument(
        "--grid-area-basis",
        choices=GRID_AREA_BASES,
        default="colm_sphere",
        help="Column-capacity area formula only; does not rescale weights or model area",
    )
    parser.add_argument("--reference", help="Monthly full-cell fraction NetCDF")
    parser.add_argument("--reference-var")
    parser.add_argument("--reference-lat", default="lat")
    parser.add_argument("--reference-lon", default="lon")
    parser.add_argument("--history-glob", help="Quoted glob for native unsharded unitcat history")
    parser.add_argument("--history-frequency", choices=("day", "month"))
    parser.add_argument("--start", help="First calendar month, YYYY-MM")
    parser.add_argument("--end", help="Last calendar month, YYYY-MM")
    parser.add_argument("--output-dir", required=True, help="New directory; existing directories are refused")
    parser.add_argument("--area-rtol", type=float, default=1e-3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit-only", action="store_true", help="Inspect mapping/support without evaluating")
    mode.add_argument(
        "--history-time-audit",
        action="store_true",
        help="Validate native history window metadata only; no network, reference or flood values",
    )
    mode.add_argument(
        "--experimental-reference-only",
        action="store_true",
        help="Estimate reference area on mapped support; no model history, fraction or scores",
    )
    mode.add_argument(
        "--experimental-area-match",
        action="store_true",
        help="Match native and experimental reference areas without confirming support or scoring",
    )
    parser.add_argument(
        "--confirm-support",
        action="store_true",
        help=(
            "Assert that the history uses this network, inpmat_area is a geographic overlap, "
            "topo_area refers to the same support, and the reference uses full geographic cell area. "
            "Confirm these from data provenance before evaluation."
        ),
    )
    return parser


def _run_history_time_audit(args: argparse.Namespace, output: Path) -> dict:
    if args.confirm_support:
        raise ValueError("History time audit cannot confirm physical support")
    if not all((args.history_glob, args.history_frequency, args.start, args.end)):
        raise ValueError("History time audit requires history glob/frequency and start/end months")
    if any((args.network, args.overlap_area_unit, args.reference, args.reference_var, args.overlap_unit_override_reason)):
        raise ValueError("History time audit needs only history files and time settings, not network/reference options")
    paths = sorted(glob.glob(args.history_glob))
    windows = audit_history_windows(paths, start=args.start, end=args.end, frequency=args.history_frequency)
    grouped = windows.groupby(windows["window_start"].dt.to_period("M"))
    monthly = (
        grouped.agg(
            record_count=("record_index", "size"),
            window_start=("window_start", "min"),
            window_end=("window_end", "max"),
            calendar_seconds=("calendar_window_seconds", "sum"),
            recorded_seconds=("history_window_seconds", "sum"),
        )
        .rename_axis("month")
        .reset_index()
    )
    summary = {
        "mode": "history_time_audit",
        "status": "complete",
        "history_glob": args.history_glob,
        "history_frequency": args.history_frequency,
        "start": args.start,
        "end": args.end,
        "matched_file_count": len(paths),
        "selected_source_file_count": int(windows["source_file"].nunique()),
        "verified_window_count": len(windows),
        "verified_month_count": len(monthly),
        "first_window_start": windows["window_start"].min().isoformat(),
        "last_window_end": windows["window_end"].max().isoformat(),
        "max_duration_error_seconds": float(
            np.abs(windows["history_window_seconds"] - windows["calendar_window_seconds"]).max()
        ),
        "physical_support_user_confirmed": False,
        "scoring_performed": False,
        "note": "File-level complete calendar windows; per-unit internal time coverage is not established.",
    }
    output.mkdir(parents=True, exist_ok=False)
    windows.to_csv(output / "history_time_windows.csv", index=False)
    monthly.to_csv(output / "history_monthly_coverage.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run(args: argparse.Namespace) -> dict:
    """Run without changing OpenBench's legacy grid/station configuration."""
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    if args.history_time_audit:
        return _run_history_time_audit(args, output)
    if not all((args.network, args.overlap_area_unit, args.reference, args.reference_var)):
        raise ValueError("Spatial audit/preprocessing/evaluation requires network, area unit, reference and reference variable")
    if getattr(args, "experimental_area_match", False):
        if args.confirm_support:
            raise ValueError("Experimental area match cannot confirm physical support")
        if not all((args.history_glob, args.history_frequency, args.start, args.end)):
            raise ValueError("Experimental area match requires history glob/frequency and start/end months")
        products = prepare_experimental_area_match(
            network_file=args.network,
            history_files=sorted(glob.glob(args.history_glob)),
            reference_file=args.reference,
            fraction_var=args.reference_var,
            start=args.start,
            end=args.end,
            history_frequency=args.history_frequency,
            overlap_area_unit=args.overlap_area_unit,
            lat_name=args.reference_lat,
            lon_name=args.reference_lon,
            grid_area_basis=args.grid_area_basis,
            area_rtol=args.area_rtol,
            overlap_unit_override_reason=args.overlap_unit_override_reason,
        )
        return write_experimental_area_match(products, output)
    experimental = args.experimental_reference_only
    if experimental:
        if args.confirm_support or args.history_glob or args.history_frequency:
            raise ValueError("Experimental reference-only mode cannot confirm support or read simulation history")
        if not all((args.start, args.end)):
            raise ValueError("Experimental reference-only mode requires start/end months")
    elif not args.audit_only:
        if not args.confirm_support:
            raise ValueError("Run --audit-only and verify physical support before using --confirm-support")
        if not all((args.history_glob, args.history_frequency, args.start, args.end)):
            raise ValueError("Evaluation requires history glob/frequency and start/end months")
    spatial = prepare_spatial_inputs(
        network_file=args.network,
        reference_file=args.reference,
        fraction_var=args.reference_var,
        overlap_area_unit=args.overlap_area_unit,
        lat_name=args.reference_lat,
        lon_name=args.reference_lon,
        area_rtol=args.area_rtol,
        grid_area_basis=args.grid_area_basis,
        overlap_unit_override_reason=args.overlap_unit_override_reason,
    )
    network, support, grid_support = spatial.network, spatial.support, spatial.grid_support
    eligible = support["area_support_eligible"].values == 1
    summary = {
        "mode": "experimental_reference_only" if experimental else ("audit" if args.audit_only else "evaluation"),
        "status": "started",
        "network_sha256": network.fingerprint,
        "unitcatchment_count": len(network.ids),
        "eligible_unitcatchment_count": int(eligible.sum()),
        "eligible_topo_area_m2": float(network.topo_area_m2[eligible].sum()),
        "mapped_area_m2": float(network.mapped_area_m2.sum()),
        "overlap_entries": int(network.overlap.nnz),
        "grid_shape": [len(network.lat), len(network.lon)],
        "area_rtol": args.area_rtol,
        "overlap_area_unit": network.overlap_area_unit,
        "declared_overlap_area_unit": network.declared_overlap_area_unit,
        "overlap_unit_override_reason": network.overlap_unit_override_reason,
        "grid_area_basis": network.grid_area_basis,
        "column_area_rtol": network.column_area_rtol,
        "mapped_support_unit_count": int(support["mapped_support_present"].sum()),
        "strict_column_excess_count": int(grid_support["strict_excess"].sum()),
        "column_excess_beyond_tolerance_count": int(grid_support["excess_beyond_tolerance"].sum()),
        "max_column_coverage_ratio": float(grid_support["coverage_ratio"].max()),
        "units_touching_strict_column_excess": int(support["touches_strict_column_excess"].sum()),
        "physical_support_user_confirmed": bool(args.confirm_support),
        "uniform_reference_fraction_assumption": True,
        "network_file": str(Path(args.network).resolve()),
        "reference_file": str(Path(args.reference).resolve()),
        "reference_var": args.reference_var,
    }
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "summary.json"
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write(support, output / "network_support.nc")
    _write(grid_support, output / "grid_support.nc")
    if experimental:
        ref = aggregate_reference(
            args.reference,
            network,
            fraction_var=args.reference_var,
            start=args.start,
            end=args.end,
            lat_name=args.reference_lat,
            lon_name=args.reference_lon,
            area_rtol=args.area_rtol,
            experimental_reference_only=True,
        )
        _write(ref, output / "experimental_reference_monthly.nc")
        finite = np.isfinite(ref["experimental_reference_area"])
        summary.update(
            start=args.start,
            end=args.end,
            estimated_unit_month_count=int(finite.sum()),
            units_with_estimates=int(finite.any("time").sum()),
            estimated_unit_months_outside_strict_support=int(
                (finite & (ref["area_support_eligible"] == 0)).sum()
            ),
            physical_support_user_confirmed=False,
            scoring_performed=False,
        )
    elif not args.audit_only:
        if not eligible.any():
            raise ValueError("No units with compatible area denominators; inspect network_support.nc")
        paths = sorted(glob.glob(args.history_glob))
        sim = read_colm_history(
            paths, network, start=args.start, end=args.end, frequency=args.history_frequency
        )
        ref = aggregate_reference(
            args.reference,
            network,
            fraction_var=args.reference_var,
            start=args.start,
            end=args.end,
            lat_name=args.reference_lat,
            lon_name=args.reference_lon,
            area_rtol=args.area_rtol,
        )
        from openbench.core.evaluation_unitcatchment import (
            common_support_totals,
            evaluate_unitcatchment,
            summarize_scores,
        )

        _write(sim, output / "simulation_monthly.nc")
        _write(ref, output / "reference_monthly.nc")
        results = evaluate_unitcatchment(sim, ref, network)
        for item, ds in results.items():
            _write(ds, output / f"scores_{item}.nc")
        summarize_scores(results).to_csv(output / "global_summary.csv", index=False)
        _write(common_support_totals(sim, ref, network), output / "common_support_timeseries.nc")
        paired = results["inundation_fraction"]["valid_pair_count"]
        summary.update(
            history_file_count=len(paths),
            history_glob=args.history_glob,
            start=args.start,
            end=args.end,
            units_with_paired_months=int((paired > 0).sum()),
            paired_unit_month_count=int(paired.sum()),
            max_native_fraction_identity_error=float(sim.attrs["max_native_fraction_identity_error"]),
            history_window_metadata_policy=sim.attrs["history_window_metadata_policy"],
            history_resampling_method=sim.attrs["history_resampling_method"],
            history_extraction_method=sim.attrs["history_extraction_method"],
            native_fraction_upper_bound=sim.attrs["native_fraction_upper_bound"],
            native_fraction_raw_above_one_count=sim.attrs["native_fraction_raw_above_one_count"],
            max_native_fraction_raw_excess=sim.attrs["max_native_fraction_raw_excess"],
            monthly_fraction_clipped_above_one_count=sim.attrs["monthly_fraction_clipped_above_one_count"],
            max_monthly_fraction_excess_before_clipping=sim.attrs["max_monthly_fraction_excess_before_clipping"],
            history_window_max_duration_error_seconds=float(sim.attrs["history_window_max_duration_error_seconds"]),
            missing_reference_unit_months=int(np.isnan(ref["inundation_fraction"].values).sum()),
        )
    summary["status"] = "complete"
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        result = run(args)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Unitcatchment evaluation: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
