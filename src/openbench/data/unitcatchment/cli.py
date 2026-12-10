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
from .mapping import reference_on_input_grid, support_diagnostics
from .network import read_colm_network
from .temporal import check_fraction


def _write(ds: xr.Dataset, path: Path) -> None:
    encoding = {name: {"zlib": True, "complevel": 2} for name in ds.data_vars if ds[name].ndim}
    ds.to_netcdf(path, engine="netcdf4", encoding=encoding)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", required=True, help="Actual CoLM unit-catchment parameter NetCDF")
    parser.add_argument("--overlap-area-unit", required=True, choices=("m2", "km2"))
    parser.add_argument("--reference", required=True, help="Monthly full-cell fraction NetCDF")
    parser.add_argument("--reference-var", required=True)
    parser.add_argument("--reference-lat", default="lat")
    parser.add_argument("--reference-lon", default="lon")
    parser.add_argument("--history-glob", help="Quoted glob for native unsharded unitcat history")
    parser.add_argument("--history-frequency", choices=("day", "month"))
    parser.add_argument("--start", help="First calendar month, YYYY-MM")
    parser.add_argument("--end", help="Last calendar month, YYYY-MM")
    parser.add_argument("--output-dir", required=True, help="New directory; existing directories are refused")
    parser.add_argument("--area-rtol", type=float, default=1e-3)
    parser.add_argument("--audit-only", action="store_true", help="Inspect mapping/support without evaluating")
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


def run(args: argparse.Namespace) -> dict:
    """Run without changing OpenBench's legacy grid/station configuration."""
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    if not args.audit_only:
        if not args.confirm_support:
            raise ValueError("Run --audit-only and verify physical support before using --confirm-support")
        if not all((args.history_glob, args.history_frequency, args.start, args.end)):
            raise ValueError("Evaluation requires history glob/frequency and start/end months")
    network = read_colm_network(
        args.network, overlap_area_unit=args.overlap_area_unit, area_rtol=args.area_rtol
    )
    support = support_diagnostics(network, area_rtol=args.area_rtol)
    with xr.open_dataset(args.reference, mask_and_scale=True) as ds:
        ref = reference_on_input_grid(
            ds,
            args.reference_var,
            network,
            lat_name=args.reference_lat,
            lon_name=args.reference_lon,
        )
        check_fraction(ref)
    eligible = support["area_support_eligible"].values == 1
    summary = {
        "mode": "audit" if args.audit_only else "evaluation",
        "status": "started",
        "network_sha256": network.fingerprint,
        "unitcatchment_count": len(network.ids),
        "eligible_unitcatchment_count": int(eligible.sum()),
        "eligible_topo_area_m2": float(network.topo_area_m2[eligible].sum()),
        "mapped_area_m2": float(network.mapped_area_m2.sum()),
        "overlap_entries": int(network.overlap.nnz),
        "grid_shape": [len(network.lat), len(network.lon)],
        "area_rtol": args.area_rtol,
        "overlap_area_unit": args.overlap_area_unit,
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
    if not args.audit_only:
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
