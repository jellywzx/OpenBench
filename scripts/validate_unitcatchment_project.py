"""Run and validate a single-pair native experimental project against prior products.

This is an opt-in real-data acceptance helper, not a score calculation.
Requires an unused output project and existing independently validated
simulation/reference monthly NetCDFs. It never edits the inputs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import xarray as xr

from openbench.config import load_config
from openbench.runner.unitcatchment import MANIFEST_NAME, PRODUCTS, plan_unitcatchment_tasks


def _command(*args: str) -> None:
    subprocess.run(
        [sys.executable, "-c", "from openbench.cli.main import cli; cli()", *args],
        check=True,
    )


def _aligned_baseline(ds: xr.Dataset, matched: xr.Dataset, fingerprint: str) -> xr.Dataset:
    if ds.attrs.get("network_sha256") != fingerprint:
        raise ValueError("Baseline network fingerprint differs")
    for dim in ("time", "unitcatchment"):
        if dim not in ds.coords or not ds.get_index(dim).is_unique:
            raise ValueError(f"Baseline has missing/nonunique {dim}")
        if set(ds[dim].values) != set(matched[dim].values):
            raise ValueError(f"Baseline {dim} set differs from the matched product")
    ds = ds.sel(time=matched.time, unitcatchment=matched.unitcatchment)
    xr.align(ds, matched, join="exact")
    return ds


def validate(config: Path, baseline_simulation: Path, baseline_reference: Path, expected: list[int] | None) -> dict:
    for path in (baseline_simulation, baseline_reference):
        if not path.is_file():
            raise FileNotFoundError(path)
    cfg = load_config(config, allow_unitcatchment_preview=True)
    _, root, tasks = plan_unitcatchment_tasks(cfg)
    if len(tasks) != 1:
        raise ValueError("This acceptance helper requires exactly one simulation/reference pair")
    _command("check", str(config))
    _command("run", str(config), "--dry-run")
    _command("run", str(config))
    manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    if (
        manifest["status"] != "complete"
        or manifest["scoring_performed"] is not False
        or manifest["physical_support_user_confirmed"] is not False
        or len(manifest["tasks"]) != 1
        or manifest["tasks"][0]["status"] != "complete"
    ):
        raise ValueError("Experimental project did not complete without scoring")
    output = root / tasks[0]["relative_output"]
    if {path.name for path in output.iterdir()} != set(PRODUCTS):
        raise ValueError("Unexpected experimental product set")
    if any((root / name).exists() for name in ("metrics", "scores", "figures", "comparisons", "run_manifest.json")):
        raise ValueError("Legacy evaluation outputs are not allowed")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "complete" or summary["scoring_performed"] or summary["physical_support_user_confirmed"]:
        raise ValueError("Invalid pair completion status")
    with (
        xr.open_dataset(output / "matched_area.nc", decode_timedelta=False) as matched,
        xr.open_dataset(baseline_simulation, decode_timedelta=False) as raw_sim,
        xr.open_dataset(baseline_reference, decode_timedelta=False) as raw_ref,
    ):
        fingerprint = matched.attrs["network_sha256"]
        sim = _aligned_baseline(raw_sim, matched, fingerprint)
        ref = _aligned_baseline(raw_ref, matched, fingerprint)
        for result_name, baseline, source_name in (
            ("simulation_area", sim, "inundation_area"),
            ("experimental_reference_area", ref, "experimental_reference_area"),
        ):
            if matched[result_name].attrs.get("units") != "m2" or baseline[source_name].attrs.get("units") != "m2":
                raise ValueError("Area units differ")
            np.testing.assert_array_equal(matched[result_name].values, baseline[source_name].values)
        for name in (
            "history_valid_count",
            "history_expected_count",
            "history_valid_seconds",
            "history_expected_seconds",
        ):
            np.testing.assert_array_equal(matched[name].values, sim[name].values)
        for name in ("valid_coverage", "area_support_eligible", "touches_strict_column_excess"):
            np.testing.assert_array_equal(matched[name].values, ref[name].values)
        paired = np.isfinite(sim.inundation_area) & np.isfinite(ref.experimental_reference_area)
        np.testing.assert_array_equal(matched.paired_valid.values, paired.values)
        counts = [
            int(paired.sum()),
            int((paired & (ref.area_support_eligible == 1)).sum()),
            int((paired & (ref.area_support_eligible == 0)).sum()),
            int((paired & (ref.touches_strict_column_excess == 1)).sum()),
        ]
        if expected is not None and counts != expected:
            raise ValueError(f"Expected pair counts {expected}, obtained {counts}")
    return {
        "status": "passed",
        "output_dir": str(root),
        "network_sha256": fingerprint,
        "paired_unit_month_count": counts[0],
        "strict_support_unit_month_count": counts[1],
        "outside_strict_support_unit_month_count": counts[2],
        "touching_strict_column_excess_unit_month_count": counts[3],
        "baseline_area_and_diagnostic_values_identical": True,
        "scoring_performed": False,
        "physical_support_user_confirmed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--baseline-simulation", type=Path, required=True)
    parser.add_argument("--baseline-reference", type=Path, required=True)
    parser.add_argument(
        "--expected-counts", type=int, nargs=4, metavar=("PAIRED", "STRICT", "OUTSIDE", "COLUMN_EXCESS")
    )
    args = parser.parse_args()
    report = validate(args.config, args.baseline_simulation, args.baseline_reference, args.expected_counts)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
