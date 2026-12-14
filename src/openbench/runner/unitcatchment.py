"""Explicit no-scoring runner for native Unitcatchment projects.

The first integrated version supports only CoLM native Inundation_Area
against explicitly bound monthly grid fractions. No grid/station processing,
evaluation, unified mask, drawing, cache reuse, or resume is performed.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import xarray as xr

from openbench.config.loader import (
    ConfigError,
    _validate_path_safe_source_name,
    _validate_unitcatchment_preview,
)
from openbench.config.schema import OpenBenchConfig, is_simple_project_name
from openbench.data.unitcatchment.colm_reader import _check_history_grid
from openbench.data.unitcatchment.mapping import reference_on_input_grid
from openbench.data.unitcatchment.network import _area_unit
from openbench.data.unitcatchment.service import (
    prepare_experimental_area_match,
    prepare_spatial_inputs,
    write_experimental_area_match,
)
from openbench.data.unitcatchment.temporal import (
    audit_history_windows,
    check_fraction,
    gregorian_times,
    reject_zero_fill,
    requested_months,
)
from openbench.runner.hashing import (
    algorithm_source_fingerprint,
    numeric_stack_signature,
    openbench_version,
    single_file_signature,
    stable_hash_data,
)
from openbench.util.names import get_mapping_value_case_insensitive, normalize_name
from openbench.util.netcdf import write_file_atomic

MANIFEST_NAME = "unitcatchment_run_manifest.json"
TASK_KIND = "unitcatchment_experimental_area_match"
PRODUCTS = (
    "network_support.nc",
    "grid_support.nc",
    "simulation_monthly.nc",
    "experimental_reference_monthly.nc",
    "matched_area.nc",
    "summary.json",
)
ALGORITHM_MODULES = (
    "openbench.config.loader",
    "openbench.config.schema",
    "openbench.runner.unitcatchment",
    "openbench.runner.hashing",
    "openbench.data.unitcatchment.alignment",
    "openbench.data.unitcatchment.service",
    "openbench.data.unitcatchment.network",
    "openbench.data.unitcatchment.mapping",
    "openbench.data.unitcatchment.aggregation",
    "openbench.data.unitcatchment.colm_reader",
    "openbench.data.unitcatchment.temporal",
    "openbench.data.time_utils",
    "openbench.util.groupby",
    "openbench.util.netcdf",
)


def _project_dir(cfg: OpenBenchConfig) -> Path:
    if not is_simple_project_name(cfg.project.name):
        raise ConfigError("project.name must be a simple directory name")
    return Path(os.path.expandvars(os.path.expanduser(cfg.project.output_dir))).resolve() / cfg.project.name


def reject_legacy_output_collision(output_dir: Path) -> None:
    """Do not let a legacy run overwrite an experimental project."""
    if (output_dir / MANIFEST_NAME).exists():
        raise ConfigError(
            f"{output_dir} is a Unitcatchment experimental project; use a separate Grid/Station project name"
        )


def _safe_label(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{path} must be a string")
    return _validate_path_safe_source_name(value, path)


def _existing_file(path: str, label: str) -> str:
    candidate = Path(path)
    if not candidate.is_file():
        raise ConfigError(f"{label}: file not found: {candidate}")
    return str(candidate.resolve())


def plan_unitcatchment_tasks(
    cfg: OpenBenchConfig,
    *,
    force: bool = False,
    comparison_only: bool = False,
    resume: bool = False,
) -> tuple[OpenBenchConfig, Path, list[dict[str, Any]]]:
    """Validate a dedicated experimental project and enumerate all sim/ref tasks.

    No data values are read and no output directories are created here.
    Validate again for programmatic callers that did not pass through YAML.
    """
    if force or cfg.project.force or comparison_only or resume:
        raise ConfigError("Unitcatchment experimental projects do not support force, resume or comparison-only")
    if cfg.project.dask.enabled or cfg.project.strict_reference:
        raise ConfigError("Unitcatchment experimental projects do not support Dask or registry strict-reference mode")
    if cfg.project.grid_res is not None:
        raise ConfigError("Unitcatchment uses the native input grid; omit project.grid_res")
    if cfg.project.weight is not None:
        raise ConfigError("Unitcatchment experimental area matching does not use score weighting; omit project.weight")
    if cfg.reference.overrides:
        raise ConfigError("Unitcatchment uses explicit pair-specific reference bindings; omit reference.overrides")
    if not cfg.simulation or len(cfg.evaluation.variables) != 1:
        raise ConfigError(
            "Unitcatchment execution requires a dedicated Inundation_Area-only project; mixed runs are not supported"
        )
    item = cfg.evaluation.variables[0]
    if not isinstance(item, str) or normalize_name(item) != "inundation_area":
        raise ConfigError("Unitcatchment execution requires a dedicated Inundation_Area-only project")
    if item not in cfg.reference.sources:
        raise ConfigError(f"Missing reference sources for {item}")
    refs = cfg.reference.sources[item]
    refs = [refs] if isinstance(refs, str) else refs
    if not isinstance(refs, list) or not refs:
        raise ConfigError("Unitcatchment requires at least one reference source")
    refs = [_safe_label(ref, "reference source") for ref in refs]
    if len({normalize_name(ref) for ref in refs}) != len(refs):
        raise ConfigError("Duplicate reference sources in Unitcatchment project")

    # The loader's validated block has absolute paths and canonical choices.
    # Revalidate a copy; never mutate the caller's configuration.
    cfg = deepcopy(cfg)
    _validate_unitcatchment_preview(cfg, config_dir=Path.cwd())
    root = _project_dir(cfg)
    if os.path.lexists(root):
        raise FileExistsError(f"Unitcatchment requires a new project directory; already exists: {root}")

    tasks = []
    seen = set()
    for label, entry in cfg.simulation.items():
        _safe_label(label, "simulation label")
        if normalize_name(label) in seen:
            raise ConfigError("Duplicate simulation labels in Unitcatchment project")
        seen.add(normalize_name(label))
        inline = get_mapping_value_case_insensitive(entry.variables or {}, item)
        if not isinstance(inline, dict) or inline.get("data_type") != "unitcatchment":
            raise ConfigError(
                f"{item}/{label}: every selected simulation must explicitly use unitcatchment; "
                "mixed runs are not supported"
            )
        block = inline["unitcatchment"]
        network = _existing_file(block["network_file"], f"{label} network")
        history = sorted({str(Path(path).resolve()) for path in glob.glob(block["history_glob"])})
        if not history:
            raise ConfigError(f"{label}: no history files match {block['history_glob']}")
        for path in history:
            _existing_file(path, f"{label} history")
        for ref in refs:
            binding = block["references"][ref]
            reference = _existing_file(binding["reference_file"], f"{label}/{ref} reference")
            kwargs = {
                "network_file": network,
                "history_files": history,
                "reference_file": reference,
                "fraction_var": binding["fraction_var"],
                "lat_name": binding["lat_name"],
                "lon_name": binding["lon_name"],
                "start": block["start"],
                "end": block["end"],
                "history_frequency": block["history_frequency"],
                "overlap_area_unit": block["overlap_area_unit"],
                "overlap_unit_override_reason": block["overlap_unit_override_reason"],
                "grid_area_basis": block["grid_area_basis"],
                "area_rtol": block["area_rtol"],
            }
            tasks.append(
                {
                    "kind": TASK_KIND,
                    "variable": item,
                    "simulation": label,
                    "reference": ref,
                    "relative_output": str(Path("data") / "unitcatchment" / item / label / ref),
                    "parameters": kwargs,
                    "reference_binding": dict(binding),
                    "history_glob": block["history_glob"],
                }
            )
    return cfg, root, tasks


def preflight_unitcatchment(
    cfg: OpenBenchConfig,
    *,
    force: bool = False,
    comparison_only: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Check file presence, spatial metadata and exact calendar windows.

    This does not read the flood fields or reference fraction values. It
    does not certify physical comparability or completeness per unit.
    """
    _, root, tasks = plan_unitcatchment_tasks(cfg, force=force, comparison_only=comparison_only, resume=resume)
    results = []
    for task in tasks:
        params = task["parameters"]
        spatial_keys = (
            "network_file",
            "reference_file",
            "fraction_var",
            "lat_name",
            "lon_name",
            "overlap_area_unit",
            "overlap_unit_override_reason",
            "grid_area_basis",
            "area_rtol",
        )
        spatial = prepare_spatial_inputs(**{key: params[key] for key in spatial_keys})
        network = spatial.network
        windows = audit_history_windows(
            params["history_files"], start=params["start"], end=params["end"], frequency=params["history_frequency"]
        )
        with xr.open_dataset(params["reference_file"], mask_and_scale=True) as ds:
            da = reference_on_input_grid(
                ds, params["fraction_var"], network, lat_name=params["lat_name"], lon_name=params["lon_name"]
            )
            periods = gregorian_times(da.time).to_period("M")
            for month in requested_months(params["start"], params["end"]):
                if int((periods == month).sum()) != 1:
                    raise ValueError(f"Expected exactly one monthly reference sample for {month}")
        # Inspect native flood variable headers; full range/identity checks
        # and data coverage remain the responsibility of the actual reader.
        for path in params["history_files"]:
            with xr.open_dataset(path, mask_and_scale=True, decode_timedelta=False) as ds:
                _check_history_grid(ds, network)
                for name in ("f_floodarea", "f_floodfrc"):
                    if name not in ds or set(ds[name].dims) != {"time", "lat_ucat", "lon_ucat"}:
                        raise ValueError(f"{path}: {name} is not native unitcatchment history")
                reject_zero_fill(ds["f_floodarea"])
                check_fraction(ds["f_floodfrc"], native=True)
                declared = ds["f_floodarea"].attrs.get("units")
                if declared and _area_unit(declared) != "m2":
                    raise ValueError(f"{path}: native f_floodarea must use m2")
        results.append(
            {
                "simulation": task["simulation"],
                "reference": task["reference"],
                "network_sha256": network.fingerprint,
                "unitcatchment_count": len(network.ids),
                "verified_history_windows": len(windows),
                "verified_months": len(requested_months(params["start"], params["end"])),
            }
        )
    return {
        "status": "validated_metadata_only",
        "mode": TASK_KIND,
        "output_dir": str(root),
        "tasks": results,
        "scoring_performed": False,
        "physical_support_user_confirmed": False,
    }


def _input_signatures(parameters: dict[str, Any]) -> dict[str, Any]:
    paths = {
        "network": [parameters["network_file"]],
        "reference": [parameters["reference_file"]],
        "history": parameters["history_files"],
    }
    signatures = {role: [single_file_signature(path) for path in files] for role, files in paths.items()}
    for entries in signatures.values():
        for entry in entries:
            if not entry.get("exists") or not entry.get("sample_sha256"):
                raise OSError(f"Unable to fingerprint input: {entry.get('path')}")
    return signatures


def _signature(task: dict[str, Any], inputs: dict, network_sha256: str, algorithm: dict) -> tuple[str, dict]:
    payload = {
        "contract": 1,
        "task": task,
        "inputs": inputs,
        "network_sha256": network_sha256,
        "algorithm": algorithm,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest(), payload


def _write_manifest(path: Path, manifest: dict) -> None:
    write_file_atomic(path, lambda temp: temp.write_text(json.dumps(manifest, indent=2), encoding="utf-8"))


def _validate_products(output: Path, network_sha256: str) -> None:
    if not all((output / name).is_file() for name in PRODUCTS):
        raise OSError(f"Incomplete Unitcatchment products: {output}")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if (
        summary.get("status") != "complete"
        or summary.get("mode") != "experimental_area_match"
        or summary.get("scoring_performed") is not False
        or summary.get("physical_support_user_confirmed") is not False
        or summary.get("network_sha256") != network_sha256
    ):
        raise ValueError(f"Invalid experimental completion manifest: {output}")
    for name in PRODUCTS[:-1]:
        with xr.open_dataset(output / name, decode_timedelta=False) as ds:
            if ds.attrs.get("network_sha256") != network_sha256:
                raise ValueError(f"{name}: output network fingerprint differs")
            if name == "matched_area.nc":
                if not all(
                    var in ds and ds[var].dims == ("time", "unitcatchment")
                    for var in ("simulation_area", "experimental_reference_area", "paired_valid")
                ):
                    raise ValueError("Invalid matched area dimensions")
                if (
                    ds.attrs.get("evaluation_mode") != "experimental_area_match"
                    or ds.attrs.get("scoring_performed") != 0
                    or ds.attrs.get("physical_support_user_confirmed") != 0
                    or "inundation_area" in ds
                    or "inundation_fraction" in ds
                ):
                    raise ValueError("Invalid experimental matched area contract")


def run_unitcatchment_project(
    cfg: OpenBenchConfig,
    *,
    force: bool = False,
    comparison_only: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Run serial experimental tasks in a fresh, isolated project.

    Provenance signatures are audit evidence, not cache keys that grant
    reuse. The network SHA is full-content; other file digests are sampled
    with file size/mtime/ctime, using the existing OpenBench helper.
    """
    cfg, root, tasks = plan_unitcatchment_tasks(cfg, force=force, comparison_only=comparison_only, resume=resume)
    algorithm = {
        "version": openbench_version(),
        "source_fingerprint": algorithm_source_fingerprint(ALGORITHM_MODULES),
        "source_modules": list(ALGORITHM_MODULES),
        "numeric_stack": numeric_stack_signature(),
    }
    root.mkdir(parents=True, exist_ok=False)
    manifest_path = root / MANIFEST_NAME
    manifest = {
        "schema_version": 1,
        "mode": TASK_KIND,
        "status": "started",
        "canonical_config": stable_hash_data(cfg),
        "algorithm": algorithm,
        "cache_policy": "disabled; new project only; no reuse or resume",
        "input_signature_policy": "full network SHA256; sampled history/reference SHA256 plus file stat",
        "physical_support_user_confirmed": False,
        "scoring_performed": False,
        "tasks": [{**task, "status": "pending"} for task in tasks],
    }
    _write_manifest(manifest_path, manifest)
    for task, record in zip(tasks, manifest["tasks"]):
        try:
            record["status"] = "started"
            _write_manifest(manifest_path, manifest)
            inputs = _input_signatures(task["parameters"])
            products = prepare_experimental_area_match(**task["parameters"])
            if inputs != _input_signatures(task["parameters"]):
                raise OSError("Input file signatures changed during Unitcatchment processing")
            network_sha256 = products.spatial.network.fingerprint
            digest, payload = _signature(task, inputs, network_sha256, algorithm)
            record.update(task_signature=digest, signature_payload=payload)
            products = replace(
                products,
                summary={
                    **products.summary,
                    "task_signature": digest,
                    "cache_reused": False,
                    "task_kind": TASK_KIND,
                },
            )
            output = root / task["relative_output"]
            summary = write_experimental_area_match(products, output)
            _validate_products(output, network_sha256)
            record.update(status="complete", summary=summary)
            del products
            _write_manifest(manifest_path, manifest)
        except Exception as exc:
            record.update(status="failed", error=str(exc))
            manifest["status"] = "failed"
            _write_manifest(manifest_path, manifest)
            raise
    manifest["status"] = "complete"
    _write_manifest(manifest_path, manifest)
    return {
        "status": "success",
        "mode": TASK_KIND,
        "output_dir": str(root),
        "manifest": str(manifest_path),
        "matched": [record["summary"] for record in manifest["tasks"]],
        "variables": list(cfg.evaluation.variables),
        "simulations": list(cfg.simulation),
        "scoring_performed": False,
        "physical_support_user_confirmed": False,
        "errors": [],
    }
