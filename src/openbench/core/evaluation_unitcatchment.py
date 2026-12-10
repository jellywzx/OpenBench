"""Metrics on matched native unit-catchment time series.

This evaluator is deliberately separate from Evaluation_grid and Evaluation_stn.
It reuses OpenBench's existing metric definitions without interpreting outlet
coordinates as geographic cell centres.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from openbench.core.metrics import metrics, validated_pair
from openbench.core.scores import scores
from openbench.data.unitcatchment.network import UnitCatchmentNetwork

ITEMS = ("inundation_fraction", "inundation_area")
METRICS = ("bias", "RMSE", "mean_absolute_error", "correlation", "NSE", "KGE")
SCORE_WEIGHTS = {"nBiasScore": 1.0, "nRMSEScore": 2.0, "nPhaseScore": 1.0, "nIavScore": 1.0, "nSpatialScore": 1.0}


def _check_dataset(ds: xr.Dataset, network: UnitCatchmentNetwork) -> xr.Dataset:
    if ds.attrs.get("network_sha256") != network.fingerprint:
        raise ValueError("Network fingerprint differs from the evaluated network")
    for dim in ("time", "unitcatchment"):
        if dim not in ds.coords or ds[dim].dims != (dim,) or not ds.get_index(dim).is_unique:
            raise ValueError(f"Missing or non-unique {dim} coordinate")
    if set(ds["unitcatchment"].values) != set(network.ids):
        raise ValueError("Unit-catchment ID set differs from the evaluated network")
    for name in ITEMS:
        if name not in ds or set(ds[name].dims) != {"time", "unitcatchment"}:
            raise ValueError(f"{name}: expected time and unitcatchment dimensions")
        expected = "1" if name == "inundation_fraction" else "m2"
        if ds[name].attrs.get("units") != expected:
            raise ValueError(f"{name}: expected units {expected}")
    return ds.sel(unitcatchment=network.ids).sortby("time")


def _score_one(s: xr.DataArray, o: xr.DataArray) -> xr.Dataset:
    s, o = validated_pair(s, o)
    valid_count = np.isfinite(s).sum("time")
    result = {"valid_pair_count": valid_count}
    metric_engine = metrics()
    score_engine = scores()
    for name in METRICS:
        result[name] = getattr(metric_engine, name)(s, o).where(valid_count > 0)
    for name in ("nBiasScore", "nRMSEScore", "nPhaseScore", "nIavScore", "nSeasonalityScore"):
        result[name] = getattr(score_engine, name)(s, o).where(valid_count > 0)
    smean = s.mean("time")
    omean = o.mean("time")
    spatial = score_engine._spatial_score_from_means(smean, omean, dim="unitcatchment")
    result["nSpatialScore"] = xr.full_like(smean, 1.0).where(valid_count > 0) * spatial
    components = [(result[name], weight) for name, weight in SCORE_WEIGHTS.items()]
    overall, _, denominator = score_engine._weighted_score_components(components)
    nonspatial = sum(np.isfinite(result[name]).astype(int) for name in list(SCORE_WEIGHTS)[:-1])
    component_count = nonspatial + np.isfinite(result["nSpatialScore"]).astype(int)
    # Preserve the fork's existing policy: available weights, no spatial-only score.
    result["Overall_Score"] = overall.where(nonspatial > 0)
    result["Overall_Score_strict"] = overall.where(component_count == len(SCORE_WEIGHTS))
    result["overall_component_count"] = component_count.where(valid_count > 0, 0)
    result["overall_weight_sum"] = denominator.where(valid_count > 0, 0)
    result["simulation_paired_mean"] = smean
    result["reference_paired_mean"] = omean
    result["network_spatial_score"] = spatial
    ds = xr.Dataset(result)
    for name in ("bias", "RMSE", "mean_absolute_error", "simulation_paired_mean", "reference_paired_mean"):
        ds[name].attrs["units"] = s.attrs.get("units", "")
    ds.attrs.update(
        spatial_score_definition="unweighted unit-catchment pattern score of paired monthly means",
        overall_definition="available component weights, requiring at least one nonspatial component",
        strict_overall_definition="all five existing components required",
    )
    return ds


def evaluate_unitcatchment(
    simulation: xr.Dataset,
    reference: xr.Dataset,
    network: UnitCatchmentNetwork,
) -> dict[str, xr.Dataset]:
    """Calculate native-scale metrics on exactly aligned IDs, months and support."""
    sim = _check_dataset(simulation, network)
    ref = _check_dataset(reference, network)
    sim, ref = xr.align(sim, ref, join="exact")
    if "area_support_eligible" not in ref or ref["area_support_eligible"].dims != ("unitcatchment",):
        raise ValueError("Reference must include verified area support diagnostics")
    eligible = ref["area_support_eligible"] == 1
    outputs = {}
    for item in ITEMS:
        s = sim[item].where(eligible)
        o = ref[item].where(eligible)
        s, o = validated_pair(s, o)
        if not bool(np.isfinite(s).any()):
            raise ValueError(f"No valid paired months for {item}; inspect support and coverage")
        out = _score_one(s, o)
        out["topo_area"] = ("unitcatchment", network.topo_area_m2)
        out["topo_area"].attrs["units"] = "m2"
        out["area_support_eligible"] = eligible.astype(np.int8)
        out.attrs.update(network_sha256=network.fingerprint, evaluation_item=item)
        outputs[item] = out
    return outputs


def summarize_scores(outputs: dict[str, xr.Dataset]) -> pd.DataFrame:
    """Area-weighted means of location scores, not scores of regional totals."""
    rows = []
    names = (*METRICS, *SCORE_WEIGHTS, "nSeasonalityScore", "Overall_Score", "Overall_Score_strict")
    for item, ds in outputs.items():
        weight = ds["topo_area"]
        eligible = (ds["area_support_eligible"] == 1) & np.isfinite(weight) & (weight > 0)
        eligible_area = float(weight.where(eligible).sum())
        for name in names:
            value = ds[name]
            valid = eligible & np.isfinite(value)
            valid_area = float(weight.where(valid).sum())
            average = float((value * weight).where(valid).sum() / valid_area) if valid_area > 0 else np.nan
            rows.append(
                {
                    "evaluation_item": item,
                    "metric": name,
                    "area_weighted_mean": average,
                    "valid_unit_count": int(valid.sum()),
                    "valid_area_m2": valid_area,
                    "eligible_area_m2": eligible_area,
                    "valid_area_fraction": valid_area / eligible_area if eligible_area else np.nan,
                }
            )
    return pd.DataFrame(rows)


def common_support_totals(
    simulation: xr.Dataset,
    reference: xr.Dataset,
    network: UnitCatchmentNetwork,
) -> xr.Dataset:
    """Area totals for paired units; report both changing and fixed support."""
    sim = _check_dataset(simulation, network)
    ref = _check_dataset(reference, network)
    sim, ref = xr.align(sim, ref, join="exact")
    eligible = ref["area_support_eligible"] == 1
    s, o = validated_pair(sim["inundation_area"].where(eligible), ref["inundation_area"].where(eligible))
    common = np.isfinite(s) & np.isfinite(o)
    fixed = common.all("time")
    weight = xr.DataArray(network.topo_area_m2, dims="unitcatchment", coords={"unitcatchment": network.ids})
    result = xr.Dataset()
    for label, mask in (("monthly", common), ("fixed", common & fixed)):
        result[f"{label}_simulation_area"] = s.where(mask).sum("unitcatchment", skipna=True, min_count=1)
        result[f"{label}_reference_area"] = o.where(mask).sum("unitcatchment", skipna=True, min_count=1)
        result[f"{label}_paired_unit_count"] = mask.sum("unitcatchment")
        result[f"{label}_paired_support_area"] = weight.where(mask).sum("unitcatchment")
        for name in ("simulation_area", "reference_area", "paired_support_area"):
            result[f"{label}_{name}"].attrs["units"] = "m2"
    result.attrs.update(
        network_sha256=network.fingerprint,
        note="Totals cover only paired eligible units, not the unobserved global domain.",
    )
    return result
