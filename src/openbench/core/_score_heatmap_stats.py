"""Finite-location support and weighted reductions for score comparisons."""

from __future__ import annotations

import numpy as np
import xarray as xr


def summarize_scores(scores: dict[str, xr.DataArray], weights: dict[str, xr.DataArray], mode: str):
    """Summarize aligned scores; counts refer to locations, never time samples.

    Station arrays must already be reindexed to the union of unique IDs. Grids
    must have identical coordinates; silent xarray alignment would bias results.
    """
    if mode not in {"independent", "common"}:
        raise ValueError(f"Unknown score support mode: {mode!r}")
    if not scores:
        return {}
    if scores.keys() != weights.keys():
        raise ValueError("Each experiment must have a matching weight array")
    aligned = xr.align(*scores.values(), join="exact", copy=False)
    names = list(scores)
    reference = aligned[0]
    if any(a.dims != reference.dims for a in aligned):
        raise ValueError("Score dimensions must match exactly")
    masks = [np.isfinite(a) for a in aligned]
    common = masks[0].copy()
    for mask in masks[1:]:
        common = common & mask
    common_count = int(common.sum())
    result = {}
    for name, array, finite in zip(names, aligned, masks):
        weight = weights[name]
        _, weight = xr.align(array, weight, join="exact", copy=False)
        weight = weight.broadcast_like(array).transpose(*array.dims)
        support = common if mode == "common" else finite
        valid = support & np.isfinite(weight) & (weight > 0)
        count = int(valid.sum())
        denominator = float(weight.where(valid, 0).sum())
        mean = (
            float((array.where(valid, 0) * weight.where(valid, 0)).sum() / denominator) if denominator > 0 else np.nan
        )
        result[name] = {
            "score": mean,
            "valid_count": int(finite.sum()),
            "common_count": common_count,
            "used_count": count,
        }
    return result
