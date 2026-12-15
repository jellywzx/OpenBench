"""Recompute network-wide grid spatial scores on common comparison support."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from openbench.core._overall_diagnostics import NAMES, WEIGHTS
from openbench.core._score_heatmap_stats import summarize_scores
from openbench.core.metrics import validated_pair
from openbench.core.scores import scores as ScoreMethods
from openbench.util.converttype import Convert_Type
from openbench.util.dataset_loader import open_dataset
from openbench.util.names import select_data_array


def _common_spatial(pairs, weights):
    """Compute spatial statistics after intersecting paired-mean and weight masks.

    The spatial formula itself remains unweighted, as in nSpatialScore.
    Positive weights define eligible locations; their magnitudes only enter
    subsequent reductions of per-location scores.
    """
    names = list(pairs)
    arrays = xr.align(*(a for sim in names for a in pairs[sim]), join="exact", copy=False)
    template = arrays[0]
    if any(a.dims != template.dims for a in arrays):
        raise ValueError("Spatial comparison fields must have identical dimensions")
    pairs = {sim: (arrays[2 * i], arrays[2 * i + 1]) for i, sim in enumerate(names)}
    masks = {sim: np.isfinite(s) & np.isfinite(o) for sim, (s, o) in pairs.items()}
    common = xr.ones_like(template, dtype=bool)
    for mask in masks.values():
        common = common & mask
    common_count = int(common.sum())
    used = common.copy()
    for sim in names:
        _, weight = xr.align(template, weights[sim], join="exact", copy=False)
        weight = weight.broadcast_like(template).transpose(*template.dims)
        used = used & np.isfinite(weight) & (weight > 0)
    used_count = int(used.sum())
    results, fields = {}, {}
    for sim, (s, o) in pairs.items():
        value = np.nan
        if used_count >= 2:
            value = float(
                ScoreMethods._spatial_score_from_means(
                    s.where(used), o.where(used), dim=list(template.dims)
                )
            )
        # Report how many locations were supplied to the spatial statistic,
        # even if it is undefined (e.g. zero spatial variance).
        results[sim] = {
            "score": value,
            "valid_count": int(masks[sim].sum()),
            "common_count": common_count,
            "used_count": used_count,
        }
        # Overall Score uses the same common spatial scalar. Preserve each
        # experiment's paired-data mask for the per-location aggregation.
        fields[sim] = xr.full_like(s, value, dtype=float).where(masks[sim])
    return results, fields


def _grid_inputs(handler, root, item, ref, sim, sim_nml, ref_nml, requested):
    """Read the preprocessed pair, using the same time pairing as evaluation."""
    root = Path(root)
    ref_section, sim_section = ref_nml[item], sim_nml[item]
    ref_var = ref_section.get(f"{ref}_varname") or item
    sim_var = sim_section.get(f"{sim}_varname") or item
    ref_path = handler._ref_data_path(root, item, ref, ref_var, sim)
    sim_path = root / "data" / f"{item}_sim_{sim}_{sim_var}.nc"
    method = getattr(handler, "weight", "none").lower()
    need_overall = "Overall_Score" in requested
    component_names = NAMES[:-1]
    component_paths = {
        name: root / "scores" / f"{item}_ref_{ref}_sim_{sim}_{name}.nc"
        for name in component_names
    }
    # Only reuse components requested in this run. Overall-only runs may not
    # have them; calculate the missing terms from the same input pair instead.
    cached = {
        name for name, path in component_paths.items() if name in requested and path.is_file()
    } if need_overall else set()
    scorer = ScoreMethods()
    with open_dataset(str(ref_path)) as ref_ds, open_dataset(str(sim_path)) as sim_ds:
        raw_ref = Convert_Type.convert_nc(select_data_array(ref_ds, ref_var, item))
        o, s = raw_ref, Convert_Type.convert_nc(select_data_array(sim_ds, sim_var, item))
        compare_tim_res = getattr(handler, "compare_tim_res", None)
        if str(compare_tim_res).lower() in {"climatology-year", "climatology-month"}:
            from openbench.data.climatology import process_climatology_evaluation

            o_ds, s_ds, supported = process_climatology_evaluation(
                ref_ds,
                sim_ds,
                [name for name in requested if name in {"nSpatialScore", "Overall_Score"}],
                compare_tim_res=compare_tim_res,
                syear=int(getattr(handler, "syear", None) or 2000),
                ref_tim_res=ref_section.get(f"{ref}_tim_res"),
                sim_tim_res=sim_section.get(f"{sim}_tim_res"),
            )
            needed = {"nSpatialScore", "Overall_Score"}.intersection(requested)
            if o_ds is None or s_ds is None or not needed.issubset(supported):
                raise ValueError(f"Cannot recompute common spatial scores for {item}/{ref}/{sim}: invalid climatology")
            o = Convert_Type.convert_nc(select_data_array(o_ds, ref_var, item))
            s = Convert_Type.convert_nc(select_data_array(s_ds, sim_var, item))
        if getattr(handler, "time_alignment", "intersection") == "strict":
            s, o = xr.align(s, o, join="exact", copy=False)
        else:
            s, o = xr.align(s, o, join="exact", exclude={"time"}, copy=False)
            s, o = xr.align(s, o, join="inner", copy=False)
        if s.sizes.get("time", 0) == 0:
            raise ValueError(f"No overlapping timestamps for common spatial score: {item}/{ref}/{sim}")
        if item == "Terrestrial_Water_Storage_Change":
            s, o = s - s.shift(time=1), o - o.shift(time=1)
        s, o = validated_pair(s, o)
        fields = {
            "sim_mean": s.mean("time").transpose("lat", "lon"),
            "ref_mean": o.mean("time").transpose("lat", "lon"),
        }
        if need_overall:
            for name in component_names:
                if name not in cached:
                    fields[name] = getattr(scorer, name)(s, o).transpose("lat", "lon")
        if method == "mass":
            fields["mass_weight"] = (
                np.cos(np.deg2rad(raw_ref.lat)) * abs(raw_ref.mean("time"))
            ).transpose("lat", "lon")
        fields = xr.Dataset(fields).load()
    pair = (fields["sim_mean"], fields["ref_mean"])
    if method == "none":
        weight = xr.ones_like(pair[0])
    elif method == "area":
        weight = np.cos(np.deg2rad(pair[0].lat))
    elif method == "mass":
        weight = fields["mass_weight"]
    else:
        raise ValueError(f"Unsupported score heatmap weighting: {method}")
    components = []
    if need_overall:
        for name, factor in zip(component_names, WEIGHTS[:-1]):
            if name in cached:
                with xr.open_dataset(component_paths[name]) as ds:
                    component = Convert_Type.convert_nc(ds[name].load()).transpose("lat", "lon")
            else:
                component = fields[name]
            component, _ = xr.align(component, pair[0], join="exact", copy=False)
            components.append((component, factor))
    return pair, weight, components


def common_grid_spatial_results(handler, root, item, ref, sources, sim_nml, ref_nml, requested):
    """Build common spatial and Overall heatmap rows without rewriting scores."""
    pairs, weights, components = {}, {}, {}
    for sim in sources:
        pairs[sim], weights[sim], components[sim] = _grid_inputs(
            handler, root, item, ref, sim, sim_nml, ref_nml, requested
        )
    spatial_results, spatial_fields = _common_spatial(pairs, weights)
    results = {"nSpatialScore": spatial_results}
    complete_counts = {}
    if "Overall_Score" in requested:
        overall = {}
        for sim in sources:
            temporal = components[sim]
            has_nonspatial = sum(np.isfinite(a).astype(int) for a, _ in temporal) > 0
            all_components = [*temporal, (spatial_fields[sim], WEIGHTS[-1])]
            value, _, _ = ScoreMethods._weighted_score_components(all_components)
            overall[sim] = value.where(has_nonspatial)
            complete = sum(np.isfinite(a).astype(int) for a, _ in all_components) == len(NAMES)
            complete_counts[sim] = int((np.isfinite(overall[sim]) & complete).sum())
        results["Overall_Score"] = summarize_scores(overall, weights, "common")
    return results, complete_counts
