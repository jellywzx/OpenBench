"""Combined score heatmaps with explicit location support counts."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from openbench.core._comparison_helpers import _atomic_text_writer, _comparison_sim_groups, _station_evaluation_frame
from openbench.core._score_heatmap_stats import summarize_scores
from openbench.core._score_heatmap_spatial import common_grid_spatial_results
from openbench.core._overall_diagnostics import NAMES
from openbench.util.converttype import Convert_Type
from openbench.util.filenames import join_filename_components
from openbench.util.names import select_data_array

COLUMNS = [
    "item",
    "reference",
    "kind",
    "score_name",
    "simulation",
    "value",
    "valid_count",
    "common_count",
    "used_count",
    "mode",
    "weight",
    "complete_components_count",
]


def _as_list(value):
    return value if isinstance(value, list) else [value]


def output_path(root, item, ref, kind, mode):
    return Path(root) / "comparisons" / "Score_HeatMap" / (join_filename_components(item, ref, kind, mode) + ".csv")


def _grid_data(handler, root, item, ref, sim, score, varname):
    path = Path(root) / "scores" / f"{item}_ref_{ref}_sim_{sim}_{score}.nc"
    with xr.open_dataset(path) as ds:
        data = Convert_Type.convert_nc(ds.load())[score]
    method = getattr(handler, "weight", "none").lower()
    if method == "none":
        weight = xr.ones_like(data)
    elif method in {"area", "mass"}:
        weight = np.cos(np.deg2rad(data.lat))
        if method == "mass":
            path = handler._ref_data_path(root, item, ref, varname, sim)
            with xr.open_dataset(path) as ds:
                reference = Convert_Type.convert_nc(select_data_array(ds, varname, item).load())
            weight = weight * abs(reference.mean("time"))
    else:
        raise ValueError(f"Unsupported score heatmap weighting: {method}")
    return data, weight


def _station_data(root, item, ref, sims, score):
    frames = {}
    for sim in sims:
        frame = _station_evaluation_frame(root, item, ref, sim, kind="scores")
        if "ID" not in frame or frame.ID.isna().any() or frame.ID.duplicated().any():
            raise ValueError(f"Missing or duplicate station IDs for {item}/{ref}/{sim}")
        if score not in frame:
            raise KeyError(f"Missing score {score} for {item}/{ref}/{sim}")
        frames[sim] = frame.set_index("ID")[score]
    ids = pd.Index(sorted(set().union(*(set(frame.index) for frame in frames.values()))), name="ID")
    data = {
        sim: xr.DataArray(pd.to_numeric(frame.reindex(ids), errors="coerce").to_numpy(), dims="ID", coords={"ID": ids})
        for sim, frame in frames.items()
    }
    return data, {sim: xr.ones_like(a) for sim, a in data.items()}


def _verified_complete_count(root, item, ref, sim, overall):
    """Use a diagnostic only when its component masks match current files."""
    base = Path(root) / "diagnostics" / "overall_score" / f"{item}__ref__{ref}__sim__{sim}"
    candidates = [base, *sorted(base.parent.glob(base.name + "__run_*"))]
    for candidate in candidates:
        path = candidate / "component_validity.nc"
        if not path.exists():
            continue
        try:
            with xr.open_dataset(path) as ds:
                diagnostic = ds.load()
            valid = True
            for name in NAMES:
                score_path = Path(root) / "scores" / f"{item}_ref_{ref}_sim_{sim}_{name}.nc"
                with xr.open_dataset(score_path) as ds:
                    component = Convert_Type.convert_nc(ds.load())[name]
                component, mask = xr.align(component, diagnostic[name + "_valid_mask"], join="exact")
                if not bool((np.isfinite(component) == (mask == 1)).all()):
                    valid = False
                    break
            if valid:
                overall, mask = xr.align(overall, diagnostic["all_five_valid_mask"], join="exact")
                return int((np.isfinite(overall) & (mask == 1)).sum())
        except (OSError, KeyError, ValueError):
            continue
    return ""


def _verified_station_complete_count(root, item, ref, sim):
    """Count complete stations only when diagnostic masks match current scores."""
    base = Path(root) / "diagnostics" / "overall_score" / f"{item}__ref__{ref}__sim__{sim}"
    try:
        frame = _station_evaluation_frame(root, item, ref, sim, kind="scores")
        if frame.ID.isna().any() or frame.ID.duplicated().any():
            return ""
        frame = frame.set_index("ID")
        if any(name not in frame for name in (*NAMES, "Overall_Score")):
            return ""
        for candidate in [base, *sorted(base.parent.glob(base.name + "__run_*"))]:
            path = candidate / "component_validity.csv"
            if not path.exists():
                continue
            diagnostic = pd.read_csv(path, dtype={"ID": str})
            if diagnostic.ID.isna().any() or diagnostic.ID.duplicated().any():
                continue
            diagnostic = diagnostic.set_index("ID")
            if set(frame.index) != set(diagnostic.index):
                continue
            diagnostic = diagnostic.reindex(frame.index)
            if all(
                np.array_equal(
                    np.isfinite(pd.to_numeric(frame[name], errors="coerce")),
                    diagnostic[name + "_valid_mask"].to_numpy() == 1,
                )
                for name in NAMES
            ):
                return int(
                    (
                        np.isfinite(pd.to_numeric(frame["Overall_Score"], errors="coerce"))
                        & (diagnostic["all_five_valid_mask"] == 1)
                    ).sum()
                )
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return ""


def redraw(path, option):
    from openbench.visualization.Fig_score_heatmap import make_score_heatmap

    make_score_heatmap(path, option)


class ScoreHeatMapComparisonMixin:
    def scenarios_Score_HeatMap_comparison(self, casedir, sim_nml, ref_nml, evaluation_items, scores, metrics, option):
        if not scores:
            raise ValueError("Score_HeatMap requires at least one score")
        mode = getattr(self, "score_heatmap_mode", "independent")
        for item in evaluation_items:
            sims = _as_list(sim_nml["general"][f"{item}_sim_source"])
            for ref in _as_list(ref_nml["general"][f"{item}_ref_source"]):
                groups = _comparison_sim_groups(item, sims, ref, sim_nml, ref_nml)
                varname = ref_nml[item][f"{ref}_varname"]
                for kind, sources in groups.items():
                    rows = []
                    spatial_results, complete_counts = {}, {}
                    if kind == "grid" and mode == "common" and {"nSpatialScore", "Overall_Score"}.intersection(scores):
                        spatial_results, complete_counts = common_grid_spatial_results(
                            self, casedir, item, ref, sources, sim_nml, ref_nml, scores
                        )
                    for score in scores:
                        if score in spatial_results:
                            results = spatial_results[score]
                        else:
                            if kind == "stn":
                                data, weights = _station_data(casedir, item, ref, sources, score)
                            else:
                                pairs = {sim: _grid_data(self, casedir, item, ref, sim, score, varname) for sim in sources}
                                data = {sim: pair[0] for sim, pair in pairs.items()}
                                weights = {sim: pair[1] for sim, pair in pairs.items()}
                            results = summarize_scores(data, weights, mode)
                        for sim in sources:
                            row = results[sim]
                            rows.append(
                                dict(
                                    item=item,
                                    reference=ref,
                                    kind=kind,
                                    score_name=score,
                                    simulation=sim,
                                    value=row["score"],
                                    valid_count=row["valid_count"],
                                    common_count=row["common_count"],
                                    used_count=row["used_count"],
                                    mode=mode,
                                    weight="none" if kind == "stn" else getattr(self, "weight", "none"),
                                    complete_components_count=(
                                        complete_counts[sim]
                                        if score == "Overall_Score" and sim in complete_counts
                                        else _verified_complete_count(casedir, item, ref, sim, data[sim])
                                        if score == "Overall_Score" and kind == "grid"
                                        else _verified_station_complete_count(casedir, item, ref, sim)
                                        if score == "Overall_Score" and kind == "stn"
                                        else ""
                                    ),
                                )
                            )
                    path = output_path(casedir, item, ref, kind, mode)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with _atomic_text_writer(str(path)) as handle:
                        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
                        writer.writeheader()
                        writer.writerows(rows)
                    redraw(path, option)
