"""Regression tests for common-domain spatial score comparisons."""

import csv
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.core._comparison_score_heatmap import ScoreHeatMapComparisonMixin, output_path
from openbench.core._score_heatmap_spatial import _common_spatial, _grid_inputs
from openbench.core._score_heatmap_stats import summarize_scores
from openbench.core.scores import scores


def field(values):
    return xr.DataArray([values], dims=("lat", "lon"), coords={"lat": [0.0], "lon": list(range(len(values)))})


def test_recompute_spatial_on_shared_paired_means():
    pairs = {
        "A": (field([1, 2, 3, 100]), field([1, 2, 3, 4])),
        "B": (field([3, 2, 1, np.nan]), field([1, 2, 3, np.nan])),
    }
    weights = {sim: xr.ones_like(s) for sim, (s, _) in pairs.items()}
    actual, _ = _common_spatial(pairs, weights)
    old = float(scores._spatial_score_from_means(*pairs["A"]))
    assert old < 0.1
    assert actual["A"]["score"] == pytest.approx(1.0)
    assert actual["B"]["score"] == pytest.approx(0.0, abs=1e-12)
    assert actual["A"]["valid_count"] == 4
    assert actual["B"]["valid_count"] == 3
    assert all(row["common_count"] == row["used_count"] == 3 for row in actual.values())


def test_spatial_common_weight_intersection_and_degenerate_fields():
    pairs = {
        "A": (field([1, 2, 3, 4]), field([1, 2, 3, 4])),
        "B": (field([1, 1, 1, 1]), field([1, 2, 3, 4])),
    }
    weights = {"A": field([1, 1, 1, 0]), "B": field([0, 1, 1, 1])}
    actual, _ = _common_spatial(pairs, weights)
    assert actual["A"]["score"] == pytest.approx(1.0)
    assert np.isnan(actual["B"]["score"])
    assert all(row["common_count"] == 4 and row["used_count"] == 2 for row in actual.values())
    generic = summarize_scores({sim: pair[0] for sim, pair in pairs.items()}, weights, "common")
    assert all(row["used_count"] == 2 for row in generic.values())
    weights["B"] = field([0, 0, 1, 1])
    actual, _ = _common_spatial(pairs, weights)
    assert all(np.isnan(row["score"]) and row["used_count"] == 1 for row in actual.values())


def test_grid_heatmap_recomputes_spatial_and_overall(tmp_path, monkeypatch):
    from openbench.core import _comparison_score_heatmap as module

    monkeypatch.setattr(module, "redraw", lambda *args: None)
    (tmp_path / "data").mkdir()
    (tmp_path / "scores").mkdir()
    times = pd.date_range("2001-01-01", periods=24, freq="MS")
    # Nonconstant monthly and interannual variability keeps all four
    # temporal components defined on the three common locations.
    signal = (np.arange(24) % 12) / 100 + np.arange(24) / 1000
    obs = np.array([1.0, 2.0, 3.0, 4.0])[None, None, :] + signal[:, None, None]
    a = obs.copy()
    a[:, :, 3] += 100
    b = obs.copy()
    b[:, :, :3] = np.array([3.0, 2.0, 1.0])[None, None, :] + signal[:, None, None]
    b[:, :, 3] = np.nan
    coords = {"time": times, "lat": [0.0], "lon": [0.0, 1.0, 2.0, 3.0]}
    reference = xr.DataArray(obs, dims=("time", "lat", "lon"), coords=coords, name="runoff")
    reference.to_netcdf(tmp_path / "data" / "Runoff_ref_Obs_runoff.nc")
    scorer = scores()
    for sim, values in {"A": a, "B": b}.items():
        simulation = xr.DataArray(values, dims=reference.dims, coords=coords, name="runoff")
        simulation.to_netcdf(tmp_path / "data" / f"Runoff_sim_{sim}_runoff.nc")
        for name in ("nSpatialScore", "Overall_Score"):
            result = getattr(scorer, name)(simulation, reference).rename(name)
            result.to_netcdf(tmp_path / "scores" / f"Runoff_ref_Obs_sim_{sim}_{name}.nc")
    handler = SimpleNamespace(
        score_heatmap_mode="common",
        weight="none",
        _ref_data_path=lambda root, *args: root / "data" / "Runoff_ref_Obs_runoff.nc",
    )
    sim_nml = {
        "general": {"Runoff_sim_source": ["A", "B"]},
        "Runoff": {
            "A_data_type": "grid",
            "B_data_type": "grid",
            "A_varname": "runoff",
            "B_varname": "runoff",
        },
    }
    ref_nml = {
        "general": {"Runoff_ref_source": "Obs"},
        "Runoff": {"Obs_data_type": "grid", "Obs_varname": "runoff"},
    }

    def compare(requested, mode):
        handler.score_heatmap_mode = mode
        ScoreHeatMapComparisonMixin.scenarios_Score_HeatMap_comparison(
            handler, tmp_path, sim_nml, ref_nml, ["Runoff"], requested, [], {}
        )
        path = output_path(tmp_path, "Runoff", "Obs", "grid", mode)
        with path.open() as handle:
            return {(row["score_name"], row["simulation"]): row for row in csv.DictReader(handle)}

    rows = compare(["nSpatialScore", "Overall_Score"], "common")
    assert float(rows["nSpatialScore", "A"]["value"]) == pytest.approx(1.0)
    assert float(rows["nSpatialScore", "B"]["value"]) == pytest.approx(0.0, abs=1e-6)
    assert int(rows["nSpatialScore", "A"]["used_count"]) == 3
    assert float(rows["Overall_Score", "A"]["value"]) == pytest.approx(1.0)
    assert int(rows["Overall_Score", "A"]["used_count"]) == 3
    # Overall-only comparisons also recompute the spatial component.
    overall_only = compare(["Overall_Score"], "common")
    assert float(overall_only["Overall_Score", "A"]["value"]) == pytest.approx(1.0)
    independent = compare(["nSpatialScore", "Overall_Score"], "independent")
    assert float(independent["nSpatialScore", "A"]["value"]) < 0.1
    assert float(independent["Overall_Score", "A"]["value"]) < 1.0
    # Original evaluation artifacts are not rewritten.
    with xr.open_dataset(tmp_path / "scores" / "Runoff_ref_Obs_sim_A_nSpatialScore.nc") as ds:
        assert float(ds.nSpatialScore.isel(lat=0, lon=0)) < 0.1


def test_storage_change_reference_is_not_differenced_again(tmp_path):
    item = "Terrestrial_Water_Storage_Change"
    data = tmp_path / "data"
    data.mkdir()
    coords = {"time": pd.date_range("2001-01-01", periods=3, freq="MS"), "lat": [0.0], "lon": [0.0, 1.0]}
    for name, values, path in (
        ("storage", [[[10.0, 20.0]], [[11.0, 22.0]], [[14.0, 26.0]]], data / f"{item}_sim_A_storage.nc"),
        ("change", [[[9.0, 9.0]], [[1.0, 2.0]], [[3.0, 4.0]]], data / "reference.nc"),
    ):
        xr.DataArray(values, dims=("time", "lat", "lon"), coords=coords, name=name).to_netcdf(path)
    handler = SimpleNamespace(weight="none", _ref_data_path=lambda root, *args: root / "data" / "reference.nc")
    sim_nml = {item: {"A_varname": "storage"}}
    ref_nml = {item: {"Obs_varname": "change"}}
    (s, o), _, _ = _grid_inputs(handler, tmp_path, item, "Obs", "A", sim_nml, ref_nml, ["nSpatialScore"])
    np.testing.assert_allclose(s.values, [[2.0, 3.0]])
    np.testing.assert_allclose(o.values, [[2.0, 3.0]])


@pytest.mark.parametrize("reuse_components", [False, True])
def test_common_heatmap_honors_strict_overall_mode(tmp_path, monkeypatch, reuse_components):
    from openbench.core import _comparison_score_heatmap as module
    from openbench.core._overall_diagnostics import NAMES

    monkeypatch.setattr(module, "redraw", lambda *args: None)
    (tmp_path / "data").mkdir()
    (tmp_path / "scores").mkdir()
    times = pd.date_range("2001-01-01", periods=24, freq="MS")
    seasonal = np.tile(np.arange(12, dtype=float), 2)
    interannual = np.repeat([0.0, 2.0], 12)
    obs = np.arange(1.0, 6.0)[None, None, :] + (seasonal + interannual)[:, None, None]
    # Cell 2 has no interannual variability; cell 4 is a constant zero.
    obs[:, 0, 2] = 3.0 + seasonal
    obs[:, 0, 4] = 0.0
    coords = {"time": times, "lat": [0.0], "lon": np.arange(5, dtype=float)}
    ref = xr.DataArray(obs, dims=("time", "lat", "lon"), coords=coords, name="runoff")
    ref.to_netcdf(tmp_path / "data" / "Runoff_ref_Obs_runoff.nc")
    a = ref.copy(deep=True)
    b = ref.copy(deep=True)
    # Cell 3 lacks a simulated seasonal cycle only for B.
    b.values[:, 0, 3] = float(ref.isel(lat=0, lon=3).mean())
    scorer = scores()
    for sim, data in {"A": a, "B": b}.items():
        data.to_netcdf(tmp_path / "data" / f"Runoff_sim_{sim}_runoff.nc")
        if reuse_components:
            for name in NAMES[:-1]:
                getattr(scorer, name)(data, ref).rename(name).to_netcdf(
                    tmp_path / "scores" / f"Runoff_ref_Obs_sim_{sim}_{name}.nc"
                )
    requested = ["Overall_Score", *NAMES[:-1]] if reuse_components else ["Overall_Score"]
    handler = SimpleNamespace(
        score_heatmap_mode="common",
        weight="none",
        _ref_data_path=lambda root, *args: root / "data" / "Runoff_ref_Obs_runoff.nc",
    )
    sim_nml = {
        "general": {"Runoff_sim_source": ["A", "B"]},
        "Runoff": {f"{sim}_{key}": value for sim in ("A", "B")
                   for key, value in (("data_type", "grid"), ("varname", "runoff"))},
    }
    ref_nml = {
        "general": {"Runoff_ref_source": "Obs"},
        "Runoff": {"Obs_data_type": "grid", "Obs_varname": "runoff"},
    }

    def compare():
        ScoreHeatMapComparisonMixin.scenarios_Score_HeatMap_comparison(
            handler, tmp_path, sim_nml, ref_nml, ["Runoff"], requested, [], {}
        )
        with output_path(tmp_path, "Runoff", "Obs", "grid", "common").open() as handle:
            return {(row["score_name"], row["simulation"]): row for row in csv.DictReader(handle)}

    available = compare()
    handler.overall_score_mode = "available"
    assert compare() == available  # Default behavior is preserved.
    handler.overall_score_mode = "strict"
    strict = compare()
    for sim, complete_count in (("A", 3), ("B", 2)):
        old = available["Overall_Score", sim]
        new = strict["Overall_Score", sim]
        assert int(old["used_count"]) == 4
        assert int(new["used_count"]) == int(new["common_count"]) == 2
        assert int(new["valid_count"]) == int(new["complete_components_count"]) == complete_count
        assert float(new["value"]) == pytest.approx(1.0)
    if reuse_components:
        for sim in ("A", "B"):
            assert int(strict["nPhaseScore", sim]["used_count"]) == 3
            assert int(strict["nIavScore", sim]["used_count"]) == 3
            for name in NAMES[:-1]:
                assert strict[name, sim] == available[name, sim]


def test_common_strict_overall_is_missing_when_spatial_is_undefined(monkeypatch):
    from openbench.core import _score_heatmap_spatial as module
    from openbench.core._overall_diagnostics import WEIGHTS

    pairs = {
        "A": (field([1.0, 2.0, 3.0]), field([1.0, 2.0, 3.0])),
        "B": (field([1.0, 1.0, 1.0]), field([1.0, 2.0, 3.0])),
    }
    components = [(field([0.5, 0.5, 0.5]), w) for w in WEIGHTS[:-1]]

    def inputs(handler, root, item, ref, sim, *args):
        return pairs[sim], xr.ones_like(pairs[sim][0]), components

    monkeypatch.setattr(module, "_grid_inputs", inputs)
    handler = SimpleNamespace(overall_score_mode="strict")
    results, counts = module.common_grid_spatial_results(
        handler, None, "Runoff", "Obs", ["A", "B"], {}, {}, ["Overall_Score"]
    )
    assert np.isnan(results["nSpatialScore"]["B"]["score"])
    assert counts == {"A": 3, "B": 0}
    assert all(row["used_count"] == 0 and np.isnan(row["score"]) for row in results["Overall_Score"].values())
    handler.overall_score_mode = "available"
    results, _ = module.common_grid_spatial_results(
        handler, None, "Runoff", "Obs", ["A", "B"], {}, {}, ["Overall_Score"]
    )
    assert all(row["used_count"] == 3 for row in results["Overall_Score"].values())
    assert results["Overall_Score"]["B"]["score"] == pytest.approx(0.5)
