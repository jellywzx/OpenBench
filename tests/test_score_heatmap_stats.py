import numpy as np
import pytest
import xarray as xr

from openbench.core._score_heatmap_stats import summarize_scores


def array(values, coords=(0, 1, 2)):
    return xr.DataArray(values, dims="location", coords={"location": list(coords)})


def test_independent_and_common_support_with_weights():
    scores = {"A": array([1.0, 0.0, np.nan]), "B": array([0.0, np.nan, 1.0])}
    weights = {"A": array([1.0, 2.0, 1.0]), "B": array([1.0, 1.0, 0.0])}
    independent = summarize_scores(scores, weights, "independent")
    assert independent["A"] == {"score": pytest.approx(1 / 3), "valid_count": 2, "common_count": 1, "used_count": 2}
    assert independent["B"] == {"score": 0.0, "valid_count": 2, "common_count": 1, "used_count": 1}
    common = summarize_scores(scores, weights, "common")
    assert common["A"]["score"] == 1.0
    assert common["B"]["score"] == 0.0
    assert common["A"]["used_count"] == common["B"]["used_count"] == 1


def test_empty_support_and_mismatched_grid():
    scores = {"A": array([1.0, np.nan, np.nan]), "B": array([np.nan, 1.0, np.nan])}
    weights = {"A": array([1.0, 1.0, 1.0]), "B": array([1.0, 1.0, 1.0])}
    assert np.isnan(summarize_scores(scores, weights, "common")["A"]["score"])
    scores["B"] = array([1.0, 2.0, 3.0], coords=(1, 2, 3))
    with pytest.raises(ValueError):
        summarize_scores(scores, weights, "independent")


def test_grid_comparison_generates_csv_and_heatmap(tmp_path):
    import csv
    from types import SimpleNamespace

    from openbench.core._comparison_score_heatmap import ScoreHeatMapComparisonMixin, output_path

    score_dir = tmp_path / "scores"
    score_dir.mkdir()
    for sim, values in {"A": [[0.2, np.nan]], "B": [[0.8, 0.6]]}.items():
        xr.Dataset({"nBiasScore": (("lat", "lon"), values)}, coords={"lat": [0.0], "lon": [0.0, 1.0]}).to_netcdf(
            score_dir / f"Runoff_ref_Obs_sim_{sim}_nBiasScore.nc"
        )
    handler = SimpleNamespace(score_heatmap_mode="common", weight="none")
    sim_nml = {"general": {"Runoff_sim_source": ["A", "B"]}, "Runoff": {"A_data_type": "grid", "B_data_type": "grid"}}
    ref_nml = {"general": {"Runoff_ref_source": "Obs"}, "Runoff": {"Obs_data_type": "grid", "Obs_varname": "runoff"}}
    ScoreHeatMapComparisonMixin.scenarios_Score_HeatMap_comparison(
        handler, tmp_path, sim_nml, ref_nml, ["Runoff"], ["nBiasScore"], [], {}
    )
    path = output_path(tmp_path, "Runoff", "Obs", "grid", "common")
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["common_count"]) for row in rows] == [1, 1]
    assert [float(row["value"]) for row in rows] == pytest.approx([0.2, 0.8])
    assert path.with_suffix(".png").exists()
    path.with_suffix(".png").unlink()
    from openbench.visualization.only_drawing import ComparisonProcessing_only_drawing

    redraw_handler = SimpleNamespace(main_nml={"general": {"score_heatmap_mode": "common"}})
    ComparisonProcessing_only_drawing.scenarios_Score_HeatMap_comparison(
        redraw_handler, tmp_path, sim_nml, ref_nml, ["Runoff"], ["nBiasScore"], [], {}
    )
    assert path.with_suffix(".png").exists()


def test_station_ids_are_aligned_and_duplicates_rejected(monkeypatch):
    import pandas as pd

    from openbench.core import _comparison_score_heatmap as module

    frames = {
        "A": pd.DataFrame({"ID": ["1", "2"], "score": [0.2, 0.4]}),
        "B": pd.DataFrame({"ID": ["2", "3"], "score": [0.6, 0.8]}),
    }
    monkeypatch.setattr(module, "_station_evaluation_frame", lambda root, item, ref, sim, kind: frames[sim])
    scores, weights = module._station_data("unused", "item", "ref", ["A", "B"], "score")
    result = summarize_scores(scores, weights, "common")
    assert result["A"]["score"] == pytest.approx(0.4)
    assert result["B"]["score"] == pytest.approx(0.6)
    assert result["A"]["common_count"] == 1
    frames["A"] = pd.DataFrame({"ID": ["1", "1"], "score": [0.1, 0.2]})
    with pytest.raises(ValueError, match="duplicate"):
        module._station_data("unused", "item", "ref", ["A", "B"], "score")


def test_heatmap_mode_config_validation():
    from openbench.config.loader import ConfigError, _build_comparison

    assert _build_comparison({}).score_heatmap_mode == "independent"
    assert _build_comparison({"score_heatmap_mode": "common"}).score_heatmap_mode == "common"
    with pytest.raises(ConfigError):
        _build_comparison({"score_heatmap_mode": "unexpected"})


@pytest.mark.parametrize("method", ["none", "area", "mass"])
def test_grid_weighting_matches_existing_heatmap(tmp_path, method):
    from types import SimpleNamespace

    from openbench.core._comparison_helpers import _grid_score_mean
    from openbench.core._comparison_score_heatmap import _grid_data

    (tmp_path / "scores").mkdir()
    (tmp_path / "data").mkdir()
    coords = {"lat": [0.0, 60.0], "lon": [0.0, 1.0]}
    xr.Dataset({"nBiasScore": (("lat", "lon"), [[0.2, 0.6], [0.8, np.nan]])}, coords=coords).to_netcdf(
        tmp_path / "scores" / "Runoff_ref_Obs_sim_A_nBiasScore.nc"
    )
    ref = tmp_path / "data" / "reference.nc"
    xr.Dataset(
        {"runoff": (("time", "lat", "lon"), [[[1.0, 2.0], [3.0, 4.0]]])}, coords={**coords, "time": [0]}
    ).to_netcdf(ref)
    handler = SimpleNamespace(weight=method, _ref_data_path=lambda *args: str(ref))
    data, weights = _grid_data(handler, tmp_path, "Runoff", "Obs", "A", "nBiasScore", "runoff")
    result = summarize_scores({"A": data}, {"A": weights}, "independent")["A"]["score"]
    original = _grid_score_mean(handler, tmp_path, "Runoff", "Obs", "A", "runoff", "nBiasScore")
    assert result == pytest.approx(float(original))


def test_complete_count_requires_matching_diagnostic(tmp_path):
    from openbench.core._comparison_score_heatmap import _verified_complete_count
    from openbench.core._overall_diagnostics import NAMES

    scores = tmp_path / "scores"
    scores.mkdir()
    diagnostic_dir = tmp_path / "diagnostics" / "overall_score" / "X__ref__R__sim__A"
    diagnostic_dir.mkdir(parents=True)
    overall = xr.DataArray([0.3, 0.2], dims="lat", coords={"lat": [0.0, 1.0]})
    masks = {}
    for name in NAMES:
        values = xr.DataArray([0.3, np.nan], dims="lat", coords={"lat": [0.0, 1.0]})
        xr.Dataset({name: values}).to_netcdf(scores / f"X_ref_R_sim_A_{name}.nc")
        masks[name + "_valid_mask"] = xr.DataArray([1, 0], dims="lat", coords={"lat": [0.0, 1.0]})
    masks["all_five_valid_mask"] = xr.DataArray([1, 0], dims="lat", coords={"lat": [0.0, 1.0]})
    xr.Dataset(masks).to_netcdf(diagnostic_dir / "component_validity.nc")
    assert _verified_complete_count(tmp_path, "X", "R", "A", overall) == 1
    (scores / "X_ref_R_sim_A_nBiasScore.nc").unlink()
    assert _verified_complete_count(tmp_path, "X", "R", "A", overall) == ""


@pytest.mark.parametrize("mode", ["independent", "common"])
def test_score_heatmap_registered_for_cli_and_adapter(tmp_path, mode):
    """New comparisons must pass CLI preflight and load their figure options."""
    from openbench.cli.check import _config_findings
    from openbench.config.adapter import build_fig_nml
    from openbench.config.schema import (
        ComparisonConfig,
        EvaluationConfig,
        OpenBenchConfig,
        ProjectConfig,
        ReferenceConfig,
        SimulationEntry,
    )

    cfg = OpenBenchConfig(
        project=ProjectConfig(name="score_heatmap", output_dir=str(tmp_path), years=[2001, 2005]),
        evaluation=EvaluationConfig(variables=["Inundation_Fraction"]),
        reference=ReferenceConfig(sources={"Inundation_Fraction": "GIEMS_MC_LowRes"}),
        simulation={"A": SimulationEntry(model="CoLM2024", root_dir=str(tmp_path))},
        scores=["nBiasScore"],
        comparison=ComparisonConfig(enabled=True, items=["HeatMap", "Score_HeatMap"], score_heatmap_mode=mode),
    )
    errors, _ = _config_findings(cfg)
    assert not errors, errors

    figures = build_fig_nml()["Comparison"]
    assert "HeatMap" in figures
    assert figures["Score_HeatMap"]["saving_format"] == "png"
    assert figures["Score_HeatMap"]["dpi"] == 150


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_score_heatmap_uses_heatmap_style_and_restores_rc(tmp_path, monkeypatch, orientation):
    import csv

    import matplotlib

    from openbench.config.adapter import build_fig_nml
    from openbench.visualization import Fig_score_heatmap as module

    path = tmp_path / "scores.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["item", "reference", "kind", "mode", "score_name", "simulation", "value", "used_count"]
        )
        writer.writeheader()
        writer.writerow(
            dict(
                item="Runoff",
                reference="Obs",
                kind="grid",
                mode="common",
                score_name="Bias",
                simulation="A",
                value="0.1",
                used_count="3",
            )
        )
    observed = {}

    def capture(fig, output, **kwargs):
        ax = fig.axes[0]
        observed.update(
            cmap=ax.images[0].cmap.name,
            limits=ax.images[0].get_clim(),
            fontsize=ax.texts[0].get_fontsize(),
            text=ax.texts[0].get_text(),
            orientation=fig.axes[1]._colorbar.orientation,
        )

    monkeypatch.setattr(module, "save_figure", capture)
    before = matplotlib.rcParams["font.size"]
    module.make_score_heatmap(path, {"colorbar_position": orientation})
    defaults = build_fig_nml()["Comparison"]["HeatMap"]
    assert observed["cmap"] == defaults["cmap"]
    assert observed["limits"] == (0, 1)
    assert observed["fontsize"] == defaults["fontsize"]
    assert observed["text"] == "0.10\nn=3"
    assert observed["orientation"] == orientation
    assert matplotlib.rcParams["font.size"] == before
