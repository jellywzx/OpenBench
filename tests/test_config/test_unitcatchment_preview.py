"""Task 07B: validate UC configuration without enabling legacy execution."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from openbench.config.adapter import build_runner_config, simulation_file_layout
from openbench.config.loader import (
    ConfigError,
    _build_config,
    has_unitcatchment_config,
    load_config,
    reject_unintegrated_unitcatchment,
)
from openbench.config.runtime_info import GeneralInfoReader


def _raw():
    return {
        "project": {
            "name": "uctest",
            "output_dir": "./output",
            "years": [2001, 2005],
            "tim_res": "Month",
            "unified_mask": False,
            "generate_report": False,
        },
        "evaluation": {"variables": ["Inundation_Area"]},
        "reference": {"Inundation_Area": "ISW"},
        "simulation": {
            "CTL": {
                "model": "CoLM2024",
                "root_dir": "./history",
                "data_type": "grid",
                "variables": {
                    "Inundation_Area": {
                        "data_type": "unitcatchment",
                        "unitcatchment": {
                            "mode": "experimental_area_match",
                            "network_file": "./network.nc",
                            "history_glob": "./history/*_hist_unitcat_*.nc",
                            "history_frequency": "day",
                            "overlap_area_unit": "m2",
                            "overlap_unit_override_reason": "Legacy unit label; provenance unresolved",
                            "grid_area_basis": "cama_rgetarea",
                            "start": "2001-07",
                            "end": "2001-07",
                            "references": {
                                "ISW": {
                                    "reference_file": "./reference.nc",
                                    "fraction_var": "isw",
                                    "lat_name": "latitude",
                                    "lon_name": "longitude",
                                    "data_type": "grid",
                                    "tim_res": "Month",
                                    "denominator": "full_geographic_grid_cell",
                                    "allocation": "uniform_within_cell",
                                }
                            },
                        },
                    }
                },
            }
        },
        "metrics": [],
        "scores": [],
    }


def _inline(raw):
    return raw["simulation"]["CTL"]["variables"]["Inundation_Area"]


def _preview(raw, tmp_path):
    return _build_config(raw, allow_unitcatchment_preview=True, config_dir=tmp_path)


def test_preview_normalizes_paths_without_io_or_mutating_raw(tmp_path, monkeypatch):
    raw = _raw()
    block = _inline(raw)["unitcatchment"]
    monkeypatch.setenv("UC_DATA", str(tmp_path / "data"))
    block["network_file"] = "$UC_DATA/network.nc"
    before = deepcopy(raw)
    cfg = _preview(raw, tmp_path)
    assert raw == before
    assert has_unitcatchment_config(cfg)
    entry = cfg.simulation["CTL"]
    assert entry.data_type == "grid"
    inline = entry.variables["Inundation_Area"]
    assert inline["data_type"] == "unitcatchment"
    assert inline["varname"] == "f_floodarea"
    assert inline["varunit"] == "m2"
    assert inline["tim_res"] == "Day"
    options = inline["unitcatchment"]
    assert options["network_file"] == str(tmp_path / "data" / "network.nc")
    assert options["history_glob"] == str(tmp_path / "history" / "*_hist_unitcat_*.nc")
    assert options["references"]["ISW"]["reference_file"] == str(tmp_path / "reference.nc")
    assert options["area_rtol"] == 0.001
    assert options["start"] == options["end"] == "2001-07"
    assert not Path(options["network_file"]).exists()


def test_yaml_preview_explicit_opt_in_and_legacy_gate(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(_raw()), encoding="utf-8")
    with pytest.raises(ConfigError, match="preview-only"):
        load_config(path)
    cfg = load_config(path, allow_unitcatchment_preview=True)
    assert has_unitcatchment_config(cfg)
    with pytest.raises(ConfigError, match="preview-only"):
        reject_unintegrated_unitcatchment(cfg)
    with pytest.raises(ConfigError, match="preview-only"):
        build_runner_config(cfg)
    with pytest.raises(ConfigError, match="preview-only"):
        simulation_file_layout(cfg.simulation["CTL"], None, "Inundation_Area")


def test_variable_scope_preserves_grid_and_station_layout(tmp_path):
    raw = _raw()
    raw["evaluation"]["variables"].extend(["GPP", "Streamflow"])
    raw["reference"].update(GPP="GPP_ref", Streamflow="Q_ref")
    raw["simulation"]["CTL"]["variables"].update(
        GPP={"varname": "f_gpp"},
        Streamflow={"data_type": "stn", "varname": "outflw"},
    )
    cfg = _preview(raw, tmp_path)
    entry = cfg.simulation["CTL"]
    assert simulation_file_layout(entry, None, "GPP")["data_type"] == "grid"
    assert simulation_file_layout(entry, None, "Streamflow")["data_type"] == "stn"
    assert entry.variables["GPP"] == {"varname": "f_gpp"}
    # Mixed declarations are representable, not executable.
    with pytest.raises(ConfigError, match="preview-only"):
        build_runner_config(cfg)


def test_legacy_non_uc_config_and_empty_metric_rule(tmp_path):
    raw = _raw()
    inline = _inline(raw)
    inline.clear()
    inline.update(data_type="grid", varname="f_floodarea")
    with pytest.raises(ConfigError, match="metrics and scores cannot both be empty"):
        _preview(raw, tmp_path)
    raw.pop("metrics")
    raw.pop("scores")
    cfg = _build_config(raw)
    assert not has_unitcatchment_config(cfg)
    assert cfg.simulation["CTL"].variables["Inundation_Area"] == inline
    assert cfg.metrics is None and cfg.scores is None
    reject_unintegrated_unitcatchment(cfg)


def test_default_merge_and_case_normalization_do_not_share_options(tmp_path):
    raw = _raw()
    sim = raw["simulation"]["CTL"]
    default_inline = sim.pop("variables")
    default_inline["Inundation_Area"]["data_type"] = "UNITCATCHMENT"
    default_inline["Inundation_Area"]["unitcatchment"]["references"] = {
        "isw": default_inline["Inundation_Area"]["unitcatchment"]["references"]["ISW"]
    }
    raw["simulation"]["_defaults"] = {"variables": default_inline}
    raw["simulation"]["D"] = deepcopy(sim)
    cfg = _preview(raw, tmp_path)
    a = cfg.simulation["CTL"].variables["Inundation_Area"]
    b = cfg.simulation["D"].variables["Inundation_Area"]
    assert a == b and a is not b
    assert a["unitcatchment"] is not b["unitcatchment"]
    assert list(a["unitcatchment"]["references"]) == ["ISW"]
    assert a["data_type"] == "unitcatchment"
    assert default_inline["Inundation_Area"]["data_type"] == "UNITCATCHMENT"


def test_multiple_reference_bindings_and_project_year_defaults(tmp_path):
    raw = _raw()
    block = _inline(raw)["unitcatchment"]
    raw["reference"]["Inundation_Area"] = ["ISW", "Other"]
    block["references"]["Other"] = deepcopy(block["references"]["ISW"])
    block["references"]["Other"]["reference_file"] = "other.nc"
    del block["start"], block["end"]
    cfg = _preview(raw, tmp_path)
    options = cfg.simulation["CTL"].variables["Inundation_Area"]["unitcatchment"]
    assert options["start"] == "2001-01" and options["end"] == "2005-12"
    assert options["references"]["Other"]["reference_file"] == str(tmp_path / "other.nc")


@pytest.mark.parametrize(
    "problem,match",
    [
        ("source_type", "simulation.CTL.data_type"),
        ("reference_type", "simulation-variable-only"),
        ("reference_variable_type", "simulation-variable-only"),
        ("no_block", "unitcatchment must be a mapping"),
        ("block_on_grid", "block requires data_type"),
        ("unknown_nested", "Unknown configuration key"),
        ("unknown_reference", "Unknown configuration key"),
        ("missing_network", "network_file must be a non-empty string"),
        ("network_glob", "local path"),
        ("unresolved_path", "local path"),
        ("bad_frequency", "history_frequency must be one of"),
        ("bad_unit", "overlap_area_unit must be one of"),
        ("bad_reason", "override_reason must be a non-empty string"),
        ("reason_km2", "override requires m2"),
        ("bad_basis", "grid_area_basis must be one of"),
        ("bad_tolerance", "area_rtol must be between"),
        ("null_tolerance", "area_rtol must be a number"),
        ("bad_month", "YYYY-MM within project.years"),
        ("month_outside", "YYYY-MM within project.years"),
        ("month_order", "end month precedes"),
        ("bad_mode", "mode must be one of"),
        ("missing_binding", "references must match"),
        ("extra_binding", "references must match"),
        ("duplicate_binding", "references must match"),
        ("station_ref", "data_type must be one of"),
        ("station_override", "only grid references"),
        ("daily_override", "only monthly references"),
        ("denominator", "denominator must be one of"),
        ("allocation", "allocation must be one of"),
        ("axis_collision", "names must be distinct"),
        ("wrong_variable", "only selected Inundation_Area"),
        ("wrong_model", "only the CoLM2024"),
        ("wrong_varunit", "requires f_floodarea in m2"),
        ("convert", "Unknown configuration key"),
        ("wrong_sim_time", "conflicts with history_frequency"),
        ("default_metrics", "explicit metrics"),
        ("score_request", "explicit metrics"),
        ("unified_mask", "requires unified_mask"),
        ("comparison", "requires unified_mask"),
        ("statistics", "requires unified_mask"),
        ("only_drawing", "requires unified_mask"),
        ("regional", "requires global bounds"),
        ("daily_target", "requires project.tim_res"),
    ],
)
def test_preview_rejects_unsupported_config(tmp_path, problem, match):
    raw = _raw()
    inline = _inline(raw)
    block = inline["unitcatchment"]
    binding = block["references"]["ISW"]
    if problem == "source_type":
        raw["simulation"]["CTL"]["data_type"] = "unitcatchment"
    elif problem == "reference_type":
        raw["reference"]["overrides"] = {"ISW": {"data_type": "unitcatchment"}}
    elif problem == "reference_variable_type":
        raw["reference"]["overrides"] = {"ISW": {"variables": {"Inundation_Area": {"data_type": "unitcatchment"}}}}
    elif problem == "no_block":
        del inline["unitcatchment"]
    elif problem == "block_on_grid":
        inline["data_type"] = "grid"
    elif problem == "unknown_nested":
        block["network_flie"] = "oops"
    elif problem == "unknown_reference":
        binding["confirm_support"] = True
    elif problem == "missing_network":
        del block["network_file"]
    elif problem == "network_glob":
        block["network_file"] = "network*.nc"
    elif problem == "unresolved_path":
        block["network_file"] = "$__OPENBENCH_NONEXISTENT_UC_TEST_VAR__/file.nc"
    elif problem == "bad_frequency":
        block["history_frequency"] = "hour"
    elif problem == "bad_unit":
        block["overlap_area_unit"] = "1"
    elif problem == "bad_reason":
        block["overlap_unit_override_reason"] = " "
    elif problem == "reason_km2":
        block["overlap_area_unit"] = "km2"
    elif problem == "bad_basis":
        block["grid_area_basis"] = "unknown"
    elif problem == "bad_tolerance":
        block["area_rtol"] = 0.1
    elif problem == "null_tolerance":
        block["area_rtol"] = None
    elif problem == "bad_month":
        block["start"] = "2001-13"
    elif problem == "month_outside":
        block["start"] = "2000-12"
    elif problem == "month_order":
        block["end"] = "2001-06"
    elif problem == "bad_mode":
        block["mode"] = "evaluation"
    elif problem == "missing_binding":
        raw["reference"]["Inundation_Area"] = ["ISW", "Other"]
    elif problem in {"extra_binding", "duplicate_binding"}:
        block["references"]["Other" if problem == "extra_binding" else "isw"] = deepcopy(binding)
    elif problem == "station_ref":
        binding["data_type"] = "stn"
    elif problem == "station_override":
        raw["reference"]["overrides"] = {"ISW": {"data_type": "stn"}}
    elif problem == "daily_override":
        raw["reference"]["overrides"] = {"ISW": {"tim_res": "Day"}}
    elif problem == "denominator":
        binding["denominator"] = "land_area"
    elif problem == "allocation":
        binding["allocation"] = "normalized"
    elif problem == "axis_collision":
        binding["lat_name"] = "time"
    elif problem == "wrong_variable":
        raw["evaluation"]["variables"] = ["GPP"]
        raw["reference"]["GPP"] = "ISW"
        raw["simulation"]["CTL"]["variables"] = {"GPP": inline}
    elif problem == "wrong_model":
        raw["simulation"]["CTL"]["model"] = "Other"
    elif problem == "wrong_varunit":
        inline["varunit"] = "km2"
    elif problem == "convert":
        inline["convert"] = "value * 1e6"
    elif problem == "wrong_sim_time":
        inline["tim_res"] = "Month"
    elif problem == "default_metrics":
        del raw["metrics"]
    elif problem == "score_request":
        raw["scores"] = ["Overall_Score"]
    elif problem == "unified_mask":
        raw["project"]["unified_mask"] = True
    elif problem == "comparison":
        raw["comparison"] = {"enabled": True}
    elif problem == "statistics":
        raw["statistics"] = {"enabled": True}
    elif problem == "only_drawing":
        raw["project"]["only_drawing"] = True
    elif problem == "regional":
        raw["project"]["lat_range"] = [-60, 60]
    elif problem == "daily_target":
        raw["project"]["tim_res"] = "Day"
    with pytest.raises(ConfigError, match=match):
        _preview(raw, tmp_path)


def test_direct_runtime_info_rejects_unitcatchment():
    info = SimpleNamespace(ref_data_type="grid", sim_data_type="unitcatchment")
    with pytest.raises(ValueError, match="preview-only"):
        GeneralInfoReader._process_data_types(info)
