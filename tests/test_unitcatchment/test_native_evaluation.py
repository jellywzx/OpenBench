"""Small, reproducible native-UC tests; no external model data required."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.core.evaluation_unitcatchment import (
    common_support_totals,
    evaluate_unitcatchment,
    summarize_scores,
)
from openbench.data.unitcatchment.aggregation import aggregate_reference
from openbench.data.unitcatchment.colm_reader import read_colm_history
from openbench.data.unitcatchment.mapping import grid_support_diagnostics, support_diagnostics
from openbench.data.unitcatchment.network import read_colm_network
from openbench.data.unitcatchment.temporal import NATIVE_FRACTION_MAX, audit_history_windows, checked_fraction_values


def _network_ds():
    # Deliberately mix axis orders. Row 3 has inconsistent mapped/topo area.
    return xr.Dataset(
        {
            "seq_x": ("seq", [1, 3, 4]),
            "seq_y": ("seq", [1, 1, 2]),
            "seq_next": ("seq", [2, 0, 0]),
            "topo_area": ("seq", [50.0, 40.0, 20.0], {"units": "m2"}),
            "inpmat_x": (("seq", "part"), [[1, 2], [2, 3], [4, 0]]),
            "inpmat_y": (("part", "seq"), [[1, 1, 2], [1, 1, 0]]),
            "inpmat_area": (("part", "seq"), [[20.0, 10.0, 10.0], [30.0, 30.0, 0.0]], {"units": "m2"}),
        },
        coords={"lat": [45.0, -45.0], "lon": [-135.0, -45.0, 45.0, 135.0]},
    )


@pytest.fixture
def network(tmp_path):
    path = tmp_path / "network.nc"
    _network_ds().to_netcdf(path)
    return read_colm_network(path, overlap_area_unit="m2")


def _reference_ds(network):
    values = np.array(
        [
            [[0.25, 0.0, 0.5, 0.0], [0.0, 0.0, 0.0, 0.2]],
            [[0.0, np.nan, 0.5, 0.0], [0.0, 0.0, 0.0, 0.2]],
            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        ]
    )
    return xr.Dataset(
        {"isw": (("time", "lat", "lon"), values, {"units": "1"})},
        coords={
            "time": pd.date_range("2001-01-01", periods=3, freq="MS"),
            "lat": network.lat,
            "lon": network.lon,
        },
    )


def _history_ds(network, times, areas, frequency="month"):
    data = np.full((len(times), len(network.lat), len(network.lon)), np.nan)
    frac = data.copy()
    data[:, network.outlet_y, network.outlet_x] = areas
    frac[:, network.outlet_y, network.outlet_x] = areas / network.topo_area_m2
    dates = pd.DatetimeIndex(times)
    if frequency == "day":
        starts = dates.normalize()
        ends = starts + pd.Timedelta(days=1)
        labels = starts + pd.Timedelta(hours=12)
    else:
        periods = dates.to_period("M")
        starts = periods.to_timestamp()
        ends = (periods + 1).to_timestamp()
        # CoLM uses a fixed 15-day offset even for 28/29/31-day months.
        labels = ends - pd.Timedelta(days=15)
    seconds = (ends - starts).total_seconds()
    end_minutes = (ends - pd.Timestamp("1900-01-01")) / pd.Timedelta(minutes=1)
    return xr.Dataset(
        {
            "f_floodarea": (("time", "lat_ucat", "lon_ucat"), data, {"units": "m^2"}),
            "f_floodfrc": (("time", "lat_ucat", "lon_ucat"), frac, {"units": "100%"}),
            "history_window_seconds": ("time", seconds, {"units": "s"}),
            "history_window_end_minutes": (
                "time",
                end_minutes,
                {"units": "minutes since 1900-1-1 0:0:0"},
            ),
        },
        coords={"time": labels, "lat_ucat": network.lat, "lon_ucat": network.lon},
    )


def test_network_order_and_support(network):
    np.testing.assert_array_equal(network.ids, [1, 2, 3])
    np.testing.assert_array_equal(network.outlet_x, [0, 2, 3])
    np.testing.assert_array_equal(network.outlet_y, [0, 0, 1])
    np.testing.assert_array_equal(network.downstream_id, [2, 0, 0])
    np.testing.assert_allclose(network.mapped_area_m2, [50, 40, 10])
    np.testing.assert_allclose(network.overlap.toarray()[0], [20, 30, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(support_diagnostics(network)["area_support_eligible"], [1, 1, 0])


@pytest.mark.parametrize("problem", ["duplicate_slot", "bad_index", "duplicate_overlap", "wrong_unit"])
def test_invalid_network_is_rejected(tmp_path, problem):
    ds = _network_ds()
    unit = "m2"
    if problem == "duplicate_slot":
        ds["seq_x"].values[1] = 1
    elif problem == "bad_index":
        ds["inpmat_x"].values[0, 0] = 9
    elif problem == "duplicate_overlap":
        ds["inpmat_x"].values[0, 1] = 1
    else:
        unit = "km2"
    path = tmp_path / "bad.nc"
    ds.to_netcdf(path)
    with pytest.raises(ValueError):
        read_colm_network(path, overlap_area_unit=unit)


def test_reference_reorders_grid_and_preserves_zero(tmp_path, network):
    ds = _reference_ds(network).sortby("lat")
    ds = ds.assign_coords(lon=(ds.lon + 360) % 360).sortby("lon")
    path = tmp_path / "reference.nc"
    ds.to_netcdf(path)
    ref = aggregate_reference(path, network, fraction_var="isw", start="2001-01", end="2001-03")
    np.testing.assert_allclose(ref["inundation_area"][0], [5.0, 15.0, np.nan], equal_nan=True)
    np.testing.assert_allclose(ref["inundation_fraction"][0], [0.1, 0.375, np.nan], equal_nan=True)
    np.testing.assert_allclose(ref["valid_coverage"][1], [0.4, 0.75, 1.0])
    assert np.isnan(ref["inundation_area"][1]).all()
    np.testing.assert_allclose(ref["inundation_area"][2], [0, 0, np.nan], equal_nan=True)
    assert float(ref["known_reference_area"][1, 0]) == 0.0


@pytest.mark.parametrize("problem", ["shifted", "zero_fill", "invalid_fraction", "different_bounds"])
def test_invalid_reference_is_rejected(tmp_path, network, problem):
    ds = _reference_ds(network)
    encoding = {}
    if problem == "shifted":
        ds = ds.assign_coords(lon=ds.lon + 1)
    elif problem == "zero_fill":
        encoding = {"isw": {"_FillValue": 0.0}}
    elif problem == "invalid_fraction":
        ds["isw"].values[0, 0, 0] = -999
    else:
        ds["lon_bounds"] = (("lon", "bounds"), np.column_stack((ds.lon.values - 30, ds.lon.values + 30)))
        ds.lon.attrs["bounds"] = "lon_bounds"
    path = tmp_path / "reference.nc"
    ds.to_netcdf(path, encoding=encoding)
    with pytest.raises(ValueError):
        aggregate_reference(path, network, fraction_var="isw", start="2001-01", end="2001-03")


def test_history_native_slots_and_monthly_identity(tmp_path, network):
    times = pd.date_range("2001-01-01", periods=3, freq="MS") + pd.Timedelta(days=14)
    areas = np.array([[5.0, 15.0, 0.0], [10.0, 10.0, 0.0], [0.0, 0.0, 0.0]])
    path = tmp_path / "hist.nc"
    _history_ds(network, times, areas).to_netcdf(path)
    sim = read_colm_history([path], network, start="2001-01", end="2001-03", frequency="month")
    np.testing.assert_allclose(sim["inundation_area"], areas)
    np.testing.assert_allclose(sim["inundation_fraction"], areas / network.topo_area_m2)
    assert int(sim["history_valid_count"].min()) == 1


def test_incomplete_daily_unit_is_missing_not_zero(tmp_path, network):
    times = pd.date_range("2001-02-01", periods=28, freq="D") + pd.Timedelta(hours=12)
    areas = np.tile([5.0, 0.0, 1.0], (28, 1))
    areas[0, 0] = np.nan
    path = tmp_path / "daily.nc"
    _history_ds(network, times, areas, frequency="day").to_netcdf(path)
    sim = read_colm_history([path], network, start="2001-02", end="2001-02", frequency="day")
    assert np.isnan(sim["inundation_area"][0, 0])
    assert float(sim["inundation_area"][0, 1]) == 0
    assert int(sim["history_valid_count"][0, 0]) == 27
    assert int(sim["history_expected_count"][0]) == 28


@pytest.mark.parametrize("problem", ["identity", "missing_day", "wrong_grid"])
def test_bad_history_is_rejected(tmp_path, network, problem):
    times = pd.date_range("2001-02-01", periods=28, freq="D")
    areas = np.tile([5.0, 0.0, 1.0], (28, 1))
    ds = _history_ds(network, times, areas, frequency="day")
    if problem == "identity":
        ds["f_floodfrc"].values[0, 0, 0] = 0.5
    elif problem == "missing_day":
        ds = ds.isel(time=slice(1, None))
    else:
        ds = ds.assign_coords(lat_ucat=ds.lat_ucat[::-1])
    path = tmp_path / "bad.nc"
    ds.to_netcdf(path)
    with pytest.raises(ValueError):
        read_colm_history([path], network, start="2001-02", end="2001-02", frequency="day")


def _paired_datasets(network):
    t = np.arange(24)
    fractions = np.column_stack(
        (0.1 + 0.005 * (t % 12) + 0.03 * (t // 12), 0.3 + 0.003 * (t % 12) + 0.02 * (t // 12), t * 0.0)
    )
    sim = xr.Dataset(
        {
            "inundation_fraction": (("time", "unitcatchment"), fractions, {"units": "1"}),
            "inundation_area": (
                ("time", "unitcatchment"),
                fractions * network.topo_area_m2,
                {"units": "m2"},
            ),
        },
        coords={"time": pd.date_range("2001-01-01", periods=24, freq="MS"), **network.coordinates()},
        attrs={"network_sha256": network.fingerprint},
    )
    ref = sim.copy(deep=True)
    ref["area_support_eligible"] = ("unitcatchment", [1, 1, 0])
    return sim, ref


def test_identity_scores_and_id_alignment(network):
    sim, ref = _paired_datasets(network)
    outputs = evaluate_unitcatchment(sim.sel(unitcatchment=[3, 2, 1]), ref, network)
    for ds in outputs.values():
        np.testing.assert_allclose(ds["RMSE"][:2], 0.0)
        np.testing.assert_allclose(ds["KGE"][:2], 1.0)
        np.testing.assert_allclose(ds["Overall_Score_strict"][:2], 1.0)
        assert np.isnan(ds["Overall_Score"][2])
        assert int(ds["valid_pair_count"][2]) == 0
    summary = summarize_scores(outputs)
    row = summary[(summary.evaluation_item == "inundation_fraction") & (summary.metric == "RMSE")].iloc[0]
    assert row.area_weighted_mean == 0
    assert row.valid_area_m2 == 90
    totals = common_support_totals(sim, ref, network)
    np.testing.assert_allclose(totals["fixed_simulation_area"], totals["fixed_reference_area"])
    np.testing.assert_array_equal(totals["fixed_paired_unit_count"], np.full(24, 2))


def test_no_spatial_only_overall_and_strict_time_alignment(network):
    sim, ref = _paired_datasets(network)
    for ds in (sim, ref):
        ds["inundation_fraction"].values[:, 0] = 0.0
        ds["inundation_area"].values[:, 0] = 0.0
    output = evaluate_unitcatchment(sim, ref, network)["inundation_fraction"]
    assert np.isfinite(output["nSpatialScore"][0])
    assert np.isnan(output["Overall_Score"][0])
    assert np.isnan(output["Overall_Score_strict"][0])
    with pytest.raises(ValueError):
        evaluate_unitcatchment(sim.isel(time=slice(1, None)), ref, network)


def test_cli_audit_and_evaluation(tmp_path, network):
    pytest.importorskip("netCDF4")
    from openbench.data.unitcatchment.cli import main

    net = tmp_path / "network.nc"
    ref = tmp_path / "reference.nc"
    hist = tmp_path / "hist.nc"
    _reference_ds(network).to_netcdf(ref)
    times = pd.date_range("2001-01-01", periods=3, freq="MS") + pd.Timedelta(days=14)
    areas = np.array([[5.0, 15.0, 0.0], [10.0, 10.0, 0.0], [0.0, 0.0, 0.0]])
    _history_ds(network, times, areas).to_netcdf(hist)
    common = [
        "--network",
        str(net),
        "--overlap-area-unit",
        "m2",
        "--reference",
        str(ref),
        "--reference-var",
        "isw",
    ]
    audit = tmp_path / "audit"
    assert main([*common, "--audit-only", "--output-dir", str(audit)]) == 0
    assert (audit / "network_support.nc").exists()
    output = tmp_path / "evaluation"
    assert (
        main(
            [
                *common,
                "--confirm-support",
                "--history-glob",
                str(hist),
                "--history-frequency",
                "month",
                "--start",
                "2001-01",
                "--end",
                "2001-03",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    assert (output / "global_summary.csv").exists()
    with xr.open_dataset(output / "scores_inundation_fraction.nc") as ds:
        np.testing.assert_array_equal(ds["valid_pair_count"], [2, 2, 0])


def test_real_format_and_legacy_unit_override(tmp_path):
    ds = _network_ds().rename_dims({"lat": "ny", "lon": "nx"})
    ds["inpmat_area"].attrs["units"] = "1"
    path = tmp_path / "legacy.nc"
    ds.to_netcdf(path)
    with pytest.raises(ValueError, match="Unsupported area unit"):
        read_colm_network(path, overlap_area_unit="m2")
    with pytest.raises(ValueError, match="only supported"):
        read_colm_network(path, overlap_area_unit="km2", overlap_unit_override_reason="test")
    network = read_colm_network(path, overlap_area_unit="m2", overlap_unit_override_reason="CaMa source supports m2")
    np.testing.assert_allclose(network.mapped_area_m2, [50, 40, 10])
    support = support_diagnostics(network)
    assert support.attrs["declared_overlap_area_unit"] == "1"
    assert support.attrs["overlap_unit_override_reason"] == "CaMa source supports m2"
    ds = ds.assign_coords(lon=("nx", ds.lon.values + 0.25))
    ds.to_netcdf(path)
    with pytest.raises(ValueError, match="parameter coordinates differ"):
        read_colm_network(path, overlap_area_unit="m2", overlap_unit_override_reason="test")


def test_cama_area_basis_retains_excess_and_raw_weights(tmp_path):
    lat = 90.0 - (np.arange(720) + 0.5) * 0.25
    lon = -180.0 + (np.arange(1440) + 0.5) * 0.25
    y = 26
    north, south = np.deg2rad([lat[y] + 0.125, lat[y] - 0.125])
    sphere = 6371220.0**2 * np.deg2rad(0.25) * (np.sin(north) - np.sin(south))
    weight = sphere * 1.005192
    ds = xr.Dataset(
        {
            "seq_x": ("nseqmax", [1]),
            "seq_y": ("nseqmax", [y + 1]),
            "seq_next": ("nseqmax", [0]),
            "topo_area": ("nseqmax", [weight * 0.95], {"units": "m2"}),
            "inpmat_x": (("nseqmax", "inpn"), [[1]]),
            "inpmat_y": (("nseqmax", "inpn"), [[y + 1]]),
            "inpmat_area": (("nseqmax", "inpn"), [[weight]], {"units": "m2"}),
            "lon": ("nx", lon),
            "lat": ("ny", lat),
        }
    )
    path = tmp_path / "high_latitude.nc"
    ds.to_netcdf(path)
    with pytest.raises(ValueError, match="colm_sphere"):
        read_colm_network(path, overlap_area_unit="m2")
    network = read_colm_network(path, overlap_area_unit="m2", grid_area_basis="cama_rgetarea")
    assert network.overlap.data[0] == weight
    assert network.column_area_rtol == 0.001
    grid = grid_support_diagnostics(network)
    np.testing.assert_allclose(grid["coverage_ratio_colm_sphere"][y, 0], 1.005192, rtol=1e-12)
    assert float(grid["coverage_ratio_cama_rgetarea"][y, 0]) < 1.001
    assert int(grid["excess_beyond_tolerance"].sum()) == 0
    assert int(support_diagnostics(network)["area_support_eligible"][0]) == 0
    full_cama = float(grid["full_grid_area"][y, 0])
    ds["inpmat_area"].values[0, 0] = full_cama * 1.000229
    ds.to_netcdf(path)
    network = read_colm_network(path, overlap_area_unit="m2", grid_area_basis="cama_rgetarea")
    grid = grid_support_diagnostics(network)
    assert int(grid["strict_excess"][y, 0]) == 1
    assert int(grid["excess_beyond_tolerance"][y, 0]) == 0
    assert int(support_diagnostics(network)["touches_strict_column_excess"][0]) == 1
    np.testing.assert_allclose(network.mapped_area_m2, [full_cama * 1.000229])
    ds["inpmat_area"].values[0, 0] = full_cama * 1.002
    ds.to_netcdf(path)
    with pytest.raises(ValueError, match="cama_rgetarea"):
        read_colm_network(path, overlap_area_unit="m2", grid_area_basis="cama_rgetarea")


def test_experimental_reference_area_and_missing_masks(tmp_path, network):
    ds = _reference_ds(network)
    # Hand calculation: UC1 = 20*.25 + 30*.2 = 11; UC2 = 10*.2 + 30*.5 = 17.
    ds["isw"].values[0, 0, 1] = 0.2
    ds["isw"].values[2] = np.nan
    path = tmp_path / "reference.nc"
    ds.to_netcdf(path)
    ref = aggregate_reference(
        path,
        network,
        fraction_var="isw",
        start="2001-01",
        end="2001-03",
        experimental_reference_only=True,
    )
    assert ref.attrs["evaluation_mode"] == "experimental_reference_only"
    assert "inundation_area" not in ref
    assert "inundation_fraction" not in ref
    np.testing.assert_allclose(ref["experimental_reference_area"][0], [11.0, 17.0, 2.0])
    np.testing.assert_allclose(ref["experimental_reference_area"][1], [np.nan, np.nan, 2.0], equal_nan=True)
    assert np.isnan(ref["experimental_reference_area"][2]).all()
    assert np.isnan(ref["known_reference_area"][2]).all()
    np.testing.assert_allclose(ref["valid_coverage"][2], [0, 0, 0])
    np.testing.assert_array_equal(ref["area_support_eligible"], [1, 1, 0])
    strict = aggregate_reference(path, network, fraction_var="isw", start="2001-01", end="2001-03")
    assert np.isnan(strict["inundation_area"][0, 2])
    sim, _ = _paired_datasets(network)
    with pytest.raises(ValueError, match="inundation_fraction"):
        evaluate_unitcatchment(sim, ref, network)
    ds["isw"].values[2] = 0.0
    ds.to_netcdf(path)
    dry = aggregate_reference(
        path,
        network,
        fraction_var="isw",
        start="2001-03",
        end="2001-03",
        experimental_reference_only=True,
    )
    np.testing.assert_allclose(dry["experimental_reference_area"][0], [0, 0, 0])


def test_cli_experimental_reference_only_is_not_scoring(tmp_path, network):
    pytest.importorskip("netCDF4")
    from openbench.data.unitcatchment.cli import main

    net = tmp_path / "network.nc"
    ref = tmp_path / "reference.nc"
    output = tmp_path / "experimental"
    _reference_ds(network).to_netcdf(ref)
    args = [
        "--network",
        str(net),
        "--overlap-area-unit",
        "m2",
        "--reference",
        str(ref),
        "--reference-var",
        "isw",
        "--start",
        "2001-01",
        "--end",
        "2001-03",
        "--experimental-reference-only",
        "--output-dir",
        str(output),
    ]
    with pytest.raises(SystemExit) as exc:
        main([*args, "--confirm-support"])
    assert exc.value.code == 2
    assert not output.exists()
    assert main(args) == 0
    assert (output / "grid_support.nc").exists()
    assert (output / "experimental_reference_monthly.nc").exists()
    assert not list(output.glob("scores_*.nc"))
    assert not (output / "global_summary.csv").exists()
    assert not (output / "simulation_monthly.nc").exists()
    with xr.open_dataset(output / "experimental_reference_monthly.nc") as ds:
        assert "experimental_reference_area" in ds
        assert "inundation_fraction" not in ds


def test_daily_monthly_mean_leap_year_and_all_missing(tmp_path, network):
    times = pd.date_range("2004-02-01", periods=29, freq="D")
    # Nonconstant daily means: arithmetic mean of 0..28 is 14, not sum 406.
    # Unit 2 is missing on every day. Unit 3 has a genuine dry month.
    areas = np.column_stack((np.arange(29.0), np.full(29, np.nan), np.zeros(29)))
    ds = _history_ds(network, times, areas, frequency="day")
    first = tmp_path / "z_early.nc"
    last = tmp_path / "a_late.nc"
    ds.isel(time=slice(0, 13)).to_netcdf(first)
    ds.isel(time=slice(13, None)).to_netcdf(last)
    sim = read_colm_history([last, first], network, start="2004-02", end="2004-02", frequency="day")
    np.testing.assert_allclose(sim["inundation_area"][0], [14, np.nan, 0], equal_nan=True)
    np.testing.assert_allclose(sim["inundation_fraction"][0], [14 / 50, np.nan, 0], equal_nan=True)
    np.testing.assert_array_equal(sim["history_valid_count"][0], [29, 0, 29])
    np.testing.assert_array_equal(sim["history_valid_seconds"][0], [29 * 86400, 0, 29 * 86400])
    assert int(sim["history_expected_seconds"][0]) == 29 * 86400
    windows = audit_history_windows([last, first], start="2004-02", end="2004-02", frequency="day")
    assert len(windows) == 29
    assert windows.window_start.iloc[0] == pd.Timestamp("2004-02-01")
    assert windows.window_end.iloc[-1] == pd.Timestamp("2004-03-01")


def test_monthly_fixed_colm_labels_and_true_midpoints(tmp_path, network):
    dates = pd.date_range("2004-01-01", periods=3, freq="MS")
    areas = np.array([[5.0, 10.0, 0.0], [7.0, 20.0, 1.0], [9.0, 15.0, 0.0]])
    ds = _history_ds(network, dates, areas)
    # Mix the CoLM fixed-offset labels with a true February midpoint.
    labels = ds.time.values.copy()
    labels[1] = np.datetime64("2004-02-15T12:00")
    ds = ds.assign_coords(time=labels)
    path = tmp_path / "monthly.nc"
    ds.to_netcdf(path)
    sim = read_colm_history([path], network, start="2004-01", end="2004-03", frequency="month")
    np.testing.assert_allclose(sim.inundation_area, areas)
    np.testing.assert_array_equal(sim.history_expected_seconds, np.array([31, 29, 31]) * 86400)
    windows = audit_history_windows([path], start="2004-01", end="2004-03", frequency="month")
    assert windows.time_label.iloc[0] == pd.Timestamp("2004-01-17")
    assert windows.time_label.iloc[1] == pd.Timestamp("2004-02-15T12:00")


@pytest.mark.parametrize(
    "problem, message",
    [
        ("missing_seconds", "required history window metadata missing"),
        ("missing_end", "required history window metadata missing"),
        ("wrong_units", "must be one-dimensional seconds"),
        ("wrong_end_units", "must declare CF minutes"),
        ("short_window", "not a complete calendar"),
        ("shifted_window", "not the expected calendar boundary"),
        ("bad_label", "does not match the verified CoLM window"),
        ("cross_month", "not the expected calendar boundary"),
        ("nan_seconds", "invalid elapsed seconds"),
    ],
)
def test_invalid_window_metadata_is_rejected(tmp_path, network, problem, message):
    dates = pd.date_range("2001-02-01", periods=28, freq="D")
    areas = np.tile([5.0, 0.0, 1.0], (28, 1))
    ds = _history_ds(network, dates, areas, frequency="day")
    if problem == "missing_seconds":
        ds = ds.drop_vars("history_window_seconds")
    elif problem == "missing_end":
        ds = ds.drop_vars("history_window_end_minutes")
    elif problem == "wrong_units":
        ds.history_window_seconds.attrs["units"] = "hours"
    elif problem == "wrong_end_units":
        ds.history_window_end_minutes.attrs["units"] = "s"
    elif problem == "short_window":
        ds.history_window_seconds.values[0] -= 60
    elif problem == "shifted_window":
        ds.history_window_end_minutes.values[0] += 60
    elif problem == "bad_label":
        labels = ds.time.values.copy()
        labels[0] -= np.timedelta64(1, "h")
        ds = ds.assign_coords(time=labels)
    elif problem == "cross_month":
        ds.history_window_end_minutes.values[-1] += 720
    else:
        ds.history_window_seconds.values[0] = np.nan
    path = tmp_path / "bad_window.nc"
    ds.to_netcdf(path)
    with pytest.raises(ValueError, match=message):
        audit_history_windows([path], start="2001-02", end="2001-02", frequency="day")
    with pytest.raises(ValueError, match=message):
        read_colm_history([path], network, start="2001-02", end="2001-02", frequency="day")


def test_restart_overlap_and_gap_across_files(tmp_path, network):
    dates = pd.date_range("2001-02-01", periods=28, freq="D")
    ds = _history_ds(network, dates, np.tile([5.0, 0.0, 1.0], (28, 1)), frequency="day")
    first = tmp_path / "first.nc"
    second = tmp_path / "second.nc"
    ds.isel(time=slice(0, 15)).to_netcdf(first)
    ds.isel(time=slice(14, None)).to_netcdf(second)
    with pytest.raises(ValueError, match="Duplicate/overlapping"):
        audit_history_windows([first, second], start="2001-02", end="2001-02", frequency="day")
    ds.isel(time=slice(16, None)).to_netcdf(second)
    with pytest.raises(ValueError, match="Incomplete native calendar months"):
        audit_history_windows([first, second], start="2001-02", end="2001-02", frequency="day")


def test_cli_time_audit_needs_no_spatial_data_or_flood_values(tmp_path, network):
    from openbench.data.unitcatchment.cli import main

    dates = pd.date_range("2001-02-01", periods=28, freq="D")
    ds = _history_ds(network, dates, np.zeros((28, 3)), frequency="day")
    # Time audit must work without inundation values or even spatial axes.
    ds = ds[["history_window_seconds", "history_window_end_minutes"]]
    path = tmp_path / "time_only.nc"
    ds.to_netcdf(path)
    output = tmp_path / "time_audit"
    args = [
        "--history-time-audit",
        "--history-glob",
        str(path),
        "--history-frequency",
        "day",
        "--start",
        "2001-02",
        "--end",
        "2001-02",
        "--output-dir",
        str(output),
    ]
    assert main(args) == 0
    assert {p.name for p in output.iterdir()} == {
        "summary.json",
        "history_time_windows.csv",
        "history_monthly_coverage.csv",
    }
    monthly = pd.read_csv(output / "history_monthly_coverage.csv")
    assert monthly.record_count.iloc[0] == 28
    assert monthly.calendar_seconds.iloc[0] == 28 * 86400


def test_native_history_reuses_shared_resampler_across_files_and_months(tmp_path, network, monkeypatch):
    import openbench.data.unitcatchment.colm_reader as reader
    from openbench.data.time_utils import resample_time

    dates = pd.date_range("2004-02-01", "2004-03-31", freq="D")
    # First unit varies within each month; second is dry; third lacks one day.
    areas = np.column_stack((dates.day.to_numpy(dtype=float), np.zeros(len(dates)), np.ones(len(dates))))
    areas[30, 2] = np.nan
    ds = _history_ds(network, dates, areas, frequency="day")
    first = tmp_path / "a.nc"
    second = tmp_path / "b.nc"
    # The first file spans two months; the second continues March.
    ds.isel(time=slice(0, 35)).to_netcdf(first)
    ds.isel(time=slice(35, None)).to_netcdf(second)
    calls = []

    def tracked_resample(data, freq, how):
        calls.append((data.sizes["time"], freq, how))
        return resample_time(data, freq, how)

    assert reader.resample_time is resample_time
    monkeypatch.setattr(reader, "resample_time", tracked_resample)
    result = reader.read_colm_history([second, first], network, start="2004-02", end="2004-03", frequency="day")
    assert calls == [(29, "MS", "mean"), (31, "MS", "mean")]
    np.testing.assert_allclose(result.inundation_area, [[15.0, 0.0, 1.0], [16.0, 0.0, np.nan]], equal_nan=True)
    np.testing.assert_array_equal(result.history_valid_count, [[29, 29, 29], [31, 31, 30]])
    np.testing.assert_array_equal(result.history_valid_seconds, np.array([[29, 29, 29], [31, 31, 30]]) * 86400)
    assert "time_utils.resample_time" in result.attrs["history_resampling_method"]


def test_native_fraction_preserves_exact_binary64_roundoff():
    assert NATIVE_FRACTION_MAX == 1.0000000000000002
    raw = np.array([0.0, 0.5, 1.0, NATIVE_FRACTION_MAX, np.nan])
    result = checked_fraction_values(raw, "f_floodfrc", native=True)
    # Native values must remain unchanged until the area identity is checked.
    np.testing.assert_array_equal(result, raw)
    with pytest.raises(ValueError, match="fraction outside"):
        checked_fraction_values(raw, "isw")


@pytest.mark.parametrize(
    "invalid",
    [np.nextafter(NATIVE_FRACTION_MAX, np.inf), 1.000001, -np.finfo(np.float64).eps, np.inf, -np.inf],
)
def test_native_fraction_rejects_values_outside_exact_roundoff_bound(invalid):
    with pytest.raises(ValueError, match="fraction outside"):
        checked_fraction_values([invalid], "f_floodfrc", native=True)


def test_native_history_roundoff_preserves_area_and_reports_correction(tmp_path, network):
    times = pd.date_range("2001-07-01", periods=1, freq="MS")
    areas = np.array([[np.nextafter(network.topo_area_m2[0], np.inf), 0.0, np.nan]])
    ds = _history_ds(network, times, areas)
    assert ds.f_floodfrc.values[0, network.outlet_y[0], network.outlet_x[0]] == NATIVE_FRACTION_MAX
    ds.f_floodfrc.attrs["units"] = "-"
    path = tmp_path / "roundoff.nc"
    ds.to_netcdf(path)
    result = read_colm_history([path], network, start="2001-07", end="2001-07", frequency="month")
    np.testing.assert_array_equal(result.inundation_area.values, areas)
    np.testing.assert_array_equal(result.inundation_fraction.values, [[1.0, 0.0, np.nan]])
    np.testing.assert_array_equal(result.history_valid_count.values, [[1, 1, 0]])
    assert result.attrs["max_native_fraction_identity_error"] == 0.0
    assert result.attrs["native_fraction_upper_bound"] == NATIVE_FRACTION_MAX
    assert result.attrs["native_fraction_raw_above_one_count"] == 1
    assert result.attrs["max_native_fraction_raw_excess"] == np.finfo(np.float64).eps
    assert result.attrs["monthly_fraction_clipped_above_one_count"] == 1
    assert result.attrs["max_monthly_fraction_excess_before_clipping"] == np.finfo(np.float64).eps
    with xr.open_dataset(path) as source:
        assert source.f_floodfrc.values[0, network.outlet_y[0], network.outlet_x[0]] == NATIVE_FRACTION_MAX


def test_native_roundoff_does_not_bypass_area_identity(tmp_path, network):
    times = pd.date_range("2001-07-01", periods=1, freq="MS")
    ds = _history_ds(network, times, np.array([[25.0, 0.0, 1.0]]))
    ds.f_floodfrc.values[0, network.outlet_y[0], network.outlet_x[0]] = NATIVE_FRACTION_MAX
    path = tmp_path / "bad_identity.nc"
    ds.to_netcdf(path)
    with pytest.raises(ValueError, match="disagrees with f_floodfrc"):
        read_colm_history([path], network, start="2001-07", end="2001-07", frequency="month")


def test_reference_aggregation_does_not_inherit_native_roundoff(tmp_path, network):
    ds = _reference_ds(network)
    ds.isw.values[0, 0, 0] = NATIVE_FRACTION_MAX
    path = tmp_path / "bad_reference.nc"
    ds.to_netcdf(path)
    with pytest.raises(ValueError, match="fraction outside"):
        aggregate_reference(
            path,
            network,
            fraction_var="isw",
            start="2001-01",
            end="2001-01",
            experimental_reference_only=True,
        )


@pytest.mark.parametrize(
    "order",
    [("time", "lat_ucat", "lon_ucat"), ("lon_ucat", "time", "lat_ucat")],
)
def test_bounded_slab_extraction_preserves_paired_slots_order_and_cf_masks(tmp_path, network, order, monkeypatch):
    import openbench.data.unitcatchment.colm_reader as reader

    shape = (9, len(network.lat), len(network.lon))
    raw = np.arange(np.prod(shape), dtype=np.float64).reshape(shape) * 0.25
    raw[6, network.outlet_y[1], network.outlet_x[1]] = np.nan
    ds = xr.Dataset(
        {"flood": (("time", "lat_ucat", "lon_ucat"), raw, {"units": "m2"})},
        coords={
            "time": pd.date_range("2001-07-01", periods=9, freq="D"),
            "lat_ucat": network.lat,
            "lon_ucat": network.lon,
        },
    )
    path = tmp_path / "packed_history.nc"
    ds.transpose(*order).to_netcdf(
        path, encoding={"flood": {"dtype": "int16", "scale_factor": 0.25, "_FillValue": -32768}}
    )
    # Mixed contiguous runs, a gap and unsorted records must keep requested
    # time order; repeated latitude indices must not become a Cartesian product.
    take = np.array([5, 6, 7, 8, 0, 2, 3, 4, 1])
    expected = raw[take][:, network.outlet_y, network.outlet_x]
    calls = []
    original_isel = xr.DataArray.isel

    def track_isel(self, indexers=None, *args, **kwargs):
        if self.name == "flood":
            calls.append(dict(indexers or {}, **kwargs))
        return original_isel(self, indexers, *args, **kwargs)

    with xr.open_dataset(path, mask_and_scale=True) as source:
        # Make the byte cap smaller than the four-record cap, exercising both
        # the contiguous-run and memory-budget conditions.
        monkeypatch.setattr(reader, "_READ_BLOCK_BYTES", 2 * len(network.lat) * len(network.lon) * 8)
        monkeypatch.setattr(xr.DataArray, "isel", track_isel)
        extracted = reader._extract(source.flood, network, take)
    assert extracted.dims == ("time", "unitcatchment")
    np.testing.assert_array_equal(extracted.values, expected)
    np.testing.assert_array_equal(extracted.time.values, ds.time.values[take])
    np.testing.assert_array_equal(extracted.unitcatchment.values, network.ids)
    assert extracted.attrs["units"] == "m2"
    assert len(calls) >= 1
    for call in calls:
        assert set(call) == {"time"}
        assert isinstance(call["time"], slice)
        assert 0 < call["time"].stop - call["time"].start <= 2


@pytest.fixture
def experimental_match_inputs(tmp_path, network):
    from openbench.data.unitcatchment.service import prepare_experimental_area_match

    ref_path = tmp_path / "match_reference.nc"
    hist_path = tmp_path / "match_history.nc"
    ref = _reference_ds(network)
    ref["isw"].values[0, 0, :2] = 0.0
    ref["isw"].values[2] = np.nan
    ref.to_netcdf(ref_path)
    months = pd.date_range("2001-01-01", periods=3, freq="MS")
    _history_ds(network, months, np.array([[0.0, 15.0, 1.0], [np.nan, 10.0, 0.0], [0.0, 0.0, 0.0]])).to_netcdf(
        hist_path
    )
    kwargs = {
        "network_file": tmp_path / "network.nc",
        "history_files": [hist_path],
        "reference_file": ref_path,
        "fraction_var": "isw",
        "start": "2001-01",
        "end": "2001-03",
        "history_frequency": "month",
        "overlap_area_unit": "m2",
    }
    return kwargs, prepare_experimental_area_match(**kwargs)


def test_experimental_match_service_matches_existing_readers(experimental_match_inputs, network, monkeypatch):
    import openbench.core.evaluation_unitcatchment as evaluator
    from openbench.data.unitcatchment.service import prepare_experimental_area_match

    def forbidden(*args, **kwargs):
        pytest.fail("Experimental matching must not call evaluation or scoring")

    for name in ("evaluate_unitcatchment", "common_support_totals", "summarize_scores", "metrics", "scores"):
        monkeypatch.setattr(evaluator, name, forbidden)
    kwargs, _ = experimental_match_inputs
    products = prepare_experimental_area_match(**kwargs)
    sim = read_colm_history(
        kwargs["history_files"], network, start=kwargs["start"], end=kwargs["end"], frequency="month"
    )
    ref = aggregate_reference(
        kwargs["reference_file"],
        network,
        fraction_var="isw",
        start=kwargs["start"],
        end=kwargs["end"],
        experimental_reference_only=True,
    )
    xr.testing.assert_identical(products.simulation, sim)
    xr.testing.assert_identical(products.reference, ref)
    matched = products.matched
    np.testing.assert_array_equal(matched.paired_valid, [[1, 1, 1], [0, 0, 1], [0, 0, 0]])
    np.testing.assert_array_equal(matched.area_support_eligible, [1, 1, 0])
    np.testing.assert_array_equal(matched.paired_unit_count, [3, 1, 0])
    np.testing.assert_allclose(matched.paired_simulation_area_total, [16, 0, np.nan], equal_nan=True)
    np.testing.assert_allclose(matched.paired_reference_area_total, [17, 2, np.nan], equal_nan=True)
    np.testing.assert_array_equal(matched.simulation_area, sim.inundation_area)
    np.testing.assert_array_equal(matched.experimental_reference_area, ref.experimental_reference_area)
    assert "inundation_fraction" not in matched
    assert "inundation_area" not in matched
    assert matched.attrs["scoring_performed"] == 0
    assert matched.attrs["physical_support_user_confirmed"] == 0
    assert products.summary["paired_unit_month_count"] == 4
    assert products.summary["paired_unit_months_outside_strict_support"] == 2
    assert products.summary["scoring_performed"] is False


def test_experimental_match_reorders_ids_and_months(experimental_match_inputs, network):
    from openbench.data.unitcatchment.service import match_experimental_area

    _, p = experimental_match_inputs
    sim = p.simulation.isel(unitcatchment=[2, 0, 1], time=[2, 0, 1])
    ref = p.reference.isel(unitcatchment=[1, 2, 0], time=[1, 2, 0])
    actual = match_experimental_area(sim, ref, network, start="2001-01", end="2001-03")
    xr.testing.assert_identical(actual, p.matched)


@pytest.mark.parametrize(
    "problem,message",
    [
        ("network", "Network fingerprint"),
        ("missing_id", "ID set differs"),
        ("duplicate_id", "non-unique unitcatchment"),
        ("other_id", "ID set differs"),
        ("missing_month", "exact requested calendar-month"),
        ("wrong_month", "exact requested calendar-month"),
        ("duplicate_month", "non-unique time"),
        ("wrong_unit", "expected units m2"),
        ("wrong_mode", "experimental_reference_only"),
        ("strict_variable", "experimental_reference_only"),
        ("support", "Reference support diagnostic differs"),
        ("coordinate", "representative coordinate"),
        ("area_basis", "Reference support metadata differs"),
        ("negative", "invalid area"),
        ("infinite", "invalid area"),
    ],
)
def test_experimental_match_rejects_incompatible_products(experimental_match_inputs, network, problem, message):
    from openbench.data.unitcatchment.service import match_experimental_area

    _, p = experimental_match_inputs
    sim = p.simulation.copy(deep=True)
    ref = p.reference.copy(deep=True)
    if problem == "network":
        ref.attrs["network_sha256"] = "other network"
    elif problem == "missing_id":
        ref = ref.isel(unitcatchment=slice(0, 2))
    elif problem == "duplicate_id":
        ref = ref.assign_coords(unitcatchment=[1, 1, 3])
    elif problem == "other_id":
        ref = ref.assign_coords(unitcatchment=[1, 2, 4])
    elif problem == "missing_month":
        sim = sim.isel(time=slice(0, 2))
    elif problem == "wrong_month":
        ref = ref.assign_coords(time=pd.date_range("2001-02-01", periods=3, freq="MS"))
    elif problem == "duplicate_month":
        sim = sim.assign_coords(time=sim.time.values[[0, 0, 2]])
    elif problem == "wrong_unit":
        ref.experimental_reference_area.attrs["units"] = "km2"
    elif problem == "wrong_mode":
        ref.attrs["evaluation_mode"] = "evaluation"
    elif problem == "strict_variable":
        ref["inundation_area"] = ref.experimental_reference_area
    elif problem == "support":
        ref["area_support_eligible"].values[2] = 1
    elif problem == "coordinate":
        sim = sim.assign_coords(representative_lat=("unitcatchment", [0.0, 0.0, 0.0]))
    elif problem == "area_basis":
        ref.attrs["grid_area_basis"] = "cama_rgetarea"
    elif problem == "negative":
        ref.experimental_reference_area.values[0, 0] = -1.0
    elif problem == "infinite":
        sim.inundation_area.values[0, 0] = np.inf
    with pytest.raises(ValueError, match=message):
        match_experimental_area(sim, ref, network, start="2001-01", end="2001-03")


def test_experimental_match_cli_and_roundtrip(tmp_path, experimental_match_inputs):
    pytest.importorskip("netCDF4")
    import json

    from openbench.data.unitcatchment.cli import main

    kwargs, products = experimental_match_inputs
    output = tmp_path / "match_output"
    args = [
        "--network",
        str(kwargs["network_file"]),
        "--reference",
        str(kwargs["reference_file"]),
        "--reference-var",
        kwargs["fraction_var"],
        "--overlap-area-unit",
        "m2",
        "--history-glob",
        str(kwargs["history_files"][0]),
        "--history-frequency",
        "month",
        "--start",
        kwargs["start"],
        "--end",
        kwargs["end"],
        "--experimental-area-match",
        "--output-dir",
        str(output),
    ]
    with pytest.raises(SystemExit) as exc:
        main([*args, "--confirm-support"])
    assert exc.value.code == 2
    assert not output.exists()
    assert main(args) == 0
    assert {p.name for p in output.iterdir()} == {
        "summary.json",
        "network_support.nc",
        "grid_support.nc",
        "simulation_monthly.nc",
        "experimental_reference_monthly.nc",
        "matched_area.nc",
    }
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "complete"
    assert summary["scoring_performed"] is False
    with xr.open_dataset(output / "matched_area.nc", decode_timedelta=False) as ds:
        xr.testing.assert_identical(ds, products.matched)
    with pytest.raises(SystemExit):
        main(args)


def test_experimental_match_failed_write_cannot_mark_complete(tmp_path, experimental_match_inputs, monkeypatch):
    import json

    import openbench.data.unitcatchment.service as service

    _, products = experimental_match_inputs
    output = tmp_path / "failed_match"

    def fail_write(dataset, path, **kwargs):
        if path.name == "matched_area.nc":
            raise OSError("synthetic write failure")
        path.touch()

    monkeypatch.setattr(service, "write_netcdf_atomic", fail_write)
    with pytest.raises(OSError, match="synthetic write failure"):
        service.write_experimental_area_match(products, output)
    assert json.loads((output / "summary.json").read_text())["status"] == "started"
    assert not (output / "matched_area.nc").exists()


@pytest.fixture
def integrated_uc_config(tmp_path, experimental_match_inputs):
    import yaml

    kwargs, products = experimental_match_inputs
    raw = {
        "project": {
            "name": "native_runner",
            "output_dir": str(tmp_path / "results"),
            "years": [2001, 2001],
            "tim_res": "Month",
            "unified_mask": False,
            "generate_report": False,
        },
        "evaluation": {"variables": ["Inundation_Area"]},
        "reference": {"Inundation_Area": "ISW"},
        "simulation": {
            "CTL": {
                "model": "CoLM2024",
                "root_dir": str(tmp_path),
                "variables": {
                    "Inundation_Area": {
                        "data_type": "unitcatchment",
                        "unitcatchment": {
                            "mode": "experimental_area_match",
                            "network_file": str(kwargs["network_file"]),
                            "history_glob": str(kwargs["history_files"][0]),
                            "history_frequency": "month",
                            "overlap_area_unit": "m2",
                            "start": kwargs["start"],
                            "end": kwargs["end"],
                            "references": {
                                "ISW": {
                                    "reference_file": str(kwargs["reference_file"]),
                                    "fraction_var": "isw",
                                    "data_type": "grid",
                                    "tim_res": "Month",
                                    "denominator": "full_geographic_grid_cell",
                                    "allocation": "uniform_within_cell",
                                },
                            },
                        },
                    },
                },
            },
        },
        "metrics": [],
        "scores": [],
    }
    path = tmp_path / "integrated_uc.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path, raw, products


def test_integrated_uc_check_and_dry_run_are_metadata_only(integrated_uc_config, monkeypatch):
    from pathlib import Path

    from click.testing import CliRunner

    from openbench.cli.check import check
    from openbench.cli.run import run
    from openbench.runner import unitcatchment as uc_runner

    path, raw, _ = integrated_uc_config

    def forbidden(*args, **kwargs):
        pytest.fail("Metadata-only check must not prepare full experimental area products")

    monkeypatch.setattr(uc_runner, "prepare_experimental_area_match", forbidden)
    cli = CliRunner()
    result = cli.invoke(check, [str(path)])
    assert result.exit_code == 0, result.output
    assert "3 history windows, 3 months" in result.output
    result = cli.invoke(run, [str(path), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "metadata checks passed" in result.output
    assert not Path(raw["project"]["output_dir"]).exists()


def test_integrated_uc_run_uses_service_and_isolated_products(integrated_uc_config, monkeypatch):
    pytest.importorskip("netCDF4")
    import json
    from pathlib import Path

    from click.testing import CliRunner

    from openbench.cli.run import run
    from openbench.runner import local
    from openbench.runner import unitcatchment as uc_runner

    path, raw, expected = integrated_uc_config

    def forbidden(*args, **kwargs):
        pytest.fail("Native experimental task must not enter the legacy runner or unified mask")

    monkeypatch.setattr(local, "_run_evaluation_impl", forbidden)
    monkeypatch.setattr(local, "_apply_unified_mask", forbidden)
    cli = CliRunner()
    result = cli.invoke(run, [str(path)])
    assert result.exit_code == 0, result.output
    assert "experimental area matching complete (no scoring)" in result.output
    root = Path(raw["project"]["output_dir"]) / raw["project"]["name"]
    manifest = json.loads((root / uc_runner.MANIFEST_NAME).read_text())
    assert manifest["status"] == "complete"
    assert manifest["scoring_performed"] is False
    assert manifest["physical_support_user_confirmed"] is False
    assert len(manifest["tasks"]) == 1
    task = manifest["tasks"][0]
    assert task["status"] == "complete"
    assert len(task["task_signature"]) == 64
    assert task["signature_payload"]["network_sha256"] == expected.spatial.network.fingerprint
    assert task["signature_payload"]["inputs"]["reference"][0]["sample_sha256"]
    output = root / "data/unitcatchment/Inundation_Area/CTL/ISW"
    assert {entry.name for entry in output.iterdir()} == set(uc_runner.PRODUCTS)
    with xr.open_dataset(output / "matched_area.nc", decode_timedelta=False) as matched:
        xr.testing.assert_identical(matched, expected.matched)
    assert not (root / "metrics").exists()
    assert not (root / "scores").exists()
    assert not (root / "figures").exists()
    assert not (root / "run_manifest.json").exists()
    assert task["summary"]["cache_reused"] is False
    result = cli.invoke(run, [str(path)])
    assert result.exit_code != 0
    assert "new project directory" in result.output
    assert json.loads((root / uc_runner.MANIFEST_NAME).read_text()) == manifest


@pytest.mark.parametrize("flag", ["--resume", "--force", "--comparison-only", "--dump-config"])
def test_integrated_uc_refuses_legacy_run_modes(integrated_uc_config, flag):
    from pathlib import Path

    from click.testing import CliRunner

    from openbench.cli.run import run

    path, raw, _ = integrated_uc_config
    result = CliRunner().invoke(run, [str(path), flag])
    assert result.exit_code != 0
    assert "not support" in result.output
    assert not Path(raw["project"]["output_dir"]).exists()


@pytest.mark.parametrize(
    "problem", ["mixed_variable", "mixed_simulation", "dask", "grid_resolution", "missing_history"]
)
def test_integrated_uc_plan_fails_closed(integrated_uc_config, problem):
    from pathlib import Path

    from openbench.config.loader import ConfigError, _build_config
    from openbench.runner.unitcatchment import plan_unitcatchment_tasks

    _, raw, _ = integrated_uc_config
    if problem == "mixed_variable":
        raw["evaluation"]["variables"].append("GPP")
        raw["reference"]["GPP"] = "GPP_ref"
    elif problem == "mixed_simulation":
        raw["simulation"]["Grid"] = {"model": "CoLM2024", "root_dir": "."}
    elif problem == "dask":
        raw["project"]["dask"] = {"enabled": True}
    elif problem == "grid_resolution":
        raw["project"]["grid_res"] = 0.25
    elif problem == "missing_history":
        raw["simulation"]["CTL"]["variables"]["Inundation_Area"]["unitcatchment"]["history_glob"] = "/missing/*.nc"
    cfg = _build_config(raw, allow_unitcatchment_preview=True)
    with pytest.raises(ConfigError):
        plan_unitcatchment_tasks(cfg)
    assert not Path(raw["project"]["output_dir"]).exists()


def test_integrated_uc_multiple_pairs_are_separate(integrated_uc_config):
    from copy import deepcopy

    from openbench.config.loader import _build_config
    from openbench.runner.unitcatchment import plan_unitcatchment_tasks

    _, raw, _ = integrated_uc_config
    block = raw["simulation"]["CTL"]["variables"]["Inundation_Area"]["unitcatchment"]
    block["references"]["Second"] = deepcopy(block["references"]["ISW"])
    raw["reference"]["Inundation_Area"] = ["ISW", "Second"]
    raw["simulation"]["D"] = deepcopy(raw["simulation"]["CTL"])
    cfg = _build_config(raw, allow_unitcatchment_preview=True)
    _, _, tasks = plan_unitcatchment_tasks(cfg)
    assert len(tasks) == 4
    assert len({task["relative_output"] for task in tasks}) == 4
    assert {task["kind"] for task in tasks} == {"unitcatchment_experimental_area_match"}


def test_integrated_uc_signature_tracks_inputs_assumptions_and_network(integrated_uc_config):
    from copy import deepcopy
    from pathlib import Path

    from openbench.config.loader import load_config
    from openbench.runner.unitcatchment import _input_signatures, _signature, plan_unitcatchment_tasks

    path, _, p = integrated_uc_config
    cfg = load_config(path, allow_unitcatchment_preview=True)
    _, _, tasks = plan_unitcatchment_tasks(cfg)
    task = tasks[0]
    inputs = _input_signatures(task["parameters"])
    fingerprint = p.spatial.network.fingerprint
    code = {"source_fingerprint": "test-code"}
    digest, _ = _signature(task, inputs, fingerprint, code)
    assert _signature(task, inputs, fingerprint, code)[0] == digest
    modified = deepcopy(task)
    modified["parameters"]["area_rtol"] = 0.002
    assert _signature(modified, inputs, fingerprint, code)[0] != digest
    assert _signature(task, inputs, "different network", code)[0] != digest
    assert _signature(task, inputs, fingerprint, {"source_fingerprint": "new-code"})[0] != digest
    reference = Path(task["parameters"]["reference_file"])
    with reference.open("ab") as handle:
        handle.write(b"changed input")
    changed = _input_signatures(task["parameters"])
    assert _signature(task, changed, fingerprint, code)[0] != digest


def test_integrated_uc_failed_task_leaves_incomplete_manifest(integrated_uc_config, monkeypatch):
    import json
    from pathlib import Path

    from openbench.config.loader import load_config
    from openbench.runner import unitcatchment as uc_runner

    path, raw, _ = integrated_uc_config
    cfg = load_config(path, allow_unitcatchment_preview=True)

    def fail_write(*args, **kwargs):
        raise OSError("synthetic integrated writer failure")

    monkeypatch.setattr(uc_runner, "write_experimental_area_match", fail_write)
    with pytest.raises(OSError, match="synthetic integrated writer failure"):
        uc_runner.run_unitcatchment_project(cfg)
    root = Path(raw["project"]["output_dir"]) / raw["project"]["name"]
    manifest = json.loads((root / uc_runner.MANIFEST_NAME).read_text())
    assert manifest["status"] == "failed"
    assert manifest["tasks"][0]["status"] == "failed"
    assert not (root / "metrics").exists()
    assert not (root / "scores").exists()


def test_integrated_uc_detects_input_change_before_write(integrated_uc_config, monkeypatch):
    import json
    from pathlib import Path

    from openbench.config.loader import load_config
    from openbench.runner import unitcatchment as uc_runner

    path, raw, products = integrated_uc_config
    cfg = load_config(path, allow_unitcatchment_preview=True)

    def changed_input(**kwargs):
        with Path(kwargs["reference_file"]).open("ab") as handle:
            handle.write(b"changed while reading")
        return products

    monkeypatch.setattr(uc_runner, "prepare_experimental_area_match", changed_input)
    with pytest.raises(OSError, match="signatures changed"):
        uc_runner.run_unitcatchment_project(cfg)
    root = Path(raw["project"]["output_dir"]) / raw["project"]["name"]
    manifest = json.loads((root / uc_runner.MANIFEST_NAME).read_text())
    assert manifest["status"] == "failed"
    assert not (root / "data").exists()


def test_integrated_uc_legacy_project_collision(tmp_path):
    from openbench.config.loader import ConfigError
    from openbench.runner.unitcatchment import MANIFEST_NAME, reject_legacy_output_collision

    reject_legacy_output_collision(tmp_path)
    (tmp_path / MANIFEST_NAME).write_text('{"status": "failed"}')
    with pytest.raises(ConfigError, match="separate Grid/Station project"):
        reject_legacy_output_collision(tmp_path)
