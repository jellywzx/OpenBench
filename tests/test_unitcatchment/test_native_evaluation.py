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
    seconds = (
        np.full(len(times), 86400.0)
        if frequency == "day"
        else pd.DatetimeIndex(times).days_in_month.to_numpy() * 86400.0
    )
    return xr.Dataset(
        {
            "f_floodarea": (("time", "lat_ucat", "lon_ucat"), data, {"units": "m^2"}),
            "f_floodfrc": (("time", "lat_ucat", "lon_ucat"), frac, {"units": "100%"}),
            "history_window_seconds": ("time", seconds),
        },
        coords={"time": times, "lat_ucat": network.lat, "lon_ucat": network.lon},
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
    network = read_colm_network(
        path, overlap_area_unit="m2", overlap_unit_override_reason="CaMa source supports m2"
    )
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
