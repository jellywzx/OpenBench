"""Read CoLM's unit-catchment topology and unnormalised overlap areas."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.sparse import csr_matrix

EARTH_RADIUS_M = 6371220.0
GRID_AREA_BASES = ("colm_sphere", "cama_rgetarea")


@dataclass(frozen=True)
class UnitCatchmentNetwork:
    """Canonical CoLM ordering; IDs are the one-based parameter row numbers.

    The overlap matrix contains square metres, not normalised weights.
    Columns follow C-order (latitude, longitude), with latitude north to south.
    Representative coordinates identify the output slot, not a polygon.
    """

    ids: np.ndarray
    outlet_x: np.ndarray
    outlet_y: np.ndarray
    downstream_id: np.ndarray
    topo_area_m2: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    overlap: csr_matrix
    fingerprint: str
    grid_area_basis: str = "colm_sphere"
    overlap_area_unit: str = "m2"
    declared_overlap_area_unit: str = ""
    overlap_unit_override_reason: str = ""
    column_area_rtol: float = 1e-3

    @property
    def mapped_area_m2(self) -> np.ndarray:
        return np.asarray(self.overlap.sum(axis=1)).ravel()

    def coordinates(self) -> dict:
        return {
            "unitcatchment": self.ids,
            "representative_lat": ("unitcatchment", self.lat[self.outlet_y]),
            "representative_lon": ("unitcatchment", self.lon[self.outlet_x]),
        }

    def grid_area_m2(self, *, basis: str | None = None) -> np.ndarray:
        """Full rectangular cell areas in canonical column order.

        cama_rgetarea reproduces the analytic approximation in CaMa's
        generate_inpmat.F90, not its single-precision pixel accumulation or
        the separately supplied high-resolution grdare land-area product.
        """
        basis = self.grid_area_basis if basis is None else basis
        nlat, nlon = len(self.lat), len(self.lon)
        sine = np.sin(np.deg2rad(np.linspace(90.0, -90.0, nlat + 1)))
        dlon = 2.0 * np.pi / nlon
        if basis == "colm_sphere":
            band = EARTH_RADIUS_M**2 * dlon * (sine[:-1] - sine[1:])
        elif basis == "cama_rgetarea":
            a, e2 = 6378136.0, 0.00669447
            f = sine * (1 + e2 * sine**2 / 2)
            band = a**2 * (1 - e2) * dlon * (f[:-1] - f[1:])
        else:
            raise ValueError(f"Unknown grid area basis: {basis!r}")
        return np.repeat(band, nlon)


def _integer(values, label: str) -> np.ndarray:
    values = np.asarray(values)
    if not np.all(np.isfinite(values)) or np.any(values != np.floor(values)):
        raise ValueError(f"{label}: expected finite integer indices")
    return values.astype(np.int64)


def _area_unit(unit: str) -> str:
    key = str(unit).lower().strip().replace(" ", "").replace("^", "").replace("**", "").replace("²", "2")
    if key not in {"m2", "km2"}:
        raise ValueError(f"Unsupported area unit {unit!r}; explicitly use m2 or km2")
    return key


def _area_values(var: xr.DataArray, configured_unit: str) -> np.ndarray:
    unit = _area_unit(configured_unit)
    declared = var.attrs.get("units")
    if declared and _area_unit(declared) != unit:
        raise ValueError(f"{var.name}: declared units {declared!r} conflict with {configured_unit!r}")
    scale = 1.0 if unit == "m2" else 1e6
    return np.asarray(var.values, dtype=np.float64) * scale


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_colm_network(
    parameter_file: str | Path,
    *,
    overlap_area_unit: str,
    area_rtol: float = 1e-3,
    grid_area_basis: str = "colm_sphere",
    overlap_unit_override_reason: str | None = None,
) -> UnitCatchmentNetwork:
    """Read native CoLM parameters without assuming overlap area equals topo_area.

    The CoLM Grid_RiverLakeNetwork implementation defines griducat by the
    global lon/lat dimension lengths, reads Fortran one-based indices, and
    numbers unit catchments by parameter row. The overlap-area unit must be
    supplied after checking the parameter product; it is never guessed.
    An explicit reason is required to interpret a legacy units="1" overlap
    variable as m2. It records an assumption, not verified provenance.
    Only the column-capacity diagnostic changes with grid_area_basis; neither
    the original weights nor the model denominator is rescaled.
    """
    if not np.isfinite(area_rtol) or not 0 <= area_rtol <= 0.01:
        raise ValueError("area_rtol must be between 0 and 0.01")
    if grid_area_basis not in GRID_AREA_BASES:
        raise ValueError(f"Unknown grid area basis: {grid_area_basis!r}")
    overlap_area_unit = _area_unit(overlap_area_unit)
    override_reason = (overlap_unit_override_reason or "").strip()
    path = Path(parameter_file)
    with xr.open_dataset(path, mask_and_scale=True) as ds:
        required = ("seq_x", "seq_y", "seq_next", "topo_area", "inpmat_x", "inpmat_y", "inpmat_area")
        absent = set(required) - set(ds.variables)
        if absent:
            raise ValueError(f"Missing CoLM parameters: {sorted(absent)}")
        # CoLM ncio_inquire_length looks up lon/lat *variables*, not named
        # dimensions. Real routing files can use lon(nx) and lat(ny).
        if any(axis not in ds.variables or ds[axis].ndim != 1 for axis in ("lon", "lat")):
            raise ValueError("CoLM parameters must define one-dimensional lon and lat variables")
        if ds["lon"].dims == ds["lat"].dims:
            raise ValueError("Expected distinct longitude and latitude dimensions")
        nx, ny = ds["lon"].size, ds["lat"].size
        if nx < 2 or ny < 2:
            raise ValueError("Expected a global CoLM routing grid")
        lat = 90.0 - (np.arange(ny) + 0.5) * 180.0 / ny
        lon = -180.0 + (np.arange(nx) + 0.5) * 360.0 / nx
        for axis, expected in (("lon", lon), ("lat", lat)):
            if not np.allclose(ds[axis].values, expected, rtol=0.0, atol=1e-6):
                raise ValueError(f"{axis}: parameter coordinates differ from CoLM's global grid/order")
        if ds["seq_x"].ndim != 1:
            raise ValueError("seq_x must have exactly one unit-catchment dimension")
        dim = ds["seq_x"].dims[0]
        n = ds.sizes[dim]
        if n == 0:
            raise ValueError("Empty unit-catchment network")
        ids = np.arange(1, n + 1, dtype=np.int64)
        for name in ("seq_y", "seq_next", "topo_area"):
            if ds[name].dims != (dim,):
                raise ValueError(f"{name}: must share seq_x's dimension")
        x = _integer(ds["seq_x"].values, "seq_x") - 1
        y = _integer(ds["seq_y"].values, "seq_y") - 1
        if np.any((x < 0) | (x >= nx) | (y < 0) | (y >= ny)):
            raise ValueError("Invalid unit-catchment output slots")
        if np.unique(y * nx + x).size != n:
            raise ValueError("Duplicate output slots cannot be read unambiguously from gridded unitcat history")
        downstream = _integer(ds["seq_next"].values, "seq_next")
        if np.any((downstream > n) | (downstream == ids)):
            raise ValueError("Invalid downstream index")
        downstream = np.maximum(downstream, 0)
        topo_area = _area_values(ds["topo_area"], "m2")
        if np.any(np.isinf(topo_area) | (topo_area < 0)):
            raise ValueError("Invalid topo_area; masked values and zero are ineligible")
        matrix = ds["inpmat_area"]
        if matrix.ndim != 2 or dim not in matrix.dims:
            raise ValueError("inpmat_area must have unit-catchment and overlap-entry dimensions")
        part = next(d for d in matrix.dims if d != dim)
        for name in ("inpmat_x", "inpmat_y"):
            if set(ds[name].dims) != {dim, part} or ds[name].ndim != 2:
                raise ValueError(f"{name}: incompatible overlap dimensions")
        declared_unit = str(matrix.attrs.get("units", "")).strip()
        if override_reason:
            if declared_unit != "1" or overlap_area_unit != "m2":
                raise ValueError("Overlap unit override is only supported for legacy units='1' interpreted as m2")
            # Preserve the raw numbers; no changes to the source metadata.
            area = np.asarray(matrix.transpose(dim, part).values, dtype=np.float64)
        else:
            area = _area_values(matrix.transpose(dim, part), overlap_area_unit)
        mx = np.asarray(ds["inpmat_x"].transpose(dim, part).values)
        my = np.asarray(ds["inpmat_y"].transpose(dim, part).values)
        active = np.isfinite(area) & (area > 0)
        valid_index = (
            np.isfinite(mx)
            & np.isfinite(my)
            & (mx >= 1)
            & (mx <= nx)
            & (my >= 1)
            & (my <= ny)
        )
        if np.any(active & ~valid_index):
            raise ValueError("Positive overlap area with invalid input-grid index")
        if np.any(valid_index & (~np.isfinite(area) | (area < 0))):
            raise ValueError("Invalid overlap area at a valid input-grid index")
        if np.any(np.isinf(area)):
            raise ValueError("Infinite overlap area")
        rows = np.nonzero(active)[0]
        cols = (_integer(my[active], "inpmat_y") - 1) * nx + _integer(mx[active], "inpmat_x") - 1
        overlap = csr_matrix((area[active], (rows, cols)), shape=(n, ny * nx))
        if overlap.nnz != rows.size:
            raise ValueError("Duplicate positive unit-catchment/input-grid overlap entries")

    network = UnitCatchmentNetwork(
        ids,
        x,
        y,
        downstream,
        topo_area,
        lat,
        lon,
        overlap,
        _file_hash(path),
        grid_area_basis=grid_area_basis,
        overlap_area_unit=overlap_area_unit,
        declared_overlap_area_unit=declared_unit,
        overlap_unit_override_reason=override_reason,
        column_area_rtol=area_rtol,
    )
    allocated = np.asarray(overlap.sum(axis=0)).ravel()
    full_area = network.grid_area_m2()
    if np.any(allocated > full_area * (1.0 + area_rtol)):
        raise ValueError(
            f"Overlap column exceeds {grid_area_basis} full grid-cell area beyond tolerance; "
            "check area basis, unit and duplicated coverage"
        )
    return network
