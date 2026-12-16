"""Exact native-network coordinate alignment, independent of scoring."""

from __future__ import annotations

import xarray as xr

from .network import UnitCatchmentNetwork


def canonicalize_native_dataset(ds: xr.Dataset, network: UnitCatchmentNetwork) -> xr.Dataset:
    """Reject incompatible network/IDs and put data in canonical ID/time order.

    Time coverage is checked by the caller for its own analysis contract.
    No inner join, interpolation or label invention is performed.
    """
    if ds.attrs.get("network_sha256") != network.fingerprint:
        raise ValueError("Network fingerprint differs from the evaluated network")
    for dim in ("time", "unitcatchment"):
        if dim not in ds.coords or ds[dim].dims != (dim,) or not ds.get_index(dim).is_unique:
            raise ValueError(f"Missing or non-unique {dim} coordinate")
    if set(ds["unitcatchment"].values) != set(network.ids):
        raise ValueError("Unit-catchment ID set differs from the evaluated network")
    return ds.sel(unitcatchment=network.ids).sortby("time")
