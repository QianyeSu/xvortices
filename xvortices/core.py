from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Optional, Union, overload

import numpy as np
import xarray as xr

from . import _core

CenterValue = Union[float, int, Sequence[float], np.ndarray, xr.DataArray]
FieldInput = Union[xr.DataArray, xr.Dataset, Sequence[xr.DataArray]]
FieldOutput = Union[xr.DataArray, list[xr.DataArray]]


def _as_center_dataarray(value: CenterValue, name: str) -> xr.DataArray:
    if isinstance(value, xr.DataArray):
        return value.astype(np.float64)

    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return xr.DataArray(arr)

    return xr.DataArray(arr, dims=(name,), coords={name: np.arange(arr.size)})


def _drop_interp_coords(obj: xr.DataArray, lonname: str, latname: str) -> xr.DataArray:
    return obj.drop_vars([latname, lonname], errors="ignore")


def _regular_spacing(coord: xr.DataArray) -> Optional[tuple[float, float]]:
    values = np.asarray(coord.values, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        return None
    diffs = np.diff(values)
    step = diffs[0]
    if not np.isfinite(step) or step == 0 or not np.allclose(diffs, step, rtol=1e-10, atol=1e-12):
        return None
    return float(values[0]), float(step)


def _compute_center_map(
    other_dims: tuple[str, ...],
    other_shape: tuple[int, ...],
    center_dims: tuple[str, ...],
    center_shape: tuple[int, ...],
) -> np.ndarray:
    nouter = int(np.prod(other_shape, dtype=np.int64)) if other_shape else 1
    if not center_dims:
        return np.zeros(nouter, dtype=np.int32)

    ncenter = int(np.prod(center_shape, dtype=np.int64))
    center_idx = np.arange(ncenter, dtype=np.int32).reshape(center_shape)
    ordered_center_dims = tuple(dim for dim in other_dims if dim in center_dims)
    if ordered_center_dims != center_dims:
        perm = [center_dims.index(dim) for dim in ordered_center_dims]
        center_idx = np.transpose(center_idx, perm)

    center_set = set(center_dims)
    bcast_shape = tuple(
        other_shape[i] if dim in center_set else 1
        for i, dim in enumerate(other_dims)
    )
    return np.ascontiguousarray(
        np.broadcast_to(center_idx.reshape(bcast_shape), other_shape).reshape(-1),
        dtype=np.int32,
    )


def _prepare_spatial_array(
    da: xr.DataArray,
    lonname: str,
    latname: str,
    other_dims: tuple[str, ...],
) -> tuple[np.ndarray, tuple[int, ...]]:
    target_dims = (*other_dims, latname, lonname)
    if da.dims != target_dims:
        da = da.transpose(*target_dims)

    arr = np.asarray(da.values)
    if arr.dtype not in (np.float32, np.float64):
        arr = np.ascontiguousarray(arr, dtype=np.float64)

    n_other = len(other_dims)
    nlat = da.sizes[latname]
    nlon = da.sizes[lonname]
    other_shape = da.shape[:-2]
    nouter = int(np.prod(other_shape, dtype=np.int64)) if other_shape else 1
    identity_perm = tuple(range(n_other))

    itemsize = arr.dtype.itemsize
    inner_contig = (
        arr.strides[-1] == itemsize
        and (nlat <= 1 or arr.strides[-2] == nlon * itemsize)
    )
    if not inner_contig:
        arr = np.ascontiguousarray(arr)
        return arr.reshape((nouter, nlat, nlon)), identity_perm

    if n_other == 0:
        return arr[np.newaxis, :, :], identity_perm
    if n_other == 1:
        return arr, identity_perm

    mem_perm = tuple(sorted(range(n_other), key=lambda i: abs(arr.strides[i]), reverse=True))
    mem_view = arr if mem_perm == identity_perm else arr.transpose(*mem_perm, n_other, n_other + 1)
    try:
        flat_view = np.reshape(mem_view, (nouter, nlat, nlon), copy=False)
        return flat_view, mem_perm
    except TypeError:
        # NumPy < 2.0 does not accept the `copy` keyword on np.reshape
        flat_view = mem_view.reshape((nouter, nlat, nlon))
        return flat_view, mem_perm
    except ValueError:
        arr = np.ascontiguousarray(arr)
        return arr.reshape((nouter, nlat, nlon)), identity_perm


def _regular_interp_spec(
    da: xr.DataArray,
    lons: xr.DataArray,
    lats: xr.DataArray,
    lonname: str,
    latname: str,
) -> Optional[tuple[tuple[float, float], tuple[float, float], tuple[str, ...]]]:
    if lonname not in da.coords or latname not in da.coords:
        return None
    if da.coords[lonname].dims != (lonname,) or da.coords[latname].dims != (latname,):
        return None
    lon_spacing = _regular_spacing(da.coords[lonname])
    lat_spacing = _regular_spacing(da.coords[latname])
    if lon_spacing is None or lat_spacing is None:
        return None
    if lons.dims != lats.dims or len(lons.dims) < 2:
        return None
    if lons.dims[-2:] != ("radi", "azim"):
        return None

    center_dims = lons.dims[:-2]
    other_dims = tuple(dim for dim in da.dims if dim not in (latname, lonname))
    if not set(center_dims).issubset(other_dims):
        return None
    if any(da.sizes[dim] != lons.sizes[dim] for dim in center_dims):
        return None

    return lon_spacing, lat_spacing, other_dims


def _wrap_cylind_result(
    out: np.ndarray,
    da: xr.DataArray,
    lons: xr.DataArray,
    other_dims: tuple[str, ...],
    other_shape: tuple[int, ...],
    mem_perm: Optional[tuple[int, ...]] = None,
) -> xr.DataArray:
    out_dims = other_dims + ("radi", "azim")
    nradi = lons.sizes["radi"]
    nazim = lons.sizes["azim"]
    if mem_perm is not None and mem_perm != tuple(range(len(other_dims))):
        mem_shape = tuple(other_shape[i] for i in mem_perm) + (nradi, nazim)
        inv_perm = [0] * len(mem_perm)
        for pos, orig in enumerate(mem_perm):
            inv_perm[orig] = pos
        n_other = len(mem_perm)
        out_data = out.reshape(mem_shape).transpose(*inv_perm, n_other, n_other + 1)
    else:
        out_shape = other_shape + (nradi, nazim)
        out_data = out.reshape(out_shape)

    out_coords = {
        dim: da.coords[dim]
        for dim in other_dims
        if dim in da.coords
    }
    out_coords["radi"] = lons.coords["radi"]
    out_coords["azim"] = lons.coords["azim"]
    return xr.DataArray(
        out_data,
        dims=out_dims,
        coords=out_coords,
        name=da.name,
        attrs=da.attrs,
    )


def _interp_dataarrays(
    items: Sequence[xr.DataArray],
    lons: xr.DataArray,
    lats: xr.DataArray,
    lonname: str,
    latname: str,
) -> list[xr.DataArray]:
    if not items:
        return []

    results: list[Optional[xr.DataArray]] = [None] * len(items)
    groups: dict[
        tuple[
            tuple[float, float],
            tuple[float, float],
            int,
            int,
            tuple[str, ...],
            tuple[int, ...],
        ],
        list[tuple[int, xr.DataArray]],
    ] = defaultdict(list)

    for idx, da in enumerate(items):
        spec = _regular_interp_spec(da, lons, lats, lonname, latname)
        if spec is None:
            results[idx] = _drop_interp_coords(
                da.interp(coords={lonname: lons, latname: lats}),
                lonname,
                latname,
            )
            continue

        lon_spacing, lat_spacing, other_dims = spec
        other_shape = tuple(da.sizes[dim] for dim in other_dims)
        key = (
            lon_spacing,
            lat_spacing,
            da.sizes[latname],
            da.sizes[lonname],
            other_dims,
            other_shape,
        )
        groups[key].append((idx, da))

    if groups:
        center_dims = lons.dims[:-2]
        center_shape = tuple(lons.sizes[dim] for dim in center_dims)
        ncenter = int(np.prod(center_shape, dtype=np.int64)) if center_shape else 1
        ntarget = lons.sizes["radi"] * lons.sizes["azim"]
        target_lon = np.ascontiguousarray(lons.values.reshape(ncenter, ntarget), dtype=np.float64)
        target_lat = np.ascontiguousarray(lats.values.reshape(ncenter, ntarget), dtype=np.float64)

        for (lon_spacing, lat_spacing, nlat, nlon, other_dims, other_shape), group in groups.items():
            prepared = [_prepare_spatial_array(da, lonname, latname, other_dims) for _, da in group]
            perm0 = prepared[0][1]
            identity_perm = tuple(range(len(other_dims)))
            if all(perm == perm0 for _, perm in prepared):
                active_perm = perm0
                arrays = [arr for arr, _ in prepared]
            else:
                active_perm = identity_perm
                nouter = int(np.prod(other_shape, dtype=np.int64)) if other_shape else 1
                arrays = []
                for (_, da), (arr, perm) in zip(group, prepared):
                    if perm == identity_perm:
                        arrays.append(arr)
                    else:
                        target_dims = (*other_dims, latname, lonname)
                        da_t = da if da.dims == target_dims else da.transpose(*target_dims)
                        raw = np.asarray(da_t.values)
                        dtype = raw.dtype if raw.dtype in (np.float32, np.float64) else np.float64
                        arrays.append(np.ascontiguousarray(raw, dtype=dtype).reshape((nouter, nlat, nlon)))

            eff_other_dims = tuple(other_dims[i] for i in active_perm)
            eff_other_shape = tuple(other_shape[i] for i in active_perm)
            center_map = _compute_center_map(eff_other_dims, eff_other_shape, center_dims, center_shape)
            lon0, dlon = lon_spacing
            lat0, dlat = lat_spacing
            if len(arrays) == 1:
                outputs = [
                    _core.interp_regular(
                        arrays[0],
                        lon0,
                        dlon,
                        lat0,
                        dlat,
                        center_map,
                        target_lon,
                        target_lat,
                    )
                ]
            else:
                outputs = _core.interp_regular_batch(
                    arrays,
                    lon0,
                    dlon,
                    lat0,
                    dlat,
                    center_map,
                    target_lon,
                    target_lat,
                )

            for (orig_idx, da), out in zip(group, outputs):
                results[orig_idx] = _wrap_cylind_result(
                    out, da, lons, other_dims, other_shape, mem_perm=active_perm
                )

    return [res for res in results if res is not None]


def _interp_dataarray(
    da: xr.DataArray,
    lons: xr.DataArray,
    lats: xr.DataArray,
    lonname: str,
    latname: str,
) -> xr.DataArray:
    return _interp_dataarrays([da], lons, lats, lonname, latname)[0]


def _compute_cylind_coords(
    olon: CenterValue,
    olat: CenterValue,
    azim_values: np.ndarray,
    radi_values: np.ndarray,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    olon_da, olat_da = xr.broadcast(
        _as_center_dataarray(olon, "center"),
        _as_center_dataarray(olat, "center"),
    )
    center_dims = olon_da.dims
    center_shape = olon_da.shape
    center_coords = {
        dim: olon_da.coords[dim]
        for dim in center_dims
        if dim in olon_da.coords
    }

    azim_arr = np.ascontiguousarray(azim_values, dtype=np.float64)
    radi_arr = np.ascontiguousarray(radi_values, dtype=np.float64)

    lons, lats, etas = _core.cylind_coords(
        np.ascontiguousarray(olon_da.values.reshape(-1), dtype=np.float64),
        np.ascontiguousarray(olat_da.values.reshape(-1), dtype=np.float64),
        azim_arr,
        radi_arr,
    )

    nradi = radi_arr.size
    nazim = azim_arr.size
    if not center_shape:
        out_shape = (nradi, nazim)
        out_dims = ("radi", "azim")
        out_coords = {"radi": radi_arr, "azim": azim_arr}
    else:
        out_shape = center_shape + (nradi, nazim)
        out_dims = center_dims + ("radi", "azim")
        out_coords = dict(center_coords)
        out_coords["radi"] = radi_arr
        out_coords["azim"] = azim_arr

    lons = lons.reshape(out_shape)
    lats = lats.reshape(out_shape)
    etas = etas.reshape(out_shape)

    return (
        xr.DataArray(lons, dims=out_dims, coords=out_coords, name="lon"),
        xr.DataArray(lats, dims=out_dims, coords=out_coords, name="lat"),
        xr.DataArray(etas, dims=out_dims, coords=out_coords, name="eta"),
    )


@overload
def load_cylind(
    ds: xr.DataArray,
    olon: CenterValue,
    olat: CenterValue,
    azimNum: int = 36,
    radiNum: int = 11,
    radMax: float = 10,
    lonname: str = "lon",
    latname: str = "lat",
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]: ...


@overload
def load_cylind(
    ds: Union[xr.Dataset, Sequence[xr.DataArray]],
    olon: CenterValue,
    olat: CenterValue,
    azimNum: int = 36,
    radiNum: int = 11,
    radMax: float = 10,
    lonname: str = "lon",
    latname: str = "lat",
) -> tuple[list[xr.DataArray], xr.DataArray, xr.DataArray, xr.DataArray]: ...


def load_cylind(
    ds: FieldInput,
    olon: CenterValue,
    olat: CenterValue,
    azimNum: int = 36,
    radiNum: int = 11,
    radMax: float = 10,
    lonname: str = "lon",
    latname: str = "lat",
) -> tuple[FieldOutput, xr.DataArray, xr.DataArray, xr.DataArray]:
    """Load binary data

    Load scalar data from a lat/lon grid to a cylindrical grid translating
    with a vortex.

    Parameters
    ----------
    ds: xarray.DataArray or a xarray.Dataset or (list of) DataArray
        A given lat/lon grid variable or dataset to be interpolated
    olon: (list of) float, numpy.array, or xarray.DataArray
        Central longitude of the cylindrical coordinate, in degree
    olat: (list of) float, numpy.array, or xarray.DataArray
        Central latitude of the cylindrical coordinate, in degree
    azimNum: int
        Number of azimuthal grid points
    radiNum: int
        Number of radial grid points
    radMax: float
        Maximum radius in degree
    lonname: str
        Name of longitude in ds
    latname: str
        Name of latitude in ds

    Return
    ----------
    vs_interp: xarray.DataArray or list of xarray.DataArray
        Interpolated variables
    lons: xarray.DataArray
        Longitudes for cylindrical coordinates (degree)
    lats: xarray.DataArray
        latitudes for cylindrical coordinates (degree)
    etas_r: xarray.DataArray
        Local angle between radial direction and local north (radian)
    """
    azim_values = np.linspace(0, 360 - 360 / azimNum, azimNum, dtype=np.float64)
    radi_values = np.linspace(0, radMax, radiNum, dtype=np.float64)

    lons, lats, etas_r = _compute_cylind_coords(olon, olat, azim_values, radi_values)

    if isinstance(ds, (list, tuple)):
        vs_interp = _interp_dataarrays(ds, lons, lats, lonname, latname)
    elif isinstance(ds, xr.Dataset):
        vs_interp = _interp_dataarrays(
            [ds[v] for v in ds.data_vars], lons, lats, lonname, latname
        )
    else:
        vs_interp = _interp_dataarray(ds, lons, lats, lonname, latname)

    return vs_interp, lons, lats, etas_r


def _can_use_project_indexed(
    u: xr.DataArray,
    v: xr.DataArray,
    etas: xr.DataArray,
) -> bool:
    if u.dims != v.dims or u.shape != v.shape:
        return False
    if u.ndim < 2 or etas.ndim < 2:
        return False
    if u.dims[-2:] != ("radi", "azim") or etas.dims[-2:] != ("radi", "azim"):
        return False
    if u.shape[-2:] != etas.shape[-2:]:
        return False
    other_dims = u.dims[:-2]
    center_dims = etas.dims[:-2]
    if not set(center_dims).issubset(other_dims):
        return False
    return all(u.sizes[dim] == etas.sizes[dim] for dim in center_dims)


def project_to_cylind(
    u: xr.DataArray,
    v: xr.DataArray,
    etas: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Re-project a vector

    Re-project zonal/meridional (u/v) velocity components onto
    azimuthal/radial (uaz/vra) components.

    Parameters
    ----------
    u: xarray.DataArray
        Zonal velocity component
    v: xarray.DataArray
        Meridional velocity component
    etas: xarray.DataArray
        Local angle between radial direction and local north

    Return
    ----------
    uaz: xarray.DataArray
        Azimuthal component of velocity
    vra: xarray.DataArray
        radial component of velocity
    """
    if _can_use_project_indexed(u, v, etas):
        other_dims = u.dims[:-2]
        other_shape = u.shape[:-2]
        center_dims = etas.dims[:-2]
        center_shape = etas.shape[:-2]
        nouter = int(np.prod(other_shape, dtype=np.int64)) if other_shape else 1
        ncenter = int(np.prod(center_shape, dtype=np.int64)) if center_shape else 1
        npoints = u.shape[-2] * u.shape[-1]

        center_map = _compute_center_map(other_dims, other_shape, center_dims, center_shape)

        u_arr = np.asarray(u.values)
        v_arr = np.asarray(v.values)
        target_dtype = np.float32 if (u_arr.dtype == np.float32 and v_arr.dtype == np.float32) else np.float64
        u_2d = np.ascontiguousarray(u_arr, dtype=target_dtype).reshape(nouter, npoints)
        v_2d = np.ascontiguousarray(v_arr, dtype=target_dtype).reshape(nouter, npoints)
        etas_2d = np.ascontiguousarray(etas.values, dtype=np.float64).reshape(ncenter, npoints)

        uaz_2d, vra_2d = _core.project_indexed(u_2d, v_2d, etas_2d, center_map)
        uaz_da = xr.DataArray(
            uaz_2d.reshape(u.shape),
            dims=u.dims,
            coords=u.coords,
            name="ut",
            attrs=u.attrs,
        )
        vra_da = xr.DataArray(
            vra_2d.reshape(u.shape),
            dims=u.dims,
            coords=u.coords,
            name="vr",
            attrs=v.attrs,
        )
        return uaz_da, vra_da

    u_b, v_b, etas_b = xr.broadcast(u, v, etas)
    uaz, vra = _core.project(
        np.ascontiguousarray(u_b.values, dtype=np.float64),
        np.ascontiguousarray(v_b.values, dtype=np.float64),
        np.ascontiguousarray(etas_b.values, dtype=np.float64),
    )
    uaz_da = xr.DataArray(uaz, dims=u_b.dims, coords=u_b.coords, name="ut", attrs=u.attrs)
    vra_da = xr.DataArray(vra, dims=u_b.dims, coords=u_b.coords, name="vr", attrs=v.attrs)

    return uaz_da, vra_da


def _can_use_storm_relative_indexed(
    uc: xr.DataArray,
    vc: xr.DataArray,
    uaz: xr.DataArray,
    vra: xr.DataArray,
) -> bool:
    if uaz.dims != vra.dims or uaz.shape != vra.shape:
        return False
    if uaz.ndim < 2 or uaz.dims[-2:] != ("radi", "azim"):
        return False
    if uaz["azim"].ndim != 1:
        return False
    if uc.dims != vc.dims or uc.shape != vc.shape:
        return False
    other_dims = uaz.dims[:-2]
    center_dims = uc.dims
    if not set(center_dims).issubset(other_dims):
        return False
    return all(uaz.sizes[dim] == uc.sizes[dim] for dim in center_dims)


def storm_relative(
    uc: xr.DataArray,
    vc: xr.DataArray,
    uaz: xr.DataArray,
    vra: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Removing storm motion

    Calculate storm-relative velocity given the translating
    velocity of the center.

    Parameters
    ----------
    uc: xarray.DataArray
        Zonal velocity of the center.
    vc: xarray.DataArray
        Meridional velocity of the center.
    uaz: xarray.DataArray
        Azimuth velocity component
    vra: xarray.DataArray
        radial velocity component

    Return
    ----------
    uaz_rel: xarray.DataArray
        Azimuthal component of storm-relative velocity
    vra_rel: xarray.DataArray
        radial component of storm-relative velocity
    """
    if "azim" not in uaz.coords:
        raise ValueError("uaz must include an 'azim' coordinate")

    if _can_use_storm_relative_indexed(uc, vc, uaz, vra):
        other_dims = uaz.dims[:-2]
        other_shape = uaz.shape[:-2]
        center_dims = uc.dims
        center_shape = uc.shape
        nouter = int(np.prod(other_shape, dtype=np.int64)) if other_shape else 1
        nradi, nazim = uaz.shape[-2], uaz.shape[-1]

        center_map = _compute_center_map(other_dims, other_shape, center_dims, center_shape)

        uc_1d = np.ascontiguousarray(uc.values, dtype=np.float64).reshape(-1)
        vc_1d = np.ascontiguousarray(vc.values, dtype=np.float64).reshape(-1)
        azim_1d = np.ascontiguousarray(uaz["azim"].values, dtype=np.float64)

        uaz_arr = np.asarray(uaz.values)
        vra_arr = np.asarray(vra.values)
        target_dtype = (
            np.float32
            if (uaz_arr.dtype == np.float32 and vra_arr.dtype == np.float32)
            else np.float64
        )
        uaz_3d = np.ascontiguousarray(uaz_arr, dtype=target_dtype).reshape(nouter, nradi, nazim)
        vra_3d = np.ascontiguousarray(vra_arr, dtype=target_dtype).reshape(nouter, nradi, nazim)

        uaz_rel_3d, vra_rel_3d = _core.storm_relative_indexed(
            uc_1d,
            vc_1d,
            azim_1d,
            uaz_3d,
            vra_3d,
            center_map,
        )
        uaz_rel = xr.DataArray(
            uaz_rel_3d.reshape(uaz.shape),
            dims=uaz.dims,
            coords=uaz.coords,
            attrs=uaz.attrs,
        )
        vra_rel = xr.DataArray(
            vra_rel_3d.reshape(uaz.shape),
            dims=uaz.dims,
            coords=uaz.coords,
            attrs=vra.attrs,
        )
        return uaz_rel, vra_rel

    azim = xr.DataArray(uaz["azim"].values, dims=("azim",), coords={"azim": uaz["azim"].values})
    uaz_b, vra_b, uc_b, vc_b, azim_b = xr.broadcast(uaz, vra, uc, vc, azim)
    uaz_rel, vra_rel = _core.storm_relative(
        np.ascontiguousarray(uc_b.values, dtype=np.float64),
        np.ascontiguousarray(vc_b.values, dtype=np.float64),
        np.ascontiguousarray(azim_b.values, dtype=np.float64),
        np.ascontiguousarray(uaz_b.values, dtype=np.float64),
        np.ascontiguousarray(vra_b.values, dtype=np.float64),
    )
    uaz_rel_da = xr.DataArray(uaz_rel, dims=uaz_b.dims, coords=uaz_b.coords, attrs=uaz.attrs)
    vra_rel_da = xr.DataArray(vra_rel, dims=uaz_b.dims, coords=uaz_b.coords, attrs=vra.attrs)

    return uaz_rel_da, vra_rel_da
