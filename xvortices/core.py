from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Sequence
from typing import Any, Literal, overload

import numpy as np
import xarray as xr

from . import _core

CenterValue = float | int | Sequence[float] | np.ndarray | xr.DataArray
FieldInput = xr.DataArray | xr.Dataset | Sequence[xr.DataArray]
FieldOutput = xr.DataArray | list[xr.DataArray]


def _as_center_dataarray(value: CenterValue, name: Hashable) -> xr.DataArray:
    if isinstance(value, xr.DataArray):
        return value.astype(np.float64)

    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return xr.DataArray(arr)

    return xr.DataArray(arr, dims=(name,), coords={name: np.arange(arr.size)})


def _drop_interp_coords(obj: xr.DataArray, lonname: str, latname: str) -> xr.DataArray:
    return obj.drop_vars([latname, lonname], errors="ignore")


def _regular_spacing(coord: xr.DataArray) -> tuple[float, float] | None:
    values = np.asarray(coord.values, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        return None
    diffs = np.diff(values)
    step = diffs[0]
    if not np.isfinite(step) or step == 0 or not np.allclose(diffs, step, rtol=1e-10, atol=1e-12):
        return None
    return float(values[0]), float(step)


def _compute_center_map(
    other_dims: tuple[Hashable, ...],
    other_shape: tuple[int, ...],
    center_dims: tuple[Hashable, ...],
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


def _plane_float_dtype(arr: np.ndarray) -> np.dtype[Any]:
    return arr.dtype if arr.dtype in (np.float32, np.float64) else np.dtype(np.float64)


def _resolve_batch_planes(
    prepared: Sequence[tuple[np.ndarray, tuple[int, ...]]],
    fallback_das: Sequence[xr.DataArray],
    target_dims: tuple[Hashable, ...],
    nouter: int,
    nrows: int,
    ncols: int,
    *,
    flip_last: bool = False,
) -> tuple[list[np.ndarray], tuple[int, ...]]:
    perm0 = prepared[0][1]
    if all(perm == perm0 for _, perm in prepared):
        return [arr for arr, _ in prepared], perm0

    identity_perm = tuple(range(len(perm0)))
    arrays: list[np.ndarray] = []
    for da, (arr, perm) in zip(fallback_das, prepared):
        if perm == identity_perm:
            arrays.append(arr)
            continue
        da_t = da if da.dims == target_dims else da.transpose(*target_dims)
        raw = np.asarray(da_t.values)
        dtype = _plane_float_dtype(raw)
        if flip_last:
            raw = raw[..., ::-1]
        arrays.append(np.ascontiguousarray(raw, dtype=dtype).reshape((nouter, nrows, ncols)))

    return arrays, identity_perm


def _reshape_3d_planes(
    arr: np.ndarray,
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
    nrows: int,
    ncols: int,
) -> tuple[np.ndarray, tuple[int, ...]]:
    if arr.dtype not in (np.float32, np.float64):
        arr = np.ascontiguousarray(arr, dtype=np.float64)

    n_outer = len(outer_shape)
    nouter = int(np.prod(outer_shape, dtype=np.int64)) if outer_shape else 1
    identity_perm = tuple(range(n_outer))

    itemsize = arr.dtype.itemsize
    expected_stride = itemsize
    inner_contig = True
    for axis_idx in range(len(inner_shape) - 1, -1, -1):
        dim_size = inner_shape[axis_idx]
        if dim_size > 1:
            if arr.strides[n_outer + axis_idx] != expected_stride:
                inner_contig = False
                break
            expected_stride *= dim_size

    if not inner_contig:
        arr = np.ascontiguousarray(arr)
        return arr.reshape((nouter, nrows, ncols)), identity_perm

    if n_outer <= 1:
        mem_perm = identity_perm
        mem_view = arr
    else:
        mem_perm = tuple(sorted(range(n_outer), key=lambda i: abs(arr.strides[i]), reverse=True))
        if mem_perm == identity_perm:
            mem_view = arr
        else:
            n_inner = len(inner_shape)
            mem_view = arr.transpose(*mem_perm, *(n_outer + k for k in range(n_inner)))

    try:
        flat_view = np.reshape(mem_view, (nouter, nrows, ncols), copy=False)
        return flat_view, mem_perm
    except TypeError:
        # NumPy < 2.0 does not accept the `copy` keyword on np.reshape
        flat_view = mem_view.reshape((nouter, nrows, ncols))
        return flat_view, mem_perm
    except ValueError:
        arr = np.ascontiguousarray(arr)
        return arr.reshape((nouter, nrows, ncols)), identity_perm


def _unpermute_outer(
    out: np.ndarray,
    outer_shape: tuple[int, ...],
    tail_shape: tuple[int, ...],
    mem_perm: tuple[int, ...] | None = None,
) -> np.ndarray:
    if mem_perm is not None and mem_perm != tuple(range(len(outer_shape))):
        mem_shape = tuple(outer_shape[i] for i in mem_perm) + tail_shape
        inv_perm = [0] * len(mem_perm)
        for pos, orig in enumerate(mem_perm):
            inv_perm[orig] = pos
        n_outer = len(mem_perm)
        n_tail = len(tail_shape)
        return out.reshape(mem_shape).transpose(
            *inv_perm, *(n_outer + k for k in range(n_tail))
        )
    return out.reshape(outer_shape + tail_shape)


def _prepare_spatial_array(
    da: xr.DataArray,
    lonname: str,
    latname: str,
    other_dims: tuple[Hashable, ...],
) -> tuple[np.ndarray, tuple[int, ...]]:
    target_dims = (*other_dims, latname, lonname)
    if da.dims != target_dims:
        da = da.transpose(*target_dims)

    nlat = da.sizes[latname]
    nlon = da.sizes[lonname]
    return _reshape_3d_planes(
        np.asarray(da.values),
        da.shape[:-2],
        (nlat, nlon),
        nlat,
        nlon,
    )


def _regular_interp_spec(
    da: xr.DataArray,
    lons: xr.DataArray,
    lats: xr.DataArray,
    lonname: str,
    latname: str,
) -> tuple[tuple[float, float], tuple[float, float], tuple[Hashable, ...]] | None:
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
    other_dims: tuple[Hashable, ...],
    other_shape: tuple[int, ...],
    mem_perm: tuple[int, ...] | None = None,
) -> xr.DataArray:
    out_dims = other_dims + ("radi", "azim")
    nradi = lons.sizes["radi"]
    nazim = lons.sizes["azim"]
    out_coords: dict[Hashable, Any] = {
        dim: da.coords[dim]
        for dim in other_dims
        if dim in da.coords
    }
    out_coords["radi"] = lons.coords["radi"]
    out_coords["azim"] = lons.coords["azim"]
    out_data = _unpermute_outer(out, other_shape, (nradi, nazim), mem_perm=mem_perm)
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

    results: list[xr.DataArray | None] = [None] * len(items)
    groups: dict[
        tuple[
            tuple[float, float],
            tuple[float, float],
            int,
            int,
            tuple[Hashable, ...],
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
            nouter = int(np.prod(other_shape, dtype=np.int64)) if other_shape else 1
            arrays, active_perm = _resolve_batch_planes(
                prepared,
                [da for _, da in group],
                (*other_dims, latname, lonname),
                nouter,
                nlat,
                nlon,
            )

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
    out_shape: tuple[int, ...]
    out_dims: tuple[Hashable, ...]
    out_coords: dict[Hashable, Any]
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
    ds: xr.Dataset | Sequence[xr.DataArray],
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

    vs_interp: FieldOutput
    if isinstance(ds, xr.DataArray):
        vs_interp = _interp_dataarray(ds, lons, lats, lonname, latname)
    elif isinstance(ds, xr.Dataset):
        vs_interp = _interp_dataarrays(
            [ds[v] for v in ds.data_vars], lons, lats, lonname, latname
        )
    else:
        vs_interp = _interp_dataarrays(ds, lons, lats, lonname, latname)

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
    uaz_rel_arr, vra_rel_arr = _core.storm_relative(
        np.ascontiguousarray(uc_b.values, dtype=np.float64),
        np.ascontiguousarray(vc_b.values, dtype=np.float64),
        np.ascontiguousarray(azim_b.values, dtype=np.float64),
        np.ascontiguousarray(uaz_b.values, dtype=np.float64),
        np.ascontiguousarray(vra_b.values, dtype=np.float64),
    )
    uaz_rel_da = xr.DataArray(uaz_rel_arr, dims=uaz_b.dims, coords=uaz_b.coords, attrs=uaz.attrs)
    vra_rel_da = xr.DataArray(vra_rel_arr, dims=uaz_b.dims, coords=uaz_b.coords, attrs=vra.attrs)

    return uaz_rel_da, vra_rel_da


def _normalize_deg_mod360(arr: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        mod = np.mod(arr, 360.0)
    mod = np.where(mod == 360.0, 0.0, mod)
    return np.where(np.isfinite(arr), mod, np.nan)


def _resolve_rotate_centers(
    angle: CenterValue | None,
    convention: str,
    ref_u: CenterValue | None,
    ref_v: CenterValue | None,
    target_azim: float,
    mirror_sh: bool,
    olat: CenterValue | None,
    method: str,
) -> tuple[xr.DataArray, xr.DataArray, float]:
    if convention not in ("compass", "math", "cylind"):
        raise ValueError(
            f"convention must be 'compass', 'math', or 'cylind'; got {convention!r}"
        )
    if method not in ("linear", "nearest"):
        raise ValueError(f"method must be 'linear' or 'nearest'; got {method!r}")
    if isinstance(target_azim, bool):
        raise ValueError("target_azim must be a finite numeric scalar")
    target_azim_f = float(target_azim)
    if not np.isfinite(target_azim_f):
        raise ValueError("target_azim must be finite")

    has_angle = angle is not None
    has_u = ref_u is not None
    has_v = ref_v is not None
    if has_u != has_v:
        raise ValueError("Both 'ref_u' and 'ref_v' must be provided together")
    if has_angle == has_u:
        raise ValueError("Provide either 'angle' or both 'ref_u' and 'ref_v'")

    if mirror_sh and olat is None:
        raise ValueError("'olat' must be provided when mirror_sh=True")

    olat_da: xr.DataArray | None = None
    if olat is not None:
        olat_da = _as_center_dataarray(olat, "center")
        if "azim" in olat_da.dims:
            raise ValueError("'olat' must not have an 'azim' dimension")

    if has_angle:
        assert angle is not None
        angle_da = _as_center_dataarray(angle, "center")
        if "azim" in angle_da.dims:
            raise ValueError("'angle' must not have an 'azim' dimension")
        if convention == "cylind":
            raw_deg = angle_da.values
        elif convention == "compass":
            raw_deg = -angle_da.values
        else:
            raw_deg = angle_da.values - 90.0
        ref_cylind = angle_da.copy(data=_normalize_deg_mod360(raw_deg))
    else:
        assert ref_u is not None and ref_v is not None
        u_raw = _as_center_dataarray(ref_u, "center")
        v_raw = _as_center_dataarray(ref_v, "center")
        if "azim" in u_raw.dims or "azim" in v_raw.dims:
            raise ValueError("'ref_u' and 'ref_v' must not have an 'azim' dimension")
        u_da, v_da = xr.broadcast(u_raw, v_raw)
        u_vals = u_da.values
        v_vals = v_da.values
        valid = (
            np.isfinite(u_vals)
            & np.isfinite(v_vals)
            & ~((u_vals == 0.0) & (v_vals == 0.0))
        )
        with np.errstate(invalid="ignore"):
            deg = np.rad2deg(np.arctan2(-u_vals, v_vals))
        ref_vals = np.where(valid, _normalize_deg_mod360(deg), np.nan)
        ref_cylind = u_da.copy(data=ref_vals)

    if mirror_sh:
        assert olat_da is not None
        ref_cylind, olat_b = xr.broadcast(ref_cylind, olat_da)
        mirror_vals = olat_b.values < 0.0
        ref_vals = np.where(np.isfinite(olat_b.values), ref_cylind.values, np.nan)
        ref_cylind = ref_cylind.copy(data=ref_vals)
        mirror_da = xr.DataArray(
            mirror_vals, dims=ref_cylind.dims, coords=ref_cylind.coords
        )
    else:
        mirror_da = xr.DataArray(
            np.zeros(ref_cylind.shape, dtype=bool),
            dims=ref_cylind.dims,
            coords=ref_cylind.coords,
        )

    return ref_cylind, mirror_da, target_azim_f


def _validate_and_orient_azim(da: xr.DataArray) -> tuple[np.ndarray, bool]:
    if "azim" not in da.dims:
        raise ValueError("DataArray must contain an 'azim' dimension")
    if "azim" not in da.coords or da.coords["azim"].dims != ("azim",):
        raise ValueError("DataArray must include a 1D 'azim' coordinate")

    azim_raw = np.asarray(da.coords["azim"].values, dtype=np.float64)
    if azim_raw.size == 0:
        raise ValueError("'azim' coordinate must not be empty")
    if not np.all(np.isfinite(azim_raw)):
        raise ValueError("'azim' coordinate values must be finite")

    if azim_raw.size == 1:
        return np.ascontiguousarray(azim_raw, dtype=np.float64), False

    diffs = np.diff(azim_raw)
    if np.all(diffs > 0.0):
        is_descending = False
        azim_asc = np.ascontiguousarray(azim_raw, dtype=np.float64)
    elif np.all(diffs < 0.0):
        is_descending = True
        azim_asc = np.ascontiguousarray(azim_raw[::-1], dtype=np.float64)
    else:
        raise ValueError("'azim' coordinate must be strictly monotonic")

    if azim_asc[-1] - azim_asc[0] > 360.0 + 1e-9:
        raise ValueError("'azim' coordinate span must not exceed 360 degrees")

    return azim_asc, is_descending


def _prepare_azim_array(
    da_work: xr.DataArray,
    outer_shape: tuple[int, ...],
    row_shape: tuple[int, ...],
    is_descending: bool,
) -> tuple[np.ndarray, tuple[int, ...]]:
    nazim = da_work.sizes["azim"]
    nrows = int(np.prod(row_shape, dtype=np.int64)) if row_shape else 1
    nouter = int(np.prod(outer_shape, dtype=np.int64)) if outer_shape else 1
    raw = np.asarray(da_work.values)

    if is_descending:
        flipped = np.ascontiguousarray(raw[..., ::-1], dtype=_plane_float_dtype(raw))
        return flipped.reshape((nouter, nrows, nazim)), tuple(range(len(outer_shape)))

    return _reshape_3d_planes(raw, outer_shape, (*row_shape, nazim), nrows, nazim)


def _rotate_dataarrays(
    items: Sequence[xr.DataArray],
    ref_cylind: xr.DataArray,
    mirror_da: xr.DataArray,
    target_azim: float,
    method: str,
) -> list[xr.DataArray]:
    if not items:
        return []

    center_dims = ref_cylind.dims
    center_shape = ref_cylind.shape
    center_set = set(center_dims)

    results: list[xr.DataArray | None] = [None] * len(items)
    groups: dict[
        tuple[
            bytes,
            bool,
            tuple[Hashable, ...],
            tuple[int, ...],
            tuple[Hashable, ...],
            tuple[int, ...],
        ],
        list[
            tuple[
                int,
                xr.DataArray,
                xr.DataArray,
                xr.DataArray,
                tuple[Hashable, ...],
                tuple[Hashable, ...],
                tuple[Hashable, ...],
                np.ndarray,
            ]
        ],
    ] = defaultdict(list)

    for idx, da in enumerate(items):
        if not isinstance(da, xr.DataArray):
            raise TypeError(f"Expected xarray.DataArray, got {type(da).__name__}")

        azim_asc, is_descending = _validate_and_orient_azim(da)
        da_aligned, _ = xr.align(da, ref_cylind, join="exact")

        extra_center_dims = tuple(dim for dim in center_dims if dim not in da_aligned.dims)
        target_orig_dims = (*extra_center_dims, *da_aligned.dims)
        other_dims = tuple(dim for dim in target_orig_dims if dim != "azim")

        split = 0
        for pos, dim in enumerate(other_dims):
            if dim in center_set:
                split = pos + 1
        outer_dims = other_dims[:split]
        row_dims = other_dims[split:]

        if extra_center_dims:
            da_expanded = da_aligned.expand_dims(
                {dim: ref_cylind.sizes[dim] for dim in extra_center_dims}
            )
        else:
            da_expanded = da_aligned

        work_dims = (*outer_dims, *row_dims, "azim")
        da_work = (
            da_expanded if da_expanded.dims == work_dims else da_expanded.transpose(*work_dims)
        )
        outer_shape = tuple(da_work.sizes[dim] for dim in outer_dims)
        row_shape = tuple(da_work.sizes[dim] for dim in row_dims)

        key = (
            azim_asc.tobytes(),
            is_descending,
            outer_dims,
            outer_shape,
            row_dims,
            row_shape,
        )
        groups[key].append(
            (
                idx,
                da,
                da_aligned,
                da_work,
                extra_center_dims,
                target_orig_dims,
                work_dims,
                azim_asc,
            )
        )

    ref_1d = np.ascontiguousarray(ref_cylind.values.reshape(-1), dtype=np.float64)
    mirror_1d = np.ascontiguousarray(mirror_da.values.reshape(-1), dtype=bool)

    for (_, is_descending, outer_dims, outer_shape, row_dims, row_shape), group in groups.items():
        azim_asc = group[0][7]
        nazim = azim_asc.size
        nrows = int(np.prod(row_shape, dtype=np.int64)) if row_shape else 1
        nouter = int(np.prod(outer_shape, dtype=np.int64)) if outer_shape else 1

        prepared = [
            _prepare_azim_array(da_work, outer_shape, row_shape, is_descending)
            for _, _, _, da_work, _, _, _, _ in group
        ]
        arrays, active_perm = _resolve_batch_planes(
            prepared,
            [da_work for _, _, _, da_work, _, _, _, _ in group],
            (*outer_dims, *row_dims, "azim"),
            nouter,
            nrows,
            nazim,
            flip_last=is_descending,
        )

        eff_outer_dims = tuple(outer_dims[i] for i in active_perm)
        eff_outer_shape = tuple(outer_shape[i] for i in active_perm)
        center_map = _compute_center_map(
            eff_outer_dims, eff_outer_shape, center_dims, center_shape
        )

        if len(arrays) == 1:
            outputs = [
                _core.rotate_azim(
                    arrays[0],
                    azim_asc,
                    ref_1d,
                    mirror_1d,
                    target_azim,
                    method,
                    center_map,
                )
            ]
        else:
            outputs = _core.rotate_azim_batch(
                arrays,
                azim_asc,
                ref_1d,
                mirror_1d,
                target_azim,
                method,
                center_map,
            )

        for (
            orig_idx,
            da,
            da_aligned,
            _,
            extra_center_dims,
            target_orig_dims,
            work_dims,
            _,
        ), out in zip(group, outputs):
            if is_descending:
                out = out[:, :, ::-1]
            out_data = _unpermute_outer(
                out, outer_shape, (*row_shape, nazim), mem_perm=active_perm
            )
            out_coords = dict(da_aligned.coords)
            for dim in extra_center_dims:
                if dim in ref_cylind.coords:
                    out_coords[dim] = ref_cylind.coords[dim]

            res = xr.DataArray(
                out_data,
                dims=work_dims,
                coords=out_coords,
                name=da.name,
                attrs=da.attrs,
            )
            if work_dims != target_orig_dims:
                res = res.transpose(*target_orig_dims)
            results[orig_idx] = res

    return [res for res in results if res is not None]


@overload
def rotate_cylind(
    obj: xr.DataArray,
    angle: CenterValue | None = None,
    *,
    convention: Literal["compass", "math", "cylind"] = "compass",
    ref_u: CenterValue | None = None,
    ref_v: CenterValue | None = None,
    target_azim: float = 0.0,
    mirror_sh: bool = False,
    olat: CenterValue | None = None,
    method: Literal["linear", "nearest"] = "linear",
) -> xr.DataArray: ...


@overload
def rotate_cylind(
    obj: xr.Dataset,
    angle: CenterValue | None = None,
    *,
    convention: Literal["compass", "math", "cylind"] = "compass",
    ref_u: CenterValue | None = None,
    ref_v: CenterValue | None = None,
    target_azim: float = 0.0,
    mirror_sh: bool = False,
    olat: CenterValue | None = None,
    method: Literal["linear", "nearest"] = "linear",
) -> xr.Dataset: ...


@overload
def rotate_cylind(
    obj: Sequence[xr.DataArray],
    angle: CenterValue | None = None,
    *,
    convention: Literal["compass", "math", "cylind"] = "compass",
    ref_u: CenterValue | None = None,
    ref_v: CenterValue | None = None,
    target_azim: float = 0.0,
    mirror_sh: bool = False,
    olat: CenterValue | None = None,
    method: Literal["linear", "nearest"] = "linear",
) -> list[xr.DataArray]: ...


def rotate_cylind(
    obj: FieldInput,
    angle: CenterValue | None = None,
    *,
    convention: Literal["compass", "math", "cylind"] = "compass",
    ref_u: CenterValue | None = None,
    ref_v: CenterValue | None = None,
    target_azim: float = 0.0,
    mirror_sh: bool = False,
    olat: CenterValue | None = None,
    method: Literal["linear", "nearest"] = "linear",
) -> xr.DataArray | xr.Dataset | list[xr.DataArray]:
    """Rotate cylindrical fields to align a reference direction with ``target_azim``.

    Periodic azimuthal interpolation aligns each center's reference direction (such as
    storm heading or vertical wind shear) to ``target_azim`` (default ``0.0`` degrees),
    preserving the output ``azim`` coordinate values.

    Angle Conventions
    -----------------
    The reference direction may be specified either by a scalar/array ``angle`` under
    ``convention`` or by vector components ``(ref_u, ref_v)`` (mutually exclusive):

    - ``"compass"`` (default): degrees clockwise from North (0 = N, 90 = E, 180 = S,
      270 = W), matching IBTrACS ``STORM_DIR`` and :func:`track_motion` ``heading``.
    - ``"math"``: degrees counter-clockwise from East (0 = E, 90 = N, 180 = W, 270 = S).
    - ``"cylind"``: native ``xvortices`` cylindrical azimuth in degrees
      counter-clockwise from North (0 = N, 90 = W, 180 = S, 270 = E).
    - ``(ref_u, ref_v)``: zonal and meridional vector components; converted via
      ``mod(rad2deg(arctan2(-ref_u, ref_v)), 360)``, with non-finite or zero vectors
      ``(0, 0)`` masked to ``NaN``.

    Vector-Component Invariance
    ---------------------------
    Already-projected cylindrical velocity components ``(uaz, vra)`` produced by
    :func:`project_to_cylind` or :func:`storm_relative` have tangential and radial
    basis vectors that co-rotate with the cylindrical grid. Rotating ``(uaz, vra)``
    therefore requires only scalar azimuthal interpolation via :func:`rotate_cylind`
    applied *after* :func:`project_to_cylind` / :func:`storm_relative`.

    Southern Hemisphere Mirroring
    -----------------------------
    When ``mirror_sh=True``, centers with ``olat < 0`` are mirrored across
    ``target_azim`` so Southern Hemisphere left-of-motion (or left-of-shear) maps onto
    Northern Hemisphere right-of-motion (non-finite ``olat`` masks the output to ``NaN``).
    For signed cyclonic quantities such as tangential wind ``uaz`` or relative vorticity,
    callers compositing across hemispheres should negate Southern Hemisphere values if
    aligning cyclonic sense, while scalars and radial wind ``vra`` keep their sign.

    Parameters
    ----------
    obj : xarray.DataArray, xarray.Dataset, or Sequence[xarray.DataArray]
        Cylindrical field(s) containing an ``"azim"`` dimension and 1D ``"azim"``
        coordinate. For a ``Dataset``, all data variables with ``"azim"`` are rotated
        while non-``"azim"`` variables are preserved unchanged.
    angle : CenterValue or None, optional
        Reference angle in degrees interpreted according to ``convention``.
    convention : {"compass", "math", "cylind"}, default "compass"
        Convention used when interpreting ``angle``.
    ref_u, ref_v : CenterValue or None, optional
        Zonal and meridional components defining the reference direction.
    target_azim : float, default 0.0
        Output cylindrical azimuth (degrees) to align the reference direction with.
    mirror_sh : bool, default False
        If ``True``, mirror azimuth across ``target_azim`` where ``olat < 0``.
    olat : CenterValue or None, optional
        Center latitude(s) in degrees; required when ``mirror_sh=True``.
    method : {"linear", "nearest"}, default "linear"
        Periodic azimuthal interpolation method.

    Returns
    -------
    xarray.DataArray, xarray.Dataset, or list[xarray.DataArray]
        Rotated cylindrical field(s) matching the input container type.
    """
    ref_cylind, mirror_da, target_azim_f = _resolve_rotate_centers(
        angle=angle,
        convention=convention,
        ref_u=ref_u,
        ref_v=ref_v,
        target_azim=target_azim,
        mirror_sh=mirror_sh,
        olat=olat,
        method=method,
    )

    if isinstance(obj, xr.DataArray):
        return _rotate_dataarrays(
            [obj], ref_cylind, mirror_da, target_azim_f, method
        )[0]

    if isinstance(obj, xr.Dataset):
        azim_vars = [name for name, var in obj.data_vars.items() if "azim" in var.dims]
        if not azim_vars:
            raise ValueError("Dataset contains no variables with an 'azim' dimension")
        rotated = _rotate_dataarrays(
            [obj[name] for name in azim_vars],
            ref_cylind,
            mirror_da,
            target_azim_f,
            method,
        )
        return obj.assign(dict(zip(azim_vars, rotated)))

    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        return _rotate_dataarrays(obj, ref_cylind, mirror_da, target_azim_f, method)

    raise TypeError(
        f"Expected DataArray, Dataset, or sequence of DataArrays; got {type(obj).__name__}"
    )


def _time_values_to_seconds(time_values: Any) -> np.ndarray:
    t_arr = np.asarray(time_values)
    if t_arr.ndim != 1 or t_arr.size == 0:
        raise ValueError("'time' must be a non-empty 1D array or coordinate")

    if np.issubdtype(t_arr.dtype, np.datetime64) or np.issubdtype(
        t_arr.dtype, np.timedelta64
    ):
        if np.any(np.isnat(t_arr)):
            raise ValueError("'time' must not contain NaT values")
        t_sec = np.asarray((t_arr - t_arr[0]) / np.timedelta64(1, "s"), dtype=np.float64)
    elif t_arr.dtype == object:
        try:
            t0 = t_arr[0]
            t_sec = np.array(
                [(val - t0).total_seconds() for val in t_arr], dtype=np.float64
            )
        except (AttributeError, TypeError) as exc:
            raise ValueError(
                "'time' object array must contain datetime/cftime/timedelta values"
            ) from exc
    else:
        t_sec = np.asarray(t_arr, dtype=np.float64)

    if not np.all(np.isfinite(t_sec)):
        raise ValueError("'time' values must be finite")

    if t_sec.size >= 2:
        dt = np.diff(t_sec)
        if not (np.all(dt > 0.0) or np.all(dt < 0.0)):
            raise ValueError("'time' must be strictly monotonic with non-zero steps")

    return t_sec


def _resolve_track_time(
    olon: CenterValue,
    olat: CenterValue,
    time: xr.DataArray | np.ndarray | Sequence[Any] | None,
) -> tuple[xr.DataArray, xr.DataArray, np.ndarray, Hashable, dict[Hashable, Any]]:
    time_coord_da: xr.DataArray | None = None
    time_dim: Hashable
    if time is None:
        da_candidates = [x for x in (olon, olat) if isinstance(x, xr.DataArray)]
        if not da_candidates:
            raise ValueError(
                "'time' must be provided when 'olon' and 'olat' are not xarray.DataArray objects"
            )
        inferred_time: xr.DataArray | None = None
        for da in da_candidates:
            if "time" in da.coords:
                t_da = da.coords["time"]
                if t_da.ndim != 1:
                    raise ValueError("Inferred 'time' coordinate must be 1D")
                inferred_time = t_da
                break
        if inferred_time is None:
            for da in da_candidates:
                if da.ndim == 1 and da.dims[0] in da.coords:
                    inferred_time = da.coords[da.dims[0]]
                    break
        if inferred_time is None:
            raise ValueError(
                "Could not infer 1D 'time' coordinate from olon/olat; pass 'time' explicitly"
            )
        time_dim = inferred_time.dims[0]
        time_raw: Any = inferred_time.values
        time_coord_da = inferred_time
    elif isinstance(time, xr.DataArray):
        if time.ndim != 1:
            raise ValueError("'time' DataArray must be 1D")
        time_dim = time.dims[0]
        time_raw = time.values
        time_coord_da = time
    else:
        time_dim = "time"
        time_raw = time

    t_sec = _time_values_to_seconds(time_raw)

    olon_da = _as_center_dataarray(olon, time_dim)
    olat_da = _as_center_dataarray(olat, time_dim)
    olon_a, olat_a = xr.align(olon_da, olat_da, join="exact")
    olon_b, olat_b = xr.broadcast(olon_a, olat_a)

    if time is not None and not isinstance(time, xr.DataArray):
        if "time" in olon_b.dims:
            time_dim = "time"
        elif olon_b.ndim == 1:
            time_dim = olon_b.dims[0]
        else:
            raise ValueError(
                "Cannot infer time dimension for multi-dimensional olon/olat; "
                "name the dimension 'time' or pass 'time' as an xarray.DataArray"
            )
    elif time_dim not in olon_b.dims:
        raise ValueError(
            f"Time dimension {time_dim!r} not present in olon/olat dimensions {olon_b.dims}"
        )

    if olon_b.sizes[time_dim] != t_sec.size:
        raise ValueError(
            f"Length along {time_dim!r} ({olon_b.sizes[time_dim]}) does not match time length ({t_sec.size})"
        )

    if (
        isinstance(time, xr.DataArray)
        and time_dim in olon_b.coords
        and time_dim in time.coords
        and not olon_b.coords[time_dim].equals(time.coords[time_dim])
    ):
        raise ValueError(f"Coordinate mismatch along time dimension {time_dim!r}")

    out_coords = dict(olon_b.coords)
    has_real_time_coord = any(
        isinstance(x, xr.DataArray) and time_dim in x.coords for x in (olon, olat)
    )
    if not has_real_time_coord and time is not None:
        out_coords[time_dim] = (
            time_coord_da if time_coord_da is not None else np.asarray(time)
        )
    elif time_dim not in out_coords and time_coord_da is not None:
        out_coords[time_dim] = time_coord_da

    return olon_b, olat_b, t_sec, time_dim, out_coords


def track_motion(
    olon: CenterValue,
    olat: CenterValue,
    time: xr.DataArray | np.ndarray | Sequence[Any] | None = None,
    min_speed: float = 1.0,
    *,
    earth_radius: float = 6_371_000.0,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """Compute center translation velocity ``(uc, vc)`` and compass ``heading``.

    Computes centered finite-difference spherical velocities along each contiguous
    finite track segment, unwrapping longitude across the antimeridian without allowing
    isolated missing points to corrupt adjacent valid segments.

    Parameters
    ----------
    olon, olat : CenterValue
        Center longitude and latitude in degrees (1D or multi-dimensional tracks).
    time : xarray.DataArray, numpy.ndarray, Sequence, or None, optional
        1D monotonic time values (numeric seconds, ``datetime64``, ``timedelta64``, or
        ``cftime``/``datetime`` objects). When ``None``, inferred from ``olon``/``olat``.
    min_speed : float, default 1.0
        Minimum translation speed (m s-1) below which ``heading`` is masked to ``NaN``.
        Exact finite ``uc`` and ``vc`` values are always preserved.
    earth_radius : float, default 6_371_000.0
        Spherical Earth radius in meters.

    Returns
    -------
    uc, vc, heading : tuple[xarray.DataArray, xarray.DataArray, xarray.DataArray]
        Zonal speed (m s-1), meridional speed (m s-1), and compass heading in degrees
        clockwise from North ``[0, 360)``.
    """
    if isinstance(min_speed, bool) or not np.isfinite(min_speed) or min_speed < 0.0:
        raise ValueError("'min_speed' must be a finite non-negative number")
    if (
        isinstance(earth_radius, bool)
        or not np.isfinite(earth_radius)
        or earth_radius <= 0.0
    ):
        raise ValueError("'earth_radius' must be a finite positive number")
    min_speed_f = float(min_speed)
    earth_radius_f = float(earth_radius)

    olon_b, olat_b, t_sec, time_dim, out_coords = _resolve_track_time(olon, olat, time)

    orig_dims = olon_b.dims
    lead_dims = tuple(dim for dim in orig_dims if dim != time_dim)
    work_dims = (*lead_dims, time_dim)
    olon_w = olon_b if olon_b.dims == work_dims else olon_b.transpose(*work_dims)
    olat_w = olat_b if olat_b.dims == work_dims else olat_b.transpose(*work_dims)

    nt = t_sec.size
    lead_shape = tuple(olon_w.sizes[dim] for dim in lead_dims)
    n_tracks = int(np.prod(lead_shape, dtype=np.int64)) if lead_shape else 1
    lon_2d = np.asarray(olon_w.values, dtype=np.float64).reshape(n_tracks, nt)
    lat_2d = np.asarray(olat_w.values, dtype=np.float64).reshape(n_tracks, nt)

    uc_2d = np.full((n_tracks, nt), np.nan, dtype=np.float64)
    vc_2d = np.full((n_tracks, nt), np.nan, dtype=np.float64)

    for i in range(n_tracks):
        lon_1d = lon_2d[i]
        lat_1d = lat_2d[i]
        valid = np.isfinite(lon_1d) & np.isfinite(lat_1d)
        if not np.any(valid):
            continue

        padded = np.empty(nt + 2, dtype=bool)
        padded[0] = False
        padded[1:-1] = valid
        padded[-1] = False
        edges = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)

        dlon_dt = np.full(nt, np.nan, dtype=np.float64)
        dlat_dt = np.full(nt, np.nan, dtype=np.float64)
        for s, e in zip(starts, ends):
            if e - s < 2:
                continue
            lon_rad = np.unwrap(np.deg2rad(lon_1d[s:e]))
            lat_rad = np.deg2rad(lat_1d[s:e])
            dlon_dt[s:e] = np.gradient(lon_rad, t_sec[s:e], edge_order=1)
            dlat_dt[s:e] = np.gradient(lat_rad, t_sec[s:e], edge_order=1)

        cos_lat = np.cos(np.deg2rad(lat_1d))
        uc_2d[i] = earth_radius_f * cos_lat * dlon_dt
        vc_2d[i] = earth_radius_f * dlat_dt

    speed_2d = np.hypot(uc_2d, vc_2d)
    with np.errstate(invalid="ignore"):
        raw_heading = np.rad2deg(np.arctan2(uc_2d, vc_2d))
    heading_2d = np.where(
        np.isfinite(speed_2d) & (speed_2d >= min_speed_f) & (speed_2d > 0.0),
        _normalize_deg_mod360(raw_heading),
        np.nan,
    )

    work_shape = (*lead_shape, nt)
    uc_da = xr.DataArray(
        uc_2d.reshape(work_shape),
        dims=work_dims,
        coords=out_coords,
        name="uc",
        attrs={"units": "m s-1", "long_name": "zonal center motion"},
    )
    vc_da = xr.DataArray(
        vc_2d.reshape(work_shape),
        dims=work_dims,
        coords=out_coords,
        name="vc",
        attrs={"units": "m s-1", "long_name": "meridional center motion"},
    )
    heading_da = xr.DataArray(
        heading_2d.reshape(work_shape),
        dims=work_dims,
        coords=out_coords,
        name="heading",
        attrs={"units": "degree", "long_name": "compass heading clockwise from north"},
    )
    if work_dims != orig_dims:
        uc_da = uc_da.transpose(*orig_dims)
        vc_da = vc_da.transpose(*orig_dims)
        heading_da = heading_da.transpose(*orig_dims)

    return uc_da, vc_da, heading_da
