import subprocess
import sys
import time
import typing

import numpy as np
import pytest
import xarray as xr

from xvortices import (
    _core,
    load_cylind,
    project_to_cylind,
    rotate_cylind,
    storm_relative,
    track_motion,
)


def reference_cylind_coords(olon, olat, azim, radi):
    olon_r = np.deg2rad(olon)[:, None, None]
    olat_r = np.deg2rad(olat)[:, None, None]
    azim_r = np.deg2rad(azim)[None, None, :]
    radi_r = np.deg2rad(radi)[None, :, None]

    lats_r = np.arcsin(
        np.sin(olat_r) * np.cos(radi_r)
        + np.cos(olat_r) * np.sin(radi_r) * np.cos(azim_r)
    )
    dlam_r = np.arcsin(np.sin(radi_r) * np.sin(azim_r)) / np.cos(lats_r)
    lons_r = olon_r - dlam_r
    etas_r = np.arccos(
        np.sin(olat_r) * np.sin(dlam_r) * np.sin(azim_r)
        - np.cos(dlam_r) * np.cos(azim_r)
    )
    etas_r = np.where(azim[None, None, :] < 180, -etas_r + np.pi, etas_r + np.pi)
    return np.rad2deg(lons_r), np.rad2deg(lats_r), etas_r


def test_core_cylind_coords_matches_reference():
    olon = np.array([120.0, 121.5, 125.0])
    olat = np.array([18.0, 20.5, 24.0])
    azim = np.linspace(0, 355, 72)
    radi = np.linspace(0, 6, 31)

    actual = _core.cylind_coords(olon, olat, azim, radi)
    expected = reference_cylind_coords(olon, olat, azim, radi)

    for got, want in zip(actual, expected):
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_load_cylind_preserves_xarray_dims_and_values():
    lat = np.linspace(10, 30, 41)
    lon = np.linspace(100, 140, 81)
    data = xr.DataArray(
        np.add.outer(lat, lon),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        name="z",
    )

    out, lons, lats, etas = load_cylind(
        data, olon=120.0, olat=20.0, azimNum=16, radiNum=9, radMax=4
    )

    assert out.dims == ("radi", "azim")
    assert lons.dims == ("radi", "azim")
    assert lats.dims == ("radi", "azim")
    assert etas.dims == ("radi", "azim")
    np.testing.assert_allclose(out.values, lons.values + lats.values, atol=1e-10)


def test_load_cylind_matches_xarray_with_missing_values():
    lat = np.linspace(0, 4, 5)
    lon = np.linspace(100, 104, 5)
    values = np.add.outer(lat, lon)
    values[2, 2] = np.nan
    data = xr.DataArray(
        values,
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        name="z",
    )
    azim_num, radi_num, rad_max = 8, 3, 1
    azim_values = np.linspace(0, 360 - 360 / azim_num, azim_num)
    radi_values = np.linspace(0, rad_max, radi_num)
    azim = xr.DataArray(azim_values, dims="azim", coords={"azim": azim_values})
    radi = xr.DataArray(radi_values, dims="radi", coords={"radi": radi_values})

    olon = 102.0
    olat = 2.0
    olon_r = np.deg2rad(olon)
    olat_r = np.deg2rad(olat)
    azim_r = np.deg2rad(azim)
    radi_r = np.deg2rad(radi)
    lats_r = np.arcsin(
        np.sin(olat_r) * np.cos(radi_r)
        + np.cos(olat_r) * np.sin(radi_r) * np.cos(azim_r)
    )
    dlam_r = np.arcsin(np.sin(radi_r) * np.sin(azim_r)) / np.cos(lats_r)
    lons = np.rad2deg(olon_r - dlam_r)
    lats = np.rad2deg(lats_r)
    expected = data.interp(coords={"lon": lons, "lat": lats}).drop_vars(
        ["lat", "lon"], errors="ignore"
    )

    actual = load_cylind(
        data, olon=olon, olat=olat, azimNum=azim_num, radiNum=radi_num, radMax=rad_max
    )[0]

    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10, equal_nan=True)
    assert np.isnan(actual.sel(radi=0.0)).all()


def test_project_to_cylind_matches_reference():
    radi = np.linspace(0, 2, 5)
    azim = np.linspace(0, 315, 8)
    dims = ("radi", "azim")
    coords = {"radi": radi, "azim": azim}
    u = xr.DataArray(np.arange(40.0).reshape(5, 8), dims=dims, coords=coords)
    v = xr.DataArray((np.arange(40.0) + 1).reshape(5, 8), dims=dims, coords=coords)
    etas = xr.DataArray(np.linspace(0, np.pi, 40).reshape(5, 8), dims=dims, coords=coords)

    uaz, vra = project_to_cylind(u, v, etas)

    np.testing.assert_allclose(uaz, -u * np.cos(etas) - v * np.sin(etas))
    np.testing.assert_allclose(vra, -u * np.sin(etas) + v * np.cos(etas))
    assert uaz.name == "ut"
    assert vra.name == "vr"


def test_storm_relative_matches_reference_and_keeps_dim_order():
    radi = np.linspace(0, 2, 5)
    azim = np.linspace(0, 315, 8)
    dims = ("time", "radi", "azim")
    coords = {"time": [0, 1], "radi": radi, "azim": azim}
    uaz = xr.DataArray(np.ones((2, 5, 8)) * 10, dims=dims, coords=coords)
    vra = xr.DataArray(np.ones((2, 5, 8)) * 2, dims=dims, coords=coords)
    uc = xr.DataArray([3.0, 4.0], dims=("time",), coords={"time": [0, 1]})
    vc = xr.DataArray([1.0, 2.0], dims=("time",), coords={"time": [0, 1]})

    uaz_rel, vra_rel = storm_relative(uc, vc, uaz, vra)

    cd = np.arctan2(vc, uc)
    cs = np.hypot(uc, vc)
    ang = cd - np.deg2rad(uaz.azim) - np.pi / 2.0
    expected_uaz = uaz - np.sin(ang) * cs
    expected_vra = vra - np.cos(ang) * cs

    assert uaz_rel.dims == dims
    assert vra_rel.dims == dims
    np.testing.assert_allclose(uaz_rel, expected_uaz, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vra_rel, expected_vra, rtol=1e-12, atol=1e-12)


def test_regular_load_cylind_path_is_faster_than_xarray_reference():
    lat = np.linspace(0, 50, 241)
    lon = np.linspace(80, 160, 361)
    times = np.arange(24)
    lev = np.arange(8)
    rng = np.random.default_rng(0)
    da = xr.DataArray(
        rng.normal(size=(times.size, lev.size, lat.size, lon.size)),
        dims=("time", "lev", "lat", "lon"),
        coords={"time": times, "lev": lev, "lat": lat, "lon": lon},
    )
    olon = xr.DataArray(np.linspace(105, 140, times.size), dims=("time",), coords={"time": times})
    olat = xr.DataArray(np.linspace(10, 35, times.size), dims=("time",), coords={"time": times})
    azim_num, radi_num, rad_max = 72, 31, 6

    def xarray_reference():
        azim = xr.DataArray(
            np.linspace(0, 360 - 360 / azim_num, azim_num),
            dims="azim",
            coords={"azim": np.linspace(0, 360 - 360 / azim_num, azim_num)},
        )
        radi = xr.DataArray(
            np.linspace(0, rad_max, radi_num),
            dims="radi",
            coords={"radi": np.linspace(0, rad_max, radi_num)},
        )
        olon_r = np.deg2rad(olon)
        olat_r = np.deg2rad(olat)
        azim_r = np.deg2rad(azim)
        radi_r = np.deg2rad(radi)
        lats_r = np.arcsin(
            np.sin(olat_r) * np.cos(radi_r)
            + np.cos(olat_r) * np.sin(radi_r) * np.cos(azim_r)
        )
        dlam_r = np.arcsin(np.sin(radi_r) * np.sin(azim_r)) / np.cos(lats_r)
        lons = np.rad2deg(olon_r - dlam_r)
        lats = np.rad2deg(lats_r)
        return da.interp(coords={"lon": lons, "lat": lats}).drop_vars(
            ["lat", "lon"], errors="ignore"
        )

    def backend():
        return load_cylind(
            da, olon, olat, azimNum=azim_num, radiNum=radi_num, radMax=rad_max
        )[0]

    np.testing.assert_allclose(backend(), xarray_reference(), rtol=1e-10, atol=1e-10)

    xarray_reference()
    backend()
    ref_times = []
    back_times = []
    for _ in range(3):
        start = time.perf_counter()
        xarray_reference()
        ref_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        backend()
        back_times.append(time.perf_counter() - start)

    reference_time = float(np.median(ref_times))
    backend_time = float(np.median(back_times))
    assert reference_time / backend_time >= 2.0


def test_load_cylind_float32_and_non_contiguous_transposed_dims():
    lat = np.linspace(10.0, 30.0, 41)
    lon = np.linspace(100.0, 140.0, 81)
    lev = np.array([1000, 850, 700, 500])
    times = np.arange(6)
    rng = np.random.default_rng(7)

    raw = rng.normal(size=(lat.size, lon.size, lev.size, times.size)).astype(np.float32)
    da = xr.DataArray(
        raw,
        dims=("lat", "lon", "lev", "time"),
        coords={"lat": lat, "lon": lon, "lev": lev, "time": times},
        name="u",
        attrs={"units": "m s-1"},
    ).isel(lev=slice(None, None, 2))

    olon = xr.DataArray(np.linspace(112.0, 128.0, times.size), dims=("time",), coords={"time": times})
    olat = xr.DataArray(np.linspace(15.0, 25.0, times.size), dims=("time",), coords={"time": times})

    out, lons, lats, _ = load_cylind(
        da, olon=olon, olat=olat, azimNum=16, radiNum=7, radMax=3.0
    )
    expected = da.interp(coords={"lon": lons, "lat": lats}).drop_vars(
        ["lat", "lon"], errors="ignore"
    )

    assert out.dims == ("lev", "time", "radi", "azim")
    assert out.attrs == {"units": "m s-1"}
    np.testing.assert_allclose(out.values, expected.transpose(*out.dims).values, rtol=1e-5, atol=1e-5)

    # Outer-strided float32 view with contiguous inner (lat, lon) plane
    da_strided = da.transpose("time", "lev", "lat", "lon").isel(time=slice(None, None, 2))
    olon_sub = olon.isel(time=slice(None, None, 2))
    olat_sub = olat.isel(time=slice(None, None, 2))
    out_s, lons_s, lats_s, _ = load_cylind(
        da_strided, olon=olon_sub, olat=olat_sub, azimNum=16, radiNum=7, radMax=3.0
    )
    expected_s = da_strided.interp(coords={"lon": lons_s, "lat": lats_s}).drop_vars(
        ["lat", "lon"], errors="ignore"
    )
    assert out_s.dims == ("time", "lev", "radi", "azim")
    np.testing.assert_allclose(out_s.values, expected_s.transpose(*out_s.dims).values, rtol=1e-5, atol=1e-5)


def test_load_cylind_descending_latitude():
    lat = np.linspace(30.0, 10.0, 41)
    lon = np.linspace(100.0, 140.0, 81)
    times = np.arange(4)
    rng = np.random.default_rng(11)
    da = xr.DataArray(
        rng.normal(size=(times.size, lat.size, lon.size)),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": lat, "lon": lon},
        name="t",
    )
    olon = xr.DataArray(np.linspace(115.0, 125.0, times.size), dims=("time",), coords={"time": times})
    olat = xr.DataArray(np.linspace(16.0, 24.0, times.size), dims=("time",), coords={"time": times})

    out, lons, lats, _ = load_cylind(
        da, olon=olon, olat=olat, azimNum=18, radiNum=9, radMax=4.0
    )
    expected = da.interp(coords={"lon": lons, "lat": lats}).drop_vars(
        ["lat", "lon"], errors="ignore"
    )
    np.testing.assert_allclose(out.values, expected.values, rtol=1e-10, atol=1e-10)


def test_load_cylind_dataset_and_list_batching(monkeypatch):
    lat = np.linspace(10.0, 30.0, 41)
    lon = np.linspace(100.0, 140.0, 81)
    times = np.arange(4)
    lev = np.arange(3)
    rng = np.random.default_rng(21)

    u = xr.DataArray(
        rng.normal(size=(times.size, lev.size, lat.size, lon.size)),
        dims=("time", "lev", "lat", "lon"),
        coords={"time": times, "lev": lev, "lat": lat, "lon": lon},
        name="u",
        attrs={"units": "m/s"},
    )
    v = xr.DataArray(
        rng.normal(size=(times.size, lev.size, lat.size, lon.size)).astype(np.float32),
        dims=("time", "lev", "lat", "lon"),
        coords={"time": times, "lev": lev, "lat": lat, "lon": lon},
        name="v",
        attrs={"units": "m/s"},
    )
    w = xr.DataArray(
        rng.normal(size=(times.size, lev.size, lat.size, lon.size)),
        dims=("time", "lev", "lat", "lon"),
        coords={"time": times, "lev": lev, "lat": lat, "lon": lon},
        name="w",
    )
    slp = xr.DataArray(
        rng.normal(size=(times.size, lat.size, lon.size)),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": lat, "lon": lon},
        name="slp",
    )
    ds = xr.Dataset({"u": u, "v": v, "w": w, "slp": slp})

    olon = xr.DataArray(np.linspace(115.0, 125.0, times.size), dims=("time",), coords={"time": times})
    olat = xr.DataArray(np.linspace(16.0, 24.0, times.size), dims=("time",), coords={"time": times})

    batch_calls = []
    real_batch = _core.interp_regular_batch

    def spy_batch(*args, **kwargs):
        batch_calls.append(len(args[0]))
        return real_batch(*args, **kwargs)

    monkeypatch.setattr(_core, "interp_regular_batch", spy_batch)

    fields_ds, lons, lats, _ = load_cylind(
        ds, olon=olon, olat=olat, azimNum=12, radiNum=5, radMax=3.0
    )
    assert isinstance(fields_ds, list)
    assert [f.name for f in fields_ds] == ["u", "v", "w", "slp"]
    assert batch_calls == [3]

    for src, got in zip((u, v, w, slp), fields_ds):
        expected = src.interp(coords={"lon": lons, "lat": lats}).drop_vars(
            ["lat", "lon"], errors="ignore"
        )
        np.testing.assert_allclose(got.values, expected.values, rtol=1e-5, atol=1e-5)

    batch_calls.clear()
    fields_list, _, _, _ = load_cylind(
        [u, w], olon=olon, olat=olat, azimNum=12, radiNum=5, radMax=3.0
    )
    assert isinstance(fields_list, list)
    assert len(fields_list) == 2
    assert batch_calls == [2]
    np.testing.assert_allclose(fields_list[0].values, fields_ds[0].values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fields_list[1].values, fields_ds[2].values, rtol=1e-12, atol=1e-12)


def test_load_cylind_irregular_grid_fallback():
    lat = np.array([10.0, 11.0, 12.5, 15.0, 18.0, 22.0, 27.0])
    lon = np.linspace(110.0, 130.0, 21)
    data = xr.DataArray(
        np.add.outer(lat, lon),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        name="z",
    )
    out, lons, lats, _ = load_cylind(
        data, olon=120.0, olat=18.0, azimNum=8, radiNum=4, radMax=3.0
    )
    expected = data.interp(coords={"lon": lons, "lat": lats}).drop_vars(
        ["lat", "lon"], errors="ignore"
    )
    np.testing.assert_allclose(out.values, expected.values, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_load_cylind_boundary_clamping_out_of_bounds_and_nan_inputs():
    lat = np.linspace(10.0, 20.0, 11)
    lon = np.linspace(110.0, 120.0, 11)
    values = np.add.outer(lat, lon)
    data = xr.DataArray(
        values,
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        name="z",
    )

    # Center right on lower/upper grid boundaries should clamp cleanly without spurious NaNs
    for olon_val, olat_val in [(110.0, 10.0), (120.0, 20.0)]:
        out, _, _, _ = load_cylind(
            data, olon=olon_val, olat=olat_val, azimNum=8, radiNum=2, radMax=0.0
        )
        np.testing.assert_allclose(out.values, olon_val + olat_val, rtol=1e-12, atol=1e-12)

    # Out-of-bounds radial ring produces NaNs matching xarray.interp
    out_oob, lons_oob, lats_oob, _ = load_cylind(
        data, olon=115.0, olat=15.0, azimNum=8, radiNum=5, radMax=8.0
    )
    expected_oob = data.interp(coords={"lon": lons_oob, "lat": lats_oob}).drop_vars(
        ["lat", "lon"], errors="ignore"
    )
    np.testing.assert_allclose(
        out_oob.values, expected_oob.values, rtol=1e-10, atol=1e-10, equal_nan=True
    )
    assert np.isnan(out_oob.isel(radi=-1).values).any()

    # Interior NaN propagates to surrounding interpolated points
    nan_values = values.copy()
    nan_values[5, 5] = np.nan
    nan_da = xr.DataArray(nan_values, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    out_nan, lons_nan, lats_nan, _ = load_cylind(
        nan_da, olon=115.0, olat=15.0, azimNum=8, radiNum=3, radMax=1.5
    )
    expected_nan = nan_da.interp(coords={"lon": lons_nan, "lat": lats_nan}).drop_vars(
        ["lat", "lon"], errors="ignore"
    )
    np.testing.assert_allclose(
        out_nan.values, expected_nan.values, rtol=1e-10, atol=1e-10, equal_nan=True
    )
    assert np.isnan(out_nan.isel(radi=0).values).all()


def test_project_to_cylind_4d_fast_path_and_exotic_dim_fallback():
    times = np.arange(3)
    lev = np.array([850, 500])
    radi = np.linspace(0.0, 2.0, 5)
    azim = np.linspace(0.0, 315.0, 8)
    rng = np.random.default_rng(33)

    u = xr.DataArray(
        rng.normal(size=(times.size, lev.size, radi.size, azim.size)),
        dims=("time", "lev", "radi", "azim"),
        coords={"time": times, "lev": lev, "radi": radi, "azim": azim},
        attrs={"units": "m s-1"},
    )
    v = xr.DataArray(
        rng.normal(size=(times.size, lev.size, radi.size, azim.size)),
        dims=("time", "lev", "radi", "azim"),
        coords={"time": times, "lev": lev, "radi": radi, "azim": azim},
        attrs={"units": "m s-1"},
    )
    etas = xr.DataArray(
        rng.uniform(0.0, 2 * np.pi, size=(times.size, radi.size, azim.size)),
        dims=("time", "radi", "azim"),
        coords={"time": times, "radi": radi, "azim": azim},
    )

    uaz, vra = project_to_cylind(u, v, etas)
    assert uaz.dims == u.dims
    assert vra.dims == v.dims
    assert uaz.name == "ut"
    assert vra.name == "vr"
    assert uaz.attrs == {"units": "m s-1"}
    np.testing.assert_allclose(uaz, -u * np.cos(etas) - v * np.sin(etas))
    np.testing.assert_allclose(vra, -u * np.sin(etas) + v * np.cos(etas))

    # Float32 fast path + transposed center dim order in etas
    etas_2c = xr.DataArray(
        rng.uniform(0.0, 2 * np.pi, size=(lev.size, times.size, radi.size, azim.size)),
        dims=("lev", "time", "radi", "azim"),
        coords={"lev": lev, "time": times, "radi": radi, "azim": azim},
    )
    u32 = u.astype(np.float32)
    v32 = v.astype(np.float32)
    uaz32, vra32 = project_to_cylind(u32, v32, etas_2c)
    np.testing.assert_allclose(uaz32, -u32 * np.cos(etas_2c) - v32 * np.sin(etas_2c), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(vra32, -u32 * np.sin(etas_2c) + v32 * np.cos(etas_2c), rtol=1e-5, atol=1e-5)

    # Scalar-center 2D etas
    etas_2d = etas.isel(time=0, drop=True)
    uaz_2d, vra_2d = project_to_cylind(u, v, etas_2d)
    np.testing.assert_allclose(uaz_2d, -u * np.cos(etas_2d) - v * np.sin(etas_2d))
    np.testing.assert_allclose(vra_2d, -u * np.sin(etas_2d) + v * np.cos(etas_2d))

    # Exotic dim order fallback: ("radi", "azim", "time")
    u_exotic = u.isel(lev=0, drop=True).transpose("radi", "azim", "time")
    v_exotic = v.isel(lev=0, drop=True).transpose("radi", "azim", "time")
    etas_exotic = etas.transpose("radi", "azim", "time")
    uaz_ex, vra_ex = project_to_cylind(u_exotic, v_exotic, etas_exotic)
    assert uaz_ex.dims == ("radi", "azim", "time")
    np.testing.assert_allclose(
        uaz_ex, -u_exotic * np.cos(etas_exotic) - v_exotic * np.sin(etas_exotic)
    )
    np.testing.assert_allclose(
        vra_ex, -u_exotic * np.sin(etas_exotic) + v_exotic * np.cos(etas_exotic)
    )


def test_storm_relative_4d_fast_path_zero_motion_and_exotic_dim_fallback():
    times = np.arange(3)
    lev = np.array([850, 500])
    radi = np.linspace(0.0, 2.0, 5)
    azim = np.linspace(0.0, 315.0, 8)
    rng = np.random.default_rng(44)

    uaz = xr.DataArray(
        rng.normal(size=(times.size, lev.size, radi.size, azim.size)),
        dims=("time", "lev", "radi", "azim"),
        coords={"time": times, "lev": lev, "radi": radi, "azim": azim},
        attrs={"units": "m s-1"},
    )
    vra = xr.DataArray(
        rng.normal(size=(times.size, lev.size, radi.size, azim.size)),
        dims=("time", "lev", "radi", "azim"),
        coords={"time": times, "lev": lev, "radi": radi, "azim": azim},
        attrs={"units": "m s-1"},
    )
    uc = xr.DataArray([2.5, -1.5, 4.0], dims=("time",), coords={"time": times})
    vc = xr.DataArray([-1.0, 3.0, 2.0], dims=("time",), coords={"time": times})

    cd = np.arctan2(vc, uc)
    cs = np.hypot(uc, vc)
    ang = cd - np.deg2rad(uaz.azim) - np.pi / 2.0
    expected_uaz = uaz - np.sin(ang) * cs
    expected_vra = vra - np.cos(ang) * cs

    uaz_rel, vra_rel = storm_relative(uc, vc, uaz, vra)
    assert uaz_rel.dims == uaz.dims
    assert vra_rel.dims == vra.dims
    assert uaz_rel.attrs == {"units": "m s-1"}
    np.testing.assert_allclose(uaz_rel, expected_uaz)
    np.testing.assert_allclose(vra_rel, expected_vra)

    # Float32 fast path
    uaz32_rel, vra32_rel = storm_relative(uc, vc, uaz.astype(np.float32), vra.astype(np.float32))
    np.testing.assert_allclose(uaz32_rel, expected_uaz, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(vra32_rel, expected_vra, rtol=1e-5, atol=1e-5)

    # Zero translation (0, 0)
    zero = xr.DataArray(0.0)
    uaz_zero, vra_zero = storm_relative(zero, zero, uaz, vra)
    np.testing.assert_allclose(uaz_zero, uaz)
    np.testing.assert_allclose(vra_zero, vra)

    # Exotic dim order fallback: ("radi", "azim", "time")
    uaz_ex = uaz.isel(lev=0, drop=True).transpose("radi", "azim", "time")
    vra_ex = vra.isel(lev=0, drop=True).transpose("radi", "azim", "time")
    uaz_ex_rel, vra_ex_rel = storm_relative(uc, vc, uaz_ex, vra_ex)
    assert uaz_ex_rel.dims == ("radi", "azim", "time")
    np.testing.assert_allclose(uaz_ex_rel, expected_uaz.isel(lev=0, drop=True).transpose("radi", "azim", "time"))
    np.testing.assert_allclose(vra_ex_rel, expected_vra.isel(lev=0, drop=True).transpose("radi", "azim", "time"))

    with pytest.raises(ValueError, match="azim"):
        storm_relative(uc, vc, uaz.drop_vars("azim"), vra.drop_vars("azim"))


def test_lazy_cartopy_matplotlib_import():
    code = (
        "import sys, xvortices; "
        "assert 'cartopy' not in sys.modules; "
        "assert 'matplotlib' not in sys.modules"
    )
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_pep604_type_hints():
    for fn in (load_cylind, project_to_cylind, storm_relative, rotate_cylind, track_motion):
        hints = typing.get_type_hints(fn)
        assert hints
        for ann in getattr(fn, "__annotations__", {}).values():
            if isinstance(ann, str):
                assert "Optional[" not in ann and "Union[" not in ann


def _reference_rotate_row(azim, values, ref_cylind, mirror, target_azim, method):
    azim = np.asarray(azim, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    out = np.full(azim.size, np.nan, dtype=np.float64)
    if not np.isfinite(ref_cylind):
        return out

    span = azim[-1] - azim[0]
    n_unique = azim.size - 1 if (azim.size >= 2 and abs(span - 360.0) <= 1e-9) else azim.size
    if n_unique == 1:
        out[:] = values[0]
        return out

    knots = azim[:n_unique]
    a0 = knots[0]
    for j, a_out in enumerate(azim):
        phi_src = (ref_cylind + target_azim - a_out) if mirror else (a_out + ref_cylind - target_azim)
        u = (phi_src - a0) % 360.0
        if u >= 360.0:
            u = 0.0
        q = a0 + u
        pos = int(np.searchsorted(knots, q, side="right"))
        if pos == 0:
            i0, i1, x0, x1 = 0, 1, knots[0], knots[1]
        elif pos == n_unique:
            i0, i1, x0, x1 = n_unique - 1, 0, knots[n_unique - 1], a0 + 360.0
        else:
            i0, i1, x0, x1 = pos - 1, pos, knots[pos - 1], knots[pos]
        frac = (q - x0) / (x1 - x0)
        if frac <= 1e-12:
            out[j] = values[i0]
        elif 1.0 - frac <= 1e-12:
            out[j] = values[i1]
        elif method == "nearest":
            out[j] = values[i0] if frac <= 0.5 else values[i1]
        else:
            out[j] = (1.0 - frac) * values[i0] + frac * values[i1]
    return out


def test_rotate_cylind_conventions_vectors_and_wraparound():
    azim = np.arange(0.0, 360.0, 10.0)
    radi = np.array([1.0, 2.0])
    # Peak at cylindrical 90 deg (West)
    vals = np.cos(np.deg2rad(azim - 90.0))[None, :] * np.array([[1.0], [2.0]])
    da = xr.DataArray(
        vals,
        dims=("radi", "azim"),
        coords={"radi": radi, "azim": azim},
        name="field",
        attrs={"units": "K"},
    )

    # Cylind 90 == Compass 270 == Math 180 == vector (-1, 0)
    rot_cyl = rotate_cylind(da, 90.0, convention="cylind")
    rot_cmp = rotate_cylind(da, 270.0, convention="compass")
    rot_mth = rotate_cylind(da, 180.0, convention="math")
    rot_vec = rotate_cylind(da, ref_u=-1.0, ref_v=0.0)

    for rot in (rot_cyl, rot_cmp, rot_mth, rot_vec):
        assert rot.dims == ("radi", "azim")
        assert rot.name == "field"
        assert rot.attrs == {"units": "K"}
        np.testing.assert_allclose(rot.coords["azim"].values, azim)
        # Peak should now be aligned to target_azim=0.0
        assert int(np.argmax(rot.isel(radi=0).values)) == 0
        np.testing.assert_allclose(
            rot.values,
            np.cos(np.deg2rad(azim))[None, :] * np.array([[1.0], [2.0]]),
            atol=1e-12,
        )

    # Wraparound angles: -45 deg and 450 deg (== 90 deg)
    rot_neg = rotate_cylind(da, -45.0, convention="compass")
    rot_pos = rotate_cylind(da, 315.0, convention="compass")
    np.testing.assert_allclose(rot_neg.values, rot_pos.values, atol=1e-12)

    rot_450 = rotate_cylind(da, 450.0, convention="cylind")
    np.testing.assert_allclose(rot_450.values, rot_cyl.values, atol=1e-12)

    # Zero vector and non-finite vector -> all NaN
    rot_zero = rotate_cylind(da, ref_u=0.0, ref_v=0.0)
    assert np.isnan(rot_zero.values).all()
    rot_nan_vec = rotate_cylind(da, ref_u=np.nan, ref_v=1.0)
    assert np.isnan(rot_nan_vec.values).all()


def test_rotate_cylind_target_azim_and_periodic_oracle():
    azim = np.linspace(0.0, 345.0, 24)
    radi = np.linspace(1.0, 3.0, 3)
    rng = np.random.default_rng(101)
    data = rng.normal(size=(radi.size, azim.size))
    da = xr.DataArray(data, dims=("radi", "azim"), coords={"radi": radi, "azim": azim})

    for target_azim in (0.0, 90.0, 270.0):
        for angle in (-45.0, 37.5, 450.0):
            ref_cylind = (-angle) % 360.0
            for method in ("linear", "nearest"):
                got = rotate_cylind(
                    da, angle, convention="compass", target_azim=target_azim, method=method
                )
                expected = np.vstack(
                    [
                        _reference_rotate_row(azim, data[r], ref_cylind, False, target_azim, method)
                        for r in range(radi.size)
                    ]
                )
                np.testing.assert_allclose(got.values, expected, rtol=1e-12, atol=1e-12)

    # Verify linear interpolation also matches np.interp with period=360 on interior points
    ang = 23.0
    got_lin = rotate_cylind(da, ang, convention="cylind", target_azim=90.0, method="linear")
    phi_src = (azim + ang - 90.0) % 360.0
    for r in range(radi.size):
        ref_np = np.interp(phi_src, azim, data[r], period=360.0)
        np.testing.assert_allclose(got_lin.values[r], ref_np, rtol=1e-12, atol=1e-12)


def test_rotate_cylind_nearest_tie_break_and_exact_hit_nan():
    azim = np.array([0.0, 90.0, 180.0, 270.0])
    # frac = 0.5 at ref_cylind = 45.0: half-way between idx 0 (10) and idx 1 (20) -> idx 0 (<= 0.5)
    da = xr.DataArray([10.0, 20.0, 30.0, 40.0], dims=("azim",), coords={"azim": azim})
    got_tie = rotate_cylind(da, 45.0, convention="cylind", method="nearest")
    np.testing.assert_allclose(got_tie.values, [10.0, 20.0, 30.0, 40.0])

    # Exact hit must not bleed adjacent NaN
    da_nan = xr.DataArray([10.0, np.nan, 30.0, 40.0], dims=("azim",), coords={"azim": azim})
    got_exact = rotate_cylind(da_nan, 90.0, convention="cylind", method="linear")
    np.testing.assert_allclose(got_exact.values, [np.nan, 30.0, 40.0, 10.0], equal_nan=True)


def test_rotate_cylind_mirror_sh_and_mixed_hemispheres():
    azim = np.arange(0.0, 360.0, 15.0)
    times = np.arange(4)
    # Asymmetric field: unique feature at +30 deg relative to reference
    rng = np.random.default_rng(7)
    data = rng.normal(size=(times.size, azim.size))
    da = xr.DataArray(data, dims=("time", "azim"), coords={"time": times, "azim": azim})

    angle = xr.DataArray([40.0, 40.0, 40.0, 40.0], dims=("time",), coords={"time": times})
    olat = xr.DataArray([15.0, -15.0, 0.0, np.nan], dims=("time",), coords={"time": times})

    got = rotate_cylind(
        da, angle, convention="compass", target_azim=90.0, mirror_sh=True, olat=olat
    )
    ref_cylind = (-40.0) % 360.0
    expected = np.vstack(
        [
            _reference_rotate_row(azim, data[0], ref_cylind, False, 90.0, "linear"),
            _reference_rotate_row(azim, data[1], ref_cylind, True, 90.0, "linear"),
            _reference_rotate_row(azim, data[2], ref_cylind, False, 90.0, "linear"),
            _reference_rotate_row(azim, data[3], np.nan, False, 90.0, "linear"),
        ]
    )
    np.testing.assert_allclose(got.values, expected, rtol=1e-12, atol=1e-12, equal_nan=True)
    assert np.isnan(got.isel(time=3).values).all()

    # Scalar angle + 1D olat broadcasts along time
    da_1d = da.isel(time=0, drop=True)
    got_scalar = rotate_cylind(
        da_1d, 40.0, convention="compass", target_azim=0.0, mirror_sh=True, olat=olat
    )
    assert got_scalar.dims == ("time", "azim")
    # NH unmirrored at +15 vs SH mirrored at -15 across target_azim=0:
    # SH value at azim=345 (15 deg right of 0) equals NH value at azim=15 (15 deg left of 0)
    np.testing.assert_allclose(
        got_scalar.isel(time=1).sel(azim=345.0),
        got_scalar.isel(time=0).sel(azim=15.0),
        atol=1e-12,
    )

    with pytest.raises(ValueError, match="olat"):
        rotate_cylind(da, angle, mirror_sh=True)


def test_rotate_cylind_nonuniform_closed_descending_and_single_azim():
    # Non-uniform periodic azim
    azim_nu = np.array([0.0, 20.0, 70.0, 140.0, 210.0, 290.0])
    rng = np.random.default_rng(13)
    data_nu = rng.normal(size=azim_nu.size)
    da_nu = xr.DataArray(data_nu, dims=("azim",), coords={"azim": azim_nu})
    got_nu = rotate_cylind(da_nu, 55.0, convention="cylind", target_azim=15.0)
    exp_nu = _reference_rotate_row(azim_nu, data_nu, 55.0, False, 15.0, "linear")
    np.testing.assert_allclose(got_nu.values, exp_nu, rtol=1e-12, atol=1e-12)

    # Closed [0..360] azim (endpoints equal)
    azim_cl = np.linspace(0.0, 360.0, 13)
    data_cl = np.sin(np.deg2rad(azim_cl))
    da_cl = xr.DataArray(data_cl, dims=("azim",), coords={"azim": azim_cl})
    got_cl = rotate_cylind(da_cl, 30.0, convention="cylind")
    np.testing.assert_allclose(got_cl.values, np.sin(np.deg2rad(azim_cl + 30.0)), atol=1e-2)
    np.testing.assert_allclose(got_cl.values[0], got_cl.values[-1], atol=1e-12)

    # Descending azim preserves descending coord and rotated values match ascending
    da_desc = da_nu.isel(azim=slice(None, None, -1))
    got_desc = rotate_cylind(da_desc, 55.0, convention="cylind", target_azim=15.0)
    np.testing.assert_allclose(got_desc.coords["azim"].values, azim_nu[::-1])
    np.testing.assert_allclose(got_desc.values, exp_nu[::-1], rtol=1e-12, atol=1e-12)

    # Single azim point (nazim == 1)
    da_1 = xr.DataArray([42.0], dims=("azim",), coords={"azim": [10.0]})
    got_1 = rotate_cylind(da_1, 123.0, convention="cylind")
    np.testing.assert_allclose(got_1.values, [42.0])
    got_1_nan = rotate_cylind(da_1, np.nan, convention="cylind")
    assert np.isnan(got_1_nan.values).all()


def test_rotate_cylind_arbitrary_dims_strided_broadcast_and_batching(monkeypatch):
    rng = np.random.default_rng(55)
    storms = np.array([0, 1])
    times = np.array([0, 1, 2, 3])
    levs = np.array([850, 500])
    radi = np.linspace(1.0, 3.0, 3)
    azim = np.linspace(0.0, 315.0, 8)

    # 5D (storm, time, lev, radi, azim) + 2D center (storm, time)
    raw5 = rng.normal(size=(storms.size, times.size, levs.size, radi.size, azim.size))
    da5 = xr.DataArray(
        raw5,
        dims=("storm", "time", "lev", "radi", "azim"),
        coords={"storm": storms, "time": times, "lev": levs, "radi": radi, "azim": azim},
        name="t",
    )
    angle2 = xr.DataArray(
        rng.uniform(0.0, 360.0, size=(storms.size, times.size)),
        dims=("storm", "time"),
        coords={"storm": storms, "time": times},
    )
    got5 = rotate_cylind(da5, angle2, convention="cylind")
    assert got5.dims == da5.dims
    for s in range(storms.size):
        for t in range(times.size):
            rc = float(angle2.isel(storm=s, time=t))
            for lv in range(levs.size):
                for r in range(radi.size):
                    exp_row = _reference_rotate_row(
                        azim, raw5[s, t, lv, r], rc, False, 0.0, "linear"
                    )
                    np.testing.assert_allclose(got5.values[s, t, lv, r], exp_row, atol=1e-12)

    # Transposed ("azim", "radi", "time") and outer-strided float32 view
    da3_tr = da5.isel(storm=0, lev=0, drop=True).transpose("azim", "radi", "time")
    ang1 = angle2.isel(storm=0, drop=True)
    got3_tr = rotate_cylind(da3_tr, ang1, convention="cylind")
    assert got3_tr.dims == ("azim", "radi", "time")
    np.testing.assert_allclose(
        got3_tr.transpose("time", "radi", "azim").values,
        got5.isel(storm=0, lev=0, drop=True).values,
        atol=1e-12,
    )

    da_strided_f32 = (
        da5.isel(storm=0, drop=True).astype(np.float32).isel(time=slice(None, None, 2))
    )
    ang_sub = ang1.isel(time=slice(None, None, 2))
    got_f32 = rotate_cylind(da_strided_f32, ang_sub, convention="cylind")
    np.testing.assert_allclose(
        got_f32.values,
        got5.isel(storm=0, drop=True).isel(time=slice(None, None, 2)).values,
        rtol=1e-5,
        atol=1e-5,
    )

    # Broadcasting extra center dim ("time",) into ("radi", "azim") array
    da_2d = da5.isel(storm=0, time=0, lev=0, drop=True)
    got_bcast = rotate_cylind(da_2d, ang1, convention="cylind")
    assert got_bcast.dims == ("time", "radi", "azim")
    for t in range(times.size):
        rc = float(ang1.isel(time=t))
        for r in range(radi.size):
            exp_row = _reference_rotate_row(azim, da_2d.values[r], rc, False, 0.0, "linear")
            np.testing.assert_allclose(got_bcast.values[t, r], exp_row, atol=1e-12)

    # Dataset with mixed azim/non-azim variables + batching spy
    ds = xr.Dataset(
        {
            "uaz": da5.isel(storm=0, drop=True),
            "vra": da5.isel(storm=0, drop=True).astype(np.float32) * 2.0,
            "t_anom": da5.isel(storm=0, drop=True) + 1.0,
            "slp": da5.isel(storm=0, lev=0, drop=True),
            "center_p": xr.DataArray([980.0, 975.0, 970.0, 965.0], dims=("time",), coords={"time": times}),
        },
        attrs={"source": "unit-test"},
    )
    batch_calls = []
    real_batch = _core.rotate_azim_batch

    def spy_batch(*args, **kwargs):
        batch_calls.append(len(args[0]))
        return real_batch(*args, **kwargs)

    monkeypatch.setattr(_core, "rotate_azim_batch", spy_batch)

    ds_rot = rotate_cylind(ds, ang1, convention="cylind")
    assert isinstance(ds_rot, xr.Dataset)
    assert ds_rot.attrs == {"source": "unit-test"}
    assert batch_calls == [3]
    xr.testing.assert_identical(ds_rot["center_p"], ds["center_p"])
    np.testing.assert_allclose(
        ds_rot["uaz"].values, got5.isel(storm=0, drop=True).values, atol=1e-12
    )
    np.testing.assert_allclose(
        ds_rot["vra"].values, got5.isel(storm=0, drop=True).values * 2.0, rtol=1e-5, atol=1e-5
    )

    # Sequence[DataArray] batching
    batch_calls.clear()
    list_rot = rotate_cylind([ds["uaz"], ds["t_anom"]], ang1, convention="cylind")
    assert isinstance(list_rot, list)
    assert batch_calls == [2]
    np.testing.assert_allclose(list_rot[0].values, ds_rot["uaz"].values, atol=1e-12)
    np.testing.assert_allclose(list_rot[1].values, ds_rot["t_anom"].values, atol=1e-12)


def test_rotate_cylind_validation_errors():
    azim = np.linspace(0.0, 315.0, 8)
    da = xr.DataArray(np.ones(8), dims=("azim",), coords={"azim": azim})

    with pytest.raises(ValueError, match="angle"):
        rotate_cylind(da)
    with pytest.raises(ValueError, match="angle"):
        rotate_cylind(da, 10.0, ref_u=1.0, ref_v=0.0)
    with pytest.raises(ValueError, match="ref_u"):
        rotate_cylind(da, ref_u=1.0)
    with pytest.raises(ValueError, match="convention"):
        rotate_cylind(da, 10.0, convention="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="method"):
        rotate_cylind(da, 10.0, method="cubic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="target_azim"):
        rotate_cylind(da, 10.0, target_azim=np.nan)
    with pytest.raises(ValueError, match="azim"):
        rotate_cylind(da, xr.DataArray(np.zeros(8), dims=("azim",)))
    with pytest.raises(ValueError, match="azim"):
        rotate_cylind(da, 0.0, mirror_sh=True, olat=xr.DataArray(np.zeros(8), dims=("azim",)))
    with pytest.raises(ValueError, match="azim"):
        rotate_cylind(da.drop_vars("azim"), 0.0)
    with pytest.raises(ValueError, match="monotonic"):
        rotate_cylind(
            xr.DataArray([1.0, 2.0, 3.0], dims=("azim",), coords={"azim": [0.0, 180.0, 90.0]}),
            0.0,
        )
    with pytest.raises(ValueError, match="360"):
        rotate_cylind(
            xr.DataArray([1.0, 2.0, 3.0], dims=("azim",), coords={"azim": [0.0, 180.0, 400.0]}),
            0.0,
        )
    with pytest.raises(ValueError, match="azim"):
        rotate_cylind(xr.Dataset({"x": (("radi",), [1.0, 2.0])}), 0.0)


def test_rotate_cylind_vector_invariance_end_to_end():
    # Verify full pipeline:
    # track_motion -> load_cylind -> project_to_cylind -> storm_relative -> rotate_cylind
    # produces the same cylindrical (uaz, vra) structure as a stationary unrotated vortex.
    lat = np.linspace(10.0, 30.0, 201)
    lon = np.linspace(110.0, 130.0, 201)
    lon2d, lat2d = np.meshgrid(lon, lat)

    def make_vortex_uv(olon0, olat0, peak_cyl_deg, uc_bg, vc_bg):
        olat0_r = np.deg2rad(olat0)
        lat_r = np.deg2rad(lat2d)
        dlon_r = np.deg2rad(lon2d - olon0)
        sin_o, cos_o = np.sin(olat0_r), np.cos(olat0_r)
        sin_l, cos_l = np.sin(lat_r), np.cos(lat_r)
        cos_dl, sin_dl = np.cos(dlon_r), np.sin(dlon_r)

        cos_c = np.clip(sin_o * sin_l + cos_o * cos_l * cos_dl, -1.0, 1.0)
        r = np.rad2deg(np.arccos(cos_c))
        # Spherical azimuth CCW from North at center (0=N, 90=W, 180=S, 270=E)
        azim_r = np.arctan2(-sin_dl * cos_l, cos_o * sin_l - sin_o * cos_l * cos_dl)
        # Local outward radial angle CCW from local North at (lat, lon)
        eta_r = np.arctan2(-sin_dl * cos_o, -(cos_l * sin_o - sin_l * cos_o * cos_dl))
        r0 = 1.8
        vt = 25.0 * (r / r0) * np.exp(0.5 * (1.0 - (r / r0) ** 2))
        vt = vt * (1.0 + 0.35 * np.cos(azim_r - np.deg2rad(peak_cyl_deg)))
        vr = -4.0 * (r / r0) * np.exp(-r / r0)
        # Convert cylindrical (vt, vr) back to local zonal/meridional (u, v)
        u = -vt * np.cos(eta_r) - vr * np.sin(eta_r) + uc_bg
        v = -vt * np.sin(eta_r) + vr * np.cos(eta_r) + vc_bg
        u_da = xr.DataArray(u, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}, name="u")
        v_da = xr.DataArray(v, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}, name="v")
        return u_da, v_da

    # Stationary unrotated reference vortex with asymmetry peak at North (cylind 0 deg)
    u0, v0 = make_vortex_uv(120.0, 20.0, 0.0, 0.0, 0.0)
    [u0_c, v0_c], _, _, etas0 = load_cylind([u0, v0], olon=120.0, olat=20.0, azimNum=72, radiNum=17, radMax=4.0)
    uaz_ref, vra_ref = project_to_cylind(u0_c, v0_c, etas0)

    # Moving vortex translating toward NE (compass 45 deg => cylind 315 deg) with asymmetry peak along heading
    times = np.array(["2020-08-01T00:00", "2020-08-01T06:00", "2020-08-01T12:00"], dtype="datetime64[m]")
    dt_sec = 6 * 3600.0
    uc_true = 6.0
    vc_true = 6.0
    earth_r = 6_371_000.0
    dlat = np.rad2deg(vc_true * dt_sec / earth_r)
    olat_arr = xr.DataArray([20.0 - dlat, 20.0, 20.0 + dlat], dims=("time",), coords={"time": times})
    dlon = np.rad2deg(uc_true * dt_sec / (earth_r * np.cos(np.deg2rad(20.0))))
    olon_arr = xr.DataArray([120.0 - dlon, 120.0, 120.0 + dlon], dims=("time",), coords={"time": times})

    uc, vc, heading = track_motion(olon_arr, olat_arr)
    t_idx = 1  # center point (120.0, 20.0)
    hdg_mid = float(heading.isel(time=t_idx))
    peak_cyl = (-hdg_mid) % 360.0
    u_m, v_m = make_vortex_uv(120.0, 20.0, peak_cyl, float(uc.isel(time=t_idx)), float(vc.isel(time=t_idx)))
    [um_c, vm_c], _, _, etasm = load_cylind([u_m, v_m], olon=120.0, olat=20.0, azimNum=72, radiNum=17, radMax=4.0)
    uaz_m, vra_m = project_to_cylind(um_c, vm_c, etasm)
    uaz_rel, vra_rel = storm_relative(uc.isel(time=t_idx), vc.isel(time=t_idx), uaz_m, vra_m)
    uaz_rot, vra_rot = rotate_cylind([uaz_rel, vra_rel], hdg_mid, convention="compass")

    # Exclude r=0 singularity; compare rotated moving vortex vs stationary unrotated reference
    np.testing.assert_allclose(uaz_rot.isel(radi=slice(2, None)), uaz_ref.isel(radi=slice(2, None)), atol=0.35)
    np.testing.assert_allclose(vra_rot.isel(radi=slice(2, None)), vra_ref.isel(radi=slice(2, None)), atol=0.35)


def test_track_motion_constant_irregular_antimeridian_and_gaps():
    earth_r = 6_371_000.0
    # Irregular datetime64 track at constant angular velocity
    times = np.array(
        ["2021-09-01T00:00", "2021-09-01T03:00", "2021-09-01T09:00", "2021-09-01T12:00"],
        dtype="datetime64[m]",
    )
    t_sec = np.array([0.0, 3 * 3600.0, 9 * 3600.0, 12 * 3600.0])
    # Constant lat=20 deg, moving purely East at 5 m/s
    uc_true = 5.0
    dlon_deg_per_s = np.rad2deg(uc_true / (earth_r * np.cos(np.deg2rad(20.0))))
    olon = xr.DataArray(179.0 + dlon_deg_per_s * t_sec, dims=("time",), coords={"time": times})
    # Wrap longitudes into [-180, 180) to test antimeridian crossing!
    olon_wrapped = ((olon + 180.0) % 360.0) - 180.0
    olat = xr.DataArray(np.full(4, 20.0), dims=("time",), coords={"time": times})

    uc, vc, heading = track_motion(olon_wrapped, olat)
    assert uc.dims == ("time",)
    assert uc.name == "uc"
    assert vc.name == "vc"
    assert heading.name == "heading"
    np.testing.assert_allclose(uc.values, uc_true, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(vc.values, 0.0, atol=1e-12)
    np.testing.assert_allclose(heading.values, 90.0, rtol=1e-10, atol=1e-10)

    # Interior NaN gap + isolated single point
    olon_gap = xr.DataArray(
        [120.0, 121.0, np.nan, 125.0, np.nan, 130.0, 131.0],
        dims=("time",),
        coords={"time": np.arange(7) * 3600.0},
    )
    olat_gap = xr.DataArray(
        [20.0, 20.0, 20.0, 20.0, np.nan, 21.0, 22.0],
        dims=("time",),
        coords={"time": np.arange(7) * 3600.0},
    )
    uc_g, vc_g, hdg_g = track_motion(olon_gap, olat_gap)
    # Segment [0, 1] finite, index 2 NaN, index 3 isolated -> NaN, index 4 NaN, segment [5, 6] finite
    assert np.all(np.isfinite(uc_g.values[[0, 1, 5, 6]]))
    assert np.all(np.isnan(uc_g.values[[2, 3, 4]]))
    assert np.all(np.isnan(vc_g.values[[2, 3, 4]]))
    assert np.all(np.isnan(hdg_g.values[[2, 3, 4]]))


def test_track_motion_min_speed_time_inference_and_2d_tracks():
    # Slow track below min_speed preserves uc/vc but masks heading
    t_num = np.array([0.0, 1000.0, 2000.0])
    olon = np.array([120.0, 120.0, 120.0])
    olat = np.array([10.0, 10.004, 10.008])  # ~0.44 m/s < min_speed=1.0
    uc, vc, hdg = track_motion(olon, olat, time=t_num, min_speed=1.0)
    assert np.all(np.isfinite(uc.values))
    assert np.all(np.isfinite(vc.values))
    assert np.all(vc.values > 0.0)
    assert np.all(np.isnan(hdg.values))
    np.testing.assert_allclose(uc.coords["time"].values, t_num)

    # Zero velocity still masks heading even when min_speed=0.0
    _, _, hdg_zero = track_motion(olon, np.array([10.0, 10.0, 10.0]), time=t_num, min_speed=0.0)
    assert np.all(np.isnan(hdg_zero.values))

    # Auto-inferred sole 1D dim coordinate
    da_lon = xr.DataArray([120.0, 120.0, 120.0], dims=("step",), coords={"step": [0.0, 3600.0, 7200.0]})
    da_lat = xr.DataArray([20.0, 21.0, 22.0], dims=("step",), coords={"step": [0.0, 3600.0, 7200.0]})
    uc_s, vc_s, hdg_s = track_motion(da_lon, da_lat)
    assert uc_s.dims == ("step",)
    np.testing.assert_allclose(hdg_s.values, 0.0, atol=1e-12)

    # 2D (storm, time) track with transposed order and per-storm NaN
    times = np.array([0.0, 3600.0, 7200.0])
    lon2d = xr.DataArray(
        [[120.0, 121.0, 122.0], [130.0, np.nan, 132.0]],
        dims=("storm", "time"),
        coords={"storm": ["A", "B"], "time": times},
    ).transpose("time", "storm")
    lat2d = xr.DataArray(
        [[20.0, 20.0, 20.0], [15.0, 16.0, 17.0]],
        dims=("storm", "time"),
        coords={"storm": ["A", "B"], "time": times},
    ).transpose("time", "storm")
    uc2, vc2, hdg2 = track_motion(lon2d, lat2d)
    assert uc2.dims == ("time", "storm")
    assert np.all(np.isfinite(uc2.sel(storm="A").values))
    assert np.all(np.isnan(uc2.sel(storm="B").values))
    assert np.all(np.isnan(hdg2.sel(storm="B").values))


def test_track_motion_cftime_like_and_validation_errors():
    class FakeCftime:
        def __init__(self, seconds: float) -> None:
            self.seconds = seconds

        def __sub__(self, other: "FakeCftime"):
            class Delta:
                def __init__(self, s: float) -> None:
                    self._s = s

                def total_seconds(self) -> float:
                    return self._s

            return Delta(self.seconds - other.seconds)

    t_cf = np.array([FakeCftime(0.0), FakeCftime(3600.0), FakeCftime(7200.0)], dtype=object)
    uc_cf, vc_cf, hdg_cf = track_motion([120.0, 120.0, 120.0], [20.0, 21.0, 22.0], time=t_cf)
    assert np.all(np.isfinite(uc_cf.values))
    assert np.all(vc_cf.values > 0.0)
    np.testing.assert_allclose(hdg_cf.values, 0.0, atol=1e-12)

    with pytest.raises(ValueError, match="time"):
        track_motion([120.0, 121.0], [20.0, 21.0])
    with pytest.raises(ValueError, match="monotonic"):
        track_motion([120.0, 121.0, 122.0], [20.0, 21.0, 22.0], time=[0.0, 10.0, 10.0])
    with pytest.raises(ValueError, match="min_speed"):
        track_motion([120.0, 121.0], [20.0, 21.0], time=[0.0, 3600.0], min_speed=-1.0)
    with pytest.raises(ValueError, match="earth_radius"):
        track_motion([120.0, 121.0], [20.0, 21.0], time=[0.0, 3600.0], earth_radius=0.0)
