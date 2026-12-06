import subprocess
import sys
import time
import typing

import numpy as np
import pytest
import xarray as xr

from xvortices import _core, load_cylind, project_to_cylind, storm_relative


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
    for fn in (load_cylind, project_to_cylind, storm_relative):
        hints = typing.get_type_hints(fn)
        assert hints
        for ann in getattr(fn, "__annotations__", {}).values():
            if isinstance(ann, str):
                assert "Optional[" not in ann and "Union[" not in ann
