//! Precomputed stencil and bilinear interpolation kernels for regular lat/lon grids.

use rayon::prelude::*;

use crate::{
    checked_mul, validate_center_map, CoreError, FloatScalar, StridedPlanes, PAR_THRESHOLD,
};

const CHUNK_LEN: usize = 4096;

/// Precomputed bilinear interpolation weights and linear base offset for a single target point.
///
/// `base == u32::MAX` denotes an invalid or out-of-bounds target point that evaluates to `f64::NAN`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct StencilPoint {
    /// Linear index `iy * nlon + ix` of the lower-left grid corner, or `u32::MAX` if invalid.
    pub base: u32,
    /// Weight for `(iy, ix)`.
    pub w00: f64,
    /// Weight for `(iy, ix + 1)`.
    pub w01: f64,
    /// Weight for `(iy + 1, ix)`.
    pub w10: f64,
    /// Weight for `(iy + 1, ix + 1)`.
    pub w11: f64,
}

impl StencilPoint {
    #[inline(always)]
    const fn invalid() -> Self {
        Self {
            base: u32::MAX,
            w00: 0.0,
            w01: 0.0,
            w10: 0.0,
            w11: 0.0,
        }
    }
}

/// Reusable bilinear interpolation stencil for `(ncenter, ntarget)` target coordinates on a
/// regular `(nlat, nlon)` grid.
#[derive(Clone, Debug)]
pub struct RegularStencil {
    nlat: usize,
    nlon: usize,
    ncenter: usize,
    ntarget: usize,
    points: Vec<StencilPoint>,
}

impl RegularStencil {
    /// Builds a reusable stencil for `(ncenter, ntarget)` points on a regular grid defined by
    /// `(lon0, dlon, nlon)` and `(lat0, dlat, nlat)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        nlat: usize,
        nlon: usize,
        lon0: f64,
        dlon: f64,
        lat0: f64,
        dlat: f64,
        target_lon: &[f64],
        target_lat: &[f64],
        ncenter: usize,
        ntarget: usize,
    ) -> Result<Self, CoreError> {
        if !lon0.is_finite() || !lat0.is_finite() {
            return Err(CoreError::InvalidParameter(
                "lon0 and lat0 must be finite".to_owned(),
            ));
        }
        if dlon == 0.0 || !dlon.is_finite() || dlat == 0.0 || !dlat.is_finite() {
            return Err(CoreError::InvalidParameter(
                "dlon and dlat must be finite and non-zero".to_owned(),
            ));
        }

        let plane_len = checked_mul(nlat, nlon, "nlat * nlon")?;
        if plane_len >= u32::MAX as usize {
            return Err(CoreError::Overflow(format!(
                "grid plane size ({nlat} * {nlon}) exceeds u32 stencil address space"
            )));
        }

        let target_total = checked_mul(ncenter, ntarget, "ncenter * ntarget")?;
        if target_lon.len() != target_total || target_lat.len() != target_total {
            return Err(CoreError::ShapeMismatch(format!(
                "target_lon and target_lat must have length {target_total} for ({ncenter}, {ntarget}), got {} and {}",
                target_lon.len(),
                target_lat.len()
            )));
        }

        if target_total == 0 {
            return Ok(Self {
                nlat,
                nlon,
                ncenter,
                ntarget,
                points: Vec::new(),
            });
        }

        if nlat < 2 || nlon < 2 {
            return Ok(Self {
                nlat,
                nlon,
                ncenter,
                ntarget,
                points: vec![StencilPoint::invalid(); target_total],
            });
        }

        let inv_dlon = 1.0 / dlon;
        let inv_dlat = 1.0 / dlat;
        let nlon_f = nlon as f64;
        let nlat_f = nlat as f64;
        let max_ix = (nlon as isize) - 1;
        let max_iy = (nlat as isize) - 1;

        let build_point = |lon: f64, lat: f64| -> StencilPoint {
            let xpos = (lon - lon0) * inv_dlon;
            let ypos = (lat - lat0) * inv_dlat;
            if !xpos.is_finite() || !ypos.is_finite() {
                return StencilPoint::invalid();
            }

            let fx = xpos.floor();
            let fy = ypos.floor();
            if fx < -1.0 || fx > nlon_f || fy < -1.0 || fy > nlat_f {
                return StencilPoint::invalid();
            }

            let mut ix = fx as isize;
            let mut iy = fy as isize;
            let mut wx = xpos - fx;
            let mut wy = ypos - fy;

            if ix == max_ix && wx.abs() < 1.0e-12 {
                ix = max_ix - 1;
                wx = 1.0;
            }
            if iy == max_iy && wy.abs() < 1.0e-12 {
                iy = max_iy - 1;
                wy = 1.0;
            }

            if ix < 0 || ix >= max_ix || iy < 0 || iy >= max_iy {
                return StencilPoint::invalid();
            }

            let ix_u = ix as usize;
            let iy_u = iy as usize;
            let base = iy_u * nlon + ix_u;
            assert!(
                base + nlon + 1 < plane_len,
                "stencil corner offset out of grid bounds"
            );

            let omx = 1.0 - wx;
            let omy = 1.0 - wy;
            StencilPoint {
                base: base as u32,
                w00: omx * omy,
                w01: wx * omy,
                w10: omx * wy,
                w11: wx * wy,
            }
        };

        let mut points = vec![StencilPoint::invalid(); target_total];
        if target_total >= PAR_THRESHOLD {
            (
                target_lon.par_chunks(CHUNK_LEN),
                target_lat.par_chunks(CHUNK_LEN),
                points.par_chunks_mut(CHUNK_LEN),
            )
                .into_par_iter()
                .for_each(|(lon_c, lat_c, pt_c)| {
                    for i in 0..lon_c.len() {
                        pt_c[i] = build_point(lon_c[i], lat_c[i]);
                    }
                });
        } else {
            for i in 0..target_total {
                points[i] = build_point(target_lon[i], target_lat[i]);
            }
        }

        Ok(Self {
            nlat,
            nlon,
            ncenter,
            ntarget,
            points,
        })
    }

    /// Interpolates all `nouter` planes of `data` at the precomputed stencil targets,
    /// returning a row-major `(nouter, ntarget)` vector.
    pub fn interp<T: FloatScalar>(
        &self,
        data: &StridedPlanes<'_, T>,
        center_map: &[i32],
    ) -> Result<Vec<f64>, CoreError> {
        let expected_plane = self.nlat * self.nlon;
        if data.plane_len() != expected_plane {
            return Err(CoreError::ShapeMismatch(format!(
                "data plane length ({}) does not match stencil grid {}x{} ({expected_plane})",
                data.plane_len(),
                self.nlat,
                self.nlon
            )));
        }

        let nouter = data.nouter();
        validate_center_map(center_map, nouter, self.ncenter)?;

        let total = checked_mul(nouter, self.ntarget, "nouter * ntarget")?;
        if total == 0 {
            return Ok(Vec::new());
        }

        let mut out = vec![0.0_f64; total];
        self.interp_into(data, center_map, &mut out)?;
        Ok(out)
    }

    /// Interpolates `data` into a caller-provided `(nouter, ntarget)` buffer.
    pub fn interp_into<T: FloatScalar>(
        &self,
        data: &StridedPlanes<'_, T>,
        center_map: &[i32],
        out: &mut [f64],
    ) -> Result<(), CoreError> {
        let expected_plane = self.nlat * self.nlon;
        if data.plane_len() != expected_plane {
            return Err(CoreError::ShapeMismatch(format!(
                "data plane length ({}) does not match stencil grid {}x{} ({expected_plane})",
                data.plane_len(),
                self.nlat,
                self.nlon
            )));
        }

        let nouter = data.nouter();
        validate_center_map(center_map, nouter, self.ncenter)?;

        let ntarget = self.ntarget;
        let total = checked_mul(nouter, ntarget, "nouter * ntarget")?;
        if out.len() != total {
            return Err(CoreError::ShapeMismatch(format!(
                "output buffer must have length {total}, got {}",
                out.len()
            )));
        }
        if total == 0 {
            return Ok(());
        }

        let nlon = self.nlon;
        let interp_slice = |plane: &[T], pts: &[StencilPoint], dst: &mut [f64]| {
            debug_assert!(plane.len() == self.nlat * nlon);
            for (out_val, pt) in dst.iter_mut().zip(pts.iter()) {
                if pt.base == u32::MAX {
                    *out_val = f64::NAN;
                } else {
                    let b = pt.base as usize;
                    // SAFETY: RegularStencil::new verified `b + nlon + 1 < nlat * nlon`
                    // for every non-sentinel StencilPoint and `plane.len() == nlat * nlon`.
                    let (v00, v01, v10, v11) = unsafe {
                        (
                            (*plane.get_unchecked(b)).to_f64(),
                            (*plane.get_unchecked(b + 1)).to_f64(),
                            (*plane.get_unchecked(b + nlon)).to_f64(),
                            (*plane.get_unchecked(b + nlon + 1)).to_f64(),
                        )
                    };
                    *out_val = pt
                        .w00
                        .mul_add(v00, pt.w01.mul_add(v01, pt.w10.mul_add(v10, pt.w11 * v11)));
                }
            }
        };

        if nouter == 1 && ntarget >= PAR_THRESHOLD {
            let center = center_map[0] as usize;
            let pts = &self.points[center * ntarget..(center + 1) * ntarget];
            let plane = data.plane(0);
            (out.par_chunks_mut(CHUNK_LEN), pts.par_chunks(CHUNK_LEN))
                .into_par_iter()
                .for_each(|(dst_c, pts_c)| interp_slice(plane, pts_c, dst_c));
        } else if total >= PAR_THRESHOLD {
            (out.par_chunks_exact_mut(ntarget), center_map.par_iter())
                .into_par_iter()
                .enumerate()
                .for_each(|(outer, (dst_row, &center))| {
                    let offset = (center as usize) * ntarget;
                    interp_slice(
                        data.plane(outer),
                        &self.points[offset..offset + ntarget],
                        dst_row,
                    );
                });
        } else {
            for (outer, (dst_row, &center)) in out
                .chunks_exact_mut(ntarget)
                .zip(center_map.iter())
                .enumerate()
            {
                let offset = (center as usize) * ntarget;
                interp_slice(
                    data.plane(outer),
                    &self.points[offset..offset + ntarget],
                    dst_row,
                );
            }
        }

        Ok(())
    }
}

/// Convenience wrapper building a `RegularStencil` and interpolating a single 3D array.
#[allow(clippy::too_many_arguments)]
pub fn interp_regular<T: FloatScalar>(
    data: &StridedPlanes<'_, T>,
    nlat: usize,
    nlon: usize,
    lon0: f64,
    dlon: f64,
    lat0: f64,
    dlat: f64,
    center_map: &[i32],
    target_lon: &[f64],
    target_lat: &[f64],
    ncenter: usize,
    ntarget: usize,
) -> Result<Vec<f64>, CoreError> {
    let stencil = RegularStencil::new(
        nlat, nlon, lon0, dlon, lat0, dlat, target_lon, target_lat, ncenter, ntarget,
    )?;
    stencil.interp(data, center_map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_interpolation_exact_on_linear_function_and_upper_boundary() {
        let nlat = 5;
        let nlon = 6;
        let lon0 = 100.0;
        let dlon = 2.0;
        let lat0 = 10.0;
        let dlat = -1.5;

        let mut grid = vec![0.0_f64; 2 * nlat * nlon];
        for outer in 0..2 {
            for iy in 0..nlat {
                for ix in 0..nlon {
                    let lon = lon0 + ix as f64 * dlon;
                    let lat = lat0 + iy as f64 * dlat;
                    grid[(outer * nlat + iy) * nlon + ix] =
                        (outer as f64 + 1.0) * (2.5 * lon - 1.25 * lat + 3.0);
                }
            }
        }

        let target_lon = [100.0, 103.5, 110.0, 110.00000000000001, 99.9, 110.1];
        let target_lat = [10.0, 7.2, 4.0, 4.0, 7.0, 7.0];
        let center_map = [0_i32, 0_i32];

        let planes = StridedPlanes::from_contiguous(&grid, 2, nlat * nlon).unwrap();
        let out = interp_regular(
            &planes,
            nlat,
            nlon,
            lon0,
            dlon,
            lat0,
            dlat,
            &center_map,
            &target_lon,
            &target_lat,
            1,
            target_lon.len(),
        )
        .unwrap();

        for outer in 0..2 {
            for t in 0..4 {
                let expected =
                    (outer as f64 + 1.0) * (2.5 * target_lon[t] - 1.25 * target_lat[t] + 3.0);
                assert!((out[outer * 6 + t] - expected).abs() < 1e-11);
            }
            assert!(out[outer * 6 + 4].is_nan());
            assert!(out[outer * 6 + 5].is_nan());
        }
    }

    #[test]
    fn shared_stencil_supports_f32_strided_planes_and_nans() {
        let nlat = 3;
        let nlon = 3;
        let p0 = [1.0_f32, 2.0, 3.0, 4.0, f32::NAN, 6.0, 7.0, 8.0, 9.0];
        let p1 = [10.0_f32, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0];
        let planes = StridedPlanes::from_planes(vec![&p0, &p1], nlat * nlon).unwrap();

        let target_lon = [0.5, 1.5, f64::NAN, 0.0, 1.5, 2.0];
        let target_lat = [0.5, 1.5, 1.0, 0.0, 0.5, 2.0];
        let stencil = RegularStencil::new(
            nlat,
            nlon,
            0.0,
            1.0,
            0.0,
            1.0,
            &target_lon,
            &target_lat,
            2,
            3,
        )
        .unwrap();

        let out = stencil.interp(&planes, &[0_i32, 1_i32]).unwrap();
        assert!(out[0].is_nan());
        assert!(out[1].is_nan());
        assert!(out[2].is_nan());
        assert!((out[3] - 10.0).abs() < 1e-12);
        assert!((out[4] - 40.0).abs() < 1e-12);
        assert!((out[5] - 90.0).abs() < 1e-12);
    }

    #[test]
    fn handles_small_grid_single_outer_parallel_and_bad_center_map() {
        let nlat = 1;
        let nlon = 2;
        let planes = StridedPlanes::from_contiguous(&[1.0_f64, 2.0], 1, 2).unwrap();
        let out = interp_regular(
            &planes,
            nlat,
            nlon,
            0.0,
            1.0,
            0.0,
            1.0,
            &[0],
            &[0.5],
            &[0.0],
            1,
            1,
        )
        .unwrap();
        assert!(out[0].is_nan());

        // Single outer with large ntarget triggers parallel target chunking.
        let n = 20_000;
        let big_grid = vec![1.0_f64, 3.0, 5.0, 7.0];
        let big_planes = StridedPlanes::from_contiguous(&big_grid, 1, 4).unwrap();
        let tlon = vec![0.5; n];
        let tlat = vec![0.5; n];
        let big_out = interp_regular(
            &big_planes,
            2,
            2,
            0.0,
            1.0,
            0.0,
            1.0,
            &[0],
            &tlon,
            &tlat,
            1,
            n,
        )
        .unwrap();
        assert!(big_out.iter().all(|&v| (v - 4.0).abs() < 1e-12));

        let err = interp_regular(
            &big_planes,
            2,
            2,
            0.0,
            1.0,
            0.0,
            1.0,
            &[1],
            &[0.5],
            &[0.5],
            1,
            1,
        )
        .unwrap_err();
        assert!(matches!(err, CoreError::OutOfBounds(_)));
    }
}
