//! Spherical-to-cylindrical coordinate transformation kernels.

use std::f64::consts::PI;

use rayon::prelude::*;

use crate::{checked_mul, CoreError, DEG2RAD, PAR_THRESHOLD, RAD2DEG};

/// Computes cylindrical grid longitudes, latitudes (degrees) and local radial-to-north
/// orientation angles `eta` (radians) for `olon`, `olat`, `azim`, and `radi`.
///
/// Output vectors have row-major shape `(olon.len(), radi.len(), azim.len())`.
pub fn cylind_coords(
    olon: &[f64],
    olat: &[f64],
    azim: &[f64],
    radi: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), CoreError> {
    if olon.len() != olat.len() {
        return Err(CoreError::ShapeMismatch(format!(
            "olon and olat must have the same length ({} vs {})",
            olon.len(),
            olat.len()
        )));
    }

    let ncenter = olon.len();
    let nradi = radi.len();
    let nazim = azim.len();
    let plane = checked_mul(nradi, nazim, "radi * azim")?;
    let total = checked_mul(ncenter, plane, "ncenter * nradi * nazim")?;

    let mut lons = vec![0.0_f64; total];
    let mut lats = vec![0.0_f64; total];
    let mut etas = vec![0.0_f64; total];

    cylind_coords_into(olon, olat, azim, radi, &mut lons, &mut lats, &mut etas)?;
    Ok((lons, lats, etas))
}

/// Computes cylindrical coordinates into caller-provided row-major buffers of length
/// `olon.len() * radi.len() * azim.len()`.
pub fn cylind_coords_into(
    olon: &[f64],
    olat: &[f64],
    azim: &[f64],
    radi: &[f64],
    lons: &mut [f64],
    lats: &mut [f64],
    etas: &mut [f64],
) -> Result<(), CoreError> {
    if olon.len() != olat.len() {
        return Err(CoreError::ShapeMismatch(format!(
            "olon and olat must have the same length ({} vs {})",
            olon.len(),
            olat.len()
        )));
    }

    let ncenter = olon.len();
    let nradi = radi.len();
    let nazim = azim.len();
    let plane = checked_mul(nradi, nazim, "radi * azim")?;
    let total = checked_mul(ncenter, plane, "ncenter * nradi * nazim")?;

    if lons.len() != total || lats.len() != total || etas.len() != total {
        return Err(CoreError::ShapeMismatch(format!(
            "output buffers must have length {total} (got {}, {}, {})",
            lons.len(),
            lats.len(),
            etas.len()
        )));
    }

    if total == 0 {
        return Ok(());
    }

    let mut olon_r_v = Vec::with_capacity(ncenter);
    let mut sin_olat = Vec::with_capacity(ncenter);
    let mut cos_olat = Vec::with_capacity(ncenter);
    for (&lon, &lat) in olon.iter().zip(olat.iter()) {
        olon_r_v.push(lon * DEG2RAD);
        let (s, c) = (lat * DEG2RAD).sin_cos();
        sin_olat.push(s);
        cos_olat.push(c);
    }

    let mut sin_azim = Vec::with_capacity(nazim);
    let mut cos_azim = Vec::with_capacity(nazim);
    let mut eta_sign = Vec::with_capacity(nazim);
    for &az in azim {
        let (s, c) = (az * DEG2RAD).sin_cos();
        sin_azim.push(s);
        cos_azim.push(c);
        // Branchless sign: -1.0 when az < 180.0, +1.0 otherwise.
        eta_sign.push(f64::from(u8::from(az < 180.0)).mul_add(-2.0, 1.0));
    }

    let mut sin_radi = Vec::with_capacity(nradi);
    let mut cos_radi = Vec::with_capacity(nradi);
    for &rad in radi {
        let (s, c) = (rad * DEG2RAD).sin_cos();
        sin_radi.push(s);
        cos_radi.push(c);
    }

    let mut dlam_base = Vec::with_capacity(plane);
    for &sr in &sin_radi {
        for &sa in &sin_azim {
            dlam_base.push((sr * sa).asin());
        }
    }

    let compute_row =
        |row_idx: usize, lon_row: &mut [f64], lat_row: &mut [f64], eta_row: &mut [f64]| {
            let ic = row_idx / nradi;
            let ir = row_idx % nradi;
            let olon_r = olon_r_v[ic];
            let s_olat = sin_olat[ic];
            let c_olat = cos_olat[ic];
            let sc = s_olat * cos_radi[ir];
            let cs = c_olat * sin_radi[ir];
            let dlam_row = &dlam_base[ir * nazim..(ir + 1) * nazim];

            for ia in 0..nazim {
                let az_sin = sin_azim[ia];
                let az_cos = cos_azim[ia];
                let sin_lats = cs.mul_add(az_cos, sc);
                let lats_r = sin_lats.asin();
                let cos_lats = (1.0 - sin_lats * sin_lats).max(0.0).sqrt();
                let dlam_r = dlam_row[ia] / cos_lats;
                let (sin_dlam, cos_dlam) = dlam_r.sin_cos();
                let raw_arg = (s_olat * sin_dlam).mul_add(az_sin, -(cos_dlam * az_cos));
                let arg = if raw_arg.is_finite() {
                    raw_arg.clamp(-1.0, 1.0)
                } else {
                    raw_arg
                };
                let eta_r = eta_sign[ia].mul_add(arg.acos(), PI);

                lon_row[ia] = (olon_r - dlam_r) * RAD2DEG;
                lat_row[ia] = lats_r * RAD2DEG;
                eta_row[ia] = eta_r;
            }
        };

    if total >= PAR_THRESHOLD {
        (
            lons.par_chunks_exact_mut(nazim),
            lats.par_chunks_exact_mut(nazim),
            etas.par_chunks_exact_mut(nazim),
        )
            .into_par_iter()
            .enumerate()
            .for_each(|(row_idx, (lon_row, lat_row, eta_row))| {
                compute_row(row_idx, lon_row, lat_row, eta_row);
            });
    } else {
        for (row_idx, ((lon_row, lat_row), eta_row)) in lons
            .chunks_exact_mut(nazim)
            .zip(lats.chunks_exact_mut(nazim))
            .zip(etas.chunks_exact_mut(nazim))
            .enumerate()
        {
            compute_row(row_idx, lon_row, lat_row, eta_row);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_point(olon: f64, olat: f64, azim: f64, radi: f64) -> (f64, f64, f64) {
        let olon_r = olon.to_radians();
        let olat_r = olat.to_radians();
        let azim_r = azim.to_radians();
        let radi_r = radi.to_radians();

        let lats_r =
            (olat_r.sin() * radi_r.cos() + olat_r.cos() * radi_r.sin() * azim_r.cos()).asin();
        let dlam_r = (radi_r.sin() * azim_r.sin()).asin() / lats_r.cos();
        let lons_r = olon_r - dlam_r;
        let arg = olat_r.sin() * dlam_r.sin() * azim_r.sin() - dlam_r.cos() * azim_r.cos();
        let arg = if arg.is_finite() {
            arg.clamp(-1.0, 1.0)
        } else {
            arg
        };
        let mut eta_r = arg.acos();
        if azim < 180.0 {
            eta_r = -eta_r + PI;
        } else {
            eta_r += PI;
        }
        (lons_r.to_degrees(), lats_r.to_degrees(), eta_r)
    }

    #[test]
    fn matches_reference_and_parallel_threshold() {
        let olon = [120.0, 121.5, 125.0];
        let olat = [18.0, 20.5, 24.0];
        let azim: Vec<f64> = (0..72).map(|i| i as f64 * 5.0).collect();
        let radi: Vec<f64> = (0..31).map(|i| i as f64 * 0.2).collect();

        let (lons, lats, etas) = cylind_coords(&olon, &olat, &azim, &radi).unwrap();
        assert_eq!(lons.len(), 3 * 31 * 72);

        for (ic, (&ol, &oa)) in olon.iter().zip(olat.iter()).enumerate() {
            for (ir, &r) in radi.iter().enumerate() {
                for (ia, &a) in azim.iter().enumerate() {
                    let idx = (ic * radi.len() + ir) * azim.len() + ia;
                    let (rlon, rlat, reta) = reference_point(ol, oa, a, r);
                    assert!((lons[idx] - rlon).abs() < 1e-12);
                    assert!((lats[idx] - rlat).abs() < 1e-12);
                    assert!((etas[idx] - reta).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn handles_radi_zero_and_nan_propagation() {
        let olon = [120.0, f64::NAN];
        let olat = [20.0, 20.0];
        let azim = [0.0, 90.0, 180.0, 270.0];
        let radi = [0.0, 2.0];

        let (lons, lats, etas) = cylind_coords(&olon, &olat, &azim, &radi).unwrap();
        // At radi = 0.0, coordinates equal center and eta is finite (no NaN from acos(+-1.0000000000000002)).
        for ia in 0..4 {
            assert!((lons[ia] - 120.0).abs() < 1e-12);
            assert!((lats[ia] - 20.0).abs() < 1e-12);
            assert!(etas[ia].is_finite());
        }
        // Center with NaN longitude produces NaN longitudes while latitudes stay valid.
        for ir in 0..2 {
            for ia in 0..4 {
                let idx = (2 + ir) * 4 + ia;
                assert!(lons[idx].is_nan());
                assert!(lats[idx].is_finite());
            }
        }
    }

    #[test]
    fn handles_empty_and_mismatched_inputs() {
        let (lons, lats, etas) = cylind_coords(&[], &[], &[0.0], &[1.0]).unwrap();
        assert!(lons.is_empty() && lats.is_empty() && etas.is_empty());

        let (lons, lats, etas) = cylind_coords(&[120.0], &[20.0], &[], &[1.0]).unwrap();
        assert!(lons.is_empty() && lats.is_empty() && etas.is_empty());

        let err = cylind_coords(&[120.0, 121.0], &[20.0], &[0.0], &[1.0]).unwrap_err();
        assert!(matches!(err, CoreError::ShapeMismatch(_)));
    }
}
