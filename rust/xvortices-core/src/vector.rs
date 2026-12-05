//! Vector projection and storm-relative velocity kernels.

use rayon::prelude::*;

use crate::{
    checked_mul, validate_center_map, CoreError, FloatScalar, StridedPlanes, DEG2RAD, PAR_THRESHOLD,
};

const CHUNK_LEN: usize = 4096;

/// Projects zonal/meridional wind `(u, v)` into cylindrical azimuthal/radial components
/// `(uaz, vra)` using local orientation angles `etas` (in radians).
pub fn project(u: &[f64], v: &[f64], etas: &[f64]) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    let n = u.len();
    if v.len() != n || etas.len() != n {
        return Err(CoreError::ShapeMismatch(format!(
            "input arrays must have the same length ({n}, {}, {})",
            v.len(),
            etas.len()
        )));
    }

    let mut uaz = vec![0.0_f64; n];
    let mut vra = vec![0.0_f64; n];

    let process_chunk =
        |u_c: &[f64], v_c: &[f64], e_c: &[f64], uaz_c: &mut [f64], vra_c: &mut [f64]| {
            for i in 0..u_c.len() {
                let (s, c) = e_c[i].sin_cos();
                let ui = u_c[i];
                let vi = v_c[i];
                uaz_c[i] = (-ui).mul_add(c, -vi * s);
                vra_c[i] = (-ui).mul_add(s, vi * c);
            }
        };

    if n >= PAR_THRESHOLD {
        (
            u.par_chunks(CHUNK_LEN),
            v.par_chunks(CHUNK_LEN),
            etas.par_chunks(CHUNK_LEN),
            uaz.par_chunks_mut(CHUNK_LEN),
            vra.par_chunks_mut(CHUNK_LEN),
        )
            .into_par_iter()
            .for_each(|(u_c, v_c, e_c, uaz_c, vra_c)| {
                process_chunk(u_c, v_c, e_c, uaz_c, vra_c);
            });
    } else {
        process_chunk(u, v, etas, &mut uaz, &mut vra);
    }

    Ok((uaz, vra))
}

/// Projects 2D `(nouter, ntarget)` fields `(u, v)` onto cylindrical components using
/// precomputed `sin(etas)` / `cos(etas)` for `(ncenter, ntarget)` targets indexed by `center_map`.
pub fn project_indexed<U: FloatScalar, V: FloatScalar>(
    u: &StridedPlanes<'_, U>,
    v: &StridedPlanes<'_, V>,
    etas: &[f64],
    ncenter: usize,
    ntarget: usize,
    center_map: &[i32],
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    let nouter = u.nouter();
    if v.nouter() != nouter || u.plane_len() != ntarget || v.plane_len() != ntarget {
        return Err(CoreError::ShapeMismatch(format!(
            "u and v must both have shape ({nouter}, {ntarget}), got v=({}, {}) and u_plane={}",
            v.nouter(),
            v.plane_len(),
            u.plane_len()
        )));
    }

    let eta_len = checked_mul(ncenter, ntarget, "ncenter * ntarget")?;
    if etas.len() != eta_len {
        return Err(CoreError::ShapeMismatch(format!(
            "etas must have length {eta_len} for ({ncenter}, {ntarget}), got {}",
            etas.len()
        )));
    }
    validate_center_map(center_map, nouter, ncenter)?;

    let total = checked_mul(nouter, ntarget, "nouter * ntarget")?;
    if total == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut sin_eta = vec![0.0_f64; eta_len];
    let mut cos_eta = vec![0.0_f64; eta_len];
    if eta_len >= PAR_THRESHOLD {
        (
            etas.par_chunks(CHUNK_LEN),
            sin_eta.par_chunks_mut(CHUNK_LEN),
            cos_eta.par_chunks_mut(CHUNK_LEN),
        )
            .into_par_iter()
            .for_each(|(e_c, s_c, c_c)| {
                for i in 0..e_c.len() {
                    let (s, c) = e_c[i].sin_cos();
                    s_c[i] = s;
                    c_c[i] = c;
                }
            });
    } else {
        for (i, &eta) in etas.iter().enumerate() {
            let (s, c) = eta.sin_cos();
            sin_eta[i] = s;
            cos_eta[i] = c;
        }
    }

    let mut uaz = vec![0.0_f64; total];
    let mut vra = vec![0.0_f64; total];

    let project_slice =
        |u_s: &[U], v_s: &[V], s_s: &[f64], c_s: &[f64], uaz_s: &mut [f64], vra_s: &mut [f64]| {
            for i in 0..u_s.len() {
                let ui = u_s[i].to_f64();
                let vi = v_s[i].to_f64();
                let s = s_s[i];
                let c = c_s[i];
                uaz_s[i] = (-ui).mul_add(c, -vi * s);
                vra_s[i] = (-ui).mul_add(s, vi * c);
            }
        };

    if nouter == 1 && ntarget >= PAR_THRESHOLD {
        let c = center_map[0] as usize;
        let offset = c * ntarget;
        let u_row = u.plane(0);
        let v_row = v.plane(0);
        let s_row = &sin_eta[offset..offset + ntarget];
        let c_row = &cos_eta[offset..offset + ntarget];
        (
            u_row.par_chunks(CHUNK_LEN),
            v_row.par_chunks(CHUNK_LEN),
            s_row.par_chunks(CHUNK_LEN),
            c_row.par_chunks(CHUNK_LEN),
            uaz.par_chunks_mut(CHUNK_LEN),
            vra.par_chunks_mut(CHUNK_LEN),
        )
            .into_par_iter()
            .for_each(|(u_c, v_c, s_c, c_c, uaz_c, vra_c)| {
                project_slice(u_c, v_c, s_c, c_c, uaz_c, vra_c);
            });
    } else if total >= PAR_THRESHOLD {
        (
            uaz.par_chunks_exact_mut(ntarget),
            vra.par_chunks_exact_mut(ntarget),
            center_map.par_iter(),
        )
            .into_par_iter()
            .enumerate()
            .for_each(|(outer, (uaz_row, vra_row, &center))| {
                let offset = (center as usize) * ntarget;
                project_slice(
                    u.plane(outer),
                    v.plane(outer),
                    &sin_eta[offset..offset + ntarget],
                    &cos_eta[offset..offset + ntarget],
                    uaz_row,
                    vra_row,
                );
            });
    } else {
        for (outer, ((uaz_row, vra_row), &center)) in uaz
            .chunks_exact_mut(ntarget)
            .zip(vra.chunks_exact_mut(ntarget))
            .zip(center_map.iter())
            .enumerate()
        {
            let offset = (center as usize) * ntarget;
            project_slice(
                u.plane(outer),
                v.plane(outer),
                &sin_eta[offset..offset + ntarget],
                &cos_eta[offset..offset + ntarget],
                uaz_row,
                vra_row,
            );
        }
    }

    Ok((uaz, vra))
}

/// Removes storm translation `(uc, vc)` from cylindrical velocity `(uaz, vra)` at azimuths `azim`
/// (in degrees) using exact simplified trigonometric identities.
pub fn storm_relative(
    uc: &[f64],
    vc: &[f64],
    azim: &[f64],
    uaz: &[f64],
    vra: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    let n = uaz.len();
    if uc.len() != n || vc.len() != n || azim.len() != n || vra.len() != n {
        return Err(CoreError::ShapeMismatch(format!(
            "input arrays must have the same length ({}, {}, {}, {n}, {})",
            uc.len(),
            vc.len(),
            azim.len(),
            vra.len()
        )));
    }

    let mut uaz_rel = vec![0.0_f64; n];
    let mut vra_rel = vec![0.0_f64; n];

    let process_chunk = |uc_c: &[f64],
                         vc_c: &[f64],
                         az_c: &[f64],
                         uaz_c: &[f64],
                         vra_c: &[f64],
                         uaz_out: &mut [f64],
                         vra_out: &mut [f64]| {
        for i in 0..uc_c.len() {
            let (s, c) = (az_c[i] * DEG2RAD).sin_cos();
            let uci = uc_c[i];
            let vci = vc_c[i];
            uaz_out[i] = uci.mul_add(c, vci.mul_add(s, uaz_c[i]));
            vra_out[i] = (-vci).mul_add(c, uci.mul_add(s, vra_c[i]));
        }
    };

    if n >= PAR_THRESHOLD {
        (
            uc.par_chunks(CHUNK_LEN),
            vc.par_chunks(CHUNK_LEN),
            azim.par_chunks(CHUNK_LEN),
            uaz.par_chunks(CHUNK_LEN),
            vra.par_chunks(CHUNK_LEN),
            uaz_rel.par_chunks_mut(CHUNK_LEN),
            vra_rel.par_chunks_mut(CHUNK_LEN),
        )
            .into_par_iter()
            .for_each(|(uc_c, vc_c, az_c, uaz_c, vra_c, uaz_out, vra_out)| {
                process_chunk(uc_c, vc_c, az_c, uaz_c, vra_c, uaz_out, vra_out);
            });
    } else {
        process_chunk(uc, vc, azim, uaz, vra, &mut uaz_rel, &mut vra_rel);
    }

    Ok((uaz_rel, vra_rel))
}

/// Removes storm translation `(uc, vc)` of length `ncenter` from 3D `(nouter, nradi, nazim)`
/// cylindrical components `(uaz, vra)` indexed via `center_map`, precomputing `sin/cos(azim)`
/// once and per-outer correction vectors across `nradi` rows.
#[allow(clippy::too_many_arguments)]
pub fn storm_relative_indexed<U: FloatScalar, V: FloatScalar>(
    uc: &[f64],
    vc: &[f64],
    azim: &[f64],
    uaz: &StridedPlanes<'_, U>,
    vra: &StridedPlanes<'_, V>,
    nradi: usize,
    nazim: usize,
    center_map: &[i32],
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    if uc.len() != vc.len() {
        return Err(CoreError::ShapeMismatch(format!(
            "uc and vc must have the same length ({} vs {})",
            uc.len(),
            vc.len()
        )));
    }
    let ncenter = uc.len();
    if azim.len() != nazim {
        return Err(CoreError::ShapeMismatch(format!(
            "azim length ({}) does not match nazim ({nazim})",
            azim.len()
        )));
    }

    let nouter = uaz.nouter();
    let plane_len = checked_mul(nradi, nazim, "nradi * nazim")?;
    if vra.nouter() != nouter || uaz.plane_len() != plane_len || vra.plane_len() != plane_len {
        return Err(CoreError::ShapeMismatch(format!(
            "uaz and vra must both have shape ({nouter}, {nradi}, {nazim})"
        )));
    }
    validate_center_map(center_map, nouter, ncenter)?;

    let total = checked_mul(nouter, plane_len, "nouter * nradi * nazim")?;
    if total == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut sin_a = Vec::with_capacity(nazim);
    let mut cos_a = Vec::with_capacity(nazim);
    for &az in azim {
        let (s, c) = (az * DEG2RAD).sin_cos();
        sin_a.push(s);
        cos_a.push(c);
    }

    let build_corrections = |center: usize, d_azim: &mut [f64], d_radi: &mut [f64]| {
        let uc_c = uc[center];
        let vc_c = vc[center];
        for ia in 0..nazim {
            let s = sin_a[ia];
            let c = cos_a[ia];
            d_azim[ia] = uc_c.mul_add(c, vc_c * s);
            d_radi[ia] = (-vc_c).mul_add(c, uc_c * s);
        }
    };

    let apply_row = |uaz_in: &[U],
                     vra_in: &[V],
                     d_azim: &[f64],
                     d_radi: &[f64],
                     uaz_out: &mut [f64],
                     vra_out: &mut [f64]| {
        for ia in 0..nazim {
            uaz_out[ia] = uaz_in[ia].to_f64() + d_azim[ia];
            vra_out[ia] = vra_in[ia].to_f64() + d_radi[ia];
        }
    };

    let mut uaz_rel = vec![0.0_f64; total];
    let mut vra_rel = vec![0.0_f64; total];

    if nouter == 1 && total >= PAR_THRESHOLD {
        let mut d_azim = vec![0.0_f64; nazim];
        let mut d_radi = vec![0.0_f64; nazim];
        build_corrections(center_map[0] as usize, &mut d_azim, &mut d_radi);
        let uaz_plane = uaz.plane(0);
        let vra_plane = vra.plane(0);
        (
            uaz_plane.par_chunks_exact(nazim),
            vra_plane.par_chunks_exact(nazim),
            uaz_rel.par_chunks_exact_mut(nazim),
            vra_rel.par_chunks_exact_mut(nazim),
        )
            .into_par_iter()
            .for_each(|(u_row, v_row, u_out, v_out)| {
                apply_row(u_row, v_row, &d_azim, &d_radi, u_out, v_out);
            });
    } else if total >= PAR_THRESHOLD {
        (
            uaz_rel.par_chunks_exact_mut(plane_len),
            vra_rel.par_chunks_exact_mut(plane_len),
            center_map.par_iter(),
        )
            .into_par_iter()
            .enumerate()
            .for_each_init(
                || (vec![0.0_f64; nazim], vec![0.0_f64; nazim]),
                |(d_azim, d_radi), (outer, (uaz_out_plane, vra_out_plane, &center))| {
                    build_corrections(center as usize, d_azim, d_radi);
                    let uaz_in_plane = uaz.plane(outer);
                    let vra_in_plane = vra.plane(outer);
                    for ir in 0..nradi {
                        let start = ir * nazim;
                        let end = start + nazim;
                        apply_row(
                            &uaz_in_plane[start..end],
                            &vra_in_plane[start..end],
                            d_azim,
                            d_radi,
                            &mut uaz_out_plane[start..end],
                            &mut vra_out_plane[start..end],
                        );
                    }
                },
            );
    } else {
        let mut d_azim = vec![0.0_f64; nazim];
        let mut d_radi = vec![0.0_f64; nazim];
        for (outer, ((uaz_out_plane, vra_out_plane), &center)) in uaz_rel
            .chunks_exact_mut(plane_len)
            .zip(vra_rel.chunks_exact_mut(plane_len))
            .zip(center_map.iter())
            .enumerate()
        {
            build_corrections(center as usize, &mut d_azim, &mut d_radi);
            let uaz_in_plane = uaz.plane(outer);
            let vra_in_plane = vra.plane(outer);
            for ir in 0..nradi {
                let start = ir * nazim;
                let end = start + nazim;
                apply_row(
                    &uaz_in_plane[start..end],
                    &vra_in_plane[start..end],
                    &d_azim,
                    &d_radi,
                    &mut uaz_out_plane[start..end],
                    &mut vra_out_plane[start..end],
                );
            }
        }
    }

    Ok((uaz_rel, vra_rel))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    fn reference_storm_relative(uc: f64, vc: f64, azim: f64, uaz: f64, vra: f64) -> (f64, f64) {
        let cd = vc.atan2(uc);
        let cs = uc.hypot(vc);
        let ang = cd - azim * DEG2RAD - PI / 2.0;
        (uaz - ang.sin() * cs, vra - ang.cos() * cs)
    }

    #[test]
    fn project_matches_reference_sequential_and_parallel() {
        let n = 20_000;
        let u: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01 - 50.0).collect();
        let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.02).sin() * 20.0).collect();
        let etas: Vec<f64> = (0..n).map(|i| (i as f64) * 0.0003).collect();

        let (uaz, vra) = project(&u, &v, &etas).unwrap();
        for i in 0..n {
            let exp_uaz = -u[i] * etas[i].cos() - v[i] * etas[i].sin();
            let exp_vra = -u[i] * etas[i].sin() + v[i] * etas[i].cos();
            assert!((uaz[i] - exp_uaz).abs() < 1e-12);
            assert!((vra[i] - exp_vra).abs() < 1e-12);
        }
    }

    #[test]
    fn project_indexed_supports_f32_and_strided_planes() {
        let u_planes: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, -2.0, 0.5, 1.5, -1.0];
        let v_planes: Vec<f64> = vec![-1.0, 0.5, 2.5, -3.0, 4.0, 1.0, -0.5, 2.0];
        let etas = vec![0.1, 0.7, 1.4, 2.3, 0.3, 1.1, 2.0, 2.9];
        let center_map = [1_i32, 0_i32];

        let u_view = StridedPlanes::from_planes(vec![&u_planes[0..4], &u_planes[4..8]], 4).unwrap();
        let v_view = StridedPlanes::from_contiguous(&v_planes, 2, 4).unwrap();

        let (uaz, vra) = project_indexed(&u_view, &v_view, &etas, 2, 4, &center_map).unwrap();
        for outer in 0..2 {
            let c = center_map[outer] as usize;
            for t in 0..4 {
                let ui = f64::from(u_planes[outer * 4 + t]);
                let vi = v_planes[outer * 4 + t];
                let eta = etas[c * 4 + t];
                let exp_uaz = -ui * eta.cos() - vi * eta.sin();
                let exp_vra = -ui * eta.sin() + vi * eta.cos();
                assert!((uaz[outer * 4 + t] - exp_uaz).abs() < 1e-12);
                assert!((vra[outer * 4 + t] - exp_vra).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn storm_relative_matches_atan2_hypot_and_nan_propagation() {
        let uc = [3.0, 4.0, -2.5, 0.0, f64::NAN, 1.0, 2.0, 2.0, 2.0];
        let vc = [1.0, 2.0, 5.5, 0.0, 1.0, f64::NAN, 3.0, 3.0, 3.0];
        let azim = [0.0, 90.0, 135.0, 270.0, 0.0, 0.0, f64::NAN, 45.0, 45.0];
        let uaz = [10.0, 10.0, -4.0, 1.0, 5.0, 5.0, 5.0, f64::NAN, 5.0];
        let vra = [2.0, 2.0, 3.0, -1.0, 2.0, 2.0, 2.0, 2.0, f64::NAN];

        let (got_uaz, got_vra) = storm_relative(&uc, &vc, &azim, &uaz, &vra).unwrap();
        for i in 0..uc.len() {
            let (exp_uaz, exp_vra) =
                reference_storm_relative(uc[i], vc[i], azim[i], uaz[i], vra[i]);
            if exp_uaz.is_nan() {
                assert!(got_uaz[i].is_nan(), "index {i} uaz expected NaN");
            } else {
                assert!((got_uaz[i] - exp_uaz).abs() < 1e-12);
            }
            if exp_vra.is_nan() {
                assert!(got_vra[i].is_nan(), "index {i} vra expected NaN");
            } else {
                assert!((got_vra[i] - exp_vra).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn storm_relative_indexed_matches_reference() {
        let uc = [3.0, -1.5];
        let vc = [1.0, 2.5];
        let azim: Vec<f64> = (0..8).map(|i| i as f64 * 45.0).collect();
        let center_map = [1_i32, 0_i32, 1_i32];
        let nradi = 4;
        let nazim = 8;
        let total = 3 * nradi * nazim;
        let uaz: Vec<f32> = (0..total).map(|i| i as f32 * 0.25).collect();
        let vra: Vec<f64> = (0..total).map(|i| -(i as f64) * 0.1).collect();

        let uaz_view = StridedPlanes::from_contiguous(&uaz, 3, nradi * nazim).unwrap();
        let vra_view = StridedPlanes::from_contiguous(&vra, 3, nradi * nazim).unwrap();
        let (got_uaz, got_vra) = storm_relative_indexed(
            &uc,
            &vc,
            &azim,
            &uaz_view,
            &vra_view,
            nradi,
            nazim,
            &center_map,
        )
        .unwrap();

        for outer in 0..3 {
            let c = center_map[outer] as usize;
            for ir in 0..nradi {
                for ia in 0..nazim {
                    let idx = (outer * nradi + ir) * nazim + ia;
                    let (exp_uaz, exp_vra) = reference_storm_relative(
                        uc[c],
                        vc[c],
                        azim[ia],
                        f64::from(uaz[idx]),
                        vra[idx],
                    );
                    assert!((got_uaz[idx] - exp_uaz).abs() < 1e-12);
                    assert!((got_vra[idx] - exp_vra).abs() < 1e-12);
                }
            }
        }
    }
}
