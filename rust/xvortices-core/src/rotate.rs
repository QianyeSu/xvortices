//! Azimuthal rotation and periodic interpolation kernels for cylindrical grids.

use rayon::prelude::*;

use crate::{
    checked_mul, validate_center_map, CoreError, FloatScalar, StridedPlanes, PAR_THRESHOLD,
};

const SNAP_TOL: f64 = 1.0e-12;
const SPAN_TOL: f64 = 1.0e-9;
const UNIFORM_TOL: f64 = 1.0e-11 + 1.0e-9 * 360.0;

/// Interpolation method used when rotating fields along the azimuthal dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AzimMethod {
    /// Periodic piecewise-linear interpolation along azimuth.
    Linear,
    /// Periodic nearest-neighbor selection along azimuth.
    Nearest,
}

#[derive(Clone, Copy, Debug)]
enum UniformCenterPlan {
    Nan,
    Exact {
        shift: usize,
        mirror: bool,
    },
    Linear {
        shift: usize,
        mirror: bool,
        w0: f64,
        w1: f64,
    },
}

#[derive(Clone, Copy, Debug)]
struct AzimStencil {
    idx0: u32,
    idx1: u32,
    w0: f64,
    w1: f64,
}

impl AzimStencil {
    #[inline(always)]
    const fn invalid() -> Self {
        Self {
            idx0: u32::MAX,
            idx1: u32::MAX,
            w0: 0.0,
            w1: 0.0,
        }
    }

    #[inline(always)]
    const fn exact(idx: usize) -> Self {
        Self {
            idx0: idx as u32,
            idx1: idx as u32,
            w0: 1.0,
            w1: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
enum PlanKind {
    Uniform(Vec<UniformCenterPlan>),
    General(Vec<AzimStencil>),
}

/// Reusable precomputed azimuthal rotation plan for `(ncenter, nazim)` coordinates.
#[derive(Clone, Debug)]
pub struct AzimRotatePlan {
    ncenter: usize,
    nazim: usize,
    kind: PlanKind,
}

impl AzimRotatePlan {
    /// Builds a reusable azimuthal rotation plan aligning each center's `ref_cylind` angle
    /// to `target_azim`, optionally reflecting azimuth (`mirror`) around `target_azim`.
    pub fn new(
        azim: &[f64],
        ref_cylind: &[f64],
        mirror: &[bool],
        target_azim: f64,
        method: AzimMethod,
    ) -> Result<Self, CoreError> {
        if !target_azim.is_finite() {
            return Err(CoreError::InvalidParameter(
                "target_azim must be finite".to_owned(),
            ));
        }
        if ref_cylind.len() != mirror.len() {
            return Err(CoreError::ShapeMismatch(format!(
                "ref_cylind length ({}) does not match mirror length ({})",
                ref_cylind.len(),
                mirror.len()
            )));
        }
        if azim.is_empty() {
            return Err(CoreError::InvalidParameter(
                "azim must not be empty".to_owned(),
            ));
        }

        for (k, &a) in azim.iter().enumerate() {
            if !a.is_finite() {
                return Err(CoreError::InvalidParameter(format!(
                    "azim[{k}] must be finite"
                )));
            }
            if k > 0 && a <= azim[k - 1] {
                return Err(CoreError::InvalidParameter(format!(
                    "azim must be strictly increasing (azim[{k}] = {a} <= azim[{}] = {})",
                    k - 1,
                    azim[k - 1]
                )));
            }
        }

        let nazim = azim.len();
        let a0 = azim[0];
        let span = azim[nazim - 1] - a0;
        if span > 360.0 + SPAN_TOL {
            return Err(CoreError::InvalidParameter(format!(
                "azim span ({span}) must not exceed 360 degrees"
            )));
        }

        let n_unique = if nazim >= 2 && (span - 360.0).abs() <= SPAN_TOL {
            nazim - 1
        } else {
            nazim
        };

        let ncenter = ref_cylind.len();
        let is_uniform = n_unique == nazim && nazim >= 2 && {
            let step = 360.0 / (nazim as f64);
            azim.iter()
                .enumerate()
                .all(|(k, &a)| (a - (a0 + (k as f64) * step)).abs() <= UNIFORM_TOL)
        };

        let kind = if is_uniform {
            PlanKind::Uniform(build_uniform_plans(
                a0,
                nazim,
                ref_cylind,
                mirror,
                target_azim,
                method,
            ))
        } else {
            PlanKind::General(build_general_stencils(
                azim,
                n_unique,
                ref_cylind,
                mirror,
                target_azim,
                method,
            )?)
        };

        Ok(Self {
            ncenter,
            nazim,
            kind,
        })
    }

    /// Rotates a `(nouter, nrows * nazim)` cylindrical array using `center_map` to select
    /// per-outer center plans, returning a newly allocated `Vec<f64>`.
    pub fn apply<T: FloatScalar>(
        &self,
        data: &StridedPlanes<'_, T>,
        nrows: usize,
        center_map: &[i32],
    ) -> Result<Vec<f64>, CoreError> {
        let total =
            self.validate_apply(data.nouter(), data.plane_len(), nrows, center_map, None)?;
        let mut out = vec![0.0_f64; total];
        if total > 0 {
            self.apply_validated(data, nrows, center_map, &mut out);
        }
        Ok(out)
    }

    /// Rotates a `(nouter, nrows * nazim)` cylindrical array into the caller-provided buffer `out`.
    pub fn apply_into<T: FloatScalar>(
        &self,
        data: &StridedPlanes<'_, T>,
        nrows: usize,
        center_map: &[i32],
        out: &mut [f64],
    ) -> Result<(), CoreError> {
        let total = self.validate_apply(
            data.nouter(),
            data.plane_len(),
            nrows,
            center_map,
            Some(out.len()),
        )?;
        if total > 0 {
            self.apply_validated(data, nrows, center_map, out);
        }
        Ok(())
    }

    fn validate_apply(
        &self,
        nouter: usize,
        plane_len: usize,
        nrows: usize,
        center_map: &[i32],
        out_len: Option<usize>,
    ) -> Result<usize, CoreError> {
        let expected_plane_len = checked_mul(nrows, self.nazim, "nrows * nazim")?;
        if plane_len != expected_plane_len {
            return Err(CoreError::ShapeMismatch(format!(
                "plane_len ({plane_len}) does not match nrows * nazim ({nrows} * {} = {expected_plane_len})",
                self.nazim
            )));
        }
        validate_center_map(center_map, nouter, self.ncenter)?;
        let total = checked_mul(nouter, plane_len, "nouter * nrows * nazim")?;
        if let Some(len) = out_len {
            if len != total {
                return Err(CoreError::ShapeMismatch(format!(
                    "output buffer length ({len}) does not match expected length ({total})"
                )));
            }
        }
        Ok(total)
    }

    fn apply_validated<T: FloatScalar>(
        &self,
        data: &StridedPlanes<'_, T>,
        nrows: usize,
        center_map: &[i32],
        out: &mut [f64],
    ) {
        let nazim = self.nazim;
        let rows_per_chunk = (4096 / nazim.max(1)).max(1);
        let chunk_elems = rows_per_chunk * nazim;

        let process_chunk = |chunk_idx: usize, out_chunk: &mut [f64]| {
            let base_row = chunk_idx * rows_per_chunk;
            for (r_in_chunk, dst_row) in out_chunk.chunks_exact_mut(nazim).enumerate() {
                let global_row = base_row + r_in_chunk;
                let outer = global_row / nrows;
                let row_in_plane = global_row % nrows;
                let ic = center_map[outer] as usize;
                let src_plane = data.plane(outer);
                let src_row = &src_plane[row_in_plane * nazim..(row_in_plane + 1) * nazim];
                match &self.kind {
                    PlanKind::Uniform(plans) => apply_uniform_row(src_row, dst_row, plans[ic]),
                    PlanKind::General(stencils) => {
                        let row_stencils = &stencils[ic * nazim..(ic + 1) * nazim];
                        apply_general_row(src_row, dst_row, row_stencils);
                    }
                }
            }
        };

        if out.len() >= PAR_THRESHOLD {
            out.par_chunks_mut(chunk_elems)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| process_chunk(chunk_idx, out_chunk));
        } else {
            for (chunk_idx, out_chunk) in out.chunks_mut(chunk_elems).enumerate() {
                process_chunk(chunk_idx, out_chunk);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum AzimFrac {
    First,
    Second,
    Blend(f64, f64),
}

#[inline(always)]
fn classify_azim_frac(frac: f64, method: AzimMethod) -> AzimFrac {
    if frac <= SNAP_TOL {
        AzimFrac::First
    } else if 1.0 - frac <= SNAP_TOL {
        AzimFrac::Second
    } else if matches!(method, AzimMethod::Nearest) {
        if frac <= 0.5 {
            AzimFrac::First
        } else {
            AzimFrac::Second
        }
    } else {
        AzimFrac::Blend(1.0 - frac, frac)
    }
}

fn build_uniform_plans(
    a0: f64,
    nazim: usize,
    ref_cylind: &[f64],
    mirror: &[bool],
    target_azim: f64,
    method: AzimMethod,
) -> Vec<UniformCenterPlan> {
    let n_f = nazim as f64;
    let step = 360.0 / n_f;
    let mut plans = Vec::with_capacity(ref_cylind.len());

    for (&rc, &is_mirror) in ref_cylind.iter().zip(mirror.iter()) {
        if !rc.is_finite() {
            plans.push(UniformCenterPlan::Nan);
            continue;
        }
        let delta_bins = if is_mirror {
            (rc + target_azim - 2.0 * a0) / step
        } else {
            (rc - target_azim) / step
        };
        let mut s = delta_bins.rem_euclid(n_f);
        if !s.is_finite() {
            plans.push(UniformCenterPlan::Nan);
            continue;
        }
        if s >= n_f {
            s = 0.0;
        }
        let f_floor = s.floor();
        let k0 = (f_floor as usize) % nazim;
        let frac = s - f_floor;

        let plan = match classify_azim_frac(frac, method) {
            AzimFrac::First => UniformCenterPlan::Exact {
                shift: k0,
                mirror: is_mirror,
            },
            AzimFrac::Second => UniformCenterPlan::Exact {
                shift: (k0 + 1) % nazim,
                mirror: is_mirror,
            },
            AzimFrac::Blend(w0, w1) => UniformCenterPlan::Linear {
                shift: k0,
                mirror: is_mirror,
                w0,
                w1,
            },
        };
        plans.push(plan);
    }

    plans
}

fn build_general_stencils(
    azim: &[f64],
    n_unique: usize,
    ref_cylind: &[f64],
    mirror: &[bool],
    target_azim: f64,
    method: AzimMethod,
) -> Result<Vec<AzimStencil>, CoreError> {
    if n_unique >= u32::MAX as usize {
        return Err(CoreError::Overflow(format!(
            "unique azimuth count ({n_unique}) exceeds u32 stencil address space"
        )));
    }
    let nazim = azim.len();
    let ncenter = ref_cylind.len();
    let total = checked_mul(ncenter, nazim, "ncenter * nazim")?;
    let mut stencils = Vec::with_capacity(total);

    if n_unique == 1 {
        for &rc in ref_cylind {
            let st = if rc.is_finite() {
                AzimStencil::exact(0)
            } else {
                AzimStencil::invalid()
            };
            stencils.resize(stencils.len() + nazim, st);
        }
        return Ok(stencils);
    }

    let knots = &azim[..n_unique];
    let a0 = knots[0];

    for (&rc, &is_mirror) in ref_cylind.iter().zip(mirror.iter()) {
        if !rc.is_finite() {
            stencils.resize(stencils.len() + nazim, AzimStencil::invalid());
            continue;
        }
        for &a_out in azim {
            let phi_src = if is_mirror {
                rc + target_azim - a_out
            } else {
                a_out + rc - target_azim
            };
            let mut u = (phi_src - a0).rem_euclid(360.0);
            if !u.is_finite() {
                stencils.push(AzimStencil::invalid());
                continue;
            }
            if u >= 360.0 {
                u = 0.0;
            }
            let q = a0 + u;
            let pos = knots.partition_point(|&k| k <= q);
            let (i0, i1, x0, x1) = if pos == 0 {
                (0, 1, knots[0], knots[1])
            } else if pos == n_unique {
                (n_unique - 1, 0, knots[n_unique - 1], a0 + 360.0)
            } else {
                (pos - 1, pos, knots[pos - 1], knots[pos])
            };
            let span = x1 - x0;
            let frac = if span > 0.0 {
                ((q - x0) / span).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let st = match classify_azim_frac(frac, method) {
                AzimFrac::First => AzimStencil::exact(i0),
                AzimFrac::Second => AzimStencil::exact(i1),
                AzimFrac::Blend(w0, w1) => AzimStencil {
                    idx0: i0 as u32,
                    idx1: i1 as u32,
                    w0,
                    w1,
                },
            };
            stencils.push(st);
        }
    }

    Ok(stencils)
}

#[inline]
fn apply_uniform_row<T: FloatScalar>(src: &[T], dst: &mut [f64], plan: UniformCenterPlan) {
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    match plan {
        UniformCenterPlan::Nan => dst.fill(f64::NAN),
        UniformCenterPlan::Exact {
            shift,
            mirror: false,
        } => {
            let split = n - shift;
            for (d, &s) in dst[..split].iter_mut().zip(src[shift..n].iter()) {
                *d = s.to_f64();
            }
            for (d, &s) in dst[split..n].iter_mut().zip(src[..shift].iter()) {
                *d = s.to_f64();
            }
        }
        UniformCenterPlan::Linear {
            shift,
            mirror: false,
            w0,
            w1,
        } => {
            let split = n - 1 - shift;
            for (d, (&s0, &s1)) in dst[..split]
                .iter_mut()
                .zip(src[shift..n - 1].iter().zip(src[shift + 1..n].iter()))
            {
                *d = w0.mul_add(s0.to_f64(), w1 * s1.to_f64());
            }
            dst[split] = w0.mul_add(src[n - 1].to_f64(), w1 * src[0].to_f64());
            if shift > 0 {
                for (d, (&s0, &s1)) in dst[split + 1..n]
                    .iter_mut()
                    .zip(src[..shift].iter().zip(src[1..shift + 1].iter()))
                {
                    *d = w0.mul_add(s0.to_f64(), w1 * s1.to_f64());
                }
            }
        }
        UniformCenterPlan::Exact {
            shift,
            mirror: true,
        } => {
            for (d, &s) in dst[..=shift].iter_mut().zip(src[..=shift].iter().rev()) {
                *d = s.to_f64();
            }
            for (d, &s) in dst[shift + 1..n]
                .iter_mut()
                .zip(src[shift + 1..n].iter().rev())
            {
                *d = s.to_f64();
            }
        }
        UniformCenterPlan::Linear {
            shift,
            mirror: true,
            w0,
            w1,
        } => {
            let wrap_val = w0.mul_add(src[n - 1].to_f64(), w1 * src[0].to_f64());
            if shift == n - 1 {
                dst[0] = wrap_val;
                for (d, (&s0, &s1)) in dst[1..n]
                    .iter_mut()
                    .zip(src[..n - 1].iter().rev().zip(src[1..n].iter().rev()))
                {
                    *d = w0.mul_add(s0.to_f64(), w1 * s1.to_f64());
                }
            } else {
                for (d, (&s0, &s1)) in dst[..=shift].iter_mut().zip(
                    src[..=shift]
                        .iter()
                        .rev()
                        .zip(src[1..=shift + 1].iter().rev()),
                ) {
                    *d = w0.mul_add(s0.to_f64(), w1 * s1.to_f64());
                }
                dst[shift + 1] = wrap_val;
                for (d, (&s0, &s1)) in dst[shift + 2..n].iter_mut().zip(
                    src[shift + 1..n - 1]
                        .iter()
                        .rev()
                        .zip(src[shift + 2..n].iter().rev()),
                ) {
                    *d = w0.mul_add(s0.to_f64(), w1 * s1.to_f64());
                }
            }
        }
    }
}

#[inline]
fn apply_general_row<T: FloatScalar>(src: &[T], dst: &mut [f64], stencils: &[AzimStencil]) {
    for (d, &st) in dst.iter_mut().zip(stencils.iter()) {
        *d = if st.idx0 == u32::MAX {
            f64::NAN
        } else if st.w1 == 0.0 {
            src[st.idx0 as usize].to_f64()
        } else {
            let v0 = src[st.idx0 as usize].to_f64();
            let v1 = src[st.idx1 as usize].to_f64();
            st.w0.mul_add(v0, st.w1 * v1)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close_or_nan(got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len());
        for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            if e.is_nan() {
                assert!(g.is_nan(), "index {i}: expected NaN, got {g}");
            } else {
                assert!(
                    (g - e).abs() <= tol,
                    "index {i}: expected {e}, got {g} (diff {})",
                    (g - e).abs()
                );
            }
        }
    }

    fn reference_rotate_row(
        azim: &[f64],
        n_unique: usize,
        src: &[f64],
        rc: f64,
        is_mirror: bool,
        target_azim: f64,
        method: AzimMethod,
    ) -> Vec<f64> {
        let nazim = azim.len();
        if !rc.is_finite() {
            return vec![f64::NAN; nazim];
        }
        if n_unique == 1 {
            return vec![src[0]; nazim];
        }
        let knots = &azim[..n_unique];
        let a0 = knots[0];
        let mut out = Vec::with_capacity(nazim);
        for &a_out in azim {
            let phi_src = if is_mirror {
                rc + target_azim - a_out
            } else {
                a_out + rc - target_azim
            };
            let mut u = (phi_src - a0).rem_euclid(360.0);
            if u >= 360.0 {
                u = 0.0;
            }
            let q = a0 + u;
            let pos = knots.partition_point(|&k| k <= q);
            let (i0, i1, x0, x1) = if pos == n_unique {
                (n_unique - 1, 0, knots[n_unique - 1], a0 + 360.0)
            } else {
                (pos - 1, pos, knots[pos - 1], knots[pos])
            };
            let frac = ((q - x0) / (x1 - x0)).clamp(0.0, 1.0);
            let val = if frac <= SNAP_TOL {
                src[i0]
            } else if 1.0 - frac <= SNAP_TOL {
                src[i1]
            } else if matches!(method, AzimMethod::Nearest) {
                src[if frac <= 0.5 { i0 } else { i1 }]
            } else {
                (1.0 - frac).mul_add(src[i0], frac * src[i1])
            };
            out.push(val);
        }
        out
    }

    #[test]
    fn uniform_exact_shifts_and_mirror_boundaries() {
        let azim = [0.0, 90.0, 180.0, 270.0];
        let src = [10.0, 20.0, 30.0, 40.0];
        let planes = StridedPlanes::from_contiguous(&src, 1, 4).unwrap();

        let expected_unmirrored = [
            (0.0, [10.0, 20.0, 30.0, 40.0]),
            (90.0, [20.0, 30.0, 40.0, 10.0]),
            (180.0, [30.0, 40.0, 10.0, 20.0]),
            (270.0, [40.0, 10.0, 20.0, 30.0]),
            (360.0, [10.0, 20.0, 30.0, 40.0]),
            (-90.0, [40.0, 10.0, 20.0, 30.0]),
        ];
        for (rc, exp) in expected_unmirrored {
            for method in [AzimMethod::Linear, AzimMethod::Nearest] {
                let plan = AzimRotatePlan::new(&azim, &[rc], &[false], 0.0, method).unwrap();
                assert!(matches!(plan.kind, PlanKind::Uniform(_)));
                let got = plan.apply(&planes, 1, &[0]).unwrap();
                assert_close_or_nan(&got, &exp, 1e-12);
            }
        }

        // Mirrored exact shifts including shift == 0 (rc = 0) and shift == n - 1 (rc = 270).
        let expected_mirrored = [
            (0.0, [10.0, 40.0, 30.0, 20.0]),
            (90.0, [20.0, 10.0, 40.0, 30.0]),
            (180.0, [30.0, 20.0, 10.0, 40.0]),
            (270.0, [40.0, 30.0, 20.0, 10.0]),
            (360.0, [10.0, 40.0, 30.0, 20.0]),
            (-90.0, [40.0, 30.0, 20.0, 10.0]),
        ];
        for (rc, exp) in expected_mirrored {
            for method in [AzimMethod::Linear, AzimMethod::Nearest] {
                let plan = AzimRotatePlan::new(&azim, &[rc], &[true], 0.0, method).unwrap();
                assert!(matches!(plan.kind, PlanKind::Uniform(_)));
                let got = plan.apply(&planes, 1, &[0]).unwrap();
                assert_close_or_nan(&got, &exp, 1e-12);
            }
        }
    }

    #[test]
    fn uniform_linear_and_nearest_tie_break_with_nonzero_a0() {
        let azim = [10.0, 100.0, 190.0, 280.0];
        let src = [1.0, 5.0, 13.0, 29.0];
        let planes = StridedPlanes::from_contiguous(&src, 1, 4).unwrap();

        // Check mirrored across all shifts (shift = 0, 1, 2, 3) and unmirrored fractional shifts.
        // Including exact 0.5 tie-break (delta = 45 deg -> frac = 0.5) and 0.5 + eps.
        let cases = [
            (45.0, false, 15.0),
            (60.0, false, 15.0),
            (60.0 + 1e-6, false, 15.0),
            (250.0, false, 15.0),
            (45.0, true, 15.0),  // shift = 0, frac = 40/90
            (135.0, true, 15.0), // shift = 1, frac = 40/90
            (225.0, true, 15.0), // shift = 2, frac = 40/90
            (315.0, true, 15.0), // shift = 3 == n - 1, frac = 40/90
            (50.0, true, 15.0),  // frac = 0.5 tie-break
            (50.0 + 1e-6, true, 15.0),
        ];
        for (rc, is_mirror, target) in cases {
            for method in [AzimMethod::Linear, AzimMethod::Nearest] {
                let plan = AzimRotatePlan::new(&azim, &[rc], &[is_mirror], target, method).unwrap();
                assert!(matches!(plan.kind, PlanKind::Uniform(_)));
                let got = plan.apply(&planes, 1, &[0]).unwrap();
                let exp = reference_rotate_row(&azim, 4, &src, rc, is_mirror, target, method);
                assert_close_or_nan(&got, &exp, 1e-12);
            }
        }
    }

    #[test]
    fn nan_center_and_exact_hit_nan_isolation() {
        let azim = [0.0, 90.0, 180.0, 270.0];
        let src = [1.0, f64::NAN, 3.0, 4.0];
        let planes = StridedPlanes::from_contiguous(&src, 1, 4).unwrap();

        // NaN center -> all NaN output
        let nan_plan =
            AzimRotatePlan::new(&azim, &[f64::NAN], &[false], 0.0, AzimMethod::Linear).unwrap();
        let got_nan = nan_plan.apply(&planes, 1, &[0]).unwrap();
        assert!(got_nan.iter().all(|v| v.is_nan()));

        // Exact hit within SNAP_TOL must NOT bleed NaN from neighbor in Uniform Linear
        let plan_u =
            AzimRotatePlan::new(&azim, &[180.0 + 1e-13], &[false], 0.0, AzimMethod::Linear)
                .unwrap();
        let got_u = plan_u.apply(&planes, 1, &[0]).unwrap();
        assert_close_or_nan(&got_u, &[3.0, 4.0, 1.0, f64::NAN], 1e-12);

        // Nearest neighbor also must NOT read the other neighbor
        let plan_n =
            AzimRotatePlan::new(&azim, &[15.0], &[false], 0.0, AzimMethod::Nearest).unwrap();
        let got_n = plan_n.apply(&planes, 1, &[0]).unwrap();
        assert_close_or_nan(&got_n, &[1.0, f64::NAN, 3.0, 4.0], 1e-12);

        // General path exact-hit / snap-tol NaN isolation from both sides of a NaN neighbor
        let azim_nu = [0.0, 60.0, 180.0, 270.0];
        for rc in [-1e-13, 1e-13] {
            let plan_g =
                AzimRotatePlan::new(&azim_nu, &[rc], &[false], 0.0, AzimMethod::Linear).unwrap();
            assert!(matches!(plan_g.kind, PlanKind::General(_)));
            let got_g = plan_g.apply(&planes, 1, &[0]).unwrap();
            assert_close_or_nan(&got_g, &[1.0, f64::NAN, 3.0, 4.0], 1e-12);
        }
    }

    #[test]
    fn nonuniform_closed_and_single_azim() {
        // Non-uniform periodic
        let azim_nu = [0.0, 30.0, 120.0, 250.0];
        let src_nu = [2.0, 5.0, 11.0, 19.0];
        let planes_nu = StridedPlanes::from_contiguous(&src_nu, 1, 4).unwrap();
        for (rc, is_mirror, target) in [(45.0, false, 10.0), (140.0, true, -20.0)] {
            for method in [AzimMethod::Linear, AzimMethod::Nearest] {
                let plan =
                    AzimRotatePlan::new(&azim_nu, &[rc], &[is_mirror], target, method).unwrap();
                assert!(matches!(plan.kind, PlanKind::General(_)));
                let got = plan.apply(&planes_nu, 1, &[0]).unwrap();
                let exp = reference_rotate_row(&azim_nu, 4, &src_nu, rc, is_mirror, target, method);
                assert_close_or_nan(&got, &exp, 1e-12);
            }
        }

        // Closed [0..360] endpoint preserves shape (..., nazim) with exact periodicity
        let azim_closed = [0.0, 90.0, 180.0, 270.0, 360.0];
        let src_closed = [10.0, 20.0, 30.0, 40.0, 10.0];
        let planes_closed = StridedPlanes::from_contiguous(&src_closed, 1, 5).unwrap();
        let plan_closed =
            AzimRotatePlan::new(&azim_closed, &[45.0], &[true], 0.0, AzimMethod::Linear).unwrap();
        assert!(matches!(plan_closed.kind, PlanKind::General(_)));
        let got_closed = plan_closed.apply(&planes_closed, 1, &[0]).unwrap();
        let exp_closed = reference_rotate_row(
            &azim_closed,
            4,
            &src_closed,
            45.0,
            true,
            0.0,
            AzimMethod::Linear,
        );
        assert_close_or_nan(&got_closed, &exp_closed, 1e-12);
        assert!((got_closed[0] - got_closed[4]).abs() <= 1e-12);

        // nazim = 1
        let azim_1 = [45.0];
        let src_1 = [42.0, -7.0];
        let planes_1 = StridedPlanes::from_contiguous(&src_1, 2, 1).unwrap();
        let plan_1 = AzimRotatePlan::new(
            &azim_1,
            &[123.0, f64::NAN],
            &[false, true],
            0.0,
            AzimMethod::Linear,
        )
        .unwrap();
        let got_1 = plan_1.apply(&planes_1, 1, &[0, 1]).unwrap();
        assert_eq!(got_1[0], 42.0);
        assert!(got_1[1].is_nan());
    }

    #[test]
    fn f32_strided_planes_and_apply_into() {
        let azim: Vec<f64> = (0..8).map(|i| -180.0 + i as f64 * 45.0).collect();
        let p0: Vec<f32> = (0..16).map(|i| i as f32 * 1.5).collect();
        let p1: Vec<f32> = (0..16).map(|i| 100.0 + i as f32 * 0.5).collect();
        let planes = StridedPlanes::from_planes(vec![&p0, &p1], 16).unwrap();

        let ref_cylind = [22.5, -67.5];
        let mirror = [false, true];
        let plan =
            AzimRotatePlan::new(&azim, &ref_cylind, &mirror, 10.0, AzimMethod::Linear).unwrap();
        let mut out = vec![0.0_f64; 32];
        plan.apply_into(&planes, 2, &[1, 0], &mut out).unwrap();

        for (outer, (src_plane, ic)) in [(&p0, 1usize), (&p1, 0usize)].into_iter().enumerate() {
            for r in 0..2 {
                let src_row: Vec<f64> = src_plane[r * 8..(r + 1) * 8]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let exp = reference_rotate_row(
                    &azim,
                    8,
                    &src_row,
                    ref_cylind[ic],
                    mirror[ic],
                    10.0,
                    AzimMethod::Linear,
                );
                let got = &out[(outer * 2 + r) * 8..(outer * 2 + r + 1) * 8];
                assert_close_or_nan(got, &exp, 1e-12);
            }
        }
    }

    #[test]
    fn parallel_execution_both_axis_shapes() {
        let nazim = 36;
        let azim: Vec<f64> = (0..nazim).map(|i| i as f64 * 10.0).collect();

        // Case 1: nouter = 1, nrows = 500 -> total = 18_000 >= PAR_THRESHOLD
        let nrows1 = 500;
        let data1: Vec<f64> = (0..nrows1 * nazim).map(|i| (i as f64) * 0.1).collect();
        let planes1 = StridedPlanes::from_contiguous(&data1, 1, nrows1 * nazim).unwrap();
        let plan1 = AzimRotatePlan::new(&azim, &[33.0], &[true], 5.0, AzimMethod::Linear).unwrap();
        let got1 = plan1.apply(&planes1, nrows1, &[0]).unwrap();
        for r in 0..nrows1 {
            let src_row = &data1[r * nazim..(r + 1) * nazim];
            let exp =
                reference_rotate_row(&azim, nazim, src_row, 33.0, true, 5.0, AzimMethod::Linear);
            assert_close_or_nan(&got1[r * nazim..(r + 1) * nazim], &exp, 1e-11);
        }

        // Case 2: nouter = 500, nrows = 2 -> total = 36_000 >= PAR_THRESHOLD
        let nouter2 = 500;
        let nrows2 = 2;
        let ref_c = [15.0, 127.0, f64::NAN, 290.0];
        let mirror = [false, true, false, true];
        let cmap: Vec<i32> = (0..nouter2).map(|o| (o % 4) as i32).collect();
        let data2: Vec<f64> = (0..nouter2 * nrows2 * nazim)
            .map(|i| ((i % 97) as f64) * 0.25)
            .collect();
        let planes2 = StridedPlanes::from_contiguous(&data2, nouter2, nrows2 * nazim).unwrap();
        let plan2 = AzimRotatePlan::new(&azim, &ref_c, &mirror, -12.0, AzimMethod::Linear).unwrap();
        let got2 = plan2.apply(&planes2, nrows2, &cmap).unwrap();
        for o in 0..nouter2 {
            let ic = cmap[o] as usize;
            for r in 0..nrows2 {
                let offset = (o * nrows2 + r) * nazim;
                let src_row = &data2[offset..offset + nazim];
                let exp = reference_rotate_row(
                    &azim,
                    nazim,
                    src_row,
                    ref_c[ic],
                    mirror[ic],
                    -12.0,
                    AzimMethod::Linear,
                );
                assert_close_or_nan(&got2[offset..offset + nazim], &exp, 1e-11);
            }
        }
    }

    #[test]
    fn error_validation() {
        assert!(matches!(
            AzimRotatePlan::new(&[0.0, 90.0], &[0.0], &[false], f64::NAN, AzimMethod::Linear),
            Err(CoreError::InvalidParameter(_))
        ));
        assert!(matches!(
            AzimRotatePlan::new(
                &[0.0, 90.0],
                &[0.0, 10.0],
                &[false],
                0.0,
                AzimMethod::Linear
            ),
            Err(CoreError::ShapeMismatch(_))
        ));
        assert!(matches!(
            AzimRotatePlan::new(&[], &[0.0], &[false], 0.0, AzimMethod::Linear),
            Err(CoreError::InvalidParameter(_))
        ));
        assert!(matches!(
            AzimRotatePlan::new(
                &[0.0, f64::INFINITY],
                &[0.0],
                &[false],
                0.0,
                AzimMethod::Linear
            ),
            Err(CoreError::InvalidParameter(_))
        ));
        assert!(matches!(
            AzimRotatePlan::new(
                &[0.0, 90.0, 90.0],
                &[0.0],
                &[false],
                0.0,
                AzimMethod::Linear
            ),
            Err(CoreError::InvalidParameter(_))
        ));
        assert!(matches!(
            AzimRotatePlan::new(
                &[0.0, 180.0, 361.0],
                &[0.0],
                &[false],
                0.0,
                AzimMethod::Linear
            ),
            Err(CoreError::InvalidParameter(_))
        ));

        let plan = AzimRotatePlan::new(
            &[0.0, 90.0, 180.0, 270.0],
            &[0.0],
            &[false],
            0.0,
            AzimMethod::Linear,
        )
        .unwrap();
        let data = [0.0_f64; 8];
        let bad_planes = StridedPlanes::from_contiguous(&data, 1, 8).unwrap();
        assert!(matches!(
            plan.apply(&bad_planes, 3, &[0]),
            Err(CoreError::ShapeMismatch(_))
        ));
        assert!(matches!(
            plan.apply(&bad_planes, 2, &[0, 0]),
            Err(CoreError::ShapeMismatch(_))
        ));
        assert!(matches!(
            plan.apply(&bad_planes, 2, &[1]),
            Err(CoreError::OutOfBounds(_))
        ));
        assert!(matches!(
            plan.apply(&bad_planes, 2, &[-1]),
            Err(CoreError::OutOfBounds(_))
        ));
        let mut short_out = [0.0_f64; 4];
        assert!(matches!(
            plan.apply_into(&bad_planes, 2, &[0], &mut short_out),
            Err(CoreError::ShapeMismatch(_))
        ));
    }
}
