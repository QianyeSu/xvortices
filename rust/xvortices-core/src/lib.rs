//! Pure-Rust computational kernels for cylindrical vortex coordinate transformations,
//! vector projections, storm-relative velocity decompositions, and regular-grid
//! bilinear interpolation.

pub mod coords;
pub mod interp;
pub mod rotate;
pub mod vector;

use std::fmt;

/// Element count threshold above which kernels switch from sequential execution
/// to Rayon parallel execution.
pub(crate) const PAR_THRESHOLD: usize = 16_384;

/// Degrees-to-radians conversion factor (`pi / 180`).
pub(crate) const DEG2RAD: f64 = std::f64::consts::PI / 180.0;

/// Radians-to-degrees conversion factor (`180 / pi`).
pub(crate) const RAD2DEG: f64 = 180.0 / std::f64::consts::PI;

/// Errors returned by `xvortices-core` computational routines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreError {
    /// Array rank or shape does not match expectations.
    ShapeMismatch(String),
    /// Index value in a mapping array falls outside valid bounds.
    OutOfBounds(String),
    /// Scalar parameter is invalid (e.g., zero or non-finite grid spacing).
    InvalidParameter(String),
    /// Size calculation overflowed addressable limits.
    Overflow(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch(msg)
            | Self::OutOfBounds(msg)
            | Self::InvalidParameter(msg)
            | Self::Overflow(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for CoreError {}

/// Floating-point scalar supported natively by `xvortices-core` array kernels.
pub trait FloatScalar: Copy + Send + Sync {
    /// Widens the scalar to `f64` for computation.
    fn to_f64(self) -> f64;
}

impl FloatScalar for f64 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}

impl FloatScalar for f32 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

/// Zero-copy view over `nouter` contiguous inner planes of fixed length `plane_len`.
///
/// Used both for fully contiguous buffers (`Contiguous`) and outer-strided arrays
/// whose inner planes are C-contiguous (`Planes`).
pub enum StridedPlanes<'a, T> {
    /// Single contiguous slice storing `nouter * plane_len` elements in row-major order.
    Contiguous {
        data: &'a [T],
        plane_len: usize,
        nouter: usize,
    },
    /// Collection of `nouter` borrowed inner slices, each of length `plane_len`.
    Planes {
        planes: Vec<&'a [T]>,
        plane_len: usize,
    },
}

impl<'a, T> StridedPlanes<'a, T> {
    /// Creates a contiguous `StridedPlanes` view after validating total length.
    pub fn from_contiguous(
        data: &'a [T],
        nouter: usize,
        plane_len: usize,
    ) -> Result<Self, CoreError> {
        let expected = checked_mul(nouter, plane_len, "array element count")?;
        if data.len() != expected {
            return Err(CoreError::ShapeMismatch(format!(
                "expected {expected} elements for ({nouter}, {plane_len}), got {}",
                data.len()
            )));
        }
        Ok(Self::Contiguous {
            data,
            plane_len,
            nouter,
        })
    }

    /// Creates a `StridedPlanes` view from borrowed per-outer slices after validating lengths.
    pub fn from_planes(planes: Vec<&'a [T]>, plane_len: usize) -> Result<Self, CoreError> {
        for (idx, plane) in planes.iter().enumerate() {
            if plane.len() != plane_len {
                return Err(CoreError::ShapeMismatch(format!(
                    "plane {idx} has length {}, expected {plane_len}",
                    plane.len()
                )));
            }
        }
        Ok(Self::Planes { planes, plane_len })
    }

    /// Number of outer planes.
    #[inline(always)]
    pub fn nouter(&self) -> usize {
        match self {
            Self::Contiguous { nouter, .. } => *nouter,
            Self::Planes { planes, .. } => planes.len(),
        }
    }

    /// Number of elements in each inner plane.
    #[inline(always)]
    pub fn plane_len(&self) -> usize {
        match self {
            Self::Contiguous { plane_len, .. } | Self::Planes { plane_len, .. } => *plane_len,
        }
    }

    /// Returns the `outer`-th inner plane slice.
    #[inline(always)]
    pub fn plane(&self, outer: usize) -> &[T] {
        match self {
            Self::Contiguous {
                data, plane_len, ..
            } => {
                let start = outer * *plane_len;
                &data[start..start + *plane_len]
            }
            Self::Planes { planes, .. } => planes[outer],
        }
    }
}

/// Multiplies two `usize` values, returning `CoreError::Overflow` on overflow.
#[inline]
pub(crate) fn checked_mul(a: usize, b: usize, context: &str) -> Result<usize, CoreError> {
    a.checked_mul(b)
        .ok_or_else(|| CoreError::Overflow(format!("size overflow computing {context}")))
}

/// Validates that `center_map` has length `nouter` and every entry is in `0..ncenter`.
pub(crate) fn validate_center_map(
    center_map: &[i32],
    nouter: usize,
    ncenter: usize,
) -> Result<(), CoreError> {
    if center_map.len() != nouter {
        return Err(CoreError::ShapeMismatch(format!(
            "center_map length ({}) does not match nouter ({nouter})",
            center_map.len()
        )));
    }
    for (idx, &center) in center_map.iter().enumerate() {
        if center < 0 || (center as usize) >= ncenter {
            return Err(CoreError::OutOfBounds(format!(
                "center_map[{idx}] = {center} is out of bounds for ncenter = {ncenter}"
            )));
        }
    }
    Ok(())
}
