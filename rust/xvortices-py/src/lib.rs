//! Python bindings (`xvortices._core`) exposing `xvortices-core` via PyO3 and NumPy.

use std::borrow::Cow;

use numpy::ndarray::{Array, Dimension, Ix2, Ix3, IxDyn};
use numpy::{
    Element, PyArray, PyArray2, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use xvortices_core::interp::RegularStencil;
use xvortices_core::rotate::{AzimMethod, AzimRotatePlan};
use xvortices_core::{coords, vector, CoreError, FloatScalar, StridedPlanes};

fn map_core_err(err: CoreError) -> PyErr {
    match err {
        CoreError::Overflow(msg) => PyOverflowError::new_err(msg),
        CoreError::ShapeMismatch(msg)
        | CoreError::OutOfBounds(msg)
        | CoreError::InvalidParameter(msg) => PyValueError::new_err(msg),
    }
}

fn borrow_contiguous<'a, T: Element + Copy>(
    arr: &'a PyReadonlyArrayDyn<'_, T>,
) -> PyResult<Cow<'a, [T]>> {
    if arr.is_aligned() && arr.is_c_contiguous() {
        if let Ok(slice) = arr.as_slice() {
            return Ok(Cow::Borrowed(slice));
        }
    }
    if arr.is_aligned() {
        return Ok(Cow::Owned(arr.as_array().iter().copied().collect()));
    }
    let aligned = arr.cast_array::<T>(false)?;
    let data = aligned
        .readonly()
        .as_slice()
        .map_err(|err| PyValueError::new_err(err.to_string()))?
        .to_vec();
    Ok(Cow::Owned(data))
}

enum PlanesSource<'a, T> {
    Borrowed(StridedPlanes<'a, T>),
    Owned {
        data: Vec<T>,
        nouter: usize,
        plane_len: usize,
    },
}

impl<'a, T> PlanesSource<'a, T> {
    fn as_planes(&self) -> Result<StridedPlanes<'_, T>, CoreError> {
        match self {
            Self::Borrowed(planes) => match planes {
                StridedPlanes::Contiguous {
                    data,
                    plane_len,
                    nouter,
                } => Ok(StridedPlanes::Contiguous {
                    data,
                    plane_len: *plane_len,
                    nouter: *nouter,
                }),
                StridedPlanes::Planes { planes, plane_len } => Ok(StridedPlanes::Planes {
                    planes: planes.clone(),
                    plane_len: *plane_len,
                }),
            },
            Self::Owned {
                data,
                nouter,
                plane_len,
            } => StridedPlanes::from_contiguous(data, *nouter, *plane_len),
        }
    }
}

fn prepare_planes<'a, T: Element + Copy>(
    arr: &'a PyReadonlyArrayDyn<'_, T>,
    nouter: usize,
    plane_len: usize,
) -> PyResult<PlanesSource<'a, T>> {
    if nouter == 0 || plane_len == 0 {
        let planes =
            StridedPlanes::from_contiguous(&[], nouter, plane_len).map_err(map_core_err)?;
        return Ok(PlanesSource::Borrowed(planes));
    }

    if arr.is_aligned() {
        if arr.is_c_contiguous() {
            if let Ok(slice) = arr.as_slice() {
                let planes = StridedPlanes::from_contiguous(slice, nouter, plane_len)
                    .map_err(map_core_err)?;
                return Ok(PlanesSource::Borrowed(planes));
            }
        }

        let view = arr.as_array();
        let shape = view.shape();
        let strides = view.strides();
        let inner_contig = match view.ndim() {
            2 => shape[1] <= 1 || strides[1] == 1,
            3 => {
                (shape[2] <= 1 || strides[2] == 1)
                    && (shape[1] <= 1 || strides[1] == shape[2] as isize)
            }
            _ => false,
        };
        if inner_contig {
            let base_ptr = view.as_ptr();
            let outer_stride = strides[0];
            let mut planes = Vec::with_capacity(nouter);
            for i in 0..nouter {
                // SAFETY: `arr` is aligned and immutably borrowed for `'a`, `inner_contig` guarantees
                // each inner plane of `plane_len` elements is contiguous in memory, and `i < nouter`.
                let slice = unsafe {
                    std::slice::from_raw_parts(
                        base_ptr.offset(i as isize * outer_stride),
                        plane_len,
                    )
                };
                planes.push(slice);
            }
            let strided = StridedPlanes::from_planes(planes, plane_len).map_err(map_core_err)?;
            return Ok(PlanesSource::Borrowed(strided));
        }

        let data: Vec<T> = view.iter().copied().collect();
        return Ok(PlanesSource::Owned {
            data,
            nouter,
            plane_len,
        });
    }

    let aligned = arr.cast_array::<T>(false)?;
    let data = aligned
        .readonly()
        .as_slice()
        .map_err(|err| PyValueError::new_err(err.to_string()))?
        .to_vec();
    Ok(PlanesSource::Owned {
        data,
        nouter,
        plane_len,
    })
}

enum FloatArrayDyn<'py> {
    F64(PyReadonlyArrayDyn<'py, f64>),
    F32(PyReadonlyArrayDyn<'py, f32>),
}

impl<'py> FloatArrayDyn<'py> {
    fn extract(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
            return Ok(Self::F64(arr));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
            return Ok(Self::F32(arr));
        }
        Err(PyTypeError::new_err(format!(
            "{name} must be a float64 or float32 NumPy array"
        )))
    }

    fn shape(&self) -> &[usize] {
        match self {
            Self::F64(a) => a.shape(),
            Self::F32(a) => a.shape(),
        }
    }
}

enum PreparedFloatPlanes<'a> {
    F64(PlanesSource<'a, f64>),
    F32(PlanesSource<'a, f32>),
}

impl<'a> PreparedFloatPlanes<'a> {
    fn prepare(arr: &'a FloatArrayDyn<'_>, nouter: usize, plane_len: usize) -> PyResult<Self> {
        match arr {
            FloatArrayDyn::F64(a) => Ok(Self::F64(prepare_planes(a, nouter, plane_len)?)),
            FloatArrayDyn::F32(a) => Ok(Self::F32(prepare_planes(a, nouter, plane_len)?)),
        }
    }
}

fn vec_to_pyarray<'py, D: Dimension>(
    py: Python<'py>,
    data: Vec<f64>,
    dims: D,
) -> PyResult<Bound<'py, PyArray<f64, D>>> {
    let arr =
        Array::from_shape_vec(dims, data).map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(PyArray::from_owned_array(py, arr))
}

fn validate_1d_f64<'py>(arr: &PyReadonlyArrayDyn<'py, f64>, fn_name: &str) -> PyResult<()> {
    if arr.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{fn_name} expects 1D float64 inputs, got {}D",
            arr.ndim()
        )));
    }
    Ok(())
}

/// Computes cylindrical sampling longitudes, latitudes (degrees), and local angle `etas` (radians).
#[pyfunction]
fn cylind_coords<'py>(
    py: Python<'py>,
    olon: PyReadonlyArrayDyn<'py, f64>,
    olat: PyReadonlyArrayDyn<'py, f64>,
    azim: PyReadonlyArrayDyn<'py, f64>,
    radi: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<(
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray3<f64>>,
)> {
    validate_1d_f64(&olon, "cylind_coords")?;
    validate_1d_f64(&olat, "cylind_coords")?;
    validate_1d_f64(&azim, "cylind_coords")?;
    validate_1d_f64(&radi, "cylind_coords")?;

    let olon_s = borrow_contiguous(&olon)?;
    let olat_s = borrow_contiguous(&olat)?;
    let azim_s = borrow_contiguous(&azim)?;
    let radi_s = borrow_contiguous(&radi)?;

    if olon_s.len() != olat_s.len() {
        return Err(PyValueError::new_err(
            "olon and olat must have the same size",
        ));
    }

    let ncenter = olon_s.len();
    let nradi = radi_s.len();
    let nazim = azim_s.len();

    let (lons, lats, etas) = py
        .detach(|| coords::cylind_coords(&olon_s, &olat_s, &azim_s, &radi_s))
        .map_err(map_core_err)?;

    let dims = Ix3(ncenter, nradi, nazim);
    Ok((
        vec_to_pyarray(py, lons, dims)?,
        vec_to_pyarray(py, lats, dims)?,
        vec_to_pyarray(py, etas, dims)?,
    ))
}

/// Projects zonal/meridional `(u, v)` vectors onto azimuthal/radial `(uaz, vra)` vectors.
#[pyfunction]
fn project<'py>(
    py: Python<'py>,
    u: PyReadonlyArrayDyn<'py, f64>,
    v: PyReadonlyArrayDyn<'py, f64>,
    etas: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>)> {
    let out_shape = u.shape().to_vec();
    let u_s = borrow_contiguous(&u)?;
    let v_s = borrow_contiguous(&v)?;
    let etas_s = borrow_contiguous(&etas)?;

    if u_s.len() != v_s.len() || u_s.len() != etas_s.len() {
        return Err(PyValueError::new_err(
            "input arrays must have the same size",
        ));
    }

    let (uaz, vra) = py
        .detach(|| vector::project(&u_s, &v_s, &etas_s))
        .map_err(map_core_err)?;

    let dims = IxDyn(&out_shape);
    Ok((
        vec_to_pyarray(py, uaz, dims.clone())?,
        vec_to_pyarray(py, vra, dims)?,
    ))
}

/// Projects 2D `(nouter, ntarget)` fields `(u, v)` (`f64` or `f32`) onto cylindrical vectors
/// using `(ncenter, ntarget)` `etas` indexed via `center_map`.
#[pyfunction]
fn project_indexed<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    etas: PyReadonlyArrayDyn<'py, f64>,
    center_map: PyReadonlyArrayDyn<'py, i32>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let u_arr = FloatArrayDyn::extract(u, "u")?;
    let v_arr = FloatArrayDyn::extract(v, "v")?;
    let u_shape = u_arr.shape();
    let v_shape = v_arr.shape();
    let eta_shape = etas.shape();

    if u_shape.len() != 2 || v_shape.len() != 2 || eta_shape.len() != 2 || center_map.ndim() != 1 {
        return Err(PyValueError::new_err(
            "project_indexed expects 2D u/v/etas and 1D center_map",
        ));
    }
    if u_shape != v_shape || u_shape[1] != eta_shape[1] {
        return Err(PyValueError::new_err(
            "project_indexed input dimensions are inconsistent",
        ));
    }

    let nouter = u_shape[0];
    let ntarget = u_shape[1];
    let ncenter = eta_shape[0];

    let etas_s = borrow_contiguous(&etas)?;
    let cmap_s = borrow_contiguous(&center_map)?;
    let u_prep = PreparedFloatPlanes::prepare(&u_arr, nouter, ntarget)?;
    let v_prep = PreparedFloatPlanes::prepare(&v_arr, nouter, ntarget)?;

    let run_pair = |u_src: &PreparedFloatPlanes<'_>,
                    v_src: &PreparedFloatPlanes<'_>|
     -> Result<(Vec<f64>, Vec<f64>), CoreError> {
        match (u_src, v_src) {
            (PreparedFloatPlanes::F64(us), PreparedFloatPlanes::F64(vs)) => {
                let up = us.as_planes()?;
                let vp = vs.as_planes()?;
                vector::project_indexed(&up, &vp, &etas_s, ncenter, ntarget, &cmap_s)
            }
            (PreparedFloatPlanes::F32(us), PreparedFloatPlanes::F32(vs)) => {
                let up = us.as_planes()?;
                let vp = vs.as_planes()?;
                vector::project_indexed(&up, &vp, &etas_s, ncenter, ntarget, &cmap_s)
            }
            (PreparedFloatPlanes::F64(us), PreparedFloatPlanes::F32(vs)) => {
                let up = us.as_planes()?;
                let vp = vs.as_planes()?;
                vector::project_indexed(&up, &vp, &etas_s, ncenter, ntarget, &cmap_s)
            }
            (PreparedFloatPlanes::F32(us), PreparedFloatPlanes::F64(vs)) => {
                let up = us.as_planes()?;
                let vp = vs.as_planes()?;
                vector::project_indexed(&up, &vp, &etas_s, ncenter, ntarget, &cmap_s)
            }
        }
    };

    let (uaz, vra) = py
        .detach(|| run_pair(&u_prep, &v_prep))
        .map_err(map_core_err)?;

    let dims = Ix2(nouter, ntarget);
    Ok((
        vec_to_pyarray(py, uaz, dims)?,
        vec_to_pyarray(py, vra, dims)?,
    ))
}

/// Removes storm translation `(uc, vc)` from cylindrical `(uaz, vra)` components.
#[pyfunction]
fn storm_relative<'py>(
    py: Python<'py>,
    uc: PyReadonlyArrayDyn<'py, f64>,
    vc: PyReadonlyArrayDyn<'py, f64>,
    azim: PyReadonlyArrayDyn<'py, f64>,
    uaz: PyReadonlyArrayDyn<'py, f64>,
    vra: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>)> {
    let out_shape = uaz.shape().to_vec();
    let uc_s = borrow_contiguous(&uc)?;
    let vc_s = borrow_contiguous(&vc)?;
    let azim_s = borrow_contiguous(&azim)?;
    let uaz_s = borrow_contiguous(&uaz)?;
    let vra_s = borrow_contiguous(&vra)?;

    let n = uaz_s.len();
    if uc_s.len() != n || vc_s.len() != n || azim_s.len() != n || vra_s.len() != n {
        return Err(PyValueError::new_err(
            "input arrays must have the same size",
        ));
    }

    let (uaz_rel, vra_rel) = py
        .detach(|| vector::storm_relative(&uc_s, &vc_s, &azim_s, &uaz_s, &vra_s))
        .map_err(map_core_err)?;

    let dims = IxDyn(&out_shape);
    Ok((
        vec_to_pyarray(py, uaz_rel, dims.clone())?,
        vec_to_pyarray(py, vra_rel, dims)?,
    ))
}

/// Removes storm translation `(uc, vc)` of length `ncenter` from 3D `(nouter, nradi, nazim)`
/// cylindrical components `(uaz, vra)` (`f64` or `f32`) indexed via `center_map`.
#[pyfunction]
fn storm_relative_indexed<'py>(
    py: Python<'py>,
    uc: PyReadonlyArrayDyn<'py, f64>,
    vc: PyReadonlyArrayDyn<'py, f64>,
    azim: PyReadonlyArrayDyn<'py, f64>,
    uaz: &Bound<'py, PyAny>,
    vra: &Bound<'py, PyAny>,
    center_map: PyReadonlyArrayDyn<'py, i32>,
) -> PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>)> {
    validate_1d_f64(&uc, "storm_relative_indexed")?;
    validate_1d_f64(&vc, "storm_relative_indexed")?;
    validate_1d_f64(&azim, "storm_relative_indexed")?;
    if center_map.ndim() != 1 {
        return Err(PyValueError::new_err(
            "storm_relative_indexed expects 1D center_map",
        ));
    }

    let uaz_arr = FloatArrayDyn::extract(uaz, "uaz")?;
    let vra_arr = FloatArrayDyn::extract(vra, "vra")?;
    let u_shape = uaz_arr.shape();
    let v_shape = vra_arr.shape();
    if u_shape.len() != 3 || v_shape.len() != 3 {
        return Err(PyValueError::new_err(
            "storm_relative_indexed expects 3D uaz and vra",
        ));
    }
    if u_shape != v_shape {
        return Err(PyValueError::new_err(
            "uaz and vra must have the same shape",
        ));
    }

    let nouter = u_shape[0];
    let nradi = u_shape[1];
    let nazim = u_shape[2];
    let plane_len = checked_plane_len(nradi, nazim, "nradi * nazim")?;

    let uc_s = borrow_contiguous(&uc)?;
    let vc_s = borrow_contiguous(&vc)?;
    let azim_s = borrow_contiguous(&azim)?;
    let cmap_s = borrow_contiguous(&center_map)?;
    let uaz_prep = PreparedFloatPlanes::prepare(&uaz_arr, nouter, plane_len)?;
    let vra_prep = PreparedFloatPlanes::prepare(&vra_arr, nouter, plane_len)?;

    let run_pair = |u_src: &PreparedFloatPlanes<'_>,
                    v_src: &PreparedFloatPlanes<'_>|
     -> Result<(Vec<f64>, Vec<f64>), CoreError> {
        match (u_src, v_src) {
            (PreparedFloatPlanes::F64(us), PreparedFloatPlanes::F64(vs)) => {
                let up = us.as_planes()?;
                let vp = vs.as_planes()?;
                vector::storm_relative_indexed(
                    &uc_s, &vc_s, &azim_s, &up, &vp, nradi, nazim, &cmap_s,
                )
            }
            (PreparedFloatPlanes::F32(us), PreparedFloatPlanes::F32(vs)) => {
                let up = us.as_planes()?;
                let vp = vs.as_planes()?;
                vector::storm_relative_indexed(
                    &uc_s, &vc_s, &azim_s, &up, &vp, nradi, nazim, &cmap_s,
                )
            }
            (PreparedFloatPlanes::F64(us), PreparedFloatPlanes::F32(vs)) => {
                let up = us.as_planes()?;
                let vp = vs.as_planes()?;
                vector::storm_relative_indexed(
                    &uc_s, &vc_s, &azim_s, &up, &vp, nradi, nazim, &cmap_s,
                )
            }
            (PreparedFloatPlanes::F32(us), PreparedFloatPlanes::F64(vs)) => {
                let up = us.as_planes()?;
                let vp = vs.as_planes()?;
                vector::storm_relative_indexed(
                    &uc_s, &vc_s, &azim_s, &up, &vp, nradi, nazim, &cmap_s,
                )
            }
        }
    };

    let (uaz_rel, vra_rel) = py
        .detach(|| run_pair(&uaz_prep, &vra_prep))
        .map_err(map_core_err)?;

    let dims = Ix3(nouter, nradi, nazim);
    Ok((
        vec_to_pyarray(py, uaz_rel, dims)?,
        vec_to_pyarray(py, vra_rel, dims)?,
    ))
}

fn checked_plane_len(nrows: usize, ncols: usize, ctx: &str) -> PyResult<usize> {
    nrows
        .checked_mul(ncols)
        .ok_or_else(|| PyOverflowError::new_err(format!("size overflow computing {ctx}")))
}

fn extract_uniform_3d_batch<'py>(
    py: Python<'py>,
    arrays: Vec<Py<PyAny>>,
) -> PyResult<(Vec<FloatArrayDyn<'py>>, [usize; 3])> {
    if arrays.is_empty() {
        return Err(PyValueError::new_err("arrays must not be empty"));
    }

    let mut extracted = Vec::with_capacity(arrays.len());
    for (idx, obj) in arrays.into_iter().enumerate() {
        let bound = obj.into_bound(py);
        let arr = FloatArrayDyn::extract(&bound, &format!("arrays[{idx}]"))?;
        if arr.shape().len() != 3 {
            return Err(PyValueError::new_err(format!("arrays[{idx}] must be 3D")));
        }
        extracted.push(arr);
    }

    let first_shape = extracted[0].shape();
    let ref_shape = [first_shape[0], first_shape[1], first_shape[2]];
    for (idx, arr) in extracted.iter().enumerate().skip(1) {
        if arr.shape() != ref_shape {
            return Err(PyValueError::new_err(format!(
                "arrays[{idx}] shape {:?} does not match arrays[0] shape {:?}",
                arr.shape(),
                ref_shape
            )));
        }
    }

    Ok((extracted, ref_shape))
}

fn prepare_batch_planes<'a>(
    extracted: &'a [FloatArrayDyn<'_>],
    nouter: usize,
    plane_len: usize,
) -> PyResult<Vec<PreparedFloatPlanes<'a>>> {
    let mut prepared = Vec::with_capacity(extracted.len());
    for arr in extracted {
        prepared.push(PreparedFloatPlanes::prepare(arr, nouter, plane_len)?);
    }
    Ok(prepared)
}

fn vecs_to_pyarrays<'py, D: Dimension + Clone>(
    py: Python<'py>,
    results: Vec<Vec<f64>>,
    dims: D,
) -> PyResult<Vec<Bound<'py, PyArray<f64, D>>>> {
    let mut py_outputs = Vec::with_capacity(results.len());
    for res in results {
        py_outputs.push(vec_to_pyarray(py, res, dims.clone())?);
    }
    Ok(py_outputs)
}

fn validate_interp_targets<'py>(
    center_map: &PyReadonlyArrayDyn<'py, i32>,
    target_lon: &PyReadonlyArrayDyn<'py, f64>,
    target_lat: &PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<(usize, usize)> {
    if center_map.ndim() != 1 || target_lon.ndim() != 2 || target_lat.ndim() != 2 {
        return Err(PyValueError::new_err(
            "interp_regular expects 1D center_map and 2D target_lon/target_lat",
        ));
    }
    if target_lon.shape() != target_lat.shape() {
        return Err(PyValueError::new_err(
            "target_lon and target_lat must have the same shape",
        ));
    }
    Ok((target_lon.shape()[0], target_lon.shape()[1]))
}

fn run_stencil_interp<T: FloatScalar>(
    stencil: &RegularStencil,
    planes: &PlanesSource<'_, T>,
    center_map: &[i32],
) -> Result<Vec<f64>, CoreError> {
    let view = planes.as_planes()?;
    stencil.interp(&view, center_map)
}

/// Bilinearly interpolates a 3D `(nouter, nlat, nlon)` `f64`/`f32` array on a regular lat/lon grid.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn interp_regular<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    lon0: f64,
    dlon: f64,
    lat0: f64,
    dlat: f64,
    center_map: PyReadonlyArrayDyn<'py, i32>,
    target_lon: PyReadonlyArrayDyn<'py, f64>,
    target_lat: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let data_arr = FloatArrayDyn::extract(data, "data")?;
    let d_shape = data_arr.shape();
    if d_shape.len() != 3 {
        return Err(PyValueError::new_err(
            "interp_regular expects 3D data(nouter, nlat, nlon)",
        ));
    }

    let (ncenter, ntarget) = validate_interp_targets(&center_map, &target_lon, &target_lat)?;
    let nouter = d_shape[0];
    let nlat = d_shape[1];
    let nlon = d_shape[2];
    if center_map.len() != nouter {
        return Err(PyValueError::new_err(
            "interp_regular input dimensions are inconsistent",
        ));
    }

    let plane_len = checked_plane_len(nlat, nlon, "nlat * nlon")?;
    let cmap_s = borrow_contiguous(&center_map)?;
    let tlon_s = borrow_contiguous(&target_lon)?;
    let tlat_s = borrow_contiguous(&target_lat)?;
    let data_prep = PreparedFloatPlanes::prepare(&data_arr, nouter, plane_len)?;

    let out = py
        .detach(|| -> Result<Vec<f64>, CoreError> {
            let stencil = RegularStencil::new(
                nlat, nlon, lon0, dlon, lat0, dlat, &tlon_s, &tlat_s, ncenter, ntarget,
            )?;
            match &data_prep {
                PreparedFloatPlanes::F64(p) => run_stencil_interp(&stencil, p, &cmap_s),
                PreparedFloatPlanes::F32(p) => run_stencil_interp(&stencil, p, &cmap_s),
            }
        })
        .map_err(map_core_err)?;

    vec_to_pyarray(py, out, Ix2(nouter, ntarget))
}

/// Bilinearly interpolates a batch of 3D `(nouter, nlat, nlon)` `f64`/`f32` arrays using a
/// single shared `RegularStencil`.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn interp_regular_batch<'py>(
    py: Python<'py>,
    arrays: Vec<Py<PyAny>>,
    lon0: f64,
    dlon: f64,
    lat0: f64,
    dlat: f64,
    center_map: PyReadonlyArrayDyn<'py, i32>,
    target_lon: PyReadonlyArrayDyn<'py, f64>,
    target_lat: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
    let (ncenter, ntarget) = validate_interp_targets(&center_map, &target_lon, &target_lat)?;
    let cmap_s = borrow_contiguous(&center_map)?;
    let tlon_s = borrow_contiguous(&target_lon)?;
    let tlat_s = borrow_contiguous(&target_lat)?;

    if arrays.is_empty() {
        // Still validate grid parameters and center_map bounds on empty batch.
        if !lon0.is_finite()
            || !lat0.is_finite()
            || dlon == 0.0
            || !dlon.is_finite()
            || dlat == 0.0
            || !dlat.is_finite()
        {
            return Err(PyValueError::new_err(
                "lon0, lat0, dlon, and dlat must be finite with non-zero step",
            ));
        }
        return Ok(Vec::new());
    }

    let (extracted, [nouter, nlat, nlon]) = extract_uniform_3d_batch(py, arrays)?;
    if cmap_s.len() != nouter {
        return Err(PyValueError::new_err(
            "interp_regular_batch center_map length does not match nouter",
        ));
    }

    let plane_len = checked_plane_len(nlat, nlon, "nlat * nlon")?;
    let prepared = prepare_batch_planes(&extracted, nouter, plane_len)?;

    let results = py
        .detach(|| -> Result<Vec<Vec<f64>>, CoreError> {
            let stencil = RegularStencil::new(
                nlat, nlon, lon0, dlon, lat0, dlat, &tlon_s, &tlat_s, ncenter, ntarget,
            )?;
            let mut outputs = Vec::with_capacity(prepared.len());
            for item in &prepared {
                let res = match item {
                    PreparedFloatPlanes::F64(p) => run_stencil_interp(&stencil, p, &cmap_s)?,
                    PreparedFloatPlanes::F32(p) => run_stencil_interp(&stencil, p, &cmap_s)?,
                };
                outputs.push(res);
            }
            Ok(outputs)
        })
        .map_err(map_core_err)?;

    vecs_to_pyarrays(py, results, Ix2(nouter, ntarget))
}

fn parse_azim_method(method: &str) -> PyResult<AzimMethod> {
    match method {
        "linear" => Ok(AzimMethod::Linear),
        "nearest" => Ok(AzimMethod::Nearest),
        _ => Err(PyValueError::new_err(format!(
            "method must be 'linear' or 'nearest', got {method:?}"
        ))),
    }
}

fn validate_rotate_1d<'py>(
    azim: &PyReadonlyArrayDyn<'py, f64>,
    ref_cylind: &PyReadonlyArrayDyn<'py, f64>,
    mirror: &PyReadonlyArrayDyn<'py, bool>,
    center_map: &PyReadonlyArrayDyn<'py, i32>,
    fn_name: &str,
) -> PyResult<()> {
    validate_1d_f64(azim, fn_name)?;
    validate_1d_f64(ref_cylind, fn_name)?;
    if mirror.ndim() != 1 || center_map.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{fn_name} expects 1D mirror and center_map"
        )));
    }
    Ok(())
}

fn build_rotate_plan(
    azim: &[f64],
    ref_cylind: &[f64],
    mirror: &[bool],
    target_azim: f64,
    method: AzimMethod,
) -> PyResult<AzimRotatePlan> {
    AzimRotatePlan::new(azim, ref_cylind, mirror, target_azim, method).map_err(map_core_err)
}

fn run_rotate_plan<T: FloatScalar>(
    plan: &AzimRotatePlan,
    planes: &PlanesSource<'_, T>,
    nrows: usize,
    center_map: &[i32],
) -> Result<Vec<f64>, CoreError> {
    let view = planes.as_planes()?;
    plan.apply(&view, nrows, center_map)
}

/// Rotates a 3D `(nouter, nrows, nazim)` `f64`/`f32` array along the azimuthal axis.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn rotate_azim<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    azim: PyReadonlyArrayDyn<'py, f64>,
    ref_cylind: PyReadonlyArrayDyn<'py, f64>,
    mirror: PyReadonlyArrayDyn<'py, bool>,
    target_azim: f64,
    method: &str,
    center_map: PyReadonlyArrayDyn<'py, i32>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    validate_rotate_1d(&azim, &ref_cylind, &mirror, &center_map, "rotate_azim")?;
    let parsed_method = parse_azim_method(method)?;

    let data_arr = FloatArrayDyn::extract(data, "data")?;
    let d_shape = data_arr.shape();
    if d_shape.len() != 3 {
        return Err(PyValueError::new_err(
            "rotate_azim expects 3D data(nouter, nrows, nazim)",
        ));
    }

    let nouter = d_shape[0];
    let nrows = d_shape[1];
    let nazim = d_shape[2];

    let azim_s = borrow_contiguous(&azim)?;
    let ref_s = borrow_contiguous(&ref_cylind)?;
    let mirror_s = borrow_contiguous(&mirror)?;
    let cmap_s = borrow_contiguous(&center_map)?;

    if nazim != azim_s.len() {
        return Err(PyValueError::new_err(format!(
            "rotate_azim data last axis ({nazim}) does not match azim length ({})",
            azim_s.len()
        )));
    }
    if cmap_s.len() != nouter {
        return Err(PyValueError::new_err(format!(
            "rotate_azim center_map length ({}) does not match nouter ({nouter})",
            cmap_s.len()
        )));
    }

    let plane_len = checked_plane_len(nrows, nazim, "nrows * nazim")?;
    let data_prep = PreparedFloatPlanes::prepare(&data_arr, nouter, plane_len)?;

    let out = py.detach(|| -> PyResult<Vec<f64>> {
        let plan = build_rotate_plan(&azim_s, &ref_s, &mirror_s, target_azim, parsed_method)?;
        match &data_prep {
            PreparedFloatPlanes::F64(p) => run_rotate_plan(&plan, p, nrows, &cmap_s),
            PreparedFloatPlanes::F32(p) => run_rotate_plan(&plan, p, nrows, &cmap_s),
        }
        .map_err(map_core_err)
    })?;

    vec_to_pyarray(py, out, Ix3(nouter, nrows, nazim))
}

/// Rotates a batch of 3D `(nouter, nrows, nazim)` `f64`/`f32` arrays along the azimuthal axis
/// using a single shared `AzimRotatePlan`.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn rotate_azim_batch<'py>(
    py: Python<'py>,
    arrays: Vec<Py<PyAny>>,
    azim: PyReadonlyArrayDyn<'py, f64>,
    ref_cylind: PyReadonlyArrayDyn<'py, f64>,
    mirror: PyReadonlyArrayDyn<'py, bool>,
    target_azim: f64,
    method: &str,
    center_map: PyReadonlyArrayDyn<'py, i32>,
) -> PyResult<Vec<Bound<'py, PyArray3<f64>>>> {
    validate_rotate_1d(
        &azim,
        &ref_cylind,
        &mirror,
        &center_map,
        "rotate_azim_batch",
    )?;
    let parsed_method = parse_azim_method(method)?;

    let azim_s = borrow_contiguous(&azim)?;
    let ref_s = borrow_contiguous(&ref_cylind)?;
    let mirror_s = borrow_contiguous(&mirror)?;
    let cmap_s = borrow_contiguous(&center_map)?;

    if arrays.is_empty() {
        py.detach(|| build_rotate_plan(&azim_s, &ref_s, &mirror_s, target_azim, parsed_method))?;
        return Ok(Vec::new());
    }

    let (extracted, [nouter, nrows, nazim]) = extract_uniform_3d_batch(py, arrays)?;

    if nazim != azim_s.len() {
        return Err(PyValueError::new_err(format!(
            "rotate_azim_batch data last axis ({nazim}) does not match azim length ({})",
            azim_s.len()
        )));
    }
    if cmap_s.len() != nouter {
        return Err(PyValueError::new_err(format!(
            "rotate_azim_batch center_map length ({}) does not match nouter ({nouter})",
            cmap_s.len()
        )));
    }

    let plane_len = checked_plane_len(nrows, nazim, "nrows * nazim")?;
    let prepared = prepare_batch_planes(&extracted, nouter, plane_len)?;

    let results = py.detach(|| -> PyResult<Vec<Vec<f64>>> {
        let plan = build_rotate_plan(&azim_s, &ref_s, &mirror_s, target_azim, parsed_method)?;
        let mut outputs = Vec::with_capacity(prepared.len());
        for item in &prepared {
            let res = match item {
                PreparedFloatPlanes::F64(p) => run_rotate_plan(&plan, p, nrows, &cmap_s),
                PreparedFloatPlanes::F32(p) => run_rotate_plan(&plan, p, nrows, &cmap_s),
            }
            .map_err(map_core_err)?;
            outputs.push(res);
        }
        Ok(outputs)
    })?;

    vecs_to_pyarrays(py, results, Ix3(nouter, nrows, nazim))
}

#[pymodule(name = "_core")]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cylind_coords, m)?)?;
    m.add_function(wrap_pyfunction!(project, m)?)?;
    m.add_function(wrap_pyfunction!(project_indexed, m)?)?;
    m.add_function(wrap_pyfunction!(storm_relative, m)?)?;
    m.add_function(wrap_pyfunction!(storm_relative_indexed, m)?)?;
    m.add_function(wrap_pyfunction!(interp_regular, m)?)?;
    m.add_function(wrap_pyfunction!(interp_regular_batch, m)?)?;
    m.add_function(wrap_pyfunction!(rotate_azim, m)?)?;
    m.add_function(wrap_pyfunction!(rotate_azim_batch, m)?)?;
    Ok(())
}
