"""Type stubs for the compiled Rust extension module ``xvortices._core``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[Any]

def cylind_coords(
    olon: NDArray[np.float64],
    olat: NDArray[np.float64],
    azim: NDArray[np.float64],
    radi: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def project(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    etas: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def project_indexed(
    u: FloatArray,
    v: FloatArray,
    etas: NDArray[np.float64],
    center_map: NDArray[np.int32],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def storm_relative(
    uc: NDArray[np.float64],
    vc: NDArray[np.float64],
    azim: NDArray[np.float64],
    uaz: NDArray[np.float64],
    vra: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def storm_relative_indexed(
    uc: NDArray[np.float64],
    vc: NDArray[np.float64],
    azim: NDArray[np.float64],
    uaz: FloatArray,
    vra: FloatArray,
    center_map: NDArray[np.int32],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

def interp_regular(
    data: FloatArray,
    lon0: float,
    dlon: float,
    lat0: float,
    dlat: float,
    center_map: NDArray[np.int32],
    target_lon: NDArray[np.float64],
    target_lat: NDArray[np.float64],
) -> NDArray[np.float64]: ...

def interp_regular_batch(
    arrays: Sequence[FloatArray],
    lon0: float,
    dlon: float,
    lat0: float,
    dlat: float,
    center_map: NDArray[np.int32],
    target_lon: NDArray[np.float64],
    target_lat: NDArray[np.float64],
) -> list[NDArray[np.float64]]: ...

def rotate_azim(
    data: FloatArray,
    azim: NDArray[np.float64],
    ref_cylind: NDArray[np.float64],
    mirror: NDArray[np.bool_],
    target_azim: float,
    method: str,
    center_map: NDArray[np.int32],
) -> NDArray[np.float64]: ...

def rotate_azim_batch(
    arrays: Sequence[FloatArray],
    azim: NDArray[np.float64],
    ref_cylind: NDArray[np.float64],
    mirror: NDArray[np.bool_],
    target_azim: float,
    method: str,
    center_map: NDArray[np.int32],
) -> list[NDArray[np.float64]]: ...
