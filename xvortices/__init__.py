from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import Any

from .core import (
    load_cylind,
    project_to_cylind,
    rotate_cylind,
    storm_relative,
    track_motion,
)

try:
    __version__ = version("xvortices")
except PackageNotFoundError:
    __version__ = "0.3.1"

__author__ = "Qianye Su"
__email__ = "suqianye2000@gmail.com"

__all__ = [
    "load_cylind",
    "plot3D",
    "project_to_cylind",
    "rotate_cylind",
    "storm_relative",
    "track_motion",
]


def plot3D(*args: Any, **kwargs: Any) -> Any:
    """Import the optional Cartopy plotting helper only when it is used."""
    from .utils import plot3D as _plot3D

    return _plot3D(*args, **kwargs)
