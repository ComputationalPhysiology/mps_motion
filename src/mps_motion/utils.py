import logging
import os
import sys
import uuid
from typing import Callable, Optional, Sequence, Union

import dask
import dask.array as da
import numpy as np


logger = logging.getLogger(__name__)

try:
    from numba import jit, prange
except ImportError:
    msg = (
        "numba not found - Numba is just to speed up the motion tracking algorithm\n"
        "To install numba use: pip install numba"
    )
    logger.debug(msg)
    prange = range

    # Create a dummy decorator
    def jit(**params):
        def decorator(f):
            logger.warning(
                "You are trying to call a numba function, but numba is not installed",
            )

            def wrap(*args, **kwargs):
                return f(*args, **kwargs)

            return wrap

        return decorator


class ShapeError(RuntimeError):
    pass


class LoggerWrapper:
    """Simple wrapper around logger so that any logger
    can be used to log the progressbar"""

    def __init__(self, _logger: logging.Logger, level: int = logging.INFO) -> None:
        self._level = level
        self._logger_level = _logger.level

    def write(self, msg: str) -> None:
        if self._logger_level <= self._level:
            sys.stdout.write(msg)

    def flush(self) -> None:
        sys.stdout.flush()


def download_demo_data(path):
    print("Downloading data. Please wait...")
    link = "https://zenodo.org/records/13929568/files/Count00000_Point2C_ChannelBF_Seq0015.npy?download=1"
    import urllib.request
    import time

    urllib.request.urlretrieve(link, path)
    time.sleep(1.0)
    print("Done downloading data")


def stack_flows(
    func: Callable[..., np.ndarray],
    args: Sequence[tuple],
    batch_size: Optional[int] = None,
) -> np.ndarray:
    """Compute the optical flow of each frame and stack the flows along the
    third axis

    The result is the same as computing ``dask.delayed(func)(*a)`` for each
    ``a`` in ``args`` in parallel and stacking the results with
    ``np.stack(..., axis=2)``, but the flows are computed in batches that are
    written into a preallocated array, so that only one copy of the full result
    is held in memory.

    Parameters
    ----------
    func : Callable[..., np.ndarray]
        Function computing the flow of one frame, of shape (N, M, 2)
    args : Sequence[tuple]
        The arguments to ``func`` for each frame
    batch_size : int, optional
        Number of flows computed at the same time, by default twice the number
        of CPUs, and at least 32

    Returns
    -------
    np.ndarray
        The flows, of shape (N, M, T, 2), where T is the number of frames
    """
    if len(args) == 0:
        raise ValueError("need at least one array to stack")
    if batch_size is None:
        batch_size = max(32, 2 * (os.cpu_count() or 1))

    out: Optional[np.ndarray] = None
    for start in range(0, len(args), batch_size):
        tasks = [dask.delayed(func)(*a) for a in args[start : start + batch_size]]
        flows = dask.compute(*tasks)
        if out is None:
            first = flows[0]
            out = np.empty(first.shape[:2] + (len(args),) + first.shape[2:], dtype=first.dtype)
        for index, flow in enumerate(flows, start=start):
            out[:, :, index] = flow
    assert out is not None
    return out


def as_dask_array(array: np.ndarray) -> da.Array:
    """Wrap a numpy array in a dask array without copying it

    ``da.from_array`` copies its input, which temporarily doubles the memory
    use for large arrays. The returned array has the same chunks as
    ``da.from_array(array)``.

    Parameters
    ----------
    array : np.ndarray
        The array, which should not be modified afterwards

    Returns
    -------
    da.Array
        Dask array backed by ``array``
    """
    name = f"array-{uuid.uuid4().hex}"
    wrapped = da.from_delayed(
        dask.delayed(array, name=name),
        shape=array.shape,
        dtype=array.dtype,
    )
    chunks = da.core.normalize_chunks("auto", array.shape, dtype=array.dtype)
    return wrapped.rechunk(chunks)


def unmask(array, fill_value=0.0):
    """Take a mask array and fills
    it with the given fill value and
    return an regular numpy array
    """
    if isinstance(array, np.ma.MaskedArray):
        return array.filled(fill_value)
    return array


PathLike = Union[str, os.PathLike]
Array = Union[da.core.Array, np.ndarray]


def check_frame_dimensions(frames, reference_image):
    if not isinstance(frames, np.ndarray):
        frames = np.asanyarray(frames)
    if len(frames.shape) != 3:
        raise ShapeError(f"Expected frame to be 3 dimensional, got {frames.shape}")
    if len(reference_image.shape) != 2:
        raise ShapeError(
            f"Expected refernce image to be 2 dimensional, got {frames.shape}",
        )
    num_frames = frames.shape[-1]
    shape = reference_image.shape
    if frames.shape != (shape[0], shape[1], num_frames):
        msg = (
            "Shape mistmact between frames and reference image. "
            f"Got frames with shape {frames.shape}, and reference "
            f"image with shape {reference_image.shape}"
        )
        raise ShapeError(msg)

    return frames


class MPSData:
    def __init__(self, frames, time_stamps, info, pacing=None, metadata=None) -> None:
        self.frames = frames
        self.time_stamps = time_stamps
        self.info = info
        if pacing is None:
            pacing = np.zeros_like(time_stamps)
        self.pacing = pacing
        if metadata is None:
            metadata = {}
        self.metadata = metadata

    @property
    def size_x(self):
        return self.frames.shape[0]

    @property
    def size_y(self):
        return self.frames.shape[1]

    @property
    def num_frames(self):
        return self.frames.shape[2]

    @property
    def framerate(self):
        return int(1000 / np.mean(np.diff(self.time_stamps)))


def to_uint8(img):
    img_float = img.astype(float)
    return (256 * (img_float / max(img_float.max(), 1e-12))).astype(np.uint8)


def ca_transient(
    t: np.ndarray,
    tstart: float = 0.05,
    tau1: float = 0.05,
    tau2: float = 0.110,
    ca_diast: float = 0.0,
    ca_ampl: float = 1.0,
) -> np.ndarray:
    beta = (tau1 / tau2) ** (-1 / (tau1 / tau2 - 1)) - (tau1 / tau2) ** (-1 / (1 - tau2 / tau1))
    ca = np.zeros_like(t)

    ca[t <= tstart] = ca_diast

    ca[t > tstart] = (ca_ampl - ca_diast) / beta * (
        np.exp(-(t[t > tstart] - tstart) / tau1) - np.exp(-(t[t > tstart] - tstart) / tau2)
    ) + ca_diast
    return ca
