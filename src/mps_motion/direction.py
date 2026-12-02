"""Direction of contraction

The magnitude of the displacement discards the direction of the motion. This
module characterizes the direction instead: the principal axis of the motion and
how uniaxial it is, and the signed strain along and across that axis.

The displacement follows the image convention used by the optical flow
algorithms: component 0 is the displacement along x (columns, axis 1) and
component 1 along y (rows, axis 0). Angles are given in degrees from the x-axis.
"""

import logging
from typing import NamedTuple, Optional, Tuple

import numpy as np

from . import frame_sequence as fs

logger = logging.getLogger(__name__)


class AxialStrain(NamedTuple):
    axial: np.ndarray
    transverse: np.ndarray
    drift: np.ndarray


class DirectionAnalysis(NamedTuple):
    angle: float
    anisotropy: float
    axial: np.ndarray
    transverse: np.ndarray
    drift: np.ndarray
    mask: np.ndarray
    peak_index: int


def tissue_mask(u: np.ndarray, threshold: float = 0.3) -> np.ndarray:
    """Pixels where the tissue moves

    Parameters
    ----------
    u : np.ndarray
        Displacement of shape (rows, columns, time, 2)
    threshold : float, optional
        Pixels whose maximum displacement over time exceeds ``threshold`` times
        the 99th percentile of the maximum displacement are included,
        by default 0.3

    Returns
    -------
    np.ndarray
        Boolean mask of shape (rows, columns)
    """
    u_max = np.linalg.norm(u, axis=-1).max(axis=2)
    return u_max > threshold * np.percentile(u_max, 99)


def principal_axis(
    u: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    r"""Principal axis of a displacement field

    The axis is the leading eigenvector of the second moment tensor
    :math:`M = \langle \mathbf{u} \mathbf{u}^T \rangle` of the displacement
    vectors, and the anisotropy is :math:`(\lambda_1 - \lambda_2) /
    (\lambda_1 + \lambda_2)`, where :math:`\lambda_1 \geq \lambda_2` are the
    eigenvalues of :math:`M`. The anisotropy is 1 if all vectors are parallel
    and 0 if there is no preferred direction.

    Parameters
    ----------
    u : np.ndarray
        Displacement at one time point, of shape (rows, columns, 2)
    mask : np.ndarray, optional
        Boolean mask of shape (rows, columns) with the pixels to include,
        by default all pixels

    Returns
    -------
    Tuple[float, float]
        The angle of the axis in degrees, in the interval (-90, 90], and the
        anisotropy
    """
    vectors = u[mask] if mask is not None else u.reshape(-1, 2)
    M = vectors.T @ vectors / len(vectors)
    eigenvalues, eigenvectors = np.linalg.eigh(M)
    axis = eigenvectors[:, 1]
    if axis[0] < 0 or (axis[0] == 0 and axis[1] < 0):
        axis = -axis
    angle = float(np.degrees(np.arctan2(axis[1], axis[0])))
    anisotropy = float((eigenvalues[1] - eigenvalues[0]) / (eigenvalues[1] + eigenvalues[0]))
    return angle, anisotropy


def axial_strain(
    u: np.ndarray,
    dx: float,
    angle: float,
    mask: Optional[np.ndarray] = None,
) -> AxialStrain:
    r"""Signed strain along and across an axis

    The displacement along the axis is fitted with a linear function of the
    position :math:`s` along the axis, :math:`u_{\parallel}(s, t) = a(t) +
    \varepsilon(t) s`, using least squares over the pixels in the mask. The slope
    :math:`\varepsilon(t)` is the axial strain (negative when the tissue
    shortens) and the intercept :math:`a(t)` is the rigid drift of the tissue
    along the axis. The transverse strain is obtained in the same way from the
    displacement across the axis.

    Parameters
    ----------
    u : np.ndarray
        Displacement of shape (rows, columns, time, 2)
    dx : float
        Distance between pixels, in the same unit as the displacement
    angle : float
        Angle of the axis in degrees from the x-axis
    mask : np.ndarray, optional
        Boolean mask of shape (rows, columns) with the pixels to include,
        by default all pixels

    Returns
    -------
    AxialStrain
        Axial strain, transverse strain and drift along the axis over time
    """
    if mask is None:
        mask = np.ones(u.shape[:2], dtype=bool)
    rows, cols = np.nonzero(mask)
    position = np.stack([cols, rows], axis=-1) * dx
    position = position - position.mean(axis=0)

    a = np.radians(angle)
    e1 = np.array([np.cos(a), np.sin(a)])
    e2 = np.array([-np.sin(a), np.cos(a)])

    vectors = u[mask]  # shape (pixels, time, 2)
    coefficients = []
    for e in (e1, e2):
        A = np.stack([np.ones(len(position)), position @ e], axis=1)
        coef, *_ = np.linalg.lstsq(A, vectors @ e, rcond=None)
        coefficients.append(coef)

    return AxialStrain(
        axial=coefficients[0][1],
        transverse=coefficients[1][1],
        drift=coefficients[0][0],
    )


def analyze_direction(
    u: fs.VectorFrameSequence,
    threshold: float = 0.3,
) -> DirectionAnalysis:
    """Direction of contraction of a displacement field

    The tissue is identified with :func:`tissue_mask`, the principal axis is
    computed at the time of maximum mean displacement within the tissue, and
    the strain along and across this axis is computed for all time points.

    Parameters
    ----------
    u : fs.VectorFrameSequence
        Displacement, e.g. from :meth:`OpticalFlow.get_displacements`
    threshold : float, optional
        Threshold for the tissue mask, see :func:`tissue_mask`, by default 0.3

    Returns
    -------
    DirectionAnalysis
        The angle and anisotropy of the principal axis, the strains and drift
        along the axis, the tissue mask and the index of the time point used to
        find the axis
    """
    # The stored displacement is scaled by 1 / scale (see FrameSequence)
    array = u.array_np * u.scale
    mask = tissue_mask(array, threshold=threshold)
    peak_index = int(np.argmax(np.linalg.norm(array[mask], axis=-1).mean(axis=0)))
    angle, anisotropy = principal_axis(array[:, :, peak_index], mask=mask)
    strain = axial_strain(array, dx=u.dx, angle=angle, mask=mask)
    logger.debug(f"Principal axis {angle:.1f} degrees, anisotropy {anisotropy:.2f}")
    return DirectionAnalysis(
        angle=angle,
        anisotropy=anisotropy,
        axial=strain.axial,
        transverse=strain.transverse,
        drift=strain.drift,
        mask=mask,
        peak_index=peak_index,
    )
