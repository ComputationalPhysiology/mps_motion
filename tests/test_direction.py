import mps_motion as mt
import numpy as np
import pytest
from mps_motion import direction


def make_field(theta, eps, nu=None, drift=None, shape=(40, 60), dx=1.0):
    """Displacement field (image convention) with axial strain ``eps``,
    transverse strain ``nu`` and rigid drift ``drift`` (all arrays over time)
    along the axis at angle ``theta`` (degrees) from the x-axis (columns)."""
    eps = np.asarray(eps, dtype=float)
    nu = np.zeros_like(eps) if nu is None else np.asarray(nu, dtype=float)
    drift = np.zeros_like(eps) if drift is None else np.asarray(drift, dtype=float)
    rows, cols = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    pos = np.stack([cols * dx, rows * dx], axis=-1)
    pos = pos - pos.mean(axis=(0, 1))
    a = np.radians(theta)
    e1 = np.array([np.cos(a), np.sin(a)])
    e2 = np.array([-np.sin(a), np.cos(a)])
    s = pos @ e1
    r = pos @ e2
    u = (s[..., None] * eps + drift)[..., None] * e1 + (r[..., None] * nu)[..., None] * e2
    return u  # shape (rows, cols, time, 2)


@pytest.mark.parametrize("theta", [0.0, 30.0, -45.0, 80.0])
def test_principal_axis_of_uniaxial_contraction(theta):
    u = make_field(theta, eps=[-0.01])[:, :, 0]

    angle, anisotropy = direction.principal_axis(u)

    assert np.isclose(angle, theta)
    assert np.isclose(anisotropy, 1.0)


def test_principal_axis_of_isotropic_contraction_has_no_anisotropy():
    u = make_field(0.0, eps=[-0.01], nu=[-0.01], shape=(50, 50))[:, :, 0]

    _, anisotropy = direction.principal_axis(u)

    assert np.isclose(anisotropy, 0.0, atol=1e-12)


def test_principal_axis_only_uses_masked_pixels():
    u = make_field(0.0, eps=[-0.01])[:, :, 0]
    # Pixels outside the mask move along y and would dominate otherwise
    mask = np.zeros(u.shape[:2], dtype=bool)
    mask[:, :30] = True
    u[~mask] = [0.0, 10.0]

    angle, anisotropy = direction.principal_axis(u, mask=mask)

    assert np.isclose(angle, 0.0)
    assert np.isclose(anisotropy, 1.0)


@pytest.mark.parametrize("theta", [0.0, 30.0])
def test_axial_strain_recovers_strain_and_drift(theta):
    t = np.linspace(0, 1, 7)
    eps = -0.01 * np.sin(np.pi * t)
    nu = 0.004 * np.sin(np.pi * t)
    drift = 0.5 * t
    dx = 1.3
    u = make_field(theta, eps=eps, nu=nu, drift=drift, dx=dx)

    result = direction.axial_strain(u, dx=dx, angle=theta)

    assert np.allclose(result.axial, eps, atol=1e-12)
    assert np.allclose(result.transverse, nu, atol=1e-12)
    assert np.allclose(result.drift, drift, atol=1e-12)


def test_tissue_mask_selects_moving_pixels():
    u = np.zeros((20, 30, 5, 2))
    u[5:10, 10:20, 2, 0] = 1.0

    mask = direction.tissue_mask(u, threshold=0.3)

    expected = np.zeros((20, 30), dtype=bool)
    expected[5:10, 10:20] = True
    assert (mask == expected).all()


def test_analyze_direction_of_vector_frame_sequence():
    t = np.linspace(0, 1, 9)
    eps = -0.01 * np.sin(np.pi * t)
    dx = 1.3
    u = mt.VectorFrameSequence(make_field(20.0, eps=eps, dx=dx), dx=dx)

    result = direction.analyze_direction(u)

    assert result.peak_index == 4
    assert np.isclose(result.angle, 20.0)
    assert np.isclose(result.anisotropy, 1.0)
    assert np.allclose(result.axial, eps, atol=1e-12)
