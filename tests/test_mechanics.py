import dask.array as da
import numpy as np
import pytest
from mps_motion import frame_sequence as fs
from mps_motion import Mechanics
from mps_motion import mechanics


def linear_field(G, dx=1.0, width=10, height=15):
    """Displacement u = G (x, y) in the image convention: component 0 is along
    x (columns, axis 1) and component 1 along y (rows, axis 0), so that the
    displacement gradient with respect to the physical position is G / dx."""
    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    u = np.zeros((height, width, 1, 2))
    u[:, :, 0, 0] = G[0, 0] * cols + G[0, 1] * rows
    u[:, :, 0, 1] = G[1, 0] * cols + G[1, 1] * rows
    return fs.VectorFrameSequence(u, dx=dx)


G = np.array([[1 / 10, -1 / 15], [-1 / 10, 1 / 15]])


def test_deformation_gradient():
    m = Mechanics(linear_field(G))

    F = G + np.eye(2)

    for i in range(2):
        for j in range(2):
            assert da.isclose(m.F[:, :, :, i, j], F[i, j]).all().compute()


def test_strain():
    m = Mechanics(linear_field(G))

    F = G + np.eye(2)
    E = 0.5 * (F.T.dot(F) - np.eye(2))

    for i in range(2):
        for j in range(2):
            assert da.isclose(m.E[:, :, :, i, j], E[i, j]).all().compute()


def test_principal_strain(mech_obj):
    e1 = mech_obj.principal_strain[:, :, :, 0]

    assert np.allclose(e1[:, :, 0], 0)

    # At the second time point u = (x / width, 0), so F = diag(1.1, 1)
    F = np.diag([1.1, 1.0])
    eig = np.linalg.eigvalsh(0.5 * (F.T @ F - np.eye(2)))
    assert np.allclose(e1[:, :, 1], eig.min())

    e2 = mech_obj.principal_strain[:, :, :, 1]

    assert np.allclose(e2[:, :, 1], eig.max())


@pytest.mark.parametrize("dx", [1.0, 0.5, 2.0])
def test_dx(dx):
    m = Mechanics(linear_field(G, dx=dx))

    for i in range(2):
        for j in range(2):
            assert da.isclose(m.du[:, :, :, i, j], G[i, j] / dx).all().compute()


def test_velocity(mech_obj):
    v = mech_obj.velocity() * 1000
    assert np.isclose(
        v[:, :, 0, 0],
        mech_obj.u[:, :, 1, 0] - mech_obj.u[:, :, 0, 0],
    ).all()
    assert np.isclose(
        v[:, :, 1, 0],
        mech_obj.u[:, :, 2, 0] - mech_obj.u[:, :, 1, 0],
    ).all()
    assert np.isclose(
        v[:, :, 0, 1],
        mech_obj.u[:, :, 1, 1] - mech_obj.u[:, :, 0, 1],
    ).all()
    assert np.isclose(
        v[:, :, 1, 1],
        mech_obj.u[:, :, 2, 1] - mech_obj.u[:, :, 1, 1],
    ).all()


def test_compute_displacement(mech_obj):
    spacing = 1  # Only implemented for spacings of 1
    v = mech_obj.velocity(spacing=spacing)
    u = mechanics.compute_displacement(
        v.array,
        mech_obj.t,
        ref_index=0,
        spacing=spacing,
    )
    assert da.isclose(u, mech_obj.u.array).all().compute()


def test_shapes():
    width = 10
    height = 12
    num_time_steps = 14

    u = np.random.random((width, height, num_time_steps, 2))
    m = Mechanics(fs.VectorFrameSequence(u))

    assert m.u.shape == (width, height, num_time_steps, 2)
    assert m.du.shape == (width, height, num_time_steps, 2, 2)
    assert m.F.shape == (width, height, num_time_steps, 2, 2)
    assert m.E.shape == (width, height, num_time_steps, 2, 2)
    assert m.principal_strain.shape == (width, height, num_time_steps, 2)


if __name__ == "__main__":
    # main()
    # mech_obj()
    # test_shapes()
    test_dx(0.5)
