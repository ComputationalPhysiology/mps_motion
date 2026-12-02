from collections import namedtuple
from pathlib import Path

import mps_motion as mt
import numpy as np
import pytest
from scipy.ndimage import geometric_transform

HERE = Path(__file__).parent.absolute()

SyntData = namedtuple("SyntData", ["data", "mech"])


def get_func(a=0.005, b=0.007):
    def func(x):
        return (x[0] * (1 - a), x[1] * (1 - b))

    return func


@pytest.fixture(scope="session", params=[1, 0.325])
def gen_data(request):
    frame1 = np.load(HERE.joinpath("first_frame.npy"))
    func1 = get_func(a=0.01, b=0.02)
    frame2 = geometric_transform(frame1.T, func1).T
    func2 = get_func(a=0.02, b=0.01)
    frame3 = geometric_transform(frame1.T, func2).T
    frames = np.stack([frame1, frame2, frame3], axis=-1)

    time_stamps = np.array([0, 1, 2])

    info = {
        "size_x": frames.shape[0],
        "size_y": frames.shape[1],
        "num_frames": frames.shape[2],
        "um_per_pixel": request.param,
    }

    data = mt.utils.MPSData(
        frames=frames,
        time_stamps=time_stamps,
        info=info,
        metadata={},
    )
    x, y = np.meshgrid(np.arange(frame1.shape[1]), np.arange(frame1.shape[0]))

    u01, v01 = func1([x, y])
    u_exact1 = x - u01
    v_exact1 = y - v01
    u1 = np.stack([u_exact1, v_exact1], axis=-1)

    u02, v02 = func2([x, y])
    u_exact2 = x - u02
    v_exact2 = y - v02
    u2 = np.stack([u_exact2, v_exact2], axis=-1)

    u0 = np.zeros_like(u1)
    u = mt.VectorFrameSequence(np.stack([u0, u1, u2], axis=2))

    mech = mt.Mechanics(u, time_stamps)

    return SyntData(data=data, mech=mech)


@pytest.mark.parametrize("index, a, b", [(1, 0.01, 0.02), (2, 0.02, 0.01)])
def test_synthetic_strain(gen_data, index, a, b):
    # Frame ``index`` is the reference frame stretched by (1 - a) along x
    # (columns, axis 1) and by (1 - b) along y (rows, axis 0), so the exact
    # displacement is u = (a x, b y) and the displacement gradient is diag(a, b)
    E = gen_data.mech.E
    du = gen_data.mech.du
    F = gen_data.mech.F

    assert (E[:, :, 0, :, :] == 0).all()

    du_exact = np.array([[a, 0], [0, b]])
    F_exact = np.eye(2) + du_exact
    E_exact = 0.5 * (F_exact.T @ F_exact - np.eye(2))

    for i in range(2):
        for j in range(2):
            assert (np.abs(du[:, :, index, i, j] - du_exact[i, j]) < 1e-12).all()
            assert (np.abs(F[:, :, index, i, j] - F_exact[i, j]) < 1e-12).all()
            assert (np.abs(E[:, :, index, i, j] - E_exact[i, j]) < 1e-12).all()


@pytest.mark.parametrize(
    "flow, tol",
    [
        (mt.farneback.flow, 0.05),
        (mt.lucas_kanade.flow, 0.21),
        (mt.block_matching.flow, 0.9),
        (mt.dualtvl1.flow, 0.05),
    ],
)
def test_synthetic_flow(flow, tol, gen_data):
    frame1 = gen_data.data.frames[:, :, 0]
    frame2 = gen_data.data.frames[:, :, 1]

    u_exact = gen_data.mech.u[:, :, 1, 0]
    v_exact = gen_data.mech.u[:, :, 1, 1]

    U = flow(frame2, frame1)

    u = U[:, :, 0]
    v = U[:, :, 1]

    assert np.linalg.norm(u - u_exact) / np.linalg.norm(u_exact) < tol
    assert np.linalg.norm(v - v_exact) / np.linalg.norm(v_exact) < tol


@pytest.mark.parametrize("unit", ["um", "pixels"])
def test_synthetic_pixels(unit, gen_data):
    data = gen_data.data
    u_exact = gen_data.mech.u

    opt_flow = mt.OpticalFlow(
        data,
        mt.FLOW_ALGORITHMS.farneback,
    )

    u = opt_flow.get_displacements(
        recompute=True,
        unit=unit,
        reference_frame=0,
        smooth_ref_transition=False,
    )

    u_exact_norm = u_exact.norm()
    u_norm = u.norm()

    # Exact solution is zero so lets do the mean
    assert np.abs((u_exact_norm - u_norm)[:, :, 0]).mean().compute() < 0.001
    fac = 1 if unit == "pixels" else data.info["um_per_pixel"]

    assert (
        np.linalg.norm((u_exact_norm * fac - u_norm)[:, :, 1]) / np.linalg.norm(u_exact_norm[:, :, 1] * fac)
    ).compute() < 0.1

    assert (
        np.linalg.norm((u_exact_norm * fac - u_norm)[:, :, 2]) / np.linalg.norm(u_exact_norm[:, :, 2] * fac)
    ).compute() < 0.1

    mech = mt.Mechanics(u)

    dE = (gen_data.mech.E - mech.E).norm()

    assert np.abs(dE[:, :, 0]).mean().compute() < 0.01
    assert np.abs(dE[:, :, 1]).mean().compute() < 0.05
    assert np.abs(dE[:, :, 2]).mean().compute() < 0.05


def test_displacement_gradient_shear():
    # Simple shear in the image convention: u_x = s * y, u_y = 0, where x is
    # along the columns (axis 1) and y along the rows (axis 0)
    s = 0.03
    rows, cols = np.meshgrid(np.arange(40), np.arange(60), indexing="ij")
    u = np.zeros((40, 60, 2, 2))
    u[:, :, 1, 0] = s * rows
    mech = mt.Mechanics(mt.VectorFrameSequence(u), t=np.array([0.0, 1.0]))

    du_exact = np.array([[0, s], [0, 0]])
    du = mech.du[:, :, 1].mean(axis=(0, 1)).compute()
    assert np.allclose(du, du_exact, atol=1e-12)


@pytest.mark.parametrize("unit", ["um", "pixels"])
@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_synthetic_deformation_gradient_with_scale(unit, scale, gen_data):
    # Frame 1 is stretched with displacement gradient diag(0.01, 0.02), which
    # should not depend on the resolution used to estimate the motion
    opt_flow = mt.OpticalFlow(gen_data.data, mt.FLOW_ALGORITHMS.farneback)
    u = opt_flow.get_displacements(
        recompute=True,
        unit=unit,
        scale=scale,
        reference_frame=0,
        smooth_ref_transition=False,
    )
    mech = mt.Mechanics(u)

    F = mech.F.mean().compute()[1]
    assert np.allclose(F, np.eye(2) + np.diag([0.01, 0.02]), atol=0.005)
    du = np.mean(mech.du.array[:, :, 1].compute(), axis=(0, 1))
    assert np.allclose(du, np.diag([0.01, 0.02]), atol=0.005)


@pytest.mark.parametrize("unit", ["um", "pixels"])
def test_synthetic_direction_with_scale(unit, gen_data):
    results = []
    for scale in [1.0, 0.5]:
        opt_flow = mt.OpticalFlow(gen_data.data, mt.FLOW_ALGORITHMS.farneback)
        u = opt_flow.get_displacements(
            recompute=True,
            unit=unit,
            scale=scale,
            reference_frame=0,
            smooth_ref_transition=False,
        )
        results.append(mt.direction.analyze_direction(u, threshold=0.0))

    for r in results:
        # Frame 2 is stretched by 2% along x and 1% along y
        assert np.isclose(r.axial[2], 0.02, atol=0.003)
        assert np.isclose(r.transverse[2], 0.01, atol=0.003)
    assert np.isclose(results[0].drift[2], results[1].drift[2], rtol=0.1)
