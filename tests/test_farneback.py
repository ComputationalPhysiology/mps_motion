import dask.array as da
import numpy as np
from mps_motion import farneback as fb


def test_flow():
    reference_image = 255 * np.random.randint(0, 255, size=(64, 64), dtype=np.uint8)
    image = 255 * np.random.randint(0, 255, size=(64, 64), dtype=np.uint8)

    flow = fb.flow(image, reference_image)
    assert flow.shape == (reference_image.shape[0], reference_image.shape[1], 2)
    assert flow.dtype == np.float32


def moving_frames(num_frames, shape=(32, 32), seed=0):
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    base = gaussian_filter(rng.random((shape[0] + 8, shape[1] + 8)), 2)
    frames = []
    for i in range(num_frames):
        shift = int(round(2 * np.sin(2 * np.pi * i / 20)))
        frames.append(base[4 + shift : 4 + shift + shape[0], 4 : 4 + shape[1]])
    frames = np.stack(frames, axis=-1)
    return (60000 * (frames - frames.min()) / np.ptp(frames)).astype(np.uint16)


def test_get_displacements_equals_flow_of_each_frame():
    frames = moving_frames(40)
    reference_image = frames[:, :, 0]

    expected = np.stack([fb.flow(frames[:, :, i], reference_image) for i in range(frames.shape[-1])], axis=2)
    U = fb.get_displacements(frames, reference_image)
    u = U.compute()

    assert u.dtype == expected.dtype
    assert np.array_equal(u, expected)
    assert U.chunks == da.from_array(expected).chunks


def test_get_velocities_equals_flow_of_each_pair_of_frames():
    frames = moving_frames(40)
    time_stamps = np.cumsum(np.full(40, 12.5))
    spacing = 2
    dts = time_stamps[spacing:] - time_stamps[:-spacing]

    expected = np.stack(
        [fb.flow(frames[:, :, i + spacing], frames[:, :, i], factor=1.0 / dts[i]) for i in range(40 - spacing)],
        axis=2,
    )
    v = fb.get_velocities(frames, time_stamps, spacing=spacing).compute()

    assert v.dtype == expected.dtype
    assert np.array_equal(v, expected)


def test_get_displacements_does_not_hold_two_copies_of_the_result(monkeypatch):
    import tracemalloc

    # The number of frames computed at the same time depends on the number of CPUs
    monkeypatch.setattr("os.cpu_count", lambda: 4)

    frames = moving_frames(320)
    reference_image = frames[:, :, 0]
    result_size = frames.size * 2 * np.dtype(np.float32).itemsize

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        u = fb.get_displacements(frames, reference_image)
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()

    assert u.shape == frames.shape + (2,)
    assert peak < 1.6 * result_size
