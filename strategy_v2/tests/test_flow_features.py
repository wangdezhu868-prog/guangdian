"""Portable and CUDA flow encoders must agree without consulting world state."""
import numpy as np
import pytest

from strategy_v2.flow_features import C, D, encode


def _pair():
    tracks = np.full((2, 32, 9), np.nan, dtype=np.float32)
    tracks[:, :, 4] = -1.
    tracks[:, :3] = [[300., 810., 0., 5., .2, .8, 0., 5., 0.],
                     [2801., 1100., 1., 3., 1., .6, 1., 0., 3.],
                     [1300., 990., -1., 0., 0., 1., 0., 1., 1.]]
    tracks[1, :3, 0] = 3000. - tracks[1, :3, 0]
    tracks[1, :2, 2] = 1. - tracks[1, :2, 2]
    obs = np.zeros((2, 122), dtype=np.float32)
    obs[:, (34, 46, 52)] = 1.
    obs[:, 118] = 1.
    route = np.full((2, 12, 12), np.nan, dtype=np.float32)
    route[:, 0, 4:6] = [900., 1100.]
    route[:, 0, 10:] = [400., 1100.]
    route[:, 2, 2:6] = [1800., 1600., 1800., 1000.]
    route[:, 2, 10:] = [320., 1010.]
    route[:, 3, 4:6] = [2800., 1350.]
    route[:, 3, 10:] = [2800., 250.]
    route[1, :, ::2] = 3000. - route[1, :, ::2]
    car = np.array([[700., 1000., 2300., 450., 180., 0., 1.],
                    [2300., 1000., 700., 450., -180., 0., 1.]], dtype=np.float32)
    kin = np.zeros((2, 8), dtype=np.float32)
    kin[:, :4] = car[:, 2:6]
    return (tracks, obs, route, car, kin, np.array([0, 1], dtype=np.int64),
            np.array([5, 5], dtype=np.int64), np.array([.75, .75], dtype=np.float32),
            np.array([[.13, -.065], [-.13, -.065]], dtype=np.float32), np.array([True, True]))


def test_mirrored_sides_and_masked_track_and_route_storage():
    data = _pair()
    pieces, ctx = encode(np, *data)
    assert pieces.shape == (2, 32, D) and ctx.shape == (2, C)
    assert pieces.dtype == ctx.dtype == np.float32
    for z in (pieces, ctx):
        assert np.isfinite(z).all()
        np.testing.assert_allclose(z[0], z[1], atol=1e-6)
    np.testing.assert_array_equal(ctx[:, :122], data[1])
    assert not pieces[:, 3:].any()
    np.testing.assert_array_equal(pieces[0, :3, -1], [1., 1., 1.])
    np.testing.assert_array_equal(pieces[0, :3, 4], [1., -1., 0.])
    np.testing.assert_array_equal(pieces[0, :3, 11:13], [[1., 0.], [0., 1.], [0., 0.]])
    np.testing.assert_allclose(ctx[0, 122:126], [.3, .1, 400./3000., .1], atol=1e-6)
    assert not ctx[:, 126:130].any()
    np.testing.assert_allclose(ctx[0, 130:134], [.6, .6, 320./3000., .01], atol=1e-6)
    np.testing.assert_allclose(ctx[0, 138:144], [0., 0., 0., 0., 0., 1.])
    np.testing.assert_allclose(ctx[0, 144:], [.125, .2, -.1, 1., 1., 0., .6, 0.], atol=1e-6)


def test_cuda_numpy_equal_and_permutation_equivariant():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required to compare device encoders")
    data = _pair()
    data[1][1, 46] = 0.
    data[2][1, 2] = np.nan
    data[0][1, :, 4] = -1.
    data[4][1, 4] = 99.
    data[9][1] = False
    pieces, ctx = encode(np, *data)
    assert not pieces[1].any()
    assert not ctx[1, -2:].any()
    gpu_inputs = [torch.as_tensor(v, device="cuda") for v in data]
    gpu_inputs[0] = gpu_inputs[0].flip(1)
    tok, context = encode(torch, *gpu_inputs)
    assert tok.is_cuda and context.is_cuda
    assert tok.dtype == context.dtype == torch.float32
    np.testing.assert_allclose(tok.cpu().numpy(), pieces[:, ::-1], atol=1e-6)
    np.testing.assert_allclose(context.cpu().numpy(), ctx, atol=1e-6)
