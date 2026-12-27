"""Side-normalized tokens for local chess tracks and the controller's context.

Both NumPy and PyTorch use this same function. All values are observations or
past actions of the controlled robot, including the 122 original BR2 features.
"""

D = 14
C = 152


def _float(xp, x):
    if x.dtype == xp.float32:
        return x
    if hasattr(x, "to"):
        return x.to(dtype=xp.float32)
    return x.astype(xp.float32, copy=False)


def encode(xp, tracks, obs, route, car, kin, side, intent, age, cmd, fresh):
    """Encode a batch with tracks [N,32,9], route [N,12,12] and cmd in m/s.

    Return float32 [N,32,D], [N,C]. X points away from home, Y stays in the
    original field frame. Tracks 7:9 are already relative to the observing side.
    The last piece channel is the validity mask. A slot older than its lifetime
    is removed by the tracker and carries negative age.
    """
    tracks, obs, route, car, kin, age, cmd = (
        _float(xp, a) for a in (tracks, obs, route, car, kin, age, cmd)
    )
    sign = 1. - 2. * _float(xp, side)
    forward = sign[:, None]
    tx, ty = tracks[..., 0], tracks[..., 1]
    x = 1500. + forward * (tx - 1500.)
    y = ty - 1000.
    team = tracks[..., 2]
    life = tracks[..., 4]
    valid = (life >= 0.) & (tracks[..., 5] > 0.)
    band = abs(y) < 266.5
    home = band & (x > 33.5) & (x < 366.5)
    away = band & (x > 2633.5) & (x < 2966.5)
    ownership = xp.where(team < 0., 0., forward * (1. - 2. * team))
    pieces = xp.stack((
        x / 3000., y / 1000.,
        forward * (tx - car[:, 0:1]) / 3000., (ty - car[:, 1:2]) / 2000.,
        ownership, tracks[..., 3] / 10.,
        tracks[..., 7] / 10., tracks[..., 8] / 10.,
        tracks[..., 5], tracks[..., 6], life / 22.,
        _float(xp, home), _float(xp, away), _float(xp, valid),
    ), -1)
    # Empty slots and infeasible routes can retain stale or uninitialized data.
    pieces = xp.where(valid[..., None], pieces, 0.)

    # Single-strip skills start pushing at waypoint 2 (zero-based). L-combo
    # starts at waypoint 1, pivots at 2 and ends at 5. The short L variant
    # repeats its first endpoint up to 5, as do all single-strip routes.
    start = xp.stack((route[:, 0, 4:6], route[:, 1, 4:6],
                      route[:, 2, 2:4], route[:, 3, 4:6]), 1)
    end = route[:, :4, 10:12]
    active = obs[:, 34:58:6] > .5
    coords = xp.stack((
        forward * (start[..., 0] - 1500.) / 3000. + .5,
        (start[..., 1] - 1000.) / 1000.,
        forward * (end[..., 0] - 1500.) / 3000. + .5,
        (end[..., 1] - 1000.) / 1000.,
    ), -1)
    coords = xp.where(active[..., None], coords, 0.).reshape(obs.shape[0], 16)
    one_hot = _float(xp, xp.stack(tuple(intent == i for i in range(6)), 1))
    extra = xp.stack((
        xp.clip(age / 6., 0., 2.),
        sign * cmd[:, 0] / .65, cmd[:, 1] / .65,
        _float(xp, fresh), car[:, 6], xp.clip(kin[:, 4] / 1.8, 0., 1.),
        xp.where(active[:, 2], sign * (route[:, 2, 4] - 1500.) / 3000. + .5, 0.),
        xp.where(active[:, 2], (route[:, 2, 5] - 1000.) / 1000., 0.),
    ), 1)
    return pieces, xp.concatenate((obs, coords, one_hot, extra), 1)
