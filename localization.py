"""Known-rectangle localization with odometry and IMU yaw priors (mm, radians).

Replay the paired sensor ablation with ``python localization.py --output
results/localization.json``. Supply center-referenced wall ranges and bearings
in the body frame to ``estimate_pose`` for a single estimator update.
"""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from arena import HEIGHT, WIDTH


@dataclass(frozen=True)
class Estimate:
    x: float
    y: float
    corrected_x: bool
    corrected_y: bool
    used_rays: int


def _walls(x, y, ux, uy):
    # First forward map intersection for each ray. A zero direction component
    # has infinite range to the respective walls.
    vertical = np.where(ux >= 0, WIDTH, 0.0)
    horizontal = np.where(uy >= 0, HEIGHT, 0.0)
    tx = np.full(len(ux), np.inf)
    ty = np.full(len(ux), np.inf)
    np.divide(vertical - x, ux, out=tx, where=np.abs(ux) > 1e-8)
    np.divide(horizontal - y, uy, out=ty, where=np.abs(uy) > 1e-8)
    return tx, ty, vertical, horizontal


def estimate_pose(prior_mm, yaw_rad, bearings_rad, ranges_mm, *, gate_mm=85.0,
                  max_range_mm=3500.0, prior_sigma_mm=24.0, echo_sigma_mm=12.0):
    """Fuse odometry position and IMU yaw with a sweep in the known arena.

    Bearings are positive clockwise (field y down), with zero on body +x.
    Input ranges have already been calibrated to originate at the car center.
    NaN and out-of-range returns are ignored. The local gate presupposes a
    roughly initialized position: this is localization, not global relocalization.
    """
    angles, ranges = np.asarray(bearings_rad, float), np.asarray(ranges_mm, float)
    if angles.ndim != 1 or angles.shape != ranges.shape:
        raise ValueError("Bearings and ranges must be matching 1-D arrays")
    if (len(prior_mm) != 2 or not all(math.isfinite(v) for v in (*prior_mm, yaw_rad,
            gate_mm, max_range_mm, prior_sigma_mm, echo_sigma_mm)) or
            min(gate_mm, max_range_mm, prior_sigma_mm, echo_sigma_mm) <= 0):
        raise ValueError("Invalid pose or estimator parameters")
    prior = np.clip(np.array(prior_mm, dtype=float), (0, 0), (WIDTH, HEIGHT))
    angles = angles + yaw_rad
    ux, uy = np.cos(angles), np.sin(angles)
    tx, ty, wall_x, wall_y = _walls(*prior, ux, uy)
    # Near a corner either wall could explain the hit; dropping that ray
    # avoids assigning a small wrong-wall return to both axes.
    valid = (np.isfinite(ranges) & np.isfinite(angles) & (ranges > 0) &
             (ranges <= max_range_mm) & (np.abs(tx - ty) > 35.0))
    result = prior.copy()
    corrected = [False, False]
    used = 0
    for axis, u, wall, first in ((0, ux, wall_x, tx < ty), (1, uy, wall_y, ty < tx)):
        offsets = wall - ranges * u - prior[axis]
        good = valid & first & (np.abs(u) > 0.45) & (np.abs(offsets) <= gate_mm)
        # Pool returns per wall. This limits the influence of a dense cluster
        # of adjacent, correlated lidar returns from one physical surface.
        centers, counts = [], []
        for positive in (False, True):
            values = offsets[good & ((u > 0) == positive)]
            if len(values):
                median = np.median(values) if len(values) > 1 else values[0]
                inliers = values[np.abs(values - median) <= 2.5 * echo_sigma_mm]
                if len(inliers):
                    centers.append(float(np.mean(inliers)))
                    counts.append(len(inliers))
        if len(centers) == 2 and abs(centers[0]-centers[1]) > 3 * echo_sigma_mm:
            # Conflicting opposite walls; without a sufficiently clear prior
            # prefer coasting to accepting an ambiguous near echo.
            idx = int(abs(centers[1]) < abs(centers[0]))
            if abs(centers[idx]) + echo_sigma_mm >= abs(centers[1-idx]):
                continue
            centers, counts = [centers[idx]], [counts[idx]]
        if centers:
            weight = prior_sigma_mm**2 / (prior_sigma_mm**2 + echo_sigma_mm**2 / len(centers))
            result[axis] += weight * sum(centers) / len(centers)
            used += sum(counts)
            corrected[axis] = True
    return Estimate(float(result[0]), float(result[1]), *corrected, used)


def _hit_box(pos, ux, uy, center, half=120.0):
    near = np.zeros(len(ux))
    far = np.full(len(ux), np.inf)
    for origin, unit, c in zip(pos, (ux, uy), center):
        parallel = np.abs(unit) < 1e-8
        safe = np.where(parallel, 1, unit)
        a, b = (c-half-origin)/safe, (c+half-origin)/safe
        t0 = np.where(parallel, -np.inf, np.minimum(a,b))
        t1 = np.where(parallel, np.inf if abs(origin-c) <= half else -np.inf, np.maximum(a,b))
        near, far = np.maximum(near,t0), np.minimum(far,t1)
    return np.where((far >= near) & (near > 0), near, np.inf)


MODES = ("clear", "opponent", "opponent_and_sector_loss")
SENSORS = ("four_wall_ranges", "lidar_72")
DT = 0.2
BEARINGS = np.deg2rad(np.arange(0, 360, 5))


def _trace(seed, duration):
    rng = np.random.default_rng(seed)
    phase, heading = rng.uniform(0, 2*np.pi, 2)
    t = np.arange(0, duration, DT)
    xy = np.column_stack((1500 + 950*np.sin(.19*t+phase), 1000 + 470*np.sin(.29*t+phase/2)))
    yaw = np.deg2rad(2.2*np.sin(.7*t+heading))
    imu = yaw + np.deg2rad(rng.normal(0,.4) + rng.normal(0,.25,len(t)))
    delta = np.diff(xy,axis=0,prepend=xy[:1])
    odom = delta * (1 + rng.normal(0,.015,2)) + DT*rng.normal(0,1.6,2) + rng.normal(0,1.2,delta.shape)
    return (t, xy, yaw, imu, odom, xy[0] + rng.normal(0,12,2),
            xy + 380*np.column_stack((np.cos(.32*t+heading),np.sin(.32*t+heading))),
            rng.normal(0,7,(len(t),72)) + np.repeat(rng.normal(0,5,(len(t),8)),9,axis=1),
            rng.random((len(t),72)) < .035)


def _ranges(pos, yaw, opponent, noise, missing, mode, now):
    ux, uy = np.cos(BEARINGS + yaw), np.sin(BEARINGS + yaw)
    tx, ty, _, _ = _walls(*pos, ux, uy)
    r = np.minimum(tx, ty)
    if mode != 'clear':
        r = np.minimum(r, _hit_box(pos, ux, uy, opponent))
    ranges = r + noise
    ranges[missing | (ranges > 3500) | (ranges <= 0)] = np.nan
    if mode == 'opponent_and_sector_loss':
        phase = now % 20
        if 7 <= phase < 11:
            # Only a 140-degree aft sector survives; it includes one cardinal ray.
            ranges[np.cos(BEARINGS) >= np.cos(np.deg2rad(110))] = np.nan
        elif 15 <= phase < 16:
            ranges[:] = np.nan
    return ranges


def benchmark(seeds=12, duration=60.0):
    if seeds < 1 or duration < DT or not math.isfinite(duration):
        raise ValueError("Positive seeds and duration >= one sample required")
    acc = {(m,s): {"errors":[], "blind":0, "full_blind":0, "longest":0., "counts":0}
           for m in MODES for s in SENSORS}
    for seed in range(seeds):
        ts, xy, yaw, imu, odom, initial, opponent, noise, missing = _trace(seed, duration)
        for mode in MODES:
            pos = [initial.copy(),initial.copy()]
            streak = [0,0]
            for i,t in enumerate(ts):
                r = _ranges(xy[i],yaw[i],opponent[i],noise[i],missing[i],mode,t)
                for k, step in enumerate((18,1)):
                    p = estimate_pose(pos[k]+odom[i], imu[i], BEARINGS[::step], r[::step])
                    pos[k] = np.array([p.x,p.y])
                    summary = acc[mode, SENSORS[k]]
                    summary['errors'].append(float(np.linalg.norm(pos[k]-xy[i])))
                    blind = not (p.corrected_x and p.corrected_y)
                    summary['blind'] += blind
                    summary['full_blind'] += not (p.corrected_x or p.corrected_y)
                    summary['counts'] += 1
                    streak[k] = (streak[k]+1) if blind else 0
                    summary['longest'] = max(summary['longest'], DT*streak[k])
    rows=[]
    for (mode,sensor),s in acc.items():
        e=np.array(s['errors'])
        rows.append({'scenario':mode,'sensor':sensor,'samples':s['counts'],
                     'rmse_mm':round(float(np.sqrt(np.mean(e**2))),2),
                     'p50_mm':round(float(np.median(e)),2),'p95_mm':round(float(np.percentile(e,95)),2),
                     'max_mm':round(float(max(e)),2),
                     'at_least_one_axis_blind_pct':round(100*s['blind']/s['counts'],2),
                     'both_axes_blind_pct':round(100*s['full_blind']/s['counts'],2),
                     'longest_partial_or_full_blind_s':round(s['longest'],2)})
    return {'seeds':list(range(seeds)),'seconds_per_trace':duration,'dt_seconds':DT,
            'sensors':'Common calibrated center and echoes; four cardinal rays vs 72 evenly spaced. No beam divergence model.',
            'noise':'Range sigma 7 mm independent + 5 mm per 45-degree sector; independent dropout 3.5%; max range 3500 mm.',
            'pose':'Known rectangle; initial xy sigma 12 mm, yaw oscillation ±2.2°, IMU bias sigma 0.4° and noise 0.25°.',
            'odometry':'Per-axis constant scale sigma 1.5%, constant drift sigma 1.6 mm/s, per-frame displacement noise sigma 1.2 mm.',
            'occlusion':'240 mm square opponent orbiting at 380 mm. Sector-loss case loses forward 220° for 4 s and all rays for 1 s per 20 s.',
            'metrics':'Euclidean xy error pooled across frames/seeds; blind indicates no accepted wall measurement on the given axis; odometry still runs.',
            'results':rows}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='已知矩形场地的四向测距与二维扫描雷达离线对比')
    parser.add_argument('--seeds',type=int,default=12)
    parser.add_argument('--duration',type=float,default=60)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=benchmark(args.seeds,args.duration)
    payload=json.dumps(result,indent=2,ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(payload+'\n',encoding='utf-8')
    print(payload)
