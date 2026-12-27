"""Near-field hard examples for the existing locked-heading Mini simulator."""
from pathlib import Path
import os

import cv2
import numpy as np

from .scenes import ROOT, H, W, scene

TRAIN = (8100000, 2000)
VAL = (8110000, 320)
HOLD = (8120000, 512)


def sample(seed):
    # One scene per seed. Separate pose generator to avoid coupling pose to paint.
    r = np.random.default_rng([seed, 479])
    depth = r.uniform(192., 630.)
    lateral = r.uniform(-1., 1.) * (depth if r.random() < .35 else 205.)
    return scene(seed, novel=bool(seed % 2), target=bool(r.random() >= .1),
                 pose=(depth, lateral, 0.))


def prepare(file: Path, first, n):
    if file.exists():
        raise FileExistsError(file)
    file.parent.mkdir(exist_ok=True, parents=True)
    partial = file.with_suffix(".partial")
    images = np.empty((n,H,W,3), np.uint8)
    labels = np.empty((n,15), np.float32)
    from .cross_probe_run import resources
    for i in range(n):
        if i % 100 == 0:
            resources()
        images[i], labels[i] = sample(first+i)
    with partial.open("xb") as stream:
        np.savez(stream, images=images, labels=labels)
    os.rename(partial, file)
    print(file.name, n, int(labels[:,0].sum()), "complete", int(labels[:,7].sum()), "present")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for split, spec in (("train",TRAIN), ("val",VAL)):
        prepare(ROOT/"cache"/("near_"+split+".npz"), *spec)
