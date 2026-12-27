"""Record the existing synthetic dual-camera chess board for offline CPU search checks."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from . import closed_loop as loop
from .paired_fix import board_scene


def demo(root, team, *, trace_plan=True):
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        motion, *rig = loop.synthetic(folder)
        folder, motion, _ = board_scene(folder, motion, rig)
        # Do not forward rendering labels. All tracks come from the saved images.
        car = loop.WholePolicy(team, record_only=True, models_root=root)
        return loop.replay(folder, dict(motion, team=team, golden=True), *rig, car, 75.,
                           timed_gold=True, trace_plan=trace_plan)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--team", choices=("white", "red"), required=True)
    p.add_argument("--models", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a new output")
    cv2.setNumThreads(1)
    with loop.models(args.models) as root:
        data = demo(root, args.team)
    loop.session.write(args.out, data)
    print({k:data[k] for k in ("source", "team", "decisions", "fixes", "sent_frames")})


if __name__ == "__main__":
    main()
