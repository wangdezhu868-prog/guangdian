"""Generate a calibrated, perspectively distorted central pile and benchmark recognition."""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageFont

from build_templates import CHARS, font_face, official_faces
from detect import Detector, ROOT, TEAMS, VALUES, annotate, save_image, write_json


def camera_geometry():
    return dict(
        frame="field",
        image_size_px=[1000, 840],
        pixels_per_mm=1.0,
        image_points=[[115, 115], [821, 74], [980, 758], [26, 809]],
        plane_points_mm=[[1050, 600], [1950, 600], [1950, 1400], [1050, 1400]],
    )


def make_scene(seed, face_for, blank=False):
    rng = np.random.default_rng(seed)
    arena = np.full((801, 901, 3), (153, 174, 136), np.uint8)
    for x in (150, 750):
        cv2.line(arena, (x, 100), (x, 700), (190, 204, 183), 3)
    for y in (100, 700):
        cv2.line(arena, (150, y), (750, y), (190, 204, 183), 3)
    locations = []
    while len(locations) < 32:
        pt = rng.uniform([184, 134], [716, 666])
        if all(np.linalg.norm(np.array(p) - pt) >= 67.1 for p in locations):
            locations.append(pt)
    tokens = [
        (t, k) for t in TEAMS for k, n in zip(VALUES, [1, 2, 2, 2, 2, 2, 5]) for _ in range(n)
    ]
    rng.shuffle(tokens)
    truth = []
    yy, xx = np.ogrid[:68, :68]
    disc = (xx - 33.5) ** 2 + (yy - 33.5) ** 2 <= 33.5**2
    for i, ((x, y), (team, kind)) in enumerate(zip(locations, tokens)):
        truth.append(dict(x=round(1050 + x, 2), y=round(600 + y, 2), team=team, kind=kind))
        crop = face_for(team, kind, rng)
        if blank and i == 0:
            crop = np.full_like(crop, 20)
            truth[-1].update(team="unknown", kind="unknown")
        crop = cv2.resize(crop, (68, 68), interpolation=cv2.INTER_AREA)
        T = cv2.getRotationMatrix2D((33.5, 33.5), rng.uniform(0, 360), rng.uniform(0.97, 1.02))
        crop = cv2.warpAffine(crop, T, (68, 68), borderValue=(20, 20, 20))
        left, top = round(x - 33.5), round(y - 33.5)
        roi = arena[top : top + 68, left : left + 68]
        roi[disc] = crop[disc]
    config = camera_geometry()
    camera_H = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [900, 0], [900, 800], [0, 800]]), np.float32(config["image_points"])
    )
    camera = cv2.warpPerspective(
        arena, camera_H, tuple(config["image_size_px"]), borderValue=(95, 110, 99)
    )
    h, w = camera.shape[:2]
    light = np.linspace(rng.uniform(0.70, 0.83), rng.uniform(0.98, 1.10), w)[None, :, None]
    camera = np.clip(camera * light + rng.normal(0, 2.5, size=camera.shape), 0, 255).astype(
        np.uint8
    )
    camera = cv2.GaussianBlur(camera, (3, 3), 0.55)
    return camera, truth


def evaluate(predictions, truth):
    available = set(range(len(truth)))
    pairs = []
    for i, p in enumerate(predictions):
        for j, q in enumerate(truth):
            dist = math.hypot(p["x"] - q["x"], p["y"] - q["y"])
            if dist <= 20:
                pairs.append((dist, i, j))
    matched = set()
    counts = dict(
        truth=len(truth),
        detections=len(predictions),
        matched=0,
        correct_team=0,
        correct_kind=0,
        classified=0,
        wrong_kind=0,
        unknown_glyphs=0,
        unknown_glyphs_rejected=0,
    )
    errors = []
    for d, i, j in sorted(pairs):
        if i in matched or j not in available:
            continue
        matched.add(i)
        available.remove(j)
        p, q = predictions[i], truth[j]
        counts["matched"] += 1
        errors.append(d)
        counts["correct_team"] += p["team"] == q["team"]
        if q["kind"] == "unknown":
            counts["unknown_glyphs"] += 1
            counts["unknown_glyphs_rejected"] += p["kind"] == "unknown"
        else:
            counts["correct_kind"] += p["kind"] == q["kind"] and p["team"] == q["team"]
            counts["classified"] += p["kind"] != "unknown"
            counts["wrong_kind"] += p["kind"] != "unknown" and (
                p["kind"] != q["kind"] or p["team"] != q["team"]
            )
    return counts, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--font",
        default="C:/Windows/Fonts/simfang.ttf",
        help="Holdout CJK font, not bundled in the template bank",
    )
    parser.add_argument(
        "--pdf", help="Also test rotation/noise on the rule illustrations used as templates"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "example")
    parser.add_argument("--seeds", type=int, default=6)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    font = ImageFont.truetype(args.font, size=100)
    cache = {}
    for team, kinds in CHARS.items():
        for kind, variants in zip(VALUES, kinds):
            cache[(team, kind)] = [font_face(char, team, font) for char in variants]

    def printed(t, k, rng):
        group = cache[t, k]
        return group[rng.integers(len(group))]

    sources = {"held_out_font": printed}
    if args.pdf:
        ref = official_faces(args.pdf)
        sources["transformed_reference_art"] = lambda t, k, rng: ref[t, k]
    config = camera_geometry()
    det = Detector(config)
    write_json(args.out / "calibration.json", config)
    report = {}
    for name, source in sources.items():
        total, all_errors = {}, []
        for seed in range(args.seeds):
            image, truth = make_scene(seed + 413, source, blank=(seed == args.seeds - 1))
            predictions = det.detect(image)
            counts, errors = evaluate(predictions["pieces"], truth)
            total = {k: total.get(k, 0) + v for k, v in counts.items()}
            all_errors.extend(errors)
            if name == "held_out_font" and seed == 0:
                save_image(args.out / "camera.png", image)
                save_image(args.out / "recognition.jpg", annotate(image, predictions))
                write_json(args.out / "detections.json", predictions)
                write_json(args.out / "truth.json", dict(units="mm", frame="field", pieces=truth))
        total["median_position_error_mm"] = (
            round(float(np.median(all_errors)), 2) if all_errors else None
        )
        total["p95_position_error_mm"] = (
            round(float(np.percentile(all_errors, 95)), 2) if all_errors else None
        )
        report[name] = total
    write_json(
        args.out / "benchmark.json",
        dict(
            scenes_per_source=args.seeds,
            first_seed=413,
            holdout_font=Path(args.font).name,
            results=report,
        ),
    )
    print(report)


if __name__ == "__main__":
    main()
