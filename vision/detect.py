"""On-board still-frame recognition for regulation 67 mm chess pieces."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
VALUES = {"king": 10, "rook": 5, "horse": 3, "cannon": 3, "elephant": 2, "advisor": 2, "pawn": 1}
RADIUS = 33.5
PATCH = 80
SIZE = 40
TEAMS = ("red", "white")


def read_image(path, flags=cv2.IMREAD_COLOR):
    data = np.fromfile(path, dtype=np.uint8)
    result = cv2.imdecode(data, flags)
    if result is None:
        raise ValueError(f"Cannot decode {path}")
    return result


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    data.tofile(path)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rotation(degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c, -s], [s, c]])


class Calibration:
    """A chess-top-plane homography. In robot mode pose axes use clockwise yaw."""

    def __init__(self, config):
        self.frame = config["frame"]
        if self.frame not in ("field", "robot"):
            raise ValueError("frame must be field or robot")
        self.source = np.float32(config["image_points"])
        coords = np.float32(config["plane_points_mm"])
        self.source_size = tuple(config["image_size_px"])
        if self.source.shape != (4, 2) or coords.shape != (4, 2):
            raise ValueError("Supply four ordered corners for both coordinate systems")
        if not all(
            np.isfinite(arr).all() and cv2.isContourConvex(arr) and cv2.contourArea(arr) > 1
            for arr in (self.source, coords)
        ):
            raise ValueError("Calibration corners must form convex quadrilaterals")
        self.minimum = coords.min(axis=0)
        self.scale = float(config.get("pixels_per_mm", 1.0))
        if not 0.5 <= self.scale <= 3.0:
            raise ValueError("pixels_per_mm must be 0.5 to 3.0")
        target = (coords - self.minimum) * self.scale
        self.shape = tuple(np.ceil(target.max(axis=0)).astype(int) + 1)
        if self.shape[0] * self.shape[1] > 64_000_000:
            raise ValueError("Unreasonably large calibration region")
        self.target_polygon = target.astype(np.float32)
        self.transform = cv2.getPerspectiveTransform(self.source, self.target_polygon)
        self.inverse = np.linalg.inv(self.transform)

    def rectify(self, image):
        if (image.shape[1], image.shape[0]) != self.source_size:
            raise ValueError("Image size differs from the calibrated image_size_px")
        return cv2.warpPerspective(image, self.transform, self.shape, borderValue=(170, 170, 170))

    def to_field(self, point, pose):
        local = np.array(point) / self.scale + self.minimum
        if self.frame == "robot":
            return rotation(pose[2]) @ local + np.array(pose[:2])
        return local


def face_masks(face):
    b, g, r = cv2.split(face.astype(np.int16))
    yy, xx = np.ogrid[:PATCH, :PATCH]
    # The illustrated chess set has a painted circular rim. Exclude it.
    center = (xx - 39.5) ** 2 + (yy - 39.5) ** 2 <= (PATCH * 0.352) ** 2
    base = np.percentile(np.max(face, axis=-1)[center], 25)
    red = center & (r > max(52, base + 18)) & (r > g * 1.25 + 9) & (r > b * 1.20 + 9)
    bright = (r + 2 * g + b) / 4
    white = (
        center
        & (bright > max(65, base + 29))
        & ((np.maximum.reduce([b, g, r]) - np.minimum.reduce([b, g, r])) < bright * 0.42 + 6)
    )
    return {team: m.astype(np.uint8) * 255 for team, m in zip(TEAMS, (red, white))}


def norm_glyph(mask):
    if np.count_nonzero(mask) < 16:
        return None
    # Remove isolated noise, keep all disconnected strokes.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.r_[False, stats[1:n, cv2.CC_STAT_AREA] >= 3]
    mask = (keep[labels] * 255).astype(np.uint8)
    ys, xs = np.nonzero(mask)
    if len(xs) < 16:
        return None
    cx, cy = xs.mean(), ys.mean()
    rms = np.sqrt(np.mean((xs - cx) ** 2 + (ys - cy) ** 2))
    scale = SIZE * 0.225 / max(rms, 1)
    transform = np.float32(
        [[scale, 0, (SIZE - 1) / 2 - cx * scale], [0, scale, (SIZE - 1) / 2 - cy * scale]]
    )
    return cv2.warpAffine(mask, transform, (SIZE, SIZE))


def vector(glyph):
    smooth = cv2.GaussianBlur(glyph.astype(np.float32) / 255, (5, 5), 0.9)
    return (smooth / max(np.linalg.norm(smooth), 1e-8)).ravel()


class TemplateBank:
    def __init__(self, directory=None):
        """Load glyph masks and optional square crops of real chess-piece faces."""
        pools = {t: {k: [] for k in VALUES} for t in TEAMS}
        with np.load(ROOT / "glyphs.npz", allow_pickle=False) as archive:
            for team in TEAMS:
                for kind in VALUES:
                    pools[team][kind].extend(archive[f"{team}_{kind}"])
        if directory:
            for file in sorted(Path(directory).glob("*/*/*")):
                if file.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                    continue
                team, kind = file.relative_to(directory).parts[:2]
                face = cv2.resize(read_image(file), (PATCH, PATCH))
                glyph = norm_glyph(face_masks(face)[team])
                if glyph is None:
                    raise ValueError(f"No readable glyph in {file}")
                pools[team][kind].append(glyph)
        self.matrices, self.indexes = {}, {}
        for team in TEAMS:
            rows, starts = [], []
            for kind in VALUES:
                starts.append(len(rows))
                if not pools[team][kind]:
                    raise ValueError(f"No templates for {team}/{kind}")
                for glyph in pools[team][kind]:
                    for angle in range(0, 360, 8):
                        transform = cv2.getRotationMatrix2D(
                            ((SIZE - 1) / 2, (SIZE - 1) / 2), angle, 1
                        )
                        rotated = cv2.warpAffine(glyph, transform, (SIZE, SIZE))
                        rows.append(vector(rotated))
            self.matrices[team] = np.stack(rows)
            self.indexes[team] = starts

    def classify(self, team, glyph):
        sim = cv2.gemm(self.matrices[team], vector(glyph)[:, None], 1, None, 0).ravel()
        by_kind = np.maximum.reduceat(sim, self.indexes[team])
        i, j = np.argsort(by_kind)[-2:][::-1]
        best, margin = float(by_kind[i]), float(by_kind[i] - by_kind[j])
        accepted = best >= 0.78 and margin >= 0.022
        # Relative match quality, not calibrated probability.
        confidence = float(np.clip((best - 0.5) * 2 * min(1, margin / 0.10), 0, 1))
        return list(VALUES)[i] if accepted else "unknown", confidence, best, margin


def find_discs(rect, cal):
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.1)
    r = RADIUS * cal.scale
    # radius prior resolves touching pieces of the same color.
    hits = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=1.60 * r,
        param1=65,
        param2=max(13, round(19 * cal.scale)),
        minRadius=round(0.86 * r),
        maxRadius=round(1.11 * r),
    )
    items = []
    for x, y, r_found in [] if hits is None else hits[0]:
        if cv2.pointPolygonTest(cal.target_polygon, (float(x), float(y)), True) < 0.98 * r:
            continue
        # Use known radius after rectification. Hough can lock onto a bright inner ring.
        diameter = round(2 * r)
        face = cv2.getRectSubPix(rect, (diameter, diameter), (float(x), float(y)))
        face = cv2.resize(face, (PATCH, PATCH))
        yy, xx = np.ogrid[:PATCH, :PATCH]
        inner = (xx - 39.5) ** 2 + (yy - 39.5) ** 2 < (PATCH * 0.42) ** 2
        if np.percentile(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)[inner], 25) <= 95:
            items.append((float(x), float(y), face))
    return sorted(items, key=lambda x: (x[1], x[0]))


class Detector:
    def __init__(self, calibration, templates=None):
        self.cal = Calibration(calibration)
        self.bank = TemplateBank(templates)

    def detect(self, image, pose=None):
        if self.cal.frame == "robot" and (
            pose is None or len(pose) != 3 or not np.isfinite(pose).all()
        ):
            raise ValueError("Robot calibration requires current pose x_mm y_mm clockwise_yaw_deg")
        rect = self.cal.rectify(image)
        pieces = []
        for x, y, face in find_discs(rect, self.cal):
            field = self.cal.to_field([x, y], pose)
            if not (0 <= field[0] <= 3000 and 0 <= field[1] <= 2000):
                continue
            masks = face_masks(face)
            counts = {k: cv2.countNonZero(v) for k, v in masks.items()}
            team = max(counts, key=counts.get)
            count = counts[team]
            dominance = count / max(1, sum(counts.values()))
            tc = min(1, count / 130) * dominance
            kind, kc, sim, margin = "unknown", 0.0, 0.0, 0.0
            if count < 36 or dominance < 0.65:
                team = "unknown"
            else:
                glyph = norm_glyph(masks[team])
                if glyph is not None:
                    kind, kc, sim, margin = self.bank.classify(team, glyph)
            p = np.float32([[[x, y]]])
            u, v = cv2.perspectiveTransform(p, self.cal.inverse)[0, 0]
            pieces.append(
                dict(
                    id=len(pieces) + 1,
                    x=round(float(field[0]), 1),
                    y=round(float(field[1]), 1),
                    team=team,
                    kind=kind,
                    value=VALUES.get(kind),
                    confidence=round(tc * kc, 3) if kind in VALUES else 0.0,
                    kind_confidence=round(kc, 3) if kind in VALUES else 0.0,
                    team_confidence=round(tc, 3) if team in TEAMS else 0.0,
                    match_similarity=round(sim, 3),
                    match_margin=round(margin, 3),
                    image_xy=[round(float(u), 1), round(float(v), 1)],
                )
            )
        visible = [
            self.cal.to_field(corner, pose).round(1).tolist() for corner in self.cal.target_polygon
        ]
        return dict(units="mm", frame="field", visible_polygon_mm=visible, pieces=pieces)


def annotate(image, result):
    out = image.copy()
    for p in result["pieces"]:
        x, y = (round(a) for a in p["image_xy"])
        color = (42, 62, 250) if p["team"] == "red" else (246, 230, 130)
        cv2.drawMarker(out, (x, y), color, cv2.MARKER_CROSS, 10, 2)
        text = f"{p['id']} {p['team'][0]} {p['kind']} {p['value'] or '?'}"
        for col, th in [((15, 15, 15), 3), (color, 1)]:
            cv2.putText(
                out, text, (x - 20, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, th, cv2.LINE_AA
            )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--overlay")
    ap.add_argument("--templates", help="Additional team/kind/full-face.png crop folders")
    ap.add_argument("--pose", type=float, nargs=3, metavar=("X_MM", "Y_MM", "CW_DEG"))
    args = ap.parse_args()
    image = read_image(args.image)
    detector = Detector(read_json(args.calibration), args.templates)
    result = detector.detect(image, args.pose)
    write_json(args.output, result)
    if args.overlay:
        save_image(args.overlay, annotate(image, result))
    print(f"Detected {len(result['pieces'])} discs -> {args.output}")


if __name__ == "__main__":
    main()
