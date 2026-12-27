"""Build bundled glyph masks from the supplied rule illustrations and local fonts."""

import argparse
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from detect import PATCH, ROOT, TEAMS, VALUES, face_masks, norm_glyph

CHARS = {
    "red": ["帅帥", "车車俥", "马馬傌", "炮砲", "相", "仕", "兵"],
    "white": ["将將", "车車", "马馬", "炮砲", "象", "士", "卒"],
}


def font_face(char, team, font):
    """Produce a square, black-body piece crop at 160 px then downsample."""
    length = 160
    im = Image.new("RGB", (length, length), (20, 20, 22))
    draw = ImageDraw.Draw(im)
    color = (213, 42, 47) if team == "red" else (229, 224, 211)
    draw.ellipse((12, 12, 147, 147), outline=color, width=4)
    bbox = draw.textbbox((0, 0), char, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((length - w) / 2 - bbox[0], (length - h) / 2 - bbox[1]), char, fill=color, font=font)
    return cv2.resize(np.asarray(im)[:, :, ::-1], (PATCH, PATCH), interpolation=cv2.INTER_AREA)


def official_faces(pdf):
    import pymupdf

    faces = {}
    with pymupdf.open(pdf) as doc:
        page = doc[7]
        figures = []
        for item in page.get_images():
            rect = page.get_image_rects(item[0])[0]
            if 46 < rect.width < 54 and 175 < rect.y0 < 440:
                figures.append((rect.y0, rect.x0, item[0]))
        figures.sort()
        if len(figures) != 16:
            raise ValueError("Rule illustrations on PDF page 8 did not match expected 4x4 grid")
        for row in range(4):
            team = TEAMS[row // 2]
            row_sorted = sorted(figures[row * 4 : (row + 1) * 4], key=lambda fig: fig[1])
            kinds = list(VALUES)[:4] if row % 2 == 0 else list(VALUES)[4:] + ["pawn"]
            for (_, _, xref), kind in zip(row_sorted, kinds):
                raw = doc.extract_image(xref)["image"]
                face = cv2.resize(
                    np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))[:, :, ::-1],
                    (PATCH, PATCH),
                    interpolation=cv2.INTER_CUBIC,
                )
                faces.setdefault((team, kind), face)
    return faces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf")
    parser.add_argument(
        "--fonts", nargs="*", default=["C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simkai.ttf"]
    )
    args = parser.parse_args()
    groups = {}
    for (team, kind), face in official_faces(args.pdf).items():
        groups[f"{team}_{kind}"] = [norm_glyph(face_masks(face)[team])]
    for font_path in args.fonts:
        font = ImageFont.truetype(font_path, size=100)
        for team, kinds in CHARS.items():
            for kind, variants in zip(VALUES, kinds):
                for char in variants:
                    face = font_face(char, team, font)
                    groups[f"{team}_{kind}"].append(norm_glyph(face_masks(face)[team]))
    np.savez_compressed(ROOT / "glyphs.npz", **{key: np.stack(val) for key, val in groups.items()})
    print(f"{sum(map(len,groups.values()))} templates across {len(groups)} team/kind combinations")


if __name__ == "__main__":
    main()
