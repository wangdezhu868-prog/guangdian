"""Reproducible YOLO detection scenes: arbitrary positions on the match plane."""
from pathlib import Path
import argparse
import json
import sys

import cv2
import numpy as np
from PIL import ImageFont
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "vision"))
from build_templates import CHARS, font_face, official_faces

KINDS = ("king", "rook", "horse", "cannon", "elephant", "advisor", "pawn")
CLASSES = [f"{team}_{kind}" for team in ("red", "white") for kind in KINDS]
SIZE = 512


def make_bank(fonts, pdf=None):
    bank = {c: [] for c in CLASSES}
    for source in fonts:
        font = ImageFont.truetype(str(source), size=100)
        for team, groups in CHARS.items():
            for kind, chars in zip(KINDS, groups):
                bank[f"{team}_{kind}"] += [font_face(char, team, font) for char in chars]
    if pdf:
        for (team, kind), face in official_faces(pdf).items():
            bank[f"{team}_{kind}"].extend([face] * 2)
    return bank


def make_scene(seed, bank, count=None):
    rng = np.random.default_rng(seed)
    count = int(rng.choice([1, 8, 16, 24, 32, 32, 32])) if count is None else count
    base = rng.integers(112, 228, 3)
    gradient = np.linspace(-18, 12, SIZE)[None,:,None] + np.linspace(9, -14, SIZE)[:,None,None]
    img = np.clip(base+gradient + rng.normal(0, 2, size=(SIZE,SIZE,1)), 0, 255).astype(np.uint8)
    for _ in range(rng.integers(0, 4)):
        point = tuple(map(int,rng.integers(0,SIZE,2)))
        axis = int(rng.integers(0,2)); end = list(point); end[axis] = SIZE
        cv2.line(img, point, tuple(end), tuple(map(int, np.clip(base+rng.integers(-40,40),0,255))), 2)
    # No chessboard lattice. Enforce non-overlap, vary size (effective camera scale).
    diameter = int(rng.integers(32,54))
    ext = int(rng.uniform(0,50))
    entries = []
    for _ in range(count):
        for attempt in range(1200):
            x,y = rng.integers(diameter//2+3+ext, SIZE-diameter//2-3-ext, 2)
            if all((x-cx)**2+(y-cy)**2 >= (diameter-1)**2 for cx,cy,_,_ in entries):
                break
        else:
            raise RuntimeError("Cannot place tokens")
        cls = int(rng.integers(14))
        entries.append((int(x), int(y), diameter, cls))
    for x,y,d,cls in entries:
        bank_cls = bank[CLASSES[cls]]
        face = bank_cls[rng.integers(len(bank_cls))]
        face = cv2.resize(face,(d,d),interpolation=cv2.INTER_AREA)
        radius = (d-1)/2
        matrix = cv2.getRotationMatrix2D((radius,radius),float(rng.uniform(0,360)),float(rng.uniform(.96,1.04)))
        face = cv2.warpAffine(face,matrix,(d,d),borderValue=(24,24,26))
        face = np.clip(face.astype(float)*rng.uniform(.73,1.17)+rng.uniform(-7,7),0,255).astype(np.uint8)
        coords = np.arange(d)-radius
        alpha = np.clip(radius+.6 - np.hypot(coords[:,None],coords),0,1)[:,:,None]
        left,top=x-d//2,y-d//2
        roi=img[top:top+d,left:left+d]
        roi[:]=(roi*(1-alpha)+face*alpha).astype(np.uint8)
    if rng.random()<.5:
        img = cv2.GaussianBlur(img,(3,3),float(rng.uniform(.3,.78)))
    return img, entries


def generate(target, ntrain, nval, ntest, train_fonts, holdout_font, pdf):
    target.mkdir(parents=True,exist_ok=True)
    train_bank=make_bank(train_fonts,pdf)
    test_bank=make_bank([holdout_font])
    for name, n, start, bank in (("train", ntrain, 10000, train_bank),
                                 ("val", nval, 100000, train_bank),
                                 ("test", ntest, 500000, test_bank)):
        images=target/"images"/name
        labels=target/"labels"/name
        images.mkdir(parents=True,exist_ok=True); labels.mkdir(parents=True,exist_ok=True)
        for i in range(n):
            img, entries=make_scene(start+i,bank,32 if name=="test" else None)
            cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,92])[1].tofile(images/f"{i:04d}.jpg")
            text=[f"{c} {x/SIZE:.7f} {y/SIZE:.7f} {d/SIZE:.7f} {d/SIZE:.7f}" for x,y,d,c in entries]
            (labels/f"{i:04d}.txt").write_text("\n".join(text),encoding="ascii")
    config={"path":str(target.resolve()),"train":"images/train","val":"images/val",
            "test":"images/test","names":CLASSES}
    (target/"data.yaml").write_text(yaml.safe_dump(config,allow_unicode=True),encoding="utf8")
    print(json.dumps({"train":ntrain,"val":nval,"test":ntest}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target",type=Path,default=ROOT/"work"/"dataset")
    parser.add_argument("--train",type=int,default=320)
    parser.add_argument("--val",type=int,default=24)
    parser.add_argument("--test",type=int,default=32)
    parser.add_argument("--fonts",nargs="+",default=["C:/Windows/Fonts/simhei.ttf","C:/Windows/Fonts/simkai.ttf"])
    parser.add_argument("--holdout-font",default="C:/Windows/Fonts/simfang.ttf")
    parser.add_argument("--pdf",type=Path,default=next(ROOT.parent.glob("*.pdf"),None))
    args=parser.parse_args()
    generate(args.target,args.train,args.val,args.test,args.fonts,args.holdout_font,args.pdf)
