"""Paired single-frame CPU evaluation. No tracker, control loop or threshold selection."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter_ns

if __name__ == "__main__":
    # Set native pool sizes before importing NumPy, OpenCV or the ONNX runtime.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"

import cv2
import numpy as np
import onnxruntime as ort

from .evaluate import inverse
from .infer import DEFAULT, GroundDetector
from .quality_data import HOLD
from .scenes import H, W, OUT, ROOT

MODEL = OUT / "quality" / "model"
CUT = .45
NEAR = range(HOLD[0], sum(HOLD))
SIZES = {"mixhold": 800, "cad": 240, "nearhold": len(NEAR)}
ARMS = ("baseline", "quality")
WARMUP = 4


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def frames(split, source):
    if split == "nearhold":
        from .quality_data import sample
        source.update(first_seed=NEAR.start, last_seed=NEAR.stop - 1,
                      encoding="ascending seeds, each HWC uint8 BGR followed by 15 little-endian float64 labels")
        h = sha256()
        for seed in NEAR:
            im, tag = sample(seed)
            h.update(np.ascontiguousarray(im).tobytes())
            h.update(np.asarray(tag, dtype="<f8").tobytes())
            yield im, tag
        source["sha256"] = h.hexdigest()
        return

    path = ROOT / "cache" / (split + ".npz")
    key = digest(path)
    reference = json.loads((OUT / ("paired_" + split + ".json")).read_bytes())
    if reference["split"] != split or key != reference["source"]:
        raise ValueError(f"changed archived holdout: {split}")
    source.update(sha256=key, encoding="npz", file=path.name)
    with np.load(path, allow_pickle=False) as data:
        yield from zip(data["images"], data["labels"], strict=True)


@dataclass(frozen=True)
class Reading:
    kind: str
    called: bool
    error_mm: float | None
    latency_ms: float

    def within(self, limit):
        return self.error_mm is not None and self.error_mm <= limit


def measure(detector, im, tag, t):
    start = perf_counter_ns()
    outputs = detector.detect(im, "front", t)
    elapsed = (perf_counter_ns() - start) / 1.e6
    if len(outputs) > 1:
        raise ValueError("expected at most one opponent")
    kind = "full" if tag[0] else "clipped" if tag[7] else "empty"
    error = None
    if outputs and kind != "empty":
        xy = inverse(outputs[0]["contact_uv"], tag)
        error = float(np.linalg.norm(xy - tag[8:10]))
        if not np.isfinite(error):
            raise ValueError("non-finite ground error")
    return Reading(kind, bool(outputs), error, elapsed)


def percentiles(values):
    if not values:
        return None
    low, high = np.percentile(values, [50, 95])
    return dict(p50=round(float(low), 4), p95=round(float(high), 4))


def summary(rows):
    full, clipped, empty = ([r for r in rows if r.kind == k] for k in ("full", "clipped", "empty"))
    calls = sum(r.called for r in rows)
    good = sum(r.within(150) for r in full)
    return dict(n=len(rows), called=calls, admissible=len(full),
                in_frame_called=sum(r.called for r in full),
                good75=sum(r.within(75) for r in full), good150=good,
                precision=good / calls if calls else None, recall=good / len(full) if full else None,
                error_mm=percentiles([r.error_mm for r in full if r.called]),
                clipped_n=len(clipped), clipped_called=sum(r.called for r in clipped),
                clipped_good75=sum(r.within(75) for r in clipped),
                clipped_good150=sum(r.within(150) for r in clipped),
                clipped_error_mm=percentiles([r.error_mm for r in clipped if r.called]),
                empty_n=len(empty), empty_fp=sum(r.called for r in empty),
                latency_ms=percentiles([r.latency_ms for r in rows]))


def changes(baseline, quality):
    pairs = list(zip(baseline, quality, strict=True))
    if any(a.kind != b.kind for a, b in pairs):
        raise ValueError("unpaired labels")

    def count(predicate):
        return dict(gained=sum(predicate(b) and not predicate(a) for a, b in pairs),
                    lost=sum(predicate(a) and not predicate(b) for a, b in pairs))

    return dict(good75=count(lambda r: r.kind == "full" and r.within(75)),
                good150=count(lambda r: r.kind == "full" and r.within(150)),
                clipped_called=count(lambda r: r.kind == "clipped" and r.called),
                empty_fp=count(lambda r: r.kind == "empty" and r.called))


def compare(split, detectors, resources):
    rows = {k: [] for k in ARMS}
    source = {}
    resources()
    for i, (im, tag) in enumerate(frames(split, source)):
        if i and i % 100 == 0:
            resources()
        tag = np.asarray(tag)
        if (im.dtype != np.uint8 or im.shape != (H, W, 3) or tag.shape != (15,)
                or not np.isfinite(tag).all() or tag[0] not in (0, 1) or tag[7] not in (0, 1)
                or tag[0] > tag[7]):
            raise ValueError(f"invalid {split} frame {i}")
        if i == 0:
            for _ in range(WARMUP):
                for name in ARMS:
                    detectors[name].detect(im, "front", 0.)
        for name in (ARMS if i % 2 == 0 else ARMS[::-1]):
            rows[name].append(measure(detectors[name], im, tag, i * .05))
    if len(rows["baseline"]) != SIZES[split]:
        raise ValueError(f"unexpected {split} size")
    return dict(input=source, arms={k: summary(v) for k, v in rows.items()},
                paired=changes(rows["baseline"], rows["quality"]))


def run(folder=MODEL):
    folder = Path(folder)
    target = folder.parent / "frames.json"
    if target.exists():
        raise FileExistsError(target)
    cv2.setNumThreads(1)
    from .cross_probe_run import resources
    resources()
    paths = dict(baseline=DEFAULT, quality=folder)
    models = {k: {f: digest(path / f) for f in ("foot.onnx", "fit.json")}
              for k, path in paths.items()}
    detectors = {k: GroundDetector(path, threshold=CUT, threads=1) for k, path in paths.items()}
    report = dict(source="synthetic, single front image, no tracker", models=models,
                  threshold=CUT, threads=1, provider="CPUExecutionProvider", ort=ort.__version__,
                  opencv=cv2.__version__, warmup_per_split=WARMUP,
                  timing="alternating order, detect only including preprocessing and decode, milliseconds",
                  criterion="full silhouette and error <=150 mm, clipped calls never count as full successes",
                  paired="gained means quality only, lost means baseline only",
                  sha256={k: digest(ROOT / k) for k in ("quality_eval.py", "quality_data.py",
                                                        "scenes.py", "evaluate.py", "infer.py")},
                  splits={})
    for name in SIZES:
        data = compare(name, detectors, resources)
        report["splits"][name] = data
        print(name, data["arms"], data["paired"], flush=True)
    payload = json.dumps(report, indent=2, allow_nan=False)
    with target.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(payload + "\n")
    return report


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("model", nargs="?", type=Path, default=MODEL)
    run(cli.parse_args().model)
