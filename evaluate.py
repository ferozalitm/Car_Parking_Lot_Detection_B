"""Scorer for the parking bay occupancy task (the same code is used to score your predictions on our hidden test set).

Prediction of an image: {"boxes": [[x1, y1, x2, y2, score, class], ...], "empty_count": int}, in pixels of
the original image; class 1 is an occupied bay and 2 an empty bay; empty_count is the number of empty bays
you would show on the entrance display.

Only the monitored zone of the camera is scored (field "zone" of the split file, a mask of the lot under
data/zones/, the union of the boxes of its labelled bays): a detection with less than half of its box
inside the zone is removed before scoring, as the VisDrone toolkit does with its ignored regions, since
PKLot labels only part of each lot. Every true box lies inside the zone.

Metrics (pycocotools for the AP; all values in percent except the counts):
  * ap (primary): COCO AP over IoU 0.50:0.05:0.95, averaged over the two classes, with up to 200
    detections per image; ap50, ap75; "ap/occupied", "ap/empty". A true box is the bounding rectangle
    of a bay. Bays whose state is unknown in PKLot are crowd regions of both classes: a detection on one
    is neither a true nor a false positive;
  * bay_accuracy: share of the true bays (known state) that are matched by a predicted box at IoU >= 0.5
    (one to one, highest score first, any class) with the right class; bay_recall: share matched at all;
  * empty_count_mae, empty_count_exact: error of empty_count against the true number of empty bays, and
    the share of images where it is exact.
A missing image counts as an image with no boxes and an empty_count of 0.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

CLASSES = ("occupied", "empty")
MAX_DETS = 200


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def check_prediction(p: Any) -> str | None:
    """None when the prediction has the right form, otherwise the problem."""
    if not isinstance(p, dict) or not isinstance(p.get("boxes"), list):
        return "prediction must be an object with a list 'boxes'"
    for b in p["boxes"]:
        if not (isinstance(b, list) and len(b) == 6 and all(_number(x) for x in b)):
            return "each box must be [x1, y1, x2, y2, score, class] of finite numbers"
        if b[2] < b[0] or b[3] < b[1]:
            return "each box needs x2 >= x1 and y2 >= y1"
        if b[5] not in (1, 2):
            return "class must be 1 (occupied) or 2 (empty)"
    c = p.get("empty_count")
    if not isinstance(c, int) or isinstance(c, bool) or c < 0:
        return "empty_count must be an integer >= 0"
    return None


def read_predictions(path: Path, ids: set[str]) -> dict[str, dict]:
    predictions: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"predictions line {number} is not JSON: {exc}") from exc
            if not isinstance(record, dict) or "sample_id" not in record or "prediction" not in record:
                raise ValueError(f"predictions line {number}: needs sample_id and prediction")
            sid = record["sample_id"]
            if sid not in ids:
                raise ValueError(f"predictions line {number}: sample_id {sid!r} is not in this split")
            if sid in predictions:
                raise ValueError(f"predictions line {number}: sample_id {sid!r} appears twice")
            problem = check_prediction(record["prediction"])
            if problem:
                raise ValueError(f"predictions line {number} ({sid}): {problem}")
            predictions[sid] = record["prediction"]
    return predictions


def load_zone(path: Path) -> np.ndarray:
    """Integral image of a zone mask (white inside), padded with a leading row and column of zeros."""
    from PIL import Image
    mask = (np.asarray(Image.open(path).convert("L")) > 127).astype(np.int64)
    return np.pad(mask.cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def in_zone(boxes: list, integral: np.ndarray) -> list:
    """The boxes with at least half of their pixels inside the zone."""
    h, w = integral.shape[0] - 1, integral.shape[1] - 1
    kept = []
    for b in boxes:
        x1, y1 = min(max(int(math.floor(b[0])), 0), w - 1), min(max(int(math.floor(b[1])), 0), h - 1)
        x2, y2 = min(max(int(math.ceil(b[2])), x1 + 1), w), min(max(int(math.ceil(b[3])), y1 + 1), h)
        inside = integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]
        if inside >= 0.5 * (x2 - x1) * (y2 - y1):
            kept.append(b)
    return kept


def coco_metrics(ids: list[str], labels: dict, predictions: dict) -> dict[str, float]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    index = {sid: i + 1 for i, sid in enumerate(ids)}
    gt = {"images": [{"id": i} for i in index.values()],
          "categories": [{"id": c + 1, "name": n} for c, n in enumerate(CLASSES)], "annotations": []}

    def add(image: int, box: list, category: int, crowd: int) -> None:
        x1, y1, x2, y2 = box[:4]
        gt["annotations"].append({"id": len(gt["annotations"]) + 1, "image_id": image, "category_id": category,
                                  "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": crowd})
    dets = []
    for sid in ids:
        for b in labels[sid]["bays"]:
            add(index[sid], b, b[4], 0)
        for b in labels[sid]["unknown"]:
            for category in (1, 2):
                add(index[sid], b, category, 1)
        boxes = sorted(predictions.get(sid, {"boxes": []})["boxes"], key=lambda b: -b[4])[:MAX_DETS]
        dets += [{"image_id": index[sid], "category_id": int(c), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s}
                 for x1, y1, x2, y2, s, c in boxes]
    zero = {"ap": 0.0, "ap50": 0.0, "ap75": 0.0} | {f"ap/{n}": 0.0 for n in CLASSES}
    if not dets:
        return zero
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = gt
        coco.createIndex()
        ev = COCOeval(coco, coco.loadRes(dets), "bbox")
        ev.params.maxDets = [1, 10, MAX_DETS]
        ev.evaluate()
        ev.accumulate()
    precision = ev.eval["precision"][:, :, :, 0, -1]          # IoU x recall x class, all areas, 200 detections

    def mean(a: np.ndarray) -> float:
        return 100 * float(a[a > -1].mean()) if (a > -1).any() else 0.0
    return {"ap": mean(precision), "ap50": mean(precision[0]), "ap75": mean(precision[5])} | \
        {f"ap/{n}": mean(precision[:, :, c]) for c, n in enumerate(CLASSES)}


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda c: (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)


def bay_matches(truth: list, boxes: list) -> tuple[int, int]:
    """(true bays matched, matched with the right class): predicted boxes highest score first, each takes
    the free true bay of highest IoU >= 0.5."""
    if not truth or not boxes:
        return 0, 0
    t = np.array([b[:4] for b in truth], dtype=float)
    order = sorted(range(len(boxes)), key=lambda i: -boxes[i][4])
    ious = _iou(np.array([boxes[i][:4] for i in order], dtype=float), t)
    used = np.zeros(len(truth), dtype=bool)
    matched = right = 0
    for k, i in enumerate(order):
        cand = np.where(used, -1.0, ious[k])
        j = int(np.argmax(cand))
        if cand[j] >= 0.5:
            used[j] = True
            matched += 1
            right += int(boxes[i][5] == truth[j][4])
    return matched, right


def evaluate(predictions_path: Path, manifest_path: Path, labels_path: Path) -> dict[str, Any]:
    samples = {s["sample_id"]: s for s in read_jsonl(manifest_path)}
    labels = {r["sample_id"]: r["label"] for r in read_jsonl(labels_path)}
    if set(samples) != set(labels):
        raise ValueError("the split's sample list and label file do not hold the same samples")
    predictions = read_predictions(predictions_path, set(samples))
    task_dir = Path(manifest_path).resolve().parents[2]
    zones = {z: load_zone(task_dir / z) for z in {s["zone"] for s in samples.values()}}
    dropped = 0
    for sid, pred in predictions.items():
        kept = in_zone(pred["boxes"], zones[samples[sid]["zone"]])
        dropped += len(pred["boxes"]) - len(kept)
        predictions[sid] = pred | {"boxes": kept}
    ids = sorted(samples)
    metrics = coco_metrics(ids, labels, predictions)
    n_bays = matched = right = 0
    errors = []
    for sid in ids:
        pred = predictions.get(sid, {"boxes": [], "empty_count": 0})
        truth = labels[sid]["bays"]
        m, r = bay_matches(truth, pred["boxes"])
        n_bays += len(truth)
        matched += m
        right += r
        errors.append(pred["empty_count"] - sum(b[4] == 2 for b in truth))
    errors = np.array(errors, dtype=float)
    metrics |= {"bay_accuracy": 100 * right / max(1, n_bays), "bay_recall": 100 * matched / max(1, n_bays),
                "empty_count_mae": float(np.abs(errors).mean()), "empty_count_exact": 100 * float((errors == 0).mean()),
                "bays_scored": float(n_bays), "detections_outside_zone": float(dropped)}
    return {"n_samples": len(ids), "n_missing": len(set(ids) - set(predictions)),
            "primary": {"name": "ap", "value": metrics["ap"]}, "metrics": metrics}
