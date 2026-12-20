"""Object-aware crop, applied AFTER geometry and photometric augmentation.

Inputs are already 640x640. Square crops are resized back to 640 to avoid
aspect-ratio distortion. Partially removed positive bays are marked ignored.
"""
import random
import cv2
import numpy as np


def object_aware_crop(image, valid, boxes, classes, cfg):
    if random.random() >= float(cfg.get('prob', 0.3)):
        return image, valid, boxes, classes
    h, w = image.shape[:2]
    assert h == w, 'Square letterboxed image required'
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    cls = list(classes)
    if not len(b):
        return image, valid, boxes, classes
    min_area = float(cfg.get('min_area', 0.7))
    retained = float(cfg.get('min_retained', 0.7))
    min_bays = int(cfg.get('min_bays', 3))
    attempts = int(cfg.get('attempts', 10))
    for _ in range(attempts):
        side = min(w, max(2, int(round(w * random.uniform(min_area, 1.0) ** 0.5))))
        left = random.randint(0, w-side)
        top = random.randint(0, h-side)
        right, bottom = left+side, top+side
        clipped = b.copy()
        clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], left, right)
        clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], top, bottom)
        original_area = np.maximum((b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1]), 1e-6)
        visible_area = np.maximum(clipped[:, 2]-clipped[:, 0], 0)*np.maximum(clipped[:, 3]-clipped[:, 1], 0)
        keep = (visible_area/original_area >= retained) & (visible_area > 4)
        if int(keep.sum()) < min_bays:
            continue
        crop_valid = valid[top:bottom, left:right].copy()
        # Exclude any partly visible but discarded positive from background loss.
        for box, area, accepted in zip(clipped, visible_area, keep):
            if accepted or area <= 0:
                continue
            x1, y1, x2, y2 = box
            xa = max(0, int(np.floor(x1-left)))
            ya = max(0, int(np.floor(y1-top)))
            xb = min(side, int(np.ceil(x2-left)))
            yb = min(side, int(np.ceil(y2-top)))
            crop_valid[ya:yb, xa:xb] = False
        cropped = image[top:bottom, left:right]
        out_img = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
        out_valid = cv2.resize(crop_valid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        kept_boxes = clipped[keep].copy()
        kept_boxes[:, [0, 2]] = (kept_boxes[:, [0, 2]] - left) * w / side
        kept_boxes[:, [1, 3]] = (kept_boxes[:, [1, 3]] - top) * h / side
        return out_img, out_valid, kept_boxes.tolist(), [c for c, k in zip(cls, keep) if k]
    # If no suitable crop is found, keep the augmented full frame.
    return image, valid, boxes, classes
