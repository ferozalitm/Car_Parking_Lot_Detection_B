"""Synchronized random projective transform for RGB, supervision mask and XYXY boxes."""
import random
import cv2
import numpy as np


def augment(image, valid, boxes, cfg):
    """image HWC uint8; valid HW bool; boxes Nx4 XYXY pixels. Returns same types."""
    h, w = image.shape[:2]
    apply_geo = random.random() < float(cfg.get('prob', 0.8))
    apply_flip = random.random() < float(cfg.get('fliplr', 0.5))
    if not apply_geo and not apply_flip:
        return image, valid, boxes
    degrees = float(cfg.get('degrees', 5.0)) if apply_geo else 0.0
    scale = float(cfg.get('scale', 0.15)) if apply_geo else 0.0
    translate = float(cfg.get('translate', 0.05)) if apply_geo else 0.0
    perspective = float(cfg.get('perspective', 0.0002)) if apply_geo else 0.0
    angle = random.uniform(-degrees, degrees)
    factor = random.uniform(1-scale, 1+scale)
    tx = random.uniform(-translate, translate)*w
    ty = random.uniform(-translate, translate)*h
    # Rotation and scaling around the image center.
    A = np.eye(3, dtype=np.float64)
    A[:2] = cv2.getRotationMatrix2D((w/2, h/2), angle, factor)
    T = np.array([[1., 0., tx], [0., 1., ty], [0., 0., 1.]])
    P = np.eye(3)
    P[2, 0] = random.uniform(-perspective, perspective)
    P[2, 1] = random.uniform(-perspective, perspective)
    C = np.array([[1., 0., -w/2], [0., 1., -h/2], [0., 0., 1.]])
    Ci = np.array([[1., 0., w/2], [0., 1., h/2], [0., 0., 1.]])
    # Perspective about center, then rotate/scale/translate.
    M = T @ A @ Ci @ P @ C
    transformed = cv2.warpPerspective(image, M, (w, h), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    # Conservative supervision: only locations with valid original source pixels are trusted.
    transformed_valid = cv2.warpPerspective(valid.astype(np.uint8), M, (w, h),
                                            flags=cv2.INTER_NEAREST,
                                            borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if apply_flip:
        transformed = cv2.flip(transformed, 1)
        transformed_valid = np.fliplr(transformed_valid).copy()
    if len(boxes) == 0:
        return transformed, transformed_valid, np.asarray(boxes).reshape(0, 4), np.zeros(0, dtype=bool)
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    corners = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], axis=1)
    homog = np.concatenate([corners, np.ones((*corners.shape[:2], 1))], axis=-1)
    projected = homog @ M.T
    denom = projected[..., 2:3]
    denom = np.where(np.abs(denom) < 1e-8, np.where(denom < 0, -1e-8, 1e-8), denom)
    xy = projected[..., :2] / denom
    if apply_flip:
        xy[..., 0] = w - xy[..., 0]  # continuous box-edge coordinates
    x1 = np.clip(xy[..., 0].min(1), 0, w)
    y1 = np.clip(xy[..., 1].min(1), 0, h)
    x2 = np.clip(xy[..., 0].max(1), 0, w)
    y2 = np.clip(xy[..., 1].max(1), 0, h)
    new = np.stack([x1, y1, x2, y2], axis=1)
    # Do not keep boxes clipped down to tiny slivers.
    old_area = np.maximum((b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1]), 1e-6)
    new_area = np.maximum(x2-x1, 0)*np.maximum(y2-y1, 0)
    keep = (x2-x1 >= 2) & (y2-y1 >= 2) & (new_area >= 0.15*old_area*factor**2)
    return transformed, transformed_valid, new.astype(np.float32), keep
