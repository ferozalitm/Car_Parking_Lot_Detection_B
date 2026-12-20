"""Visualise predictions: overlay bay boxes + scores on each image and save them.

Usage:
    python predict_bbox.py --split data/splits/val.jsonl --out_dir vis_val
    python predict_bbox.py --split data/splits/test.jsonl --out_dir vis_test --max_images 50

Uses the same model loading, zone filtering and thresholds as predict.py.
Colours: occupied (class 1) = red, empty (class 2) = green. Both are editable below.
"""
import argparse, copy, re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
import torch
from common import (
    config,
    records,
    resolve,
    data_resolve,
    zone_mask,
    integral_mask,
    inside_fraction,
)

# class id (1-based, as in predict.py) -> (name, RGB colour)
CLASSES = {1: ('occupied', (255, 40, 40)), 2: ('empty', (30, 220, 60))}


def load_font(size):
    for name in ('DejaVuSans-Bold.ttf', 'arialbd.ttf', 'arial.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def load_model(c):
    """Rebuild the 2-class YOLO11 and load the custom state_dict (same as predict.py)."""
    pre = resolve(c['paths']['pretrained'])
    pretrained = str(pre) if pre.exists() else c['paths']['pretrained']
    base = YOLO(pretrained)
    from ultralytics.nn.tasks import DetectionModel
    arch = copy.deepcopy(base.model.yaml)
    arch['nc'] = 2
    model = DetectionModel(cfg=arch, nc=2, verbose=False)
    ckpt = torch.load(resolve(c['paths']['weights']), map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['state_dict'], strict=True)
    yolo = YOLO(pretrained)
    yolo.model = model
    return yolo


def draw_boxes(im, boxes, empty_count, thickness, font, header_font):
    """boxes: [[x1, y1, x2, y2, score, class], ...] in original-image pixels."""
    d = ImageDraw.Draw(im)
    for x1, y1, x2, y2, score, cls in boxes:
        name, color = CLASSES[int(cls)]
        d.rectangle([x1, y1, x2, y2], outline=color, width=thickness)
        text = f'{name[:3]} {score:.2f}'  # e.g. "emp 0.91" / "occ 0.87"
        l, t, r, b = d.textbbox((0, 0), text, font=font)
        tw, th = r - l, b - t
        ty = y1 - th - 4 if y1 - th - 4 >= 0 else y1  # keep label inside the image
        d.rectangle([x1, ty, x1 + tw + 4, ty + th + 4], fill=color)
        d.text((x1 + 2, ty + 2 - t), text, fill=(0, 0, 0), font=font)

    # Header with legend and counts
    n_occ = sum(int(b[5]) == 1 for b in boxes)
    header = f'Empty (counted): {empty_count} | Empty boxes: {sum(int(b[5]) == 2 for b in boxes)} | Occupied boxes: {n_occ}'
    l, t, r, b = d.textbbox((0, 0), header, font=header_font)
    d.rectangle([0, 0, r - l + 16, b - t + 12], fill=(0, 0, 0))
    d.text((8, 6 - t), header, fill=(255, 255, 255), font=header_font)
    return im


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', required=True)
    p.add_argument('--out_dir', default='vis_bbox')
    p.add_argument('--config', default='config.yaml')
    p.add_argument('--max_images', type=int, default=0, help='0 = all images')
    p.add_argument('--min_score', type=float, default=None,
                   help='only draw boxes with score >= this (default: inference.conf)')
    p.add_argument('--thickness', type=int, default=2)
    p.add_argument('--quality', type=int, default=95, help='JPEG quality')
    a = p.parse_args()

    c = config(a.config)
    inf = c['inference']
    root = c['paths']['dataset_root']
    min_score = inf['conf'] if a.min_score is None else a.min_score
    yolo = load_model(c)

    split_path = Path(a.split)
    if not split_path.is_absolute() and not split_path.exists():
        split_path = Path(root) / split_path

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    font = load_font(14)
    header_font = load_font(22)

    n = 0
    for sample in records(split_path):
        if a.max_images and n >= a.max_images:
            break
        im = Image.open(data_resolve(sample['path'], root)).convert('RGB')
        w, h = im.size
        result = yolo.predict(source=im, imgsz=c['model']['imgsz'], conf=inf['conf'], iou=inf['iou'],
                              max_det=inf['max_det'], device=inf['device'], verbose=False)[0]
        integral = None
        if inf['apply_zone_filter']:
            integral = integral_mask(zone_mask(sample['zone'], (w, h), root))

        boxes = []
        for xy, score, cls in zip(result.boxes.xyxy.cpu().numpy(),
                                  result.boxes.conf.cpu().numpy(),
                                  result.boxes.cls.cpu().numpy()):
            box = [float(v) for v in xy] + [float(score), int(cls) + 1]
            if integral is None or inside_fraction(box, integral) >= 0.5:
                boxes.append(box)
        boxes.sort(key=lambda b: -b[4])
        boxes = boxes[:int(inf['max_det'])]
        empty_count = sum(b[5] == 2 and b[4] >= inf['count_conf'] for b in boxes)

        shown = [b for b in boxes if b[4] >= min_score]
        draw_boxes(im, shown, empty_count, a.thickness, font, header_font)
        name = re.sub(r'[^\w.-]', '_', str(sample['sample_id']))
        im.save(out_dir / f'{name}.jpg', quality=a.quality)
        n += 1
        if n % 20 == 0:
            print(f'{n} images done')
    print(f'Saved {n} images to {out_dir}')


if __name__ == '__main__':
    main()
