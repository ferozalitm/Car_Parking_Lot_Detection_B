# Parking Bay Detection (Occupied / Empty) with YOLO11s

Detects parking bays in a fixed-camera frame, classifies each as **occupied (class 1)** or **empty (class 2)**, and reports the **number of empty bays**.

The model is a YOLO11s (640x640) detector with a 2-class head. It is trained with a custom PyTorch loop. Bays that are unlabelled or outside the monitored zone do not count as background in the classification loss. Geometric and photometric augmentations are applied to the image, the ignore mask and the boxes together.

---

## 1. Project layout

```
.
├── config.yaml        # all parameters (paths, model, training, augmentation, inference)
├── common.py          # config loading, JSONL reading, zone mask helpers
├── dataset.py         # letterbox to 640x640, ignore mask, augmentation pipeline, collate
├── geometry.py        # synchronized flip / rotation / scale / translation / perspective
├── cropping.py        # object-aware square crop (last augmentation)
├── ignore_loss.py     # classification loss that ignores untrusted background anchors
├── train.py           # training + validation loop, saves best checkpoint by val loss
├── predict.py         # required prediction command -> JSONL
├── predict_bbox.py    # draws predicted boxes + scores on images and saves them
├── tune_count.py      # picks the empty-count confidence threshold on validation
├── evaluate.py        # official scorer (provided by examiner)
├── score_val.py       # scores validation predictions (provided by examiner)
├── resize_ckpt_size.py # optional: converts best_state.pt to a smaller FP16 checkpoint
├── requirements.txt
├── vis_bbox/          # example prediction overlays used in the Results section
├── yolo11s.pt         # pretrained YOLO11s weights (local copy)
├── runs_ignore/best_state.pt   # trained checkpoint (lowest validation loss)
└── data/              # images/, splits/, labels/, zones/ (examiner layout)
```

---

## 2. Setup

```
pip install -r requirements.txt
```

`requirements.txt` pins `ultralytics>=8.3.0,<8.4`, so use an 8.3.x release. The loss hook relies on the internals of the 8.3 `v8DetectionLoss` (see Limitations). It also needs `torch>=2.1`, `numpy`, `Pillow`, `PyYAML`, `pycocotools` and `opencv-python-headless`.

Keep `data/`, `evaluate.py` and `score_val.py` in this folder, as in the task layout.

---

## 3. How to run

```
# 1. Train (saves runs_ignore/best_state.pt)
python train.py --config config.yaml

# 2. Predict on validation and score it
python predict.py --split data/splits/val.jsonl --out val_predictions.jsonl
python score_val.py val_predictions.jsonl

# 3. Tune the empty-count threshold on validation, then set inference.count_conf in config.yaml
python tune_count.py --pred val_predictions.jsonl

# 4. Required test command
python predict.py --split data/splits/test.jsonl --out test_predictions.jsonl

# 5. Optional: save images with the predicted boxes drawn on them
python predict_bbox.py --split data/splits/val.jsonl --out_dir vis_val
```

Output format, one JSON line per image:
```
{"sample_id": "...", "prediction": {"boxes": [[x1, y1, x2, y2, score, class], ...], "empty_count": 12}}
```
Boxes are in original-image pixels. Class 1 is occupied and class 2 is empty.

---

## 4. Method

### 4.1 Model
- `YOLO11s` from Ultralytics, initialised from `yolo11s.pt`.
- The detection head is rebuilt with `nc=2`. All pretrained tensors whose shapes match are copied. The classification branch of the head is newly initialised.
- Internally the classes are 0 = occupied and 1 = empty. They are mapped to 1 and 2 on output.
- To change the head or the architecture, edit the model-building block in `train.py` and the matching block in `predict.py` / `predict_bbox.py`.

### 4.2 Input preparation (`dataset.py`)
- Each 1280x720 frame is letterboxed to 640x640 with scale 0.5, giving 640x360 pasted at the centre of a gray (114) canvas.
- The same transform is applied to the zone mask and the box coordinates.
- Training and validation both use the full frame. Nothing is grayed out in the image.

### 4.3 Ignore mask (zone and unknown bays)
For each image a boolean "trusted background" map is built:
1. Start from the lot's zone mask (white = monitored).
2. Set every `unknown` rectangle to false, expanded by `ignore.unknown_padding_px`.
3. Letterbox it with nearest-neighbour resizing, so it stays binary.

The map goes through all geometric augmentations together with the image.

### 4.4 Ignore-aware classification loss (`ignore_loss.py`)
The standard Ultralytics loss (task-aligned assignment, box loss, DFL) is kept. Only the classification BCE is replaced:
- For each feature stride (8, 16, 32) the trusted map is area-averaged to the feature-map size. An anchor is trusted if its value is >= `ignore.zone_threshold`.
- The BCE of an anchor is kept if the anchor is trusted **or** it is a positive (assigned to a known bay). Other anchors are zeroed.
- So unlabelled cars outside the zone, or in `unknown`, are not pushed towards "background". Known bays always contribute.

### 4.5 Augmentation (training only)
Order: geometry, then colour, then crop.

1. **Geometry** (`geometry.py`). One homography is built for rotation, scale, translation and perspective. It is applied to the image, the trusted map and the 4 corners of every box. The boxes are then re-enclosed as axis-aligned boxes and clipped. Boxes that shrink to slivers are dropped. A horizontal flip is drawn independently (`fliplr`), so it can happen without the other geometric transforms. Perspective can enlarge boxes slightly.
2. **Photometric**. Brightness, contrast and saturation are each scaled by a random factor in `[1-d, 1+d]`.
3. **Object-aware crop** (`cropping.py`). With probability `crop.prob`, a random square crop of `min_area`-1.0 of the canvas is taken and resized back to 640x640. A crop is accepted only if it keeps at least `min_bays` bays, each with at least `min_retained` of its area. Partly cut bays that are dropped are marked untrusted for the background loss. If no crop is accepted in `attempts` tries, the uncropped frame is used.

Validation and prediction use none of these. Mosaic is not used.

### 4.6 Training (`train.py`)
- Optimizer is AdamW with `lr` and `weight_decay` from the config, and gradient clipping at 10. There is no LR scheduler and no mixed precision.
- Each epoch trains on the training set and then computes the loss on the validation set with the same ignore-aware loss. No augmentation is applied to validation.
- The checkpoint with the **lowest validation loss** is saved to `runs_ignore/best_state.pt`. It is a plain PyTorch state dict with `epoch` and `val_loss`, not an Ultralytics `best.pt`.
- Training stops early after `training.patience` epochs without improvement.

### 4.7 Inference (`predict.py`)
1. The 2-class model is rebuilt and `best_state.pt` is loaded.
2. Ultralytics `predict` runs with `imgsz`, `conf`, `iou` and `max_det` from the `inference` section.
3. If `inference.apply_zone_filter` is true, a detection is kept only if at least 50% of its area is inside the zone image. For the hidden test lot the zone is all white, so nothing is removed.
4. Boxes are sorted by score and cut to `max_det`.
5. `empty_count` is the number of class-2 boxes with score >= `inference.count_conf`.

`predict.py` does not use `group` or `lot`. It reads only `sample_id`, `path` and `zone`.

### 4.8 Count threshold (`tune_count.py`)
Scans thresholds from 0.05 to 0.90 in steps of 0.025 on the validation predictions. It prints the value with the lowest empty-count MAE. Copy it into `inference.count_conf`. Re-run `predict.py` afterwards.

### 4.9 Visualisation (`predict_bbox.py`)
Runs the same model, zone filter and thresholds as `predict.py` and saves one JPEG per image with boxes drawn on it.
- Occupied is red and empty is green. Each box has a `occ 0.87` / `emp 0.91` tag.
- A header shows the `empty_count` and the number of boxes of each class.
- Options: `--out_dir`, `--max_images`, `--min_score` (default `inference.conf`), `--thickness`, `--quality`, `--config`.
- Colours are set in the `CLASSES` dictionary at the top of the file.

---

## 5. Results

### 5.1 Quantitative results (validation split)

Generate the numbers with:
```
python predict.py --split data/splits/val.jsonl --out val_predictions.jsonl
python score_val.py val_predictions.jsonl
```

| Metric | Value |
|---|---|
| AP (IoU 0.50:0.95, mean of 2 classes, %) | 95.2 |
| AP50 (%) | 98.9 |
| AP75 (%) | 98.9 |
| Bay accuracy | 99.9 |
| Empty-count MAE | 0.19 |

### 5.2 Qualitative results

Predictions drawn by `predict_bbox.py`, saved in `vis_bbox/`. **Red = occupied**, **green = empty**. Each box shows its class and confidence score. The banner at the top of each image shows the predicted `empty_count` and the number of boxes of each class. The images come from both training lots: `pucpr` and `ufpr04`.

**Lot `pucpr`**

| | |
|---|---|
| ![pucpr 2012-09-11 15:36:32](vis_bbox/pucpr_2012-09-11_15_36_32.jpg) | ![pucpr 2012-09-11 18:03:58](vis_bbox/pucpr_2012-09-11_18_03_58.jpg) |
| `pucpr_2012-09-11_15_36_32` | `pucpr_2012-09-11_18_03_58` |
| ![pucpr 2012-09-19 07:55:52](vis_bbox/pucpr_2012-09-19_07_55_52.jpg) | ![pucpr 2012-10-16 13:38:42](vis_bbox/pucpr_2012-10-16_13_38_42.jpg) |
| `pucpr_2012-09-19_07_55_52` | `pucpr_2012-10-16_13_38_42` |
| ![pucpr 2012-11-09 18:42:06](vis_bbox/pucpr_2012-11-09_18_42_06.jpg) | |
| `pucpr_2012-11-09_18_42_06` | |

**Lot `ufpr04`**

| | |
|---|---|
| ![ufpr04 2012-12-20 10:00:04](vis_bbox/ufpr04_2012-12-20_10_00_04.jpg) | ![ufpr04 2012-12-20 14:30:09](vis_bbox/ufpr04_2012-12-20_14_30_09.jpg) |
| `ufpr04_2012-12-20_10_00_04` | `ufpr04_2012-12-20_14_30_09` |
| ![ufpr04 2012-12-26 16:35:13](vis_bbox/ufpr04_2012-12-26_16_35_13.jpg) | ![ufpr04 2013-01-15 19:56:58](vis_bbox/ufpr04_2013-01-15_19_56_58.jpg) |
| `ufpr04_2012-12-26_16_35_13` | `ufpr04_2013-01-15_19_56_58` |
| ![ufpr04 2013-01-22 21:00:16](vis_bbox/ufpr04_2013-01-22_21_00_16.jpg) | |
| `ufpr04_2013-01-22_21_00_16` | |

To reproduce them:
```
python predict_bbox.py --split data/splits/val.jsonl --out_dir vis_bbox
```

---

## 6. Configuration (`config.yaml`)

Everything is set from the config file. These are the sections and keys the code reads:

| Section | Keys |
|---|---|
| `paths` | `dataset_root`, `train_split`, `val_split`, `train_labels`, `val_labels`, `pretrained`, `weights` |
| `model` | `imgsz` (must be 640) |
| `training` | `seed`, `device`, `batch`, `workers`, `epochs`, `lr`, `weight_decay`, `patience`, `brightness`, `contrast`, `saturation` |
| `training.geometry` | `prob`, `degrees`, `scale`, `translate`, `perspective`, `fliplr` |
| `training.crop` | `prob`, `min_area`, `min_bays`, `min_retained`, `attempts` |
| `ignore` | `unknown_padding_px`, `zone_threshold` |
| `inference` | `conf`, `iou`, `max_det`, `device`, `apply_zone_filter`, `count_conf` |

Notes:
- If `geometry.*` or `crop.*` keys are missing, the code falls back to its own defaults. These are geometry `prob` 0.8, `degrees` 5, `scale` 0.15, `translate` 0.05, `perspective` 0.0002, `fliplr` 0.5. For crop they are `prob` 0.3, `min_area` 0.7, `min_retained` 0.7, `min_bays` 3 and `attempts` 10. The values in `config.yaml` take precedence.
- Set `fliplr: 0` or `crop.prob: 0` to turn those augmentations off.
- Paths in the config, and image or zone paths inside the JSONL files, can be relative or absolute. `dataset_root` is the base for relative image, zone and split paths.
- If `paths.pretrained` points to a local file it is used. Otherwise Ultralytics downloads it.

---

## 7. Limitations

- **Loss hook depends on the Ultralytics version.** It is written for the 8.3.x `v8DetectionLoss` (`.bce` and `.stride`). It raises an error if the anchor count or loss internals differ. Keep to `ultralytics<8.4`.
- **Checkpoint choice.** The checkpoint is selected by validation loss, which is only a proxy for COCO AP. Check AP with `score_val.py`.
- **Ignoring is per anchor.** Negatives are ignored by anchor position, not by whether a predicted box overlaps an ignored area. Unknown regions are never used as positives.
- **Letterbox mismatch between training and inference.** Training uses a 640x640 canvas with gray bars above and below. `predict.py` passes the image to Ultralytics, which letterboxes to about 640x384 with minimal padding. Object scale is the same. Padding and context differ slightly.
- **Generalisation.** There are only two training lots and two cameras. Leave-one-lot-out validation is the best check of how well the model works on a new camera.

