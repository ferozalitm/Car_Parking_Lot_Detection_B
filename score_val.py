"""Score your validation predictions: python score_val.py my_val_predictions.jsonl
Needs numpy, pillow and pycocotools (pip install pycocotools)."""
import json, sys
from pathlib import Path
from evaluate import evaluate
here = Path(__file__).resolve().parent
print(json.dumps(evaluate(Path(sys.argv[1]), here / "/local/mnt/workspace/feroz/Statistics/MBZUAI/Project_Car_parking_detection/parking_yolo11_v2_ignoreBkgdLoss_FlipRotSclPerspTrans/data/splits/val.jsonl", here / "/local/mnt/workspace/feroz/Statistics/MBZUAI/Project_Car_parking_detection/parking_yolo11_v2_ignoreBkgdLoss_FlipRotSclPerspTrans/data/labels/val.jsonl"), indent=2))
