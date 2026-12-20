import json
from pathlib import Path
import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parent

def config(path='config.yaml'):
    with open(path, encoding='utf-8') as f: return yaml.safe_load(f)

def records(path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def resolve(path):
    path=Path(path)
    return path if path.is_absolute() else ROOT/path

def zone_mask(path, size, dataset_root=None):
    with Image.open(data_resolve(path, dataset_root)) as im:
        if im.size != size:
            raise ValueError(
                f"Zone size {im.size} differs from image {size}"
            )

        return np.asarray(im.convert("L")) > 127

def inside_fraction(box, integral):
    h,w=integral.shape[0]-1,integral.shape[1]-1
    x1=max(0,min(w-1,int(np.floor(box[0]))));y1=max(0,min(h-1,int(np.floor(box[1]))))
    x2=max(x1+1,min(w,int(np.ceil(box[2]))));y2=max(y1+1,min(h,int(np.ceil(box[3]))))
    count=integral[y2,x2]-integral[y1,x2]-integral[y2,x1]+integral[y1,x1]
    return float(count)/((x2-x1)*(y2-y1))

def integral_mask(mask):
    return np.pad(mask.astype(np.int64).cumsum(0).cumsum(1),((1,0),(1,0)))

def data_resolve(path, dataset_root=None):
    path = Path(path)

    if path.is_absolute():
        return path

    return Path(dataset_root) / path

