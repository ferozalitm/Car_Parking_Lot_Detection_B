import argparse,json,copy
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
import torch
from common import (
    config,
    records,
    resolve,
    data_resolve,
    zone_mask,
    integral_mask,
    inside_fraction
)

def main():
    p=argparse.ArgumentParser();p.add_argument('--split',required=True);p.add_argument('--out',required=True)
    p.add_argument('--config',default='config.yaml');a=p.parse_args();c=config(a.config);inf=c['inference']
    # Reconstruct the exact 2-class architecture and load custom PyTorch state_dict.
    pretrained=str(resolve(c['paths']['pretrained'])) if resolve(c['paths']['pretrained']).exists() else c['paths']['pretrained']
    base=YOLO(pretrained);from ultralytics.nn.tasks import DetectionModel
    arch=copy.deepcopy(base.model.yaml);arch['nc']=2
    model=DetectionModel(cfg=arch,nc=2,verbose=False)
    ckpt=torch.load(resolve(c['paths']['weights']),map_location='cpu',weights_only=True)
    model.load_state_dict(ckpt['state_dict'],strict=True)
    yolo=YOLO(pretrained);yolo.model=model
    output=Path(a.out);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w') as f:

        split_path = Path(a.split)
        if not split_path.is_absolute():
            split_path = Path(c["paths"]["dataset_root"]) / split_path

        for sample in records(split_path):
            im = Image.open(
                    data_resolve(
                        sample["path"],
                        c["paths"]["dataset_root"]
                    )
                ).convert("RGB")
            w,h=im.size
            result=yolo.predict(source=im,imgsz=c['model']['imgsz'],conf=inf['conf'],iou=inf['iou'],
                                max_det=inf['max_det'],device=inf['device'],verbose=False)[0]
            mask = zone_mask(
                    sample["zone"],
                    (w, h),
                    c["paths"]["dataset_root"]
                ) if inf["apply_zone_filter"] else None
            integral=integral_mask(mask) if mask is not None else None
            boxes=[]
            for xy,score,cls in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy(),result.boxes.cls.cpu().numpy()):
                box=[float(v) for v in xy]+[float(score),int(cls)+1]
                if integral is None or inside_fraction(box,integral)>=0.5:boxes.append(box)
            boxes.sort(key=lambda b:-b[4]);boxes=boxes[:int(inf['max_det'])]
            count=sum(b[5]==2 and b[4]>=inf['count_conf'] for b in boxes)
            f.write(json.dumps({'sample_id':sample['sample_id'],'prediction':{'boxes':boxes,'empty_count':count}})+'\n')
    print('Saved',output)
if __name__=='__main__':main()
