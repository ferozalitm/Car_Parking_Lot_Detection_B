"""Full-frame images, known labels, and dense ignore mask, letterboxed to 640."""
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageEnhance
from common import records, resolve, zone_mask, data_resolve
from geometry import augment
from cropping import object_aware_crop

class ParkingDataset(Dataset):
    def __init__(self, split, labels, size=640, train=False, cfg=None):
        self.dataset_root = cfg["paths"]["dataset_root"]
        self.samples=list(records(resolve(split)))
        self.labels={str(x['sample_id']):x['label'] for x in records(resolve(labels))}
        assert set(str(x['sample_id']) for x in self.samples)==set(self.labels)
        self.size=size;self.train=train;self.cfg=cfg
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):
        s=self.samples[i];lab=self.labels[str(s['sample_id'])]
        image_path = data_resolve( s['path'], self.dataset_root)
        im = Image.open(image_path).convert('RGB')
        w, h = im.size

        zone = zone_mask( s['zone'], (w, h), self.dataset_root )
        valid=zone.copy()
        pad=int(self.cfg['ignore']['unknown_padding_px'])
        for b in lab.get('unknown',[]):
            x1,y1,x2,y2=map(float,b[:4]);x1=max(0,int(np.floor(x1))-pad);y1=max(0,int(np.floor(y1))-pad)
            x2=min(w,int(np.ceil(x2))+pad);y2=min(h,int(np.ceil(y2))+pad)
            valid[y1:y2,x1:x2]=False
        scale=min(self.size/w,self.size/h);nw=int(round(w*scale));nh=int(round(h*scale))
        px=(self.size-nw)//2;py=(self.size-nh)//2
        canvas=Image.new('RGB',(self.size,self.size),(114,114,114))
        canvas.paste(im.resize((nw,nh),Image.Resampling.BILINEAR),(px,py))
        # Use nearest interpolation to preserve binary ignore geometry.
        vm=Image.new('L',(self.size,self.size),0)
        vm.paste(Image.fromarray(valid.astype(np.uint8)*255).resize((nw,nh),Image.Resampling.NEAREST),(px,py))
        # Construct known boxes in letterboxed pixel coordinates before augmentation.
        boxes=[];classes=[]
        for b in lab['bays']:
            x1,y1,x2,y2,c=b[:5]
            if int(c) not in (1,2):continue
            x1=max(0,min(w,float(x1)));x2=max(0,min(w,float(x2)))
            y1=max(0,min(h,float(y1)));y2=max(0,min(h,float(y2)))
            if x2<=x1 or y2<=y1:continue
            boxes.append([x1*scale+px,y1*scale+py,x2*scale+px,y2*scale+py]);classes.append(int(c)-1)
        arr=np.asarray(canvas).copy()
        valid_arr=(np.asarray(vm)>127).copy()
        if self.train:
            geo=self.cfg['training']['geometry']
            transformed=augment(arr,valid_arr,np.asarray(boxes,dtype=np.float32).reshape(-1,4),geo)
            if len(transformed)==4:
                arr,valid_arr,new_boxes,keep=transformed
                boxes=new_boxes[keep].tolist()
                classes=[c for c,k in zip(classes,keep) if k]
            else:
                arr,valid_arr,boxes=transformed
            canvas=Image.fromarray(arr)
            a=self.cfg['training']
            for enhancer,key in ((ImageEnhance.Brightness,'brightness'),(ImageEnhance.Contrast,'contrast'),(ImageEnhance.Color,'saturation')):
                delta=float(a[key]);canvas=enhancer(canvas).enhance(random.uniform(1-delta,1+delta))
            arr=np.asarray(canvas).copy()
            # Cropping deliberately runs LAST, after geometric and photometric transforms.
            arr,valid_arr,boxes,classes=object_aware_crop(
                arr,valid_arr,boxes,classes,a['crop'])
        boxes_xywh=[]
        for x1,y1,x2,y2 in boxes:
            boxes_xywh.append([(x1+x2)/(2*self.size),(y1+y2)/(2*self.size),
                               (x2-x1)/self.size,(y2-y1)/self.size])
        return {'img':torch.from_numpy(arr.copy()).permute(2,0,1).contiguous(),
                'valid':torch.from_numpy(valid_arr.copy()),
                'bboxes':torch.tensor(boxes_xywh,dtype=torch.float32).reshape(-1,4),
                'cls':torch.tensor(classes,dtype=torch.float32).reshape(-1,1)}

def collate(items):
    idx=[];bb=[];cl=[]
    for i,x in enumerate(items):
        n=len(x['cls']);idx.append(torch.full((n,),i,dtype=torch.long));bb.append(x['bboxes']);cl.append(x['cls'])
    return {'img':torch.stack([x['img'] for x in items]),'valid':torch.stack([x['valid'] for x in items]),
            'batch_idx':torch.cat(idx),'bboxes':torch.cat(bb),'cls':torch.cat(cl)}
