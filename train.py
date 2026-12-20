import argparse,copy,random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from ultralytics import YOLO
from common import config,resolve
from dataset import ParkingDataset,collate
from ignore_loss import install_ignore_loss

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='config.yaml');args=p.parse_args()
    c=config(args.config);t=c['training'];seed=int(t['seed']);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    device=torch.device(t['device'] if torch.cuda.is_available() or t['device']=='cpu' else 'cpu')
    size=int(c['model']['imgsz']);assert size==640,'This implementation is validated for a 640 square canvas'
    train=ParkingDataset(c['paths']['train_split'],c['paths']['train_labels'],size,True,c)
    val=ParkingDataset(c['paths']['val_split'],c['paths']['val_labels'],size,False,c)
    tr=DataLoader(train,batch_size=int(t['batch']),shuffle=True,num_workers=int(t['workers']),collate_fn=collate,pin_memory=device.type=='cuda')
    va=DataLoader(val,batch_size=int(t['batch']),shuffle=False,num_workers=int(t['workers']),collate_fn=collate)
    yolo=YOLO(str(resolve(c['paths']['pretrained'])) if resolve(c['paths']['pretrained']).exists() else c['paths']['pretrained']);model=yolo.model.to(device)
    if model.model[-1].nc!=2:
        # Rebuild the detection head with two classes and transfer compatible pretrained tensors.
        from ultralytics.nn.tasks import DetectionModel
        cfg=copy.deepcopy(model.yaml);cfg['nc']=2
        new=DetectionModel(cfg=cfg,nc=2,verbose=False).to(device)
        src=model.state_dict();dst=new.state_dict()
        dst.update({k:v for k,v in src.items() if k in dst and dst[k].shape==v.shape})
        new.load_state_dict(dst);model=new
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from types import SimpleNamespace
    model.args = SimpleNamespace(**DEFAULT_CFG_DICT)
    hook=install_ignore_loss(model,float(c['ignore']['zone_threshold']))
    optimizer=torch.optim.AdamW(model.parameters(),lr=float(t['lr']),weight_decay=float(t['weight_decay']))
    out=resolve('runs_ignore');out.mkdir(parents=True,exist_ok=True)
    best=float('inf');stale=0
    for epoch in range(int(t['epochs'])):
        model.train();total=0.0
        for batch in tr:
            batch={k:v.to(device,non_blocking=True) for k,v in batch.items()}
            batch['img']=batch['img'].float()/255.0
            hook.set_batch(batch['valid'])
            optimizer.zero_grad(set_to_none=True)
            # Model computes standard TAL, box and DFL; only BCE negatives are masked.
            loss,parts=model.loss(batch)
            loss.sum().backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10.0);optimizer.step()
            total+=loss.detach().sum().item()
        model.eval();vt=0.0
        with torch.no_grad():
            for batch in va:
                batch={k:v.to(device) for k,v in batch.items()};batch['img']=batch['img'].float()/255.0
                hook.set_batch(batch['valid'])
                loss,_=model.loss(batch);vt+=loss.sum().item()
        metric=vt/max(1,len(va));print(f'epoch {epoch+1}: train_loss={total/max(1,len(tr)):.4f} val_loss={metric:.4f}',flush=True)
        if metric<best:
            best=metric;stale=0
            torch.save({'state_dict':model.state_dict(),'epoch':epoch+1,'val_loss':best},out/'best_state.pt')
        else:
            stale+=1
            if stale>=int(t['patience']):break
    print('Saved',out/'best_state.pt')
if __name__=='__main__':main()
