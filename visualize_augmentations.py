"""Save the augmented/transformed training images of ONE epoch (epoch 1). No model, no training."""
import argparse,random
import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image,ImageDraw
from common import config,resolve
from dataset import ParkingDataset,collate

BOX_COLORS={0:(255,40,40),1:(30,220,60)}  # class 0 = occupied (red), class 1 = empty (green)

def save_aug_batch(batch,batch_no,save_dir,state,max_images,draw_boxes,save_masks):
    """Save the CPU uint8 images of a batch exactly as they would enter the model (after all augmentation)."""
    imgs=batch['img']  # B,3,640,640 uint8
    for j in range(imgs.shape[0]):
        if max_images and state['n']>=max_images:return
        im=Image.fromarray(imgs[j].permute(1,2,0).numpy())
        if draw_boxes:
            d=ImageDraw.Draw(im);sel=(batch['batch_idx']==j).nonzero(as_tuple=True)[0]
            for k in sel.tolist():
                cx,cy,bw,bh=(batch['bboxes'][k]*imgs.shape[-1]).tolist();col=BOX_COLORS[int(batch['cls'][k])]
                d.rectangle([cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2],outline=col,width=2)
        name=f'ep1_b{batch_no:04d}_i{j:02d}'
        im.save(save_dir/f'{name}.jpg',quality=95)
        if save_masks:  # white = valid (loss computed), black = ignored region
            Image.fromarray(batch['valid'][j].numpy().astype(np.uint8)*255).save(save_dir/f'{name}_valid.png')
        state['n']+=1

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='config.yaml')
    p.add_argument('--aug_dir',default='aug_images_epoch1',help='folder for saved augmented images')
    p.add_argument('--aug_max',type=int,default=0,help='max images to save (0 = all of epoch 1)')
    p.add_argument('--aug_boxes',action='store_true',help='also draw the GT boxes on saved images')
    p.add_argument('--aug_masks',action='store_true',help='also save the valid/ignore mask for each image')
    args=p.parse_args()
    c=config(args.config);t=c['training'];seed=int(t['seed']);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    size=int(c['model']['imgsz']);assert size==640,'This implementation is validated for a 640 square canvas'
    train=ParkingDataset(c['paths']['train_split'],c['paths']['train_labels'],size,True,c)
    # Same loader settings as training, so epoch 1 sees the same kind of augmented samples.
    tr=DataLoader(train,batch_size=int(t['batch']),shuffle=True,num_workers=int(t['workers']),collate_fn=collate)
    aug_dir=resolve(args.aug_dir);aug_dir.mkdir(parents=True,exist_ok=True);state={'n':0}
    for bi,batch in enumerate(tr):  # one pass over the training set == epoch 1
        save_aug_batch(batch,bi,aug_dir,state,args.aug_max,args.aug_boxes,args.aug_masks)
        if args.aug_max and state['n']>=args.aug_max:break
    print(f'Saved {state["n"]} augmented images to {aug_dir}',flush=True)

if __name__=='__main__':main()
