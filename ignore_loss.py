"""Mask negative classification BCE at ignored anchor locations.

For Ultralytics YOLO11 using v8DetectionLoss, the BCE receives logits [B,N,C]
and task-aligned targets [B,N,C]. This hook keeps all assigned positives,
ignores untrusted negatives, and leaves box/DFL losses unchanged.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class IgnoreAwareBCE(nn.Module):
    def __init__(self,strides,threshold=0.5):
        super().__init__();self.strides=[int(s) for s in strides];self.threshold=threshold
        self.valid=None;self.image_hw=None
    def set_batch(self,valid):
        self.valid=valid
        self.image_hw=tuple(valid.shape[-2:])
    def forward(self,logits,targets):
        if self.valid is None:raise RuntimeError('set_batch(valid) must precede loss')
        b,n,c=logits.shape;h,w=self.image_hw
        # Stride order is the same as concatenated YOLO feature maps.
        masks=[]
        for stride in self.strides:
            fh,fw=h//stride,w//stride
            # Anchor-center sampling; boundary anchors are conservatively ignored.
            v=F.interpolate(self.valid[:,None].float(),size=(fh,fw),mode='area')
            masks.append((v[:,0]>=self.threshold).reshape(b,-1))
        trusted=torch.cat(masks,dim=1)
        if trusted.shape[1]!=n:
            raise RuntimeError(f'Anchor mismatch: mask {trusted.shape[1]}, logits {n}; use YOLO11 640 and strides {self.strides}')
        positive=(targets.detach().sum(dim=-1)>0)
        active=(trusted|positive).unsqueeze(-1)
        return F.binary_cross_entropy_with_logits(logits,targets,reduction='none')*active.to(logits.dtype)

def install_ignore_loss(model,threshold):
    # Initialize standard Ultralytics loss; fail loudly on incompatible versions.
    criterion=model.init_criterion()
    if not hasattr(criterion,'bce') or not hasattr(criterion,'stride'):
        raise RuntimeError('Requires YOLO11 v8DetectionLoss with .bce and .stride')
    masked=IgnoreAwareBCE(criterion.stride,threshold)
    criterion.bce=masked
    model.criterion=criterion
    return masked
