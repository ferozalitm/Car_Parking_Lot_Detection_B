"""Tune empty-count confidence threshold using validation labels only."""
import argparse
import numpy as np
from common import records,resolve

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pred',default='val_predictions.jsonl');ap.add_argument('--labels',default='data/labels/val.jsonl');a=ap.parse_args()
    preds={str(r['sample_id']):r['prediction'] for r in records(resolve(a.pred))}
    labels={str(r['sample_id']):r['label'] for r in records(resolve(a.labels))}
    if set(preds)!=set(labels):raise ValueError('Prediction and label IDs differ')
    best=None
    for t in np.arange(0.05,0.901,0.025):
        err=np.mean([abs(sum(b[5]==2 and b[4]>=t for b in preds[sid]['boxes']) - sum(b[4]==2 for b in lab['bays'])) for sid,lab in labels.items()])
        if best is None or err<best[1]:best=(float(t),float(err))
    print(f'Best inference.count_conf={best[0]:.3f}; validation empty-count MAE={best[1]:.4f}')
if __name__=='__main__':main()
