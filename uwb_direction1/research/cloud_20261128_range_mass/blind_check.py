"""Recompute held decision scores from private raw echo and saved weights without truth."""
import argparse
import json
import time
from pathlib import Path

import numpy as np


def independent_context(records):
    # Each block is one view / 9 frames / 21 range samples. Each neighbor is
    # formed before scaling so no center values enter the input normalization.
    blocks = np.abs(records).reshape(-1, 3, 10, 9, 9, 21)
    desc = np.concatenate([blocks[:,:,:,:4].mean(3), blocks[:,:,:,4:].mean(3)], axis=-1)
    ctx = np.zeros((*desc.shape[:-1],4,42),dtype='f')
    ctx[:,:,1:,:,0] = desc[:,:,:-1]
    ctx[:,:,:-1,:,1] = desc[:,:,1:]
    ctx[:,:,:,1:,2] = desc[:,:,:,:-1]
    ctx[:,:,:,:-1,3] = desc[:,:,:,1:]
    ctx = ctx.reshape(*desc.shape[:-1],168)
    return ctx / np.maximum(np.sqrt(np.mean(ctx**2,axis=-1,keepdims=True)),1e-8)


def run(root):
    raw = np.load(root/'X_clutterremoved.npy',mmap_mode='r')
    result = []
    for h in range(1,7):
        with np.load(root/'production'/f'h{h}.npz') as model:
            ids = model['test']
            enc = model['weights'].astype('f')
            arms = ('amplitude','difference','mass','cumulative','supervised')
            coef = [model[a+'_coef'] for a in arms]
            intercept = [model[a+'_intercept'] for a in arms]
            means = [model[a+'_mean'] for a in arms]
            scales = [model[a+'_scale'] for a in arms]
            outputs = [model[a] for a in arms]
            bias = [(model['center']@w).astype('f') for w in enc]
            errors = np.zeros(5)
            disagreements = np.zeros(5,dtype=int)
            for i in range(0,len(ids),32):
                picked = ids[i:i+32]
                context = independent_context(raw[picked])
                for j,w in enumerate(enc):
                    x = (context@w-bias[j]).reshape(len(picked),3,5,2,3,3,8)
                    x = np.concatenate([x.clip(min=0),(-x).clip(min=0)],axis=-1)
                    x = x.mean(axis=(3,5)).reshape(len(picked),-1)
                    x -= means[j]
                    x /= scales[j]
                    pred = x@coef[j].T + intercept[j]
                    expected = outputs[j][i:i+len(picked)]
                    errors[j] = max(errors[j],float(np.max(np.abs(pred-expected))))
                    disagreements[j] += np.count_nonzero(pred.argmax(1)!=expected.argmax(1))
            result.append(dict(held=h,n=len(ids),max_abs_by_arm=errors.tolist(),argmax_mismatches=disagreements.tolist()))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    args=p.parse_args()
    now=time.monotonic(),time.process_time()
    result=run(args.root)
    print(json.dumps(dict(rows=result,wall=time.monotonic()-now[0],cpu=time.process_time()-now[1]),indent=2))
