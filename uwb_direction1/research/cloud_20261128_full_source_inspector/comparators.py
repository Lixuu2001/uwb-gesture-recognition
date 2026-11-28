"""Compare echo support with two frozen neural-feature scoring rules on identical hosts."""
import math
import sys
import time
import numpy as np
import torch
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
from experiment import ROOT, RAW, KNOWN, MultiViewOSRNet, DataLoader, config, dataset, split, seed, clock, write
from gate import fit_calibration, combine


def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


@torch.no_grad()
def extract_hidden(model, raw, ids):
    hidden, logits = [], []
    def capture(_layer, inputs):
        hidden.append(inputs[0].detach().numpy().copy())
    hook = model.closed_head.net[-1].register_forward_pre_hook(capture)
    try:
        batches=DataLoader(dataset(raw,ids),batch_size=128,shuffle=False)
        for x,_ in batches:
            logits.append(model(x,view_indices=[0,1,2])['logits'].numpy())
    finally:
        hook.remove()
    return np.concatenate(hidden).astype(float), np.concatenate(logits).astype(float)


def compute(train,q,train_logits,q_logits):
    scaled=normalize(train)*logsumexp(train_logits,axis=1,keepdims=True)
    normalized=normalize(q)
    guide=np.empty(len(q))
    distances=np.empty(len(q))
    scale=np.maximum(train.std(0),1e-8)
    mean=train.mean(0)
    norm_train=(train-mean)/scale
    for i in range(0,len(q),128):
        block=slice(i,i+128)
        similarities=normalized[block]@scaled.T
        guide[block]=np.partition(similarities,-10,axis=1)[:,-10:].mean(1)*logsumexp(q_logits[block],axis=1)
        distances[block]=-cdist((q[block]-mean)/scale,norm_train).min(1)
    # Independent scalar direct check without a partition, cdist or batched search.
    for idx in [0,len(q)//2,len(q)-1]:
        single=[np.dot(v, normalized[idx]) for v in scaled]
        np.testing.assert_allclose(guide[idx],sum(sorted(single)[-10:])/10*logsumexp(q_logits[idx]),atol=1e-10)
        expected=min(np.linalg.norm((r-q[idx])/scale) for r in train)
        np.testing.assert_allclose(distances[idx],-expected,atol=1e-10)
    return guide,distances


def compare(h):
    start=clock()
    seed()
    torch.set_num_threads(1)
    ids,tr,ca,te,_=split(h)
    with np.load(ROOT/'production'/f'held{h}.npz') as out:
        host=np.r_[out['cal_host'],out['scores'][:,0]]
        pred=out['pred']
        for key,rows in [('train',tr),('calibration',ca),('test',te)]:
            np.testing.assert_array_equal(out[key],ids[rows])
    model=MultiViewOSRNet(config(),len(KNOWN))
    model.load_state_dict(torch.load(ROOT/f'host{h}.pt',map_location='cpu',weights_only=True)['model'])
    model.eval()
    raw=np.load(RAW,mmap_mode='r')
    train,train_logits=extract_hidden(model,raw,ids[tr])
    q,q_logits=extract_hidden(model,raw,ids[np.r_[ca,te]])
    np.testing.assert_array_equal(KNOWN[q_logits[len(ca):].argmax(1)],pred)
    guide,dist=compute(train,q,train_logits,q_logits)
    median,scale,cutoffs=fit_calibration(host[:len(ca)],dist[:len(ca)])
    swap=combine(np.column_stack((host,dist)),median,scale)[:,1]
    thresholds=np.array([np.sort(guide[:len(ca)])[len(ca)-math.ceil(.95*len(ca))],cutoffs[1]])
    scores=np.column_stack((guide,swap))[len(ca):]
    dest=ROOT/'comparators'
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/f'held{h}.npz',train=ids[tr],test=ids[te],calibration=ids[ca],
                       pred=pred,thresholds=thresholds,scores=scores,cal_guide=guide[:len(ca)],
                       cal_swap=swap[:len(ca)],decision=np.where(scores>=thresholds,pred[:,None],-1))
    write(ROOT/f'control_time{h}.json',(clock()-start).tolist())
    print(h,(clock()-start).round(2).tolist(),flush=True)


if __name__=='__main__':
    for h in map(int,sys.argv[1:]): compare(h)
