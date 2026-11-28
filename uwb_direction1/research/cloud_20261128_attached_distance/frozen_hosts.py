"""Use the original archived host decisions in the 12-class and open-set development folds."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from gate import DistanceGate, fit_calibration, combine

ROOT=Path('/workspace/uwb-attached-distance')
PREV=Path('/workspace/uwb-open-person-support')
IDS=Path('/workspace/uwb-motif-private/production/source_ids.npz')
FEATURES=Path('/workspace/uwb-centered-inverse/production/features.npz')
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def msp(logits):
    z=logits.astype(float)
    return 1/np.exp(z-z.max(axis=1,keepdims=True)).sum(1)


def fixed_tail(h, ids, users, descriptors, dest):
    train=np.flatnonzero(~np.isin(users,[h,h%6+1]))
    ca=np.flatnonzero(users==h%6+1)
    te=np.flatnonzero(users==h)
    logits=[]
    for role,rows in [('validation',ca),('diagnostic',te)]:
        with np.load(ROOT/f'h{h}/tail_{role}_unscored.npz') as z:
            np.testing.assert_array_equal(z['ids'],ids[rows])
            logits.append(z['scores'])
    gate=DistanceGate(descriptors[train]).calibrate(msp(logits[0]),descriptors[ca])
    pred=logits[1].argmax(1)
    decision,scores=gate.decide(pred,msp(logits[1]),descriptors[te])
    if dest.name=='production':
        gate.save(ROOT/f'tail_gate_h{h}.npz')
    else:
        other=DistanceGate.load(ROOT/f'tail_gate_h{h}.npz')
        raw=np.load('/workspace/uwb-range-private/X_clutterremoved.npy',mmap_mode='r')
        ix=np.arange(0,len(te),101)
        np.testing.assert_array_equal(other.predict(pred[ix],msp(logits[1])[ix],raw[ids[te[ix]]]),decision[ix,1])
    np.savez_compressed(dest/f'tail_h{h}.npz',test=ids[te],train=ids[train],calibration=ids[ca],
                        thresholds=gate.thresholds,pred=pred,scores=scores,decision=decision)


def open_set(dest):
    old_audit=json.loads((PREV/'audit.json').read_text())['hashes']
    for name, old_sha in old_audit.items():
        orig=PREV/'production'/name
        assert sha(orig)==old_sha
        with np.load(orig) as f:
            # The original five-arm archive contains native ratio and side confidence.
            med,scale,thr=fit_calibration(f['cal_confidence'][:,0],f['cal_confidence'][:,4])
            scores=combine(f['confidence'][:,[0,4]],med,scale)
            pred=f['pred']
            decision=np.where(scores>=thr,pred[:,None],-1)
            np.testing.assert_array_equal(thr[[0,2]],f['threshold'][[0,4]])
            np.savez_compressed(dest/name,test=f['test'],train=f['train'],calibration=f['calibration'],
                                thresholds=thr,pred=pred,scores=scores,decision=decision)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode not in ['production','replay']: raise ValueError(mode)
    dest=ROOT/mode
    dest.mkdir(exist_ok=True)
    assert sha(IDS)=='d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50'
    assert sha(FEATURES)=='e6e9f60823c657928a7f663fa1c425b424dc667eb9257bd1dbc1c69c606a7432'
    with np.load(IDS) as z,np.load(FEATURES) as f:
        ids,users=z['ids'],z['users']
        np.testing.assert_array_equal(ids,f['ids'])
        x=f['center'].reshape(len(ids),126)
    for h in range(1,7):
        fixed_tail(h,ids,users,x,dest)
    open_set(dest)
