"""Verify frozen arm pairings and execute the deployment adapter on original checkpoints."""
import json
import sys
from pathlib import Path
import hashlib
import numpy as np
import torch

from run_native import ROOT, PROJECT, KNOWN, FEATURES, RAW, IDS, Config, Inspector, MultiViewOSRNet
from gate import DistanceGate
from inspector_gate import InspectorWithDistance


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(2)
    raw=np.load(RAW,mmap_mode='r')
    dst=ROOT/'production'
    paths=sorted(dst.glob('*.npz'))
    assert len(paths)==42
    hashes={}
    with np.load(IDS) as z,np.load(FEATURES) as f:
        ids,users,y=z['ids'],z['users'],z['labels']
        bank=f['center'].reshape(len(ids),126)
    for p in paths:
        ref=ROOT/'replay'/p.name
        hashes[p.name]=sha(p)
        assert sha(ref)==hashes[p.name], p.name
        with np.load(p) as f:
            pred=f['pred']; dec=f['decision']
            np.testing.assert_array_equal(dec,np.where(f['scores']>=f['thresholds'],pred[:,None],-1))
            assert np.isfinite(f['scores']).all()
            tr,ca,te=(f[k] for k in ('train','calibration','test'))
            assert len(np.unique(np.r_[tr,ca,te]))==len(tr)+len(ca)+len(te)
            h=int(p.stem[-1])
            np.testing.assert_array_equal(te,ids[users==h])
            assert np.isin(ca,ids[users==h%6+1]).all() and np.isin(tr,ids[~np.isin(users,[h,h%6+1])]).all()
            if not p.name.startswith('inspector'): continue
            idx=np.flatnonzero(np.isin(ids,tr))
            iv=np.flatnonzero(np.isin(ids,ca))
            expected_val=np.flatnonzero((users==h%6+1)&np.isin(y,KNOWN))
            expected_train=np.sort(np.concatenate([np.flatnonzero((users==u)&(y==k))[:8]
                         for u in range(1,7) if u not in (h,h%6+1) for k in KNOWN]))
            np.testing.assert_array_equal(iv,expected_val)
            np.testing.assert_array_equal(idx,expected_train)
            assert set(y[idx])==set(KNOWN)
            gate=DistanceGate(bank[idx]).calibrate(f['cal_host'],bank[iv])
            gate.save(ROOT/f'inspector_gate_h{h}.npz')
            state=torch.load(ROOT/f'inspector_h{h}.pt',map_location='cpu',weights_only=True)
            cfg=Config()
            model=MultiViewOSRNet(cfg,len(KNOWN))
            model.load_state_dict(state['model'])
            native={}
            for k,(weights,phi,sigma) in state['inspectors'].items():
                layer=Inspector(cfg.dim*2,cfg.inspector_hidden,cfg.inspector_latent,cfg.inspector_dropout)
                layer.load_state_dict(weights)
                native[k]=(layer.eval(),phi,sigma)
            adapter=InspectorWithDistance(model,native,cfg,KNOWN,DistanceGate.load(ROOT/f'inspector_gate_h{h}.npz'))
            # Forward the actual host from raw input both ways.
            q=np.arange(0,len(te),71)
            for col,enabled in [(0,False),(1,True)]:
                np.testing.assert_array_equal(adapter.predict(raw[te[q]],enabled),dec[q,col])
    (ROOT/'audit.json').write_text(json.dumps(dict(hashes=hashes,matched_files=len(paths),
                  native_adapter_checked_on_all_six=True,arms_have_identical_prerejection_labels=True),indent=2))


if __name__=='__main__': main()
