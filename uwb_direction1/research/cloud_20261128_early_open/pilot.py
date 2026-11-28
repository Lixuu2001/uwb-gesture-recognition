"""Run the original open-set host on prefixes of training clips only."""
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_enrollment_feedback'))
from feedback import HOST, ROOT, RAW, previous, split, jedan, Inspector, anomaly_scores, clock, write, read, sha


def observed_clip(raw,rows,n):
    # Slicing time at the read ensures that preprocessing has no unseen suffix.
    x=np.array(raw[rows,:,:n,:],copy=True)
    pos=np.linspace(0,n-1,90)
    left=np.floor(pos).astype(int)
    right=np.minimum(left+1,n-1)
    mix=(pos-left).astype('float32')[None,None,:,None]
    return np.ascontiguousarray((1-mix)*x[:,:,left,:]+mix*x[:,:,right,:],dtype='float32')


def run():
    start=clock()
    ids,base,_,tr,_,_,_,yt,_=split(2,1)
    rows=ids[np.concatenate([tr[yt==i][:4] for i in range(len(base))])]
    assert len(np.unique(rows))==24
    raw=np.load(RAW,mmap_mode='r')
    cfg=previous.config()
    host=HOST/'case2_held1/host.pt'
    previous.bound(host,'case2_held1/host.pt','cloud_20261128_inspector_transport')
    state=torch.load(host,weights_only=True)
    model=previous.MultiViewOSRNet(cfg,6)
    model.load_state_dict(state['model'])
    bank={}
    for k,(weights,phi,sigma) in state['bank'].items():
        head=Inspector(cfg.dim*2,cfg.inspector_hidden,cfg.inspector_latent,cfg.inspector_dropout)
        head.load_state_dict(weights)
        bank[k]=head.eval(),phi,sigma
    folder=ROOT/'case2_held1'
    pins=read(previous.PROJECT/'results/cloud_20261128_registration_transport/AUDIT.json')['members']
    for n in ['detector.npz','best.pt']:
        assert sha(folder/n)==pins['case2_held1/'+n]
    det=jedan.Detector()
    det.load_state_dict(torch.load(folder/'best.pt',weights_only=True))
    decisions=[];times=[]
    for n in [30,45]:
        t=clock()
        x=observed_clip(raw,rows,n)
        corrupted=np.full((2,3,90,189),np.nan,dtype='float32')
        corrupted[:,:,:n]=raw[rows[:2],:,:n]
        np.testing.assert_array_equal(x[:2],observed_clip(corrupted,np.arange(2),n))
        idx=np.arange(len(x))
        feat,logits,_=previous.extract(model,previous.dataset(x,idx),cfg,'cpu')
        local=logits.argmax(1)
        native=-anomaly_scores(bank,list(range(3)),feat,local,cfg,'cpu')
        _,re,ed=jedan.extract(det,jedan.maps(x,idx).numpy(),idx)
        with np.load(folder/'detector.npz') as f:
            scores=jedan.combine(np.c_[native,-(.2*ed+.8*re)],f['center'],f['scale'])[:,1]
            decisions.append(np.where(scores>=f['cut'],base[local],-1))
        times.append((clock()-t).tolist())
    eligible=(decisions[0]==decisions[1])&(decisions[0]>=0)
    return dict(n=len(rows),source_ids=rows.tolist(),frames=[30,45],accepted=[int((p>=0).sum()) for p in decisions],
                eligible=int(eligible.sum()),decisions=np.stack(decisions).tolist(),suffix_invariance_checked=True,
                wall_cpu_by_prefix=times,total_wall_cpu=(clock()-start).tolist())


if __name__=='__main__':
    pilot_dir=Path('/workspace/uwb-early-open')
    pilot_dir.mkdir(exist_ok=True)
    (pilot_dir/'pilot.lock').touch(exist_ok=False)
    jedan.init()
    write(pilot_dir/'source.json',run())
