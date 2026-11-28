"""Show observed conflicts in proposed enrollment examples, before deployment."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_registration_transport'))
from cell import split, previous, jedan, sha, read, write, HOST, ROOT, IDS, RAW, MAP, clock
from uwb_osr.inspector import Inspector, anomaly_scores


def summarize(pred,people):
    known=pred>=0
    labels,counts=np.unique(pred[known],return_counts=True)
    leaders=labels[counts==counts.max()] if len(counts) else []
    return dict(clips=len(pred),accepted_as_base=int(known.sum()),
                most_frequent_base=int(leaders[0]) if len(leaders)==1 else None,
                counts_by_base={str(k):int(n) for k,n in zip(labels,counts)},
                source_person_fractions=[float(known[people==u].mean()) for u in sorted(set(people))])


def run(case,h,role):
    start=clock()
    name=f'case{case}_held{h}'
    ids,base,new,_,_,_,shots,_,_=split(case,h)
    rows=shots[role*3:role*3+3].ravel()
    raw_ids=ids[rows]
    with np.load(IDS) as f: people=f['users'][rows]
    assert set(people).isdisjoint([h,h%6+1]) and len(np.unique(raw_ids))==15
    src=HOST/name/'host.pt'
    previous.bound(src,name+'/host.pt','cloud_20261128_inspector_transport')
    pins=read(previous.PROJECT/'results/cloud_20261128_registration_transport/AUDIT.json')['members']
    for n in ['best.pt','detector.npz','routing.npz']:
        assert sha(ROOT/name/n)==pins[name+'/'+n]
    with np.load(ROOT/name/'routing.npz') as f:
        np.testing.assert_array_equal(f['support'][role*3:role*3+3].ravel(),raw_ids)
    detector=jedan.Detector()
    detector.load_state_dict(torch.load(ROOT/name/'best.pt',weights_only=True))
    maps=np.load(MAP,mmap_mode='r')
    _,re,ed=jedan.extract(detector,maps,rows)
    cfg=previous.config()
    model=previous.MultiViewOSRNet(cfg,len(base))
    state=torch.load(src,weights_only=True)
    model.load_state_dict(state['model'])
    bank={}
    for k,(weights,phi,sigma) in state['bank'].items():
        head=Inspector(cfg.dim*2,cfg.inspector_hidden,cfg.inspector_latent,cfg.inspector_dropout)
        head.load_state_dict(weights)
        bank[k]=head.eval(),phi,sigma
    ds=previous.dataset(np.load(RAW,mmap_mode='r'),raw_ids)
    feat,logits,_=previous.extract(model,ds,cfg,'cpu')
    local=logits.argmax(1)
    native=-anomaly_scores(bank,list(range(3)),feat,local,cfg,'cpu')
    with np.load(ROOT/name/'detector.npz') as f:
        score=jedan.combine(np.c_[native,-(.2*ed+.8*re)],f['center'],f['scale'])[:,1]
        decisions=np.where(score>=f['cut'],base[local],-1)
    return dict(case=case,held=h,role=role,source_clip_ids=raw_ids.tolist(),source_people=people.tolist(),
                decisions=decisions.tolist(),elapsed_wall_cpu=(clock()-start).tolist(),
                proposals={str(c):summarize(p,u) for c,p,u in zip(new[role],decisions.reshape(3,5),people.reshape(3,5))})


if __name__=='__main__':
    pilot_dir=Path('/workspace/uwb-enrollment-feedback')
    pilot_dir.mkdir(exist_ok=True)
    pilot_dir.joinpath('pilot.lock').touch(exist_ok=False)
    jedan.init()
    write(pilot_dir/'pilot.json',run(2,1,0))
