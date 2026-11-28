"""Fit the original Inspector per vocabulary and replay its frozen on/off decisions."""
import argparse
import json
import math
from pathlib import Path
import resource
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'cloud_20261128_full_source_inspector'))
from experiment import (RAW, FEATURES, IDS, Config, DataLoader, DistanceGate, Inspector,
                        MultiViewOSRNet, MVDataset, SEED, clock, config, seed, sha, step,
                        train_inspectors, write)
from comparators import extract_hidden, compute
from config import OSR_TEST_CASES
from gate import fit_calibration, combine
from uwb_osr.engine import train_one_case
from uwb_osr.inspector import extract, anomaly_scores

ROOT = Path('/workspace/uwb-inspector-transport')
INPUT_HASHES = {RAW: '3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519',
                IDS: 'd932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50',
                FEATURES: 'e6e9f60823c657928a7f663fa1c425b424dc667eb9257bd1dbc1c69c606a7432'}


def roles(case, held):
    known = np.asarray(OSR_TEST_CASES[case-1]['known'])
    with np.load(IDS) as data:
        ids, people, labels = (data[k] for k in ('ids','users','labels'))
    np.testing.assert_array_equal(np.unique(people), np.arange(1,7))
    valid = held % 6 + 1
    train_people = sorted(set(range(1,7)) - {held,valid})
    tr = np.flatnonzero(np.isin(people,train_people) & np.isin(labels,known))
    warm = np.sort(np.concatenate([np.flatnonzero((people==u) & (labels==k))[:8]
                                   for u in train_people for k in known]))
    ca = np.flatnonzero((people==valid) & np.isin(labels,known))
    te = np.flatnonzero(people==held)
    return ids, known, labels[tr], warm, tr, ca, te


def store_model(path, value):
    tmp = path.with_suffix('.tmp')
    torch.save(value,tmp)
    tmp.replace(path)


def store_arrays(path, **values):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream,**values)
    tmp.replace(path)


def run(case, held):
    resource.setrlimit(resource.RLIMIT_CPU,(800,800))
    d = ROOT / f'case{case}_held{held}'
    d.mkdir(exist_ok=True)
    if (d/'done.json').exists():
        raise FileExistsError(d/'done.json')
    start = clock()
    cfg = config()
    ids, known, train_labels, warm, tr, ca, te = roles(case,held)
    raw = np.load(RAW,mmap_mode='r')
    with np.load(FEATURES) as f:
        np.testing.assert_array_equal(f['ids'],ids)
        desc = f['center'].reshape(len(ids),126)
    truth = np.full(len(raw),-1)
    truth[ids[tr]] = train_labels
    mapping = {int(k):i for i,k in enumerate(known)}
    ds = MVDataset(raw,truth,ids[tr],label_map=mapping,normalize=cfg.normalize)
    query = np.r_[ca,te]
    dummy = MVDataset(raw,np.zeros(len(raw),dtype=int),ids[query],normalize=cfg.normalize)
    if not (d/'warm.pt').exists():
        seed()
        short = Config(epochs=3, inspector_epochs=3, n_pos_syn=64, n_neg_syn=64,
                       batch_size_insp=64,seed=SEED,device='cpu')
        initial = train_one_case(short,MVDataset(raw,truth,ids[warm],label_map=mapping,
                                 normalize=short.normalize),len(known),'cpu',verbose=False)
        store_model(d/'warm.pt',initial.state_dict())
        write(d/'warm_time.json',(clock()-start).tolist())
    seed()
    model = MultiViewOSRNet(cfg,len(known))
    if not (d/'host.pt').exists():
        model.load_state_dict(torch.load(d/'warm.pt',weights_only=True))
        model.train()
        opt = torch.optim.Adam(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
        tick = clock()
        losses = [step(model,opt,x,y) for x,y in DataLoader(ds,batch_size=16,shuffle=True)]
        after = clock()
        assert len(losses)==math.ceil(len(tr)/16) and np.isfinite(losses).all()
        bank,_ = train_inspectors(model,ds,cfg,len(known),'cpu',verbose=False)
        write(d/'train.json',dict(losses=losses,encoder=(after-tick).tolist(),heads=(clock()-after).tolist()))
        store_model(d/'host.pt',dict(model=model.state_dict(),bank={k:(n.state_dict(),p,s)
                                       for k,(n,p,s) in bank.items()}))
    for phase in ('production','replay'):
        if (d/f'{phase}.npz').exists(): continue
        tick = clock()
        model = MultiViewOSRNet(cfg,len(known))
        state = torch.load(d/'host.pt',weights_only=True)
        model.load_state_dict(state['model'])
        bank = {}
        for k,(weights,phi,sigma) in state['bank'].items():
            head = Inspector(cfg.dim*2,cfg.inspector_hidden,cfg.inspector_latent,cfg.inspector_dropout)
            head.load_state_dict(weights)
            bank[k] = (head.eval(),phi,sigma)
        views = list(range(3))
        features,logits,_ = extract(model,dummy,cfg,'cpu',view_indices=views)
        index = logits.argmax(1)
        pred = known[index[len(ca):]]
        host = -anomaly_scores(bank,views,features,index,cfg,'cpu')
        if phase=='production':
            gate = DistanceGate(desc[tr]).calibrate(host[:len(ca)],desc[ca])
            gate.save(d/'gate.npz')
        else:
            gate = DistanceGate.load(d/'gate.npz')
        decisions,scores = gate.decide(pred,host[len(ca):],desc[te])
        write(d/f'{phase}_time.json',(clock()-tick).tolist())
        store_arrays(d/f'{phase}.npz',known=known,warm=ids[warm],train=ids[tr],calibration=ids[ca],
                     test=ids[te],pred=pred,scores=scores,decision=decisions,
                     thresholds=gate.thresholds,cal_host=host[:len(ca)])
    assert sha(d/'production.npz')==sha(d/'replay.npz')
    tick = clock()
    torch.set_num_threads(1)
    state = torch.load(d/'host.pt',weights_only=True)
    model.load_state_dict(state['model'])
    model.eval()
    hidden,train_logits = extract_hidden(model,raw,ids[tr])
    q,q_logits = extract_hidden(model,raw,ids[query])
    with np.load(d/'production.npz') as out:
        pred=out['pred']
        host=np.r_[out['cal_host'],out['scores'][:,0]]
    np.testing.assert_array_equal(known[q_logits[len(ca):].argmax(1)],pred)
    guide,dist=compute(hidden,q,train_logits,q_logits)
    center,scale,limits=fit_calibration(host[:len(ca)],dist[:len(ca)])
    swap=combine(np.c_[host,dist],center,scale)[:,1]
    all_scores=np.c_[guide,swap]
    cutoffs=np.sort(all_scores[:len(ca)],axis=0)[len(ca)-math.ceil(.95*len(ca))]
    np.testing.assert_allclose(cutoffs[1],limits[1])
    store_arrays(d/'controls.npz',pred=pred,test=ids[te],scores=all_scores[len(ca):],
                 calibration_scores=all_scores[:len(ca)],thresholds=cutoffs)
    write(d/'control_time.json',(clock()-tick).tolist())
    write(d/'done.json',dict(case=case,held=held,elapsed_wall_cpu=(clock()-start).tolist(),
                             digests={n:sha(d/n) for n in ('host.pt','warm.pt','gate.npz',
                                      'controls.npz','production.npz','replay.npz')}))
    print(d.name,'complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('case',type=int,choices=range(2,6))
    p.add_argument('held',type=int,choices=range(1,7))
    args=p.parse_args()
    run(args.case,args.held)
