"""Run the original multi-view Inspector and attach the calibrated gate at its output."""
import sys
import time
from pathlib import Path
import json
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT/'original/project'))
from config import Config, OSR_TEST_CASES
from uwb_osr.engine import train_one_case
from uwb_osr.data import MVDataset
from uwb_osr.model import MultiViewOSRNet
from uwb_osr.inspector import extract, train_inspectors, anomaly_scores, Inspector
from gate import DistanceGate, descriptors

ROOT=Path('/workspace/uwb-attached-distance')
IDS=Path('/workspace/uwb-motif-private/production/source_ids.npz')
FEATURES=Path('/workspace/uwb-centered-inverse/production/features.npz')
RAW=Path('/workspace/uwb-range-private/X_clutterremoved.npy')
KNOWN=np.array(OSR_TEST_CASES[0]['known'])


def inspector_output(model, bank, dataset, cfg):
    # Native prediction and native anomaly score, in original gesture IDs.
    views=list(range(cfg.n_views))
    features,logits,_=extract(model,dataset,cfg,'cpu',view_indices=views)
    native_class=logits.argmax(1)
    return KNOWN[native_class], -anomaly_scores(bank,views,features,native_class,cfg,'cpu')


def run(mode):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    raw=np.load(RAW,mmap_mode='r')
    with np.load(IDS) as z, np.load(FEATURES) as f:
        ids,users,y=(z[k] for k in ('ids','users','labels'))
        np.testing.assert_array_equal(f['ids'],ids)
        desc=f['center'].reshape(len(ids),126)
    truth=np.full(len(raw),-1)
    for h in range(1,7):
        start=time.monotonic()
        cpu=time.process_time()
        np.random.seed(20261128)
        torch.manual_seed(20261128)
        cfg=Config(epochs=3,inspector_epochs=3,n_pos_syn=64,n_neg_syn=64,batch_size_insp=64,
                   seed=20261128,device='cpu')
        val=h%6+1
        tr=np.sort(np.concatenate([np.flatnonzero((users==u)&(y==k))[:8] for u in range(1,7)
                         if u not in (h,val) for k in KNOWN]))
        ca=np.flatnonzero((users==val)&np.isin(y,KNOWN))
        te=np.flatnonzero(users==h)
        # No test labels enter the dataset passed through the original inference code.
        dummy=np.zeros(len(raw),dtype=np.int64)
        truth[ids[tr]]=y[tr]
        mapping={int(k):j for j,k in enumerate(KNOWN)}
        ds=MVDataset(raw,truth,ids[tr],label_map=mapping,normalize=cfg.normalize)
        ck=ROOT/f'inspector_h{h}.pt'
        if mode=='production':
            assert not ck.exists()
            model=train_one_case(cfg,ds,len(KNOWN),'cpu',verbose=False)
            bank,_=train_inspectors(model,ds,cfg,len(KNOWN),'cpu',verbose=False)
            torch.save(dict(model=model.state_dict(),inspectors={k:(net.state_dict(),phi,float(sigma))
                   for k,(net,phi,sigma) in bank.items()}),ck)
        else:
            state=torch.load(ck,map_location='cpu',weights_only=True)
            model=MultiViewOSRNet(cfg,len(KNOWN))
            model.load_state_dict(state['model'])
            bank={}
            for k,(weights,phi,sigma) in state['inspectors'].items():
                layer=Inspector(cfg.dim*2,cfg.inspector_hidden,cfg.inspector_latent,cfg.inspector_dropout)
                layer.load_state_dict(weights)
                bank[k]=(layer.eval(),phi,sigma)
        training_time=time.monotonic()-start
        queries=np.r_[ca,te]
        pred,host=inspector_output(model,bank,MVDataset(raw,dummy,ids[queries],normalize=cfg.normalize),cfg)
        np.testing.assert_allclose(descriptors(raw[ids[tr[:3]]]),desc[tr[:3]],rtol=1e-11,atol=1e-12)
        gate=DistanceGate(desc[tr]).calibrate(host[:len(ca)],desc[ca])
        decision,scores=gate.decide(pred[len(ca):],host[len(ca):],desc[te])
        dest=ROOT/mode
        dest.mkdir(exist_ok=True)
        np.savez_compressed(dest/f'inspector_h{h}.npz',train=ids[tr],calibration=ids[ca],test=ids[te],
            pred=pred[len(ca):],scores=scores,decision=decision,thresholds=gate.thresholds,median=gate.median,
            scale=gate.scale,cal_host=host[:len(ca)])
        timing=dict(phase=mode,held=h,initialize_train_or_load=training_time,wall=time.monotonic()-start,cpu=time.process_time()-cpu)
        (ROOT/f'timing_{mode}_{h}.json').write_text(json.dumps(timing))
        print(h,mode,round(timing['wall'],2),flush=True)


if __name__=='__main__':
    if sys.argv[1] not in ('production','replay'): raise ValueError('invalid mode')
    run(sys.argv[1])
