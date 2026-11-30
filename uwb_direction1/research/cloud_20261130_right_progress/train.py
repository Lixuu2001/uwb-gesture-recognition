"""Fit identical smoothed temporal CNNs; reserve every held label for release."""
import copy
import hashlib
import json
import resource
import sys

import numpy as np
import torch
from torch import nn

from features import ARMS, IDS, IDS_SHA, OUT, clock, save, sha


def network():
    return nn.Sequential(nn.Conv1d(42,48,5,stride=3,padding=2),nn.BatchNorm1d(48),nn.ReLU(),
                         nn.Conv1d(48,48,3,stride=2,padding=1),nn.BatchNorm1d(48),nn.ReLU(),
                         nn.AdaptiveAvgPool1d(5),nn.Flatten(),nn.Linear(240,12))


def predict(model,x):
    with torch.no_grad():
        model.eval()
        return torch.cat([model(b) for b in x.split(128)])


def run(arm,h,pilot=False):
    assert arm in ARMS and 1<=h<=6
    resource.setrlimit(resource.RLIMIT_CPU,(360,360))
    start=clock()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(2026)
    torch.use_deterministic_algorithms(True)
    logdir=OUT/("cost_pilot" if pilot else f"h{h}_{arm}")
    logdir.mkdir(mode=0o700,exist_ok=False)
    prep=json.loads((OUT/"prepare.json").read_text())
    for a in set((arm,"uniform","strength")):
        assert sha(OUT/(a+".npy"))==prep[a]
    assert sha(IDS)==IDS_SHA
    with np.load(IDS) as f:
        ids,users=f["ids"],f["users"]
        train=~np.isin(users,[h,h%6+1])
        val=users==h%6+1
        test=users==h
        yt=torch.tensor(f["labels"][train],dtype=torch.long)
        yv=torch.tensor(f["labels"][val],dtype=torch.long)
    assert not np.intersect1d(ids[val],ids[test]).size and len(np.unique(users[train]))==4
    strength=np.load(OUT/"strength.npy")
    threshold=float(np.quantile(strength[train][yt.numpy()==11],.95))
    idle=strength<=threshold
    base=np.load(OUT/"uniform.npy",mmap_mode="r")
    data=np.load(OUT/(arm+".npy"))
    if arm!="uniform": data[idle]=base[idle]
    x=torch.from_numpy(data)
    xt=x[train]; xv=x[val]
    model=network()
    init=hashlib.sha256(b"".join(v.numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    rng=torch.Generator().manual_seed(2026)
    batches=hashlib.sha256()
    best=float("inf")
    history=[]
    fit_start=clock()
    for epoch in range(1,(1 if pilot else 24)+1):
        model.train()
        order=torch.randperm(len(xt),generator=rng)
        batches.update(order.numpy().tobytes())
        loss_sum=0.
        for idx in order.split(128):
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(model(xt[idx]),yt[idx],label_smoothing=.1)
            loss.backward()
            opt.step()
            loss_sum+=float(loss.detach())*len(idx)
        val_loss=nn.functional.cross_entropy(predict(model,xv),yv).item() if not pilot else None
        history.append(dict(epoch=epoch,train_ce=loss_sum/len(xt),val_ce=val_loss))
        if not pilot and val_loss<best:
            best=val_loss
            selected=epoch
            state=copy.deepcopy(model.state_dict())
    fit_end=clock()
    meta=dict(init=init,batches=batches.hexdigest(),params=sum(v.numel() for v in model.parameters()),
              history=history,threshold=threshold,fit=(fit_end-fit_start).tolist())
    if not pilot:
        torch.save(state,logdir/"model.pt")
        model.load_state_dict(state)
        logits=predict(model,x[test]).numpy()
        infer_end=clock()
        fresh=network()
        fresh.load_state_dict(torch.load(logdir/"model.pt",map_location="cpu",weights_only=True))
        np.testing.assert_array_equal(predict(fresh,x[test]).numpy(),logits)
        np.savez_compressed(logdir/"held.npz",logits=logits,test=ids[test],validation=ids[val],train=ids[train],fallback=idle[test])
        meta.update(selected=selected,infer=(infer_end-fit_end).tolist(),replay=(clock()-infer_end).tolist())
    meta["wall_cpu"]=(clock()-start).tolist()
    save(logdir/"run.json",meta)


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),"pilot" in sys.argv[3:])
