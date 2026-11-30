"""Estimate per-view translations and test them on untouched gestures and repeats."""
from itertools import combinations, product
from pathlib import Path
import json
import resource
import sys
import tarfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"cloud_20261130_ordered_subspace"))
from geometry import RAW, RAW_SHA, PANEL, PANEL_SHA, sha, clock, save

OUT = Path("/workspace/uwb-range-offsets")
LAGS = np.array(sorted(range(-12,13), key=lambda d:(abs(d),d)))
CENTER = np.arange(12,177)
ARCHIVE = OUT/"range_offsets_source_v1.tgz"


def profiles(raw,ids,direct):
    values = []
    for i in range(0,len(ids),12):
        batch = raw[ids[i:i+12]].astype(float)
        if direct:
            power = np.var(batch,axis=2)
        else:
            centered = batch-batch.mean(2,keepdims=True)
            power = np.square(centered).sum(axis=2)
        total = power.sum(-1,keepdims=True)
        assert np.all(total>0)
        values.append(power/total)
    return np.concatenate(values)


def losses(a,b,direct=False):
    # Output is gesture, view, lag. Both profile arguments are already square roots.
    if direct:
        out=np.empty((len(a),3,len(LAGS)))
        for j,d in enumerate(LAGS):
            left=sum((a[...,i]-b[...,i+d])**2 for i in CENTER)
            right=sum((b[...,i]-a[...,i-d])**2 for i in CENTER)
            out[...,j]=(left+right)/2
        return out
    base=a[...,CENTER,None]
    other=b[...,CENTER,None]
    forward=np.square(base-b[...,CENTER[:,None]+LAGS]).sum(axis=-2)
    backward=np.square(other-a[...,CENTER[:,None]-LAGS]).sum(axis=-2)
    return (forward+backward)/2


def measure(ids,people,labels,raw,phase):
    direct=phase=="replay"
    p=profiles(raw,ids,direct)
    classes=np.unique(labels)
    halves=np.empty(len(ids),dtype=int)
    subjects=np.unique(people)
    cells=np.empty((len(subjects),len(classes),2,3,189))
    for a,u in enumerate(subjects):
        for b,k in enumerate(classes):
            idx=np.flatnonzero((people==u)&(labels==k))
            ordered=idx[np.argsort(ids[idx])]
            halves[ordered]=np.arange(len(idx))%2
            for h in range(2):
                cells[a,b,h]=np.sqrt(p[ordered[h::2]].mean(0))
    groups=np.arange(len(classes))%2
    records=[]
    fitlags=[]
    values=[]
    for u,v in combinations(range(4),2):
        for g,h in product(range(2),repeat=2):
            training=groups==g
            fitting=losses(cells[u,training,h],cells[v,training,h],direct)
            query=losses(cells[u,~training,1-h],cells[v,~training,1-h],direct)
            select=fitting.mean(0).argmin(-1)
            rev=np.array([np.flatnonzero(LAGS==-d)[0] for d in LAGS[select]])
            q=query.mean(0)
            view=np.arange(3)
            vals=np.stack((q[:,0],q[view,select],q[view,rev],q.min(-1),query.min(-1).mean(0)))
            assert np.all(vals>=0)
            records.append((subjects[u],subjects[v],g,h))
            fitlags.append(LAGS[select])
            values.append(vals)
    return dict(ids=ids,people=people,labels=labels,repeat_half=halves,classes=classes,
                profiles=p,settings=np.array(records),lags=np.stack(fitlags),loss=np.stack(values))


def run(phase):
    assert phase in ("pilot","production","replay")
    resource.setrlimit(resource.RLIMIT_CPU,(90,90))
    start=clock()
    OUT.mkdir(mode=0o700,exist_ok=True)
    assert sha(RAW)==RAW_SHA and sha(PANEL)==PANEL_SHA and not ARCHIVE.exists()
    with np.load(PANEL) as f: ids,people,labels=(f[k] for k in ("ids","people","labels"))
    assert len(set(ids))==880 and set(people)=={3,4,5,6} and len(set(labels))==11
    groups=[np.flatnonzero((people==u)&(labels==k)) for u in np.unique(people) for k in np.unique(labels)]
    assert all(len(g)==20 for g in groups)
    if phase=="pilot":
        ix=np.concatenate([g[np.argsort(ids[g])[:2]] for g in groups])
        ids,people,labels=ids[ix],people[ix],labels[ix]
    else: assert (OUT/"pilot.json").exists()
    result=measure(ids,people,labels,np.load(RAW,mmap_mode="r"),phase)
    dest=OUT/("pilot.npz" if phase=="pilot" else "source.npz")
    if phase=="replay":
        with np.load(dest) as f:
            for k,v in result.items():
                if k in ("profiles","loss"): np.testing.assert_allclose(v,f[k],atol=1e-12,rtol=2e-12)
                else: np.testing.assert_equal(v,f[k])
    else:
        with dest.open("xb") as f: np.savez_compressed(f,**result)
    duration=clock()-start
    assert max(duration)<90
    save(OUT/(phase+".json"),dict(wall_cpu=duration.tolist(),n=len(ids),raw=RAW_SHA,panel=PANEL_SHA))


def freeze():
    assert (OUT/"replay.json").exists()
    names=["pilot.npz","source.npz","pilot.json","production.json","replay.json"]
    save(OUT/"freeze.json",dict(code={n:sha(HERE/n) for n in ("SCREEN.md","offsets.py")},
                                files={n:sha(OUT/n) for n in names}))
    with tarfile.open(ARCHIVE,"x:gz") as tar:
        for n in names+["freeze.json"]:tar.add(OUT/n,arcname=n)


def summarize():
    receipt=json.loads((OUT/"PRIVATE_READBACK.json").read_text())
    assert receipt["raw_readback_verified"] and receipt["owner_only"] and receipt["sha256"]==sha(ARCHIVE)
    fz=json.loads((OUT/"freeze.json").read_text())
    for p,d in [(OUT,fz["files"]),(HERE,fz["code"])]:
        assert all(sha(p/n)==v for n,v in d.items())
    (OUT/"source_release.lock").touch(exist_ok=False)
    with np.load(OUT/"source.npz") as f:
        groups=f["settings"]
        losses=f["loss"]
        pairs=[]
        for u,v in combinations((3,4,5,6),2):
            take=(groups[:,0]==u)&(groups[:,1]==v)
            x=losses[take].mean(0)
            z,aligned,reverse,shared_oracle,individual_oracle=x.mean(-1)
            pairs.append(dict(pair=[u,v],zero=z,aligned=aligned,reverse=reverse,
                     recovery=(z-aligned)/z,sign_gain=(reverse-aligned)/z,
                     eval_shared_ceiling=(z-shared_oracle)/z,eval_gesture_ceiling=(z-individual_oracle)/z,
                     by_view=((x[0]-x[1])/x[0]).tolist(), splits=groups[take,2:].tolist(),
                     offsets=f["lags"][take].tolist()))
        boundary=int(np.sum(abs(f["lags"])==12))
    avg={k:float(np.mean([r[k] for r in pairs])) for k in ("recovery","sign_gain","eval_shared_ceiling","eval_gesture_ceiling")}
    wins=int(sum(r["recovery"]>0 for r in pairs))
    passed=avg["recovery"]>=.10 and wins>=4 and avg["sign_gain"]>=.05
    save(OUT/"SUMMARY.json",dict(pairs=pairs,mean=avg,wins=wins,boundary_of_72=boundary,passed=bool(passed)))


if __name__=="__main__":
    phase=sys.argv[1]
    if phase=="freeze":freeze()
    elif phase=="release":summarize()
    else:run(phase)
