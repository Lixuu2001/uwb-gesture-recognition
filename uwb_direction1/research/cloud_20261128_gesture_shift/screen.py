"""Cross-fit and cross-gesture test of feature displacement transfer."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
CACHE = Path("/workspace/uwb-bit-private/production/features1.npz")
IDS = Path("/workspace/uwb-motif-private/production/source_ids.npz")
OUT = Path("/workspace/uwb-gesture-shift-private")
SEED = 20261029


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()


def run(stage):
    t,cpu=time.monotonic(),time.process_time()
    folder=OUT/stage
    folder.mkdir(parents=True,exist_ok=False)
    ref=json.loads((PROJECT/"results/cloud_20261128_bit_error_dependence/BLIND_AUDIT.json").read_text())
    assert sha(CACHE)==ref[0]["hashes"]["features"]
    assert sha(IDS)=="d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50"
    with np.load(IDS) as z,np.load(CACHE) as cache:
        use=np.isin(z["users"],[3,4,5,6])
        ids,who,y=[z[key][use] for key in ("ids","users","labels")]
        np.testing.assert_array_equal(ids,cache["train"])
        x=cache["train_x"].astype(float)
    people=np.unique(who)
    classes=np.array(sorted(set.intersection(*(set(y[who==p]) for p in people))))
    assert len(classes)==11
    ok=np.isin(y,classes)
    ids,who,y,x=ids[ok],who[ok],y[ok],x[ok]
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.all(norm>0)
    x/=norm
    half=np.zeros(len(ids),dtype=int)
    rng=np.random.default_rng(SEED)
    for p in people:
        for g in classes:
            ix=np.flatnonzero((who==p)&(y==g))
            assert len(ix)==100
            half[rng.permutation(ix)[:50]]=1
    centers=np.array([[[x[(who==p)&(y==g)&(half==h)].mean(0) for g in classes] for p in people] for h in (0,1)])
    pairs=[]
    details=[]
    degenerate=0
    for a,b in combinations(range(4),2):
        remaining=sorted(set(range(4))-{a,b})
        err=[]
        for h in (0,1):
            geom=centers[h,remaining].mean(0)
            geom/=np.linalg.norm(geom,axis=1,keepdims=True)
            disp=centers[h,b]-centers[h,a]
            truth=centers[1-h,b]-centers[1-h,a]
            for i,g in enumerate(classes):
                other=np.flatnonzero(classes!=g)
                chosen=other[np.argsort(-(geom[other]@geom[i]),kind="stable")[:3]]
                sham=np.random.default_rng([SEED,int(people[a]),int(people[b]),int(g)]).choice(other,3,replace=False)
                preds=np.array([disp[chosen].mean(0),disp[other].mean(0),disp[sham].mean(0),np.zeros_like(truth[i])])
                scale=truth[i]@truth[i]
                if scale==0:
                    degenerate+=1
                    continue
                error=np.sum((preds-truth[i])**2,axis=1)/scale
                err.append(error)
                details.append(dict(pair=[int(people[a]),int(people[b])],half=h,gesture=int(g),neighbors=classes[chosen].tolist(),
                                    sham=classes[sham].tolist(),normalized_errors=error.tolist()))
        m=np.mean(err,axis=0)
        pairs.append(dict(pair=[int(people[a]),int(people[b])],errors=m.tolist(),gain=(m[1:]-m[0]).tolist()))
    gain=np.array([p["gain"] for p in pairs])
    mean=gain.mean(0);wins=(gain>0).sum(0)
    result=dict(pair_results=pairs,mean_gain=mean.tolist(),positive_pairs=wins.tolist(),records=len(ids),
                controls=["all_other_mean","random_three","zero"],degenerate=degenerate,
                passed=bool(degenerate==0 and np.all(mean>=.05) and np.all(wins>=4)),cells=details)
    np.savez_compressed(folder/"materials.npz",ids=ids,people=who,labels=y,half=half,centers=centers)
    (folder/"RESULT.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (folder/"COST.json").write_text(json.dumps(dict(wall=time.monotonic()-t,cpu=time.process_time()-cpu),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("production","replay"))
    run(parser.parse_args().stage)
