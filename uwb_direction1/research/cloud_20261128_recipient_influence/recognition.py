"""Fit, replay, and audit the six locked recipient-influence readouts."""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_solve
from screen import RAW, model, loss, write, clock

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/"tools"))
from second_order_core import fit_family, score

ROOT = Path("/workspace/uwb-influence-recognition")
IDS = Path("/workspace/uwb-motif-private/production/source_ids.npz")
CACHE = Path("/workspace/uwb-bit-private/production")
CONTROL = ("all", "loss", "random", "permuted", "native")
ARMS = ("influence", *CONTROL, "raw_all", "raw_selected")
HEADS = ARMS[:5]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fixed_features(raw, ids):
    parts = []
    for group in np.array_split(ids, (len(ids)+31)//32):
        power = np.square(raw[group], dtype=np.float64)
        scale = power.mean((2, 3), keepdims=True)
        power = np.divide(power, scale, out=np.zeros_like(power), where=scale > 0)
        bins = power.reshape(-1, 3, 15, 6, 7, 27).mean((3, 5))
        parts.append(np.log1p(bins.transpose(0, 2, 1, 3).reshape(len(group), -1)))
    return np.column_stack((np.concatenate(parts), np.ones(len(ids))))


def gain(z, t, w, q, residual, own):
    return (2 * ((q.T @ (z@w - t)) * residual).sum(1) - (q*q).sum(0)*own) / len(z)


def cells(u, y):
    return [np.flatnonzero((u==p) & (y==g)) for p in np.unique(u) for g in np.unique(y[u==p])]


def choose(h, train, u, y, group_list, vals):
    masks = {a:np.ones(len(y), dtype=bool) for a in HEADS}
    for group in group_list:
        rng = np.random.default_rng([20261029, h, u[group[0]], y[group[0]]])
        for arm in HEADS:
            if arm == "all":
                continue
            if arm == "random":
                order = rng.permutation(group[np.argsort(train[group])])
            else:
                order = group[np.lexsort((train[group], -vals[arm][group]))]
            masks[arm][order[:len(group)//10]] = False
    return masks


def run(phase):
    dest = ROOT/phase
    dest.mkdir(parents=True, exist_ok=False)
    start = clock()
    assert sha(RAW)=="3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    assert sha(IDS)=="d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50"
    hashes=json.loads((PROJECT/"results/cloud_20261128_bit_error_dependence/BLIND_AUDIT.json").read_text())
    pilot=phase=="pilot"
    raw=np.load(RAW,mmap_mode="r")
    times=[]
    with np.load(IDS) as roles:
        ids, users = roles["ids"], roles["users"]
        assert len(np.unique(ids))==6900 and set(users)==set(range(1,7))
        for h in ([1] if pilot else range(1,7)):
            trsel=~np.isin(users,[h,h%6+1])
            vasel=users==h%6+1
            tr,va,te=ids[trsel],ids[vasel],ids[users==h]
            u,y,vy=users[trsel],roles["labels"][trsel],roles["labels"][vasel]
            path=CACHE/f"features{h}.npz"
            assert sha(path)==hashes[h-1]["hashes"]["features"]
            with np.load(path) as gap:
                for key,subset in zip(("train","validation","test"),(tr,va,te)):
                    np.testing.assert_array_equal(subset,gap[key])
                assert all(not np.intersect1d(i,j).size for i,j in itertools.combinations((tr,va,te),2))
                gaptrain=gap["train_x"]
                if pilot:
                    take=np.sort(np.concatenate([g[:10] for g in cells(u,y)]))
                    tr,u,y,gaptrain=tr[take],u[take],y[take],gaptrain[take]
                    take=np.sort(np.concatenate([np.flatnonzero(vy==g)[:10] for g in np.unique(vy)]))
                    va,vy=va[take],vy[take]
                    te,gaptest=tr[:60],gaptrain[:60]
                else:
                    gaptest=gap["test_x"]
                t=clock()
                x,z=fixed_features(raw,tr),fixed_features(raw,va)
                target,vtarget=np.eye(12)[y],np.eye(12)[vy]
                penalty=np.eye(x.shape[1])*(.1*len(x))
                penalty[-1,-1]=0
                w,factor=model(x,target,penalty)
                dual=cho_solve(factor,x.T).T
                lev=np.einsum("ij,ij->i",dual,x)
                assert np.all(lev<1)
                residual=target-x@w
                own=(residual**2).sum(1)
                q=(z@dual.T)/(1-lev)
                perm=np.random.default_rng([20261029,h]).permutation(len(va))
                vals=dict(loss=own,influence=gain(z,vtarget,w,q,residual,own),
                          permuted=gain(z,vtarget[perm],w,q,residual,own))
                groups=cells(u,y)
                masks=choose(h,tr,u,y,groups,vals)
                direct_error=0.
                ix=groups[0][0]
                keep=np.arange(len(x))!=ix
                direct,_=model(x[keep],target[keep],penalty)
                for a,v in [("influence",vtarget),("permuted",vtarget[perm])]:
                    direct_error=max(direct_error,abs(loss(z,v,w)-loss(z,v,direct)-vals[a][ix]))
                assert direct_error < 1e-10
                stage1=clock()
                state=dict(raw_all=w,train=tr,validation=va,perm=perm,leverage=lev)
                for a in HEADS:
                    keep=masks[a]
                    assert all((~keep[g]).sum()==(0 if a=="all" else len(g)//10) for g in groups)
                    state[a+"_keep"]=keep
                    if a in vals:
                        state[a+"_criterion"]=vals[a]
                    mean,scale,bias,coef=fit_family(gaptrain[keep],y[keep],u[keep],[.1])
                    for k,v in zip(("mean","scale","bias","coef"),(mean,scale,bias,coef[0])):
                        state[f"{a}_{k}"]=v
                keep=masks["influence"]
                state["raw_selected"],_=model(x[keep],target[keep],penalty)
                stage2=clock()
                rawtest=fixed_features(raw,te)
                pred={a:score(gaptest,*(state[a+"_"+k] for k in ("mean","scale","bias","coef"))) for a in HEADS}
                pred.update({a:rawtest@state[a] for a in ("raw_all","raw_selected")})
                stage3=clock()
                times.append(dict(selector=(stage1-t).tolist(),fit=(stage2-stage1).tolist(),
                                  inference=(stage3-stage2).tolist(),direct_error=direct_error))
                if not pilot:
                    np.savez_compressed(dest/f"head{h}.npz",**state)
                    np.savez_compressed(dest/f"blind{h}.npz",test=te,native=gap["test_logits"],**pred)
    write(dest/"cost.json",dict(total=(clock()-start).tolist(),folds=times))


def audit():
    start=clock()
    manifest={}
    raw=np.load(RAW,mmap_mode="r")
    with np.load(IDS) as roles:
        for h in range(1,7):
            for f in [f"head{h}.npz",f"blind{h}.npz"]:
                manifest[f]=sha(ROOT/"production"/f)
                assert sha(ROOT/"replay"/f)==manifest[f]
            with (np.load(ROOT/"production"/f"head{h}.npz") as s,
                  np.load(ROOT/"production"/f"blind{h}.npz") as b,
                  np.load(CACHE/f"features{h}.npz") as g):
                for k in ("train","validation"):
                    np.testing.assert_array_equal(s[k],g[k])
                np.testing.assert_array_equal(b["test"],g["test"])
                np.testing.assert_array_equal(b["native"],g["test_logits"])
                fit=~np.isin(roles["users"],[h,h%6+1])
                tr,u,y=roles["ids"][fit],roles["users"][fit],roles["labels"][fit]
                for a in HEADS:
                    for group in cells(u,y):
                        drop=group[~s[a+"_keep"][group]]
                        assert len(drop)==(0 if a=="all" else len(group)//10)
                        if a in ("influence","loss","permuted"):
                            criterion=s[a+"_criterion"]
                            ordered=sorted(group,key=lambda i:(-criterion[i],tr[i]))
                            assert set(drop)==set(ordered[:len(drop)])
                    w=s[a+"_coef"]/s[a+"_scale"][:,None]
                    actual=g["test_x"]@w+(s[a+"_bias"]-s[a+"_mean"]@w)
                    np.testing.assert_allclose(actual,b[a],atol=1e-10,rtol=0)
                    np.testing.assert_array_equal(actual.argmax(1),b[a].argmax(1))
                x=fixed_features(raw,b["test"])
                for a in ("raw_all","raw_selected"):
                    np.testing.assert_allclose(x@s[a],b[a],atol=1e-10,rtol=0)
    write(ROOT/"audit.json",manifest)
    write(ROOT/"audit.cost.json",dict(total=(clock()-start).tolist()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("pilot","production","replay","audit"))
    mode=parser.parse_args().mode
    if mode=="audit": audit()
    else: run(mode)
