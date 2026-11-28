"""Fold-safe range covariance fitting, projected log powers and paired ridge heads."""
import argparse
import time
import json
import sys
from pathlib import Path
import numpy as np
from screen import RAW, R, basis, digest, write

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/"tools"))
from second_order_core import fit_family, score

ROOT = Path("/workspace/uwb-rangecov-recognition")
IDS = Path("/workspace/uwb-motif-private/production/source_ids.npz")
CACHE = Path("/workspace/uwb-bit-private/production")
ARMS = ["intact", "diagonal", "shifted", "pooled", "native", "csp_only"]
MAIN_CONTROLS = ARMS[1:5]
TYPES = ARMS[:3]


def clock():
    return np.array([time.monotonic(),time.process_time()])


def prepare(raw, ids):
    x = np.asarray(raw[ids], dtype=np.float64)
    x -= x.mean(axis=2,keepdims=True)
    power = np.sum(x*x,axis=(2,3),keepdims=True)
    if (power<=0).any(): raise ValueError("Silent clip/view")
    x /= np.sqrt(power)
    offsets=np.array([[np.random.default_rng([20261029,int(idx),v]).integers(90,size=R)
                       for v in range(3)] for idx in ids])
    shifted=np.take_along_axis(x,(np.arange(90)[None,None,:,None]+offsets[:,:,None,:])%90,axis=2)
    return x,shifted


def batches(n):
    for i in range(0,n,16):
        yield slice(i,min(i+16,n))


def person_cov(raw, ids, labels):
    cells=np.zeros((12,3,2,R,R))
    counts=np.bincount(labels,minlength=12)
    for g in np.flatnonzero(counts):
        group=ids[labels==g]
        for part in batches(len(group)):
            for i,x in enumerate(prepare(raw,group[part])):
                for radar in range(3):
                    z=x[:,radar].reshape(-1,R)
                    cells[g,radar,i]+=z.T@z
        cells[g]/=len(group)
    return cells,counts


def class_means(cells, counts):
    present=counts>0
    assert np.all(present.sum(0)>0)
    return sum(cells)/present.sum(0)[:,None,None,None,None]


def filters(means):
    state={}
    for g,pos in enumerate(means):
        neg=(means.sum(axis=0)-pos)/11
        for v in range(3):
            for a in TYPES:
                typ=int(a=="shifted")
                q,_=basis(pos[v,typ],neg[v,typ],a)
                state[f"{a}_{v}_{g}"]=q
    return state


def features(raw, ids, state):
    out={a:np.empty((len(ids),36)) for a in TYPES}
    packs={}
    for a in TYPES:
        for v in range(3):
            banks=[state[f"{a}_{v}_{g}"] for g in range(12)]
            ranks=np.array([q.shape[1] for q in banks])
            packs[a,v]=np.concatenate(banks,axis=1),np.r_[0,np.cumsum(ranks)[:-1]],ranks
    for part in batches(len(ids)):
        x,shifted=prepare(raw,ids[part])
        for a in TYPES:
            for v in range(3):
                q,starts,ranks=packs[a,v]
                projected=(shifted if a=="shifted" else x)[:,v] @ q
                power=np.square(projected).sum(axis=1)
                out[a][part,12*v:12*(v+1)]=np.log2(np.maximum(np.add.reduceat(power,starts,axis=1)/ranks,1e-15))
    return out


def inputs(gap, features_by_arm):
    return {**{a:np.column_stack((gap,features_by_arm[a])) for a in TYPES},
            "pooled":gap,"csp_only":features_by_arm["intact"]}


def run(phase):
    dest=ROOT/phase
    dest.mkdir(exist_ok=False)
    pilot=phase=="pilot"
    assert digest(RAW)=="3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    assert digest(IDS)=="d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50"
    ref=json.loads((PROJECT/"results/cloud_20261128_bit_error_dependence/BLIND_AUDIT.json").read_text())
    raw=np.load(RAW,mmap_mode="r")
    seen={}
    with np.load(IDS) as roles:
        ids,people=roles["ids"],roles["users"]
        assert len(np.unique(ids))==len(ids)==6900 and set(people)==set(range(1,7))
        for h in ([1] if pilot else range(1,7)):
            mask=~np.isin(people,[h,h%6+1])
            tr,users,y=ids[mask],people[mask],roles["labels"][mask]
            te,va=ids[people==h],ids[people==h%6+1]
            path=CACHE/f"features{h}.npz"
            assert digest(path)==ref[h-1]["hashes"]["features"]
            with np.load(path) as gap:
                for key,val in [("train",tr),("test",te),("validation",va)]:
                    np.testing.assert_array_equal(gap[key],val)
                gaptrain=gap["train_x"]
                if pilot:
                    sel=np.sort(np.concatenate([np.flatnonzero((users==u)&(y==g))[:5]
                        for u in np.unique(users) for g in np.unique(y[users==u])]))
                    tr,users,y,gaptrain=tr[sel],users[sel],y[sel],gaptrain[sel]
                    te,gaptest=tr[:60],gaptrain[:60]
                else:
                    gaptest=gap["test_x"]
                t=clock()
                cells,counts=[],[]
                for u in np.unique(users):
                    selected=users==u
                    if u not in seen:
                        matrix,count=person_cov(raw,tr[selected],y[selected])
                        seen[u]=(matrix,count,tr[selected].copy())
                    matrix,count,source_ids=seen[u]
                    np.testing.assert_array_equal(source_ids,tr[selected])
                    counts.append(count)
                    cells.append(matrix)
                means=class_means(cells,np.stack(counts))
                family=filters(means)
                times={"source_cov_and_filters":(clock()-t).tolist()}
                t=clock()
                source_features=features(raw,tr,family)
                source=inputs(gaptrain,source_features)
                times["source_features"]=(clock()-t).tolist()
                state={}
                t=clock()
                for a,x in source.items():
                    mean,scale,bias,coef=fit_family(x,y,users,[.1])
                    for var,value in zip(("mean","scale","bias","coef"),(mean,scale,bias,coef[0])):
                        state[a+"_"+var]=value
                times["head_fit"]=(clock()-t).tolist()
                t=clock()
                extra=features(raw,te,family)
                test=inputs(gaptest,extra)
                pred={a:score(x,*(state[a+"_"+v] for v in ("mean","scale","bias","coef"))) for a,x in test.items()}
                times["inference"]=(clock()-t).tolist()
                write(dest/f"times{h}.json",times)
                if pilot: continue
                np.savez(dest/f"head{h}.npz",train=tr,validation=va,counts=counts,source_people=np.unique(users),**state,**family)
                np.savez(dest/f"extra{h}.npz",**extra)
                np.savez(dest/f"blind{h}.npz",test=te,native=gap["test_logits"],**pred)
    if not pilot:
        for u,(matrix,count,source_ids) in seen.items():
            np.save(dest/f"cov_u{u}.npy",matrix)


def audit():
    prod=ROOT/"production"
    paths=sorted(list(prod.glob("*.npz"))+list(prod.glob("*.npy")))
    assert len(paths)==24
    manifest={p.name:digest(p) for p in paths}
    for p in paths: assert digest(ROOT/"replay"/p.name)==manifest[p.name]
    raw=np.load(RAW,mmap_mode="r")
    for h in range(1,7):
        with (np.load(prod/f"head{h}.npz") as st,np.load(prod/f"blind{h}.npz") as pred,
              np.load(prod/f"extra{h}.npz") as extra,np.load(CACHE/f"features{h}.npz") as gap):
            means=class_means([np.load(prod/f"cov_u{u}.npy",mmap_mode="r") for u in st["source_people"]],st["counts"])
            np.testing.assert_array_equal(pred["test"],gap["test"])
            np.testing.assert_array_equal(pred["native"],gap["test_logits"])
            for a,x in inputs(gap["test_x"],extra).items():
                w=st[a+"_coef"]/st[a+"_scale"][:,None]
                out=x@w+(st[a+"_bias"]-st[a+"_mean"]@w)
                np.testing.assert_allclose(out,pred[a],rtol=0,atol=1e-9)
                np.testing.assert_array_equal(out.argmax(1),pred[a].argmax(1))
            obs=prepare(raw,pred["test"][:2])
            for a in TYPES:
                typ=int(a=="shifted")
                for v in range(3):
                    for g in range(12):
                        q=st[f"{a}_{v}_{g}"]
                        pos=means[g,v,typ]
                        neg=np.delete(means[:,v,typ],g,axis=0).mean(0)
                        if a=="diagonal":
                            pos,neg=np.diag(pos.diagonal()),np.diag(neg.diagonal())
                        left=(.9*pos+.1*np.eye(R)/R) @ q
                        right=(.9*neg+.1*np.eye(R)/R) @ q
                        ratio=(q*left).sum()/(q*right).sum()
                        np.testing.assert_allclose(left,ratio*right,rtol=0,atol=1e-8)
                        for i,x in enumerate(obs[typ][:,v]):
                            direct=np.log2(max(np.trace(q.T @ (x.T@x) @ q)/q.shape[1],1e-15))
                            np.testing.assert_allclose(direct,extra[a][i,12*v+g],atol=1e-10)
    write(ROOT/"audit.json",manifest)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("pilot","production","replay","audit"))
    mode=parser.parse_args().mode
    if mode=="audit": audit()
    else: run(mode)
