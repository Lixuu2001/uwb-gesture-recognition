"""Source-person fixed effects on frozen GAP features, with inductive inference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT/"tools"))
from second_order_core import weights, fit_family, score

IDS = Path("/workspace/uwb-motif-private/production/source_ids.npz")
CACHE = Path("/workspace/uwb-bit-private/production")
ARMS = ["within", "pooled", "sham", "label_only", "native"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def group_means(values, groups, w):
    return np.stack([np.average(values[groups==g],axis=0,weights=w[groups==g]) for g in range(4)])


def fit(x, y, users):
    t, c = time.monotonic(), time.process_time()
    w = weights(y, users)
    mean, scale, bias, pooled = fit_family(x,y,users,[.1])
    z = (x-mean)/scale
    target = np.eye(12)[y]
    groups=np.unique(users,return_inverse=True)[1]
    shuffled=groups.copy()
    rng=np.random.default_rng(20261029)
    for k in np.unique(y):
        mask=y==k
        shuffled[mask]=rng.permutation(groups[mask])
    fitted=dict(mean=mean,scale=scale,bias=bias,pooled=pooled[0],weights=w,groups=groups,sham_groups=shuffled)
    diag={}
    for arm, g in [("within",groups),("sham",shuffled),("label_only",groups)]:
        mx, my = group_means(z,g,w), group_means(target,g,w)
        design=z if arm=="label_only" else z-mx[g]
        rhs=design.T @ (w[:,None]*(target-my[g]))
        gram=design.T @ (w[:,None]*design)
        fitted[arm]=np.linalg.solve(gram+.1*np.eye(z.shape[1]),rhs)
        if arm=="within":
            np.testing.assert_allclose(rhs,design.T @ (w[:,None]*(target-bias)),atol=1e-12)
            diag["between_feature_variance_fraction"]=float(np.sum(w[:,None]*mx[g]**2)/np.sum(w[:,None]*z**2))
            diag["between_crosscov_frobenius"]=float(np.linalg.norm(mx[g].T @ (w[:,None]*(my[g]-bias))))
            fitted["source_intercepts"]=my-mx@fitted[arm]
    diag.update(fit_wall=time.monotonic()-t,fit_cpu=time.process_time()-c)
    return fitted,diag


def run(dest, pilot=False):
    start, cpu=time.monotonic(),time.process_time()
    dest.mkdir(exist_ok=False)
    assert sha(IDS)=="d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50"
    ref=json.loads((PROJECT/"results/cloud_20261128_bit_error_dependence/BLIND_AUDIT.json").read_text())
    timings=[]
    with np.load(IDS) as ids:
        identities, people=ids["ids"],ids["users"]
        assert len(identities)==len(np.unique(identities))==6900 and set(people)==set(range(1,7))
        for h in ([1] if pilot else range(1,7)):
            path=CACHE/f"features{h}.npz"
            assert sha(path)==ref[h-1]["hashes"]["features"]
            tr=~np.isin(people,[h,h%6+1])
            with np.load(path) as z:
                for name,mask in (("train",tr),("test",people==h),("validation",people==h%6+1)):
                    np.testing.assert_array_equal(z[name],identities[mask])
                state,diag=fit(z["train_x"],ids["labels"][tr],people[tr])
                if not pilot:
                    t,c=time.monotonic(),time.process_time()
                    x=z["test_x"]
                    predictions={a:score(x,state["mean"],state["scale"],state["bias"],state[a]) for a in ARMS[:-1]}
                    diag.update(infer_wall=time.monotonic()-t,infer_cpu=time.process_time()-c)
                    np.savez(dest/f"head{h}.npz",**state,train=z["train"],validation=z["validation"])
                    np.savez(dest/f"blind{h}.npz",test=z["test"],native=z["test_logits"],**predictions)
                timings.append(diag)
    wall,used=time.monotonic()-start,time.process_time()-cpu
    write(dest/"timing.json",dict(folds=timings,wall=wall,cpu=used))
    if pilot:
        estimate=max(wall,used)*24+20
        write(dest/"admission.json",dict(projection=estimate,cap=120,admitted=estimate<120))
        if estimate>=120: raise RuntimeError("Pilot exceeds budget")


def audit(root):
    manifest={}
    with np.load(IDS) as ids:
        for h in range(1,7):
            for kind in ["head","blind"]:
                name=f"{kind}{h}.npz"
                manifest[name]=sha(root/"production"/name)
                assert manifest[name]==sha(root/"replay"/name)
            with (np.load(root/"production"/f"head{h}.npz") as state,
                  np.load(root/"production"/f"blind{h}.npz") as pred,
                  np.load(CACHE/f"features{h}.npz") as feat):
                tr=~np.isin(ids["users"],[h,h%6+1])
                z=(feat["train_x"]-state["mean"])/state["scale"]
                groups=np.eye(4)[state["groups"]]
                design=np.column_stack((z,groups))
                target=np.eye(12)[ids["labels"][tr]]
                w=state["weights"]
                penalty=np.diag([.1]*z.shape[1]+[0.]*4)
                solution=np.linalg.solve(design.T@(w[:,None]*design)+penalty,design.T@(w[:,None]*target))
                np.testing.assert_allclose(solution[:-4],state["within"],rtol=0,atol=1e-10)
                np.testing.assert_allclose(solution[-4:],state["source_intercepts"],rtol=0,atol=1e-10)
                x=(feat["test_x"]-state["mean"])/state["scale"]
                independent=x @ solution[:-4]+np.average(solution[-4:],axis=0,weights=w@groups)
                np.testing.assert_allclose(independent,pred["within"],rtol=0,atol=1e-10)
                np.testing.assert_array_equal(independent.argmax(1),pred["within"].argmax(1))
                np.testing.assert_array_equal(feat["test_logits"],pred["native"])
                np.testing.assert_array_equal(feat["test"],pred["test"])
    write(root/"audit.json",manifest)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("pilot","run","audit"))
    parser.add_argument("path",type=Path)
    a=parser.parse_args()
    if a.mode=="audit": audit(a.path)
    else: run(a.path,pilot=a.mode=="pilot")
