"""Audit independently computed principal angles and release all six folds once."""
import hashlib
import json
import sys
import tarfile

import numpy as np
from geometry import ARMS, HERE, OUT, IDS, RAW, clock, save, sha
from recognize import LEARNED, ALL, CACHE, PROJECT

ARCHIVE=OUT/"ordered_subspace_v1.tar.gz"


def direct(clip, ref, profiles):
    """Use direct SVD of the centered trace matrix and scalar canonical correlations."""
    p, directions = [], []
    for t in range(4):
        values = clip if t==3 else clip[:,30*t:30*(t+1)]
        z=values-values.mean(1,keepdims=True)
        directions.append(np.linalg.svd(z,full_matrices=False)[2][:,:2])
        if t<3:
            power=np.sum(z*z,axis=1)
            p.append(np.sqrt(power/power.sum(1,keepdims=True)))
    def match(t,s,k):
        return np.mean([np.sum(np.linalg.svd(directions[t][v]@ref[k,s,v].T,
                              compute_uv=False)**2)/2 for v in range(3)])
    results={a:[] for a in ARMS}
    for k in range(12):
        mat=np.array([[match(t,s,k) for s in range(3)] for t in range(3)])
        for a,val in zip(ARMS,(mat.trace()/3,match(3,3,k),mat.mean(),np.fliplr(mat).trace()/3,
                                           np.mean(np.sum(p*profiles[k],axis=-1)))):
            results[a].append(val)
    return results


def freeze():
    start=clock()
    assert not (OUT/"freeze.json").exists()
    for mode in ("production","replay"):
        t=json.loads((OUT/(mode+".json")).read_text())
        assert len(t["folds"])==6 and t["total"][1]<720
    raw=np.load(RAW,mmap_mode="r")
    sampled=[]
    for h in range(1,7):
        with np.load(OUT/f"held{h}.npz") as f,np.load(CACHE/f"features{h}.npz") as gap:
            for j in [0,len(f["test"])//2,len(f["test"])-1]:
                idx=f["test"][j]
                checked=direct(raw[idx].astype(float),f["template"],f["profiles"])
                for a,row in checked.items():
                    np.testing.assert_allclose(row,f[a+"_test"][j],atol=1e-6,rtol=1e-6)
                sampled.append(int(idx))
            for a in LEARNED:
                x=gap["test_x"] if a=="gap" else np.column_stack((gap["test_x"],f[a+"_test"]))
                ws=f[a+"_coef"]
                alternative=x@(ws/f[a+"_scale"][:,None])+f[a+"_bias"]-(f[a+"_mean"]/f[a+"_scale"])@ws
                np.testing.assert_allclose(alternative,f[a],rtol=0,atol=1e-8)
                np.testing.assert_equal(alternative.argmax(1),f[a].argmax(1))
            np.testing.assert_equal(f["native"],gap["test_logits"])
    save(OUT/"audit.json",dict(ids=sampled,geometry_values=len(sampled)*5*12,head_decisions=6900*6,
                               wall_cpu=(clock()-start).tolist()))
    names=["source.json","source.npz","production.json","replay.json","audit.json"]+[f"held{h}.npz" for h in range(1,7)]
    save(OUT/"freeze.json",dict(files={n:sha(OUT/n) for n in names},ids_sha=sha(IDS),raw_sha=sha(RAW),
             native_cache_provenance="results/cloud_20261128_bit_error_dependence/BLIND_AUDIT.json",
             ridge_sha=sha(PROJECT/"tools/second_order_core.py"),
             code={n:sha(HERE/n) for n in ("geometry.py","recognize.py","release.py","SOURCE.md","PROTOCOL.md")}))
    with tarfile.open(ARCHIVE,"x:gz",compresslevel=1) as tar:
        for n in [*names,"freeze.json"]: tar.add(OUT/n,arcname=n)


def release():
    fz=json.loads((OUT/"freeze.json").read_text())
    receipt=json.loads((OUT/"PRIVATE_READBACK.json").read_text())
    assert receipt["owner_only"] and receipt["raw_readback_verified"] and receipt["sha256"]==sha(ARCHIVE)
    assert sha(IDS)==fz["ids_sha"] and all(sha(HERE/n)==v for n,v in fz["code"].items())
    with tarfile.open(ARCHIVE) as tar:
        files=dict(fz["files"],**{"freeze.json":sha(OUT/"freeze.json")})
        assert set(files)==set(tar.getnames())
        for n,v in files.items(): assert hashlib.sha256(tar.extractfile(n).read()).hexdigest()==v==sha(OUT/n)
    (OUT/"score_once.lock").touch(exist_ok=False)
    rows=[]
    with np.load(IDS) as meta:
        for h in range(1,7):
            mask=meta["users"]==h
            y=meta["labels"][mask]
            count=np.bincount(y,minlength=12)
            with np.load(OUT/f"held{h}.npz") as f:
                np.testing.assert_equal(f["test"],meta["ids"][mask])
                stats={}
                for a in ALL:
                    ok=f[a].argmax(1)==y
                    correct=np.bincount(y[ok],minlength=12)
                    recalls=correct[count>0]/count[count>0]
                    stats[a]=dict(accuracy=float(ok.mean()),macro=float(recalls.mean()),correct=correct.tolist())
                rows.append(dict(h=h,support=count.tolist(),stats=stats))
    acc={a:np.array([r["stats"][a]["accuracy"] for r in rows]) for a in ALL}
    paired={}
    for a,v in acc.items():
        d=100*(acc["ordered"]-v)
        paired[a]=dict(pp=d.tolist(),mean=float(d.mean()),worst=float(d.min()),wins=int(sum(d>1e-10)))
    practical=all(paired[a]["mean"]>=.5-1e-10 and paired[a]["wins"]>=4 and paired[a]["worst"]>=-2-1e-10 for a in ("gap","native"))
    specificity=all(paired[a]["mean"]>=.25-1e-10 and paired[a]["wins"]>=4 for a in ARMS[1:])
    save(OUT/"SUMMARY.json",dict(rows=rows,mean={k:float(v.mean()) for k,v in acc.items()},
             worst={k:float(v.min()) for k,v in acc.items()},paired=paired,practical=practical,specificity=specificity))


if __name__=="__main__": {"release":release,"freeze":freeze}[sys.argv[1]]()
