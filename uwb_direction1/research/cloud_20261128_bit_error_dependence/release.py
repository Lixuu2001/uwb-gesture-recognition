"""Audit both executions blind, then release a single cohort score after raw readback."""
import argparse
import hashlib
import json

import numpy as np
from scipy.special import expit
from heads import ARMS, IDS, METRICS, ROOT


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def write(path, value):
    with path.open("x") as out:
        json.dump(value,out,indent=2,allow_nan=False)
        out.write("\n")


def audit():
    records=[]
    for h in range(1,7):
        files={}
        for stem in ("features","state","blind"):
            path=ROOT/"production"/f"{stem}{h}.npz"
            with np.load(path) as a, np.load(ROOT/"replay"/path.name) as b:
                assert set(a)==set(b)
                for k in a: np.testing.assert_array_equal(a[k],b[k])
            files[stem]=digest(path)
        folder=ROOT/"production"
        with np.load(folder/f"features{h}.npz") as x, np.load(folder/f"state{h}.npz") as m, np.load(folder/f"blind{h}.npz") as s:
            for role in ("train","validation","test"):
                np.testing.assert_array_equal(x[role],m[role])
            np.testing.assert_array_equal(s["test"],m["test"])
            def prob(head):
                z=(x["test_x"]-m[head+"_mean"])/m[head+"_scale"]
                w=m[head+"_w"]
                return expit(z@w[:-1]+w[-1])
            np.testing.assert_array_equal(s["onehot"],prob("onehot"))
            np.testing.assert_array_equal(s["native"],x["test_logits"])
            diff=prob("bits")[:,None,:]-m["code"]
            for a in METRICS:
                dist=-np.einsum("nki,ij,nkj->nk",diff,m["precision_"+a],diff)
                np.testing.assert_allclose(dist-dist[:,[0]],s[a]-s[a][:,[0]],rtol=0,atol=1e-10)
                np.testing.assert_array_equal(dist.argmax(1),s[a].argmax(1))
            records.append(dict(held=h,hashes=files,source_split_half_cosine=float(m["split_half_cosine"])))
    write(ROOT/"BLIND_AUDIT.json",records)


def score():
    proof=json.loads((ROOT/"PRIVATE_READBACK.json").read_text())
    audit_file=ROOT/"BLIND_AUDIT.json"
    assert proof["verified"] and proof["audit_sha256"]==digest(audit_file)
    records=json.loads(audit_file.read_text())
    assert [r["held"] for r in records]==list(range(1,7))
    for r in records:
        assert digest(ROOT/"production"/f"blind{r['held']}.npz")==r["hashes"]["blind"]
    (ROOT/"SCORE_ONCE.lock").touch(exist_ok=False)
    with np.load(IDS) as z:
        ids,y,u=z["ids"],z["labels"],z["users"]
    folds=[]
    for h in range(1,7):
        truth=y[u==h]
        support=np.bincount(truth,minlength=12)
        fold=dict(held=h,n=len(truth),support=support.tolist(),missing=np.flatnonzero(~support.astype(bool)).tolist())
        with np.load(ROOT/"production"/f"blind{h}.npz") as s:
            np.testing.assert_array_equal(s["test"],ids[u==h])
            for a in ARMS:
                hit=s[a].argmax(1)==truth
                counts=np.bincount(truth[hit],minlength=12)
                recalls=[float(v/n) if n else None for v,n in zip(counts,support)]
                fold[a]=dict(accuracy=float(hit.mean()),correct=int(hit.sum()),present_macro=float(np.mean([v for v in recalls if v is not None])),recalls=recalls)
        folds.append(fold)
    acc={a:np.array([r[a]["accuracy"] for r in folds]) for a in ARMS}
    paired={}
    for arm in ARMS[1:]:
        delta=100*(acc["person"]-acc[arm])
        wins=int(sum(delta>1e-10))
        paired[arm]=dict(mean_pp=delta.mean(),worst_pp=delta.min(),wins=wins,ties=int(sum(abs(delta)<=1e-10)),
            delta_pp=delta.tolist(),passed=bool(delta.mean()>=.5-1e-10 and wins>=4 and delta.min()>=-2-1e-10))
    write(ROOT/"SUMMARY.json",dict(folds=folds,mean={k:v.mean() for k,v in acc.items()},worst={k:v.min() for k,v in acc.items()},paired=paired,gate=all(p["passed"] for p in paired.values())))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["audit","score"])
    action=p.parse_args().action
    (audit if action=="audit" else score)()
