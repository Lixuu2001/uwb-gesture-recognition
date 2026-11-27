"""Joint six-person release after fresh replay, native audit and private raw readback."""
import json
import numpy as np
from recognition import ROOT,IDS,ARMS,digest,save

def main():
    audit=ROOT/"AUDIT.json"
    proof=json.loads((ROOT/"PRIVATE_READBACK.json").read_text())
    assert proof["verified"] and proof["audit_sha256"]==digest(audit)
    manifest=json.loads(audit.read_text())
    for h in range(1,7):
        for stem in ("heads","blind"):
            name=f"{stem}{h}.npz"
            assert digest(ROOT/"production"/name)==manifest[name]
    (ROOT/"SCORE_ONCE.lock").touch(exist_ok=False)
    with np.load(IDS) as z: ids,u,y=z["ids"],z["users"],z["labels"]
    folds=[]
    for h in range(1,7):
        truth=y[u==h]
        count=np.bincount(truth,minlength=12)
        row=dict(held=h,n=len(truth),support=count.tolist(),missing=np.where(count==0)[0].tolist())
        with np.load(ROOT/"production"/f"blind{h}.npz") as z:
            np.testing.assert_array_equal(ids[u==h],z["test"])
            for arm in ARMS:
                hit=z[arm].argmax(1)==truth
                correct=np.bincount(truth[hit],minlength=12)
                recall=[float(v/n) if n else None for v,n in zip(correct,count)]
                row[arm]=dict(accuracy=float(hit.mean()),correct=int(hit.sum()),recall=recall,present_macro=float(np.mean([x for x in recall if x is not None])))
        folds.append(row)
    acc={a:np.array([r[a]["accuracy"] for r in folds]) for a in ARMS}
    paired={}
    for a in ARMS[1:]:
        d=100*(acc["signed"]-acc[a])
        wins=int(sum(d>1e-10))
        paired[a]=dict(mean_pp=d.mean(),worst_pp=d.min(),delta_pp=d.tolist(),wins=wins,ties=int(sum(abs(d)<=1e-10)),passed=bool(d.mean()>=.5-1e-10 and wins>=4 and d.min()>=-2-1e-10))
    save(ROOT/"SUMMARY.json",dict(folds=folds,mean={a:v.mean() for a,v in acc.items()},worst={a:v.min() for a,v in acc.items()},paired=paired,gate=all(d["passed"] for d in paired.values())))

if __name__=="__main__":main()
