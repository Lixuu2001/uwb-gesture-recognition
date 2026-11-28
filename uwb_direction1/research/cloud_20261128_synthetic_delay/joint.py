"""Release the six held-person comparisons for this synthetic pretraining experiment."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiment import ARMS, CONTROL as MAIN_CONTROLS, IDS, sha, write


def main(root):
    proof=json.loads((root/"PRIVATE_READBACK.json").read_text())
    assert proof["verified"] and proof["owner_only"] and proof["raw_readback_verified"] and proof["audit_sha256"]==sha(root/"audit.json")
    for name,expected in json.loads((root/"audit.json").read_text()).items():
        assert sha(root/"production"/name)==expected
    (root/"score_once.lock").touch(exist_ok=False)
    rows=[]
    with np.load(IDS) as ids:
        for h in range(1,7):
            group=ids["users"]==h
            y=ids["labels"][group]
            support=np.bincount(y,minlength=12)
            row=dict(held=h,n=len(y),support=support.tolist(),missing=np.flatnonzero(support==0).tolist())
            with np.load(root/"production"/f"blind{h}.npz") as z:
                np.testing.assert_array_equal(z["test"],ids["ids"][group])
                for a in ARMS:
                    hit=z[a].argmax(1)==y
                    n=np.bincount(y[hit],minlength=12)
                    recall=[float(v/k) if k else None for v,k in zip(n,support)]
                    row[a]=dict(accuracy=float(hit.mean()),correct=int(hit.sum()),recall=recall,present_macro=float(np.mean(n[support>0]/support[support>0])))
            rows.append(row)
    acc={a:np.array([r[a]["accuracy"] for r in rows]) for a in ARMS}
    contrasts={}
    for a in MAIN_CONTROLS:
        d=100*(acc["ordered"]-acc[a])
        contrasts[a]=dict(pp=d.tolist(),wins=int(np.sum(d>1e-10)),ties=int(np.sum(abs(d)<1e-10)),mean=float(d.mean()),worst=float(d.min()))
    write(root/"SUMMARY.json",dict(rows=rows,mean={a:float(v.mean()) for a,v in acc.items()},worst={a:float(v.min()) for a,v in acc.items()},paired=contrasts,passed=all(v["mean"]>=.5-1e-10 and v["wins"]>=4 and v["worst"]>=-2-1e-10 for v in contrasts.values())))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root)
