"""Freeze every prediction and matched training trace, then score six folds once."""
import json
import sys
import tarfile
import numpy as np
from features import ARMS, HERE, PROJECT, IDS, IDS_SHA, RAW_SHA, OUT, sha, save

ARCHIVE=OUT/"right_progress_v1.tgz"


def freeze():
    paths=["source.json","prepare.json","cost_pilot/run.json"]
    for h in range(1,7):
        logs=[]
        for arm in ARMS:
            name=f"h{h}_{arm}"
            logs.append(json.loads((OUT/name/"run.json").read_text()))
            paths.extend([name+"/"+n for n in ("model.pt","held.npz","run.json")])
        for k in ("threshold","init","batches","params"):
            assert len({v[k] for v in logs})==1
        assert all(len(v["history"])==24 and v["selected"]==np.argmin([x["val_ce"] for x in v["history"]])+1 for v in logs)
        with np.load(OUT/f"h{h}_uniform/held.npz") as base:
            for arm in ARMS:
                with np.load(OUT/f"h{h}_{arm}/held.npz") as other:
                    for k in ("test","train","validation","fallback"):
                        np.testing.assert_equal(base[k],other[k])
                    assert np.isfinite(other["logits"]).all()
    code=[HERE/n for n in ("PROTOCOL.md","features.py","train.py","release.py")]
    save(OUT/"freeze.json",dict(raw=RAW_SHA,ids=IDS_SHA,files={k:sha(OUT/k) for k in paths},
                               code={str(p.relative_to(PROJECT)):sha(p) for p in code}))
    with tarfile.open(ARCHIVE,"x:gz") as t:
        for k in paths+["freeze.json"]:
            t.add(OUT/k,arcname=k)


def release():
    manifest=json.loads((OUT/"freeze.json").read_text())
    receipt=json.loads((OUT/"PRIVATE_READBACK.json").read_text())
    assert receipt["owner_only"] and receipt["raw_readback_verified"] and sha(ARCHIVE)==receipt["sha256"]
    assert sha(IDS)==manifest["ids"] and all(sha(OUT/k)==v for k,v in manifest["files"].items())
    assert all(sha(PROJECT/k)==v for k,v in manifest["code"].items())
    (OUT/"score_once.lock").touch(exist_ok=False)
    rows=[]
    with np.load(IDS) as f:
        for h in range(1,7):
            mask=f["users"]==h
            y=f["labels"][mask]
            support=np.bincount(y,minlength=12)
            row=dict(user=h,support=support.tolist(),arms={})
            for arm in ARMS:
                with np.load(OUT/f"h{h}_{arm}/held.npz") as z:
                    np.testing.assert_equal(z["test"],f["ids"][mask])
                    ok=z["logits"].argmax(1)==y
                    correct=np.bincount(y[ok],minlength=12)
                    row["arms"][arm]=dict(accuracy=float(ok.mean()),macro=float((correct[support>0]/support[support>0]).mean()),
                                          correct=correct.tolist())
                    row["fallback_by_class"]=np.bincount(y[z["fallback"]],minlength=12).tolist()
            rows.append(row)
    overall={}; paired={}
    for a in ARMS:
        overall[a]={}; paired[a]={}
        for k in ("accuracy","macro"):
            vals=np.array([r["arms"][a][k] for r in rows])
            d=100*(np.array([r["arms"]["phase"][k] for r in rows])-vals)
            overall[a][k]=dict(mean=float(vals.mean()),worst=float(vals.min()))
            paired[a][k]=dict(pp=d.tolist(),mean=float(d.mean()),wins=int((d>1e-9).sum()),worst=float(d.min()))
    gates={}
    for a in ("uniform","amplitude"):
        p=paired[a]["accuracy"]
        gates[a]=p["mean"]>=.5-1e-9 and p["wins"]>=4 and p["worst"]>=-2-1e-9 and paired[a]["macro"]["mean"]>=-1e-9
    tmp=OUT/"summary.tmp"
    tmp.write_text(json.dumps(dict(rows=rows,overall=overall,paired=paired,gates=gates,passed=all(gates.values())),indent=2,allow_nan=False)+"\n")
    tmp.replace(OUT/"SUMMARY.json")


if __name__=="__main__":
    {"freeze":freeze,"release":release}[sys.argv[1]]()
