"""Six-fold archival verification and joint, one-time scoring."""
import json
import tarfile
import sys
import numpy as np
from run import HERE, PROJECT, OUT, IDS, IDS_SHA, RAW_SHA, ARMS, sha, save

ARCHIVE = OUT/"swipe_recombination_v1.tgz"


def freeze():
    names=["pilot.json","production.json","replay.json",*(f"held{h}.npz" for h in range(1,7))]
    for m in ("production","replay"):
        data=json.loads((OUT/(m+".json")).read_text())
        assert len(data["folds"])==6 and max(data["wall_cpu"]) < 180
    code=[HERE/k for k in ("PROTOCOL.md","run.py","release.py")]
    code += [HERE.parent/"cloud_20261130_ordered_subspace/geometry.py"]
    save(OUT/"freeze.json",dict(files={k:sha(OUT/k) for k in names},code={str(k.relative_to(PROJECT)):sha(k) for k in code},ids=IDS_SHA,raw=RAW_SHA))
    with tarfile.open(ARCHIVE,"x:gz") as t:
        for n in names+["freeze.json"]:
            t.add(OUT/n,arcname=n)


def release():
    manifest=json.loads((OUT/"freeze.json").read_text())
    archive=json.loads((OUT/"PRIVATE_READBACK.json").read_text())
    assert archive["raw_readback_verified"] and archive["owner_only"] and archive["sha256"]==sha(ARCHIVE)
    assert all(sha(OUT/k)==v for k,v in manifest["files"].items())
    assert all(sha(PROJECT/k)==v for k,v in manifest["code"].items())
    assert sha(IDS)==manifest["ids"]
    (OUT/"score_once.lock").touch(exist_ok=False)
    rows=[]
    with np.load(IDS) as f:
        for h in range(1,7):
            held=f["users"]==h
            swipe=f["labels"][held] < 8
            y=f["labels"][held][swipe]
            support=np.bincount(y,minlength=8)
            row=dict(user=h,support=support.tolist(),stats={})
            with np.load(OUT/f"held{h}.npz") as z:
                np.testing.assert_equal(z["test"],f["ids"][held])
                for a in ARMS:
                    scores=z[a][swipe]
                    pred=scores.argmax(1)
                    ok=pred==y
                    recall=np.bincount(y[ok],minlength=8)/np.maximum(support,1)
                    card=float(ok[y<4].mean())
                    diag=float(ok[y>=4].mean())
                    row["stats"][a]=dict(card=card,diag=diag,harmonic=2*card*diag/(card+diag) if card+diag else 0.,
                        all=float(ok.mean()),macro=float(recall[support>0].mean()),
                        restricted=float((scores[y>=4,4:].argmax(1)+4==y[y>=4]).mean()),
                        called_cardinal_on_diagonal=float((pred[y>=4]<4).mean()),
                        confusion=np.bincount(8*y+pred,minlength=64).reshape(8,8).tolist())
            rows.append(row)
    overall={}
    comparisons={}
    for a in ARMS:
        overall[a]={}
        comparisons[a]={}
        for k in ("card","diag","harmonic","all","macro","restricted","called_cardinal_on_diagonal"):
            val=np.array([r["stats"][a][k] for r in rows])
            dif=100*(np.array([r["stats"]["placement"][k] for r in rows])-val)
            overall[a][k]=dict(mean=float(val.mean()),worst=float(val.min()))
            comparisons[a][k]=dict(deltas=dif.tolist(),mean=float(dif.mean()),worst=float(dif.min()),wins=int((dif>1e-9).sum()))
    gates=dict(diagonal=overall["placement"]["diag"]["mean"]>=.5,
               controls=all(comparisons[a]["diag"]["mean"]>=5-1e-9 and comparisons[a]["diag"]["wins"]>=4 for a in ("permuted","reversed")),
               attribute=all([comparisons["attribute"]["harmonic"]["mean"]>=2-1e-9,comparisons["attribute"]["harmonic"]["wins"]>=4,
                              comparisons["attribute"]["harmonic"]["worst"]>=-5-1e-9]))
    tmp=OUT/"summary.tmp"
    tmp.write_text(json.dumps(dict(rows=rows,overall=overall,comparisons=comparisons,gates=gates,passed=all(gates.values())),indent=2,allow_nan=False)+"\n")
    tmp.replace(OUT/"SUMMARY.json")


if __name__=="__main__":
    {"release":release,"freeze":freeze}[sys.argv[1]]()
