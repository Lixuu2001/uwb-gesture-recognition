"""Audit blinded external outputs, then score all seven participants together exactly once."""
import argparse
import hashlib
import json
import numpy as np
from pathlib import Path
from external import ARMS, PEOPLE, design, write


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root):
    hashes = {}
    prod, replay = root/"production", root/"replay"
    files = sorted(prod.glob("*.npz")) + [prod/"manifest.json"]
    assert len(files)==9
    for path in files:
        assert sha(path) == sha(replay/path.name)
        hashes[path.name] = sha(path)
    with np.load(prod/"signals.npz") as z:
        inputs = design(z["profiles"])
        users = z["users"]
    for h in range(len(PEOPLE)):
        with np.load(prod/f"fold{h}.npz") as z:
            te=z["test_ids"]
            assert np.array_equal(te,np.flatnonzero(users==h))
            assert np.array_equal(z["train_ids"],np.flatnonzero(users!=h))
            for a,x in inputs.items():
                w=z[a+"_coef"]/z[a+"_scale"]
                np.testing.assert_allclose(x[te] @ w+(z[a+"_bias"]-z[a+"_mean"] @ w),z[a],rtol=0,atol=1e-11)
    write(root/"audit.json", hashes)


def score(root):
    proof=json.loads((root/"PRIVATE_READBACK.json").read_text())
    assert proof["verified"] and proof["audit_sha256"]==sha(root/"audit.json")
    for name,expected in json.loads((root/"audit.json").read_text()).items():
        assert sha(root/"production"/name)==expected
    (root/"score_once.lock").touch(exist_ok=False)
    with np.load(root/"production/signals.npz") as z:
        targets=z["widths"]
    rows=[]
    for h in range(len(PEOPLE)):
        with np.load(root/f"production/fold{h}.npz") as pred:
            y=targets[pred["test_ids"]]
            mse={a:float(np.mean((pred[a]-y)**2)) for a in ["constant",*ARMS]}
            mse["wrong_repeat"]=float(np.mean((pred["full"]-np.roll(y,1,axis=0))**2))
        assert mse["constant"]>0
        gains={k:(v-mse["full"])/mse["constant"] for k,v in mse.items() if k not in ("constant","full")}
        rows.append(dict(held=h+1,records=len(y),mse=mse,gain=gains))
    main={}
    for k in rows[0]["gain"]:
        g=np.array([r["gain"][k] for r in rows]); main[k]=dict(mean=float(g.mean()),wins=int((g>0).sum()),worst=float(g.min()))
    write(root/"RESULT.json",dict(rows=rows,contrasts=main,passed=all(v["mean"]>=.05 and v["wins"]>=5 for v in main.values())))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("audit","score"))
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    (audit if args.mode=="audit" else score)(args.root)
