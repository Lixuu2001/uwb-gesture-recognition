"""Freeze all six folds, then release a single coupled development comparison."""
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

from experiment import ARMS, HERE, IDS, IDS_SHA, OUT, PROJECT, RAW_SHA, save, sha

ARCHIVE = OUT / "shared_hull_v1.tgz"
NAMES = (*ARMS, "gap", "native", *(a+"_test" for a in ARMS))


def freeze():
    for mode in ("production", "replay"):
        data = json.loads((OUT / (mode+".json")).read_text())
        assert len(data["folds"]) == 6 and max(data["wall_cpu"]) < 600
    names = ["pilot.json", "production.json", "replay.json", *(f"held{h}.npz" for h in range(1, 7))]
    code = [HERE / x for x in ("experiment.py", "release.py", "PROTOCOL.md")]
    code += [HERE.parent / "cloud_20261130_ordered_subspace" / x for x in ("geometry.py", "recognize.py")]
    code.append(PROJECT / "tools/second_order_core.py")
    save(OUT / "freeze.json", dict(files={n: sha(OUT/n) for n in names}, raw=RAW_SHA, ids=IDS_SHA,
                                   code={str(p.relative_to(PROJECT)): sha(p) for p in code}))
    with tarfile.open(ARCHIVE, "x:gz", compresslevel=1) as tar:
        for n in [*names, "freeze.json"]:
            tar.add(OUT/n, arcname=n)


def release():
    receipt = json.loads((OUT/"PRIVATE_READBACK.json").read_text())
    assert receipt["raw_readback_verified"] and receipt["owner_only"] and sha(ARCHIVE) == receipt["sha256"]
    manifest = json.loads((OUT/"freeze.json").read_text())
    assert sha(IDS) == manifest["ids"]
    assert all(sha(PROJECT/k) == v for k, v in manifest["code"].items())
    assert all(sha(OUT/k) == v for k, v in manifest["files"].items())
    (OUT/"score_once.lock").touch(exist_ok=False)
    rows = []
    with np.load(IDS) as f:
        for h in range(1, 7):
            ix = f["users"] == h
            y = f["labels"][ix]
            count = np.bincount(y, minlength=12)
            row = dict(held=h, support=count.tolist(), arms={})
            with np.load(OUT/f"held{h}.npz") as z:
                np.testing.assert_equal(z["test"], f["ids"][ix])
                for a in NAMES:
                    ok = z[a].argmax(1) == y
                    correct = np.bincount(y[ok], minlength=12)
                    row["arms"][a] = dict(accuracy=float(ok.mean()), correct=correct.tolist(),
                                          macro=float((correct[count>0]/count[count>0]).mean()))
            rows.append(row)
    acc = {a: np.array([r["arms"][a]["accuracy"] for r in rows]) for a in NAMES}
    paired = {}
    for a in NAMES:
        target = "shared_test" if a.endswith("_test") else "shared"
        d = (acc[target] - acc[a]) * 100
        paired[a] = dict(mean=float(d.mean()), wins=int((d>1e-9).sum()), worst=float(d.min()), pp=d.tolist())
    practical = all(paired[a]["mean"] >= .5-1e-9 and paired[a]["wins"] >= 4 and paired[a]["worst"] >= -2-1e-9 for a in ("gap","native"))
    mechanism = all(paired[a]["mean"] >= .25-1e-9 and paired[a]["wins"] >= 4 for a in ARMS[1:])
    summary = dict(rows=rows, mean={a:float(v.mean()) for a,v in acc.items()}, worst={a:float(v.min()) for a,v in acc.items()},
                   paired=paired, practical=practical, mechanism=mechanism)
    payload = json.dumps(summary, indent=2, allow_nan=False)
    tmp = OUT/"summary.tmp"
    tmp.write_text(payload+"\n")
    tmp.replace(OUT/"SUMMARY.json")


if __name__ == "__main__":
    {"freeze": freeze, "release": release}[sys.argv[1]]()
