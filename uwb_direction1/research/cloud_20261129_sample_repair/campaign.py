"""Source gate and six-fold native inference on a frozen, paired input fault."""
import resource
import sys
import time
from pathlib import Path

import numpy as np
from repair import ARMS, restore, scalar_levels

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cloud_20261129_clipped_view"))
import worker as old

OUT = Path("/workspace/uwb-sample-repair")
PINS = old.read(old.RESULTS / "cloud_20261129_clipped_view/FREEZE.json")


def prior(h):
    p = old.OUT / f"held{h}.npz"
    assert old.sha(p) == PINS["files"][p.name]
    return np.load(p)


def infer_batch(raw, query, views, rails, levels, host=None):
    clean = raw[query]
    rows = np.arange(len(clean))
    clipped = clean.copy()
    bound = rails[views, None, None]
    clipped[rows, views] = np.clip(clean[rows, views], -bound, bound)
    clean_flag, _ = old.detect(clean)
    flag, _ = old.detect(clipped)
    assert np.all(clean_flag == -1)
    logits, margins = [], []
    errors = np.empty((len(query), len(ARMS)))
    for j, arm in enumerate(ARMS):
        x = clipped.copy()
        if j:
            for i in np.flatnonzero(flag >= 0):
                v = flag[i]
                y = clipped[i, v]
                recovered = restore(y, arm, levels[v])
                peak = np.max(abs(y))
                sat = abs(y) == peak
                assert np.array_equal(y[~sat], recovered[~sat])
                projected = recovered[sat] * np.sign(y[sat])
                assert np.all((projected >= peak) & (projected <= 4 * peak))
                x[i, v] = recovered
            if host is not None:
                z, m = host.checkpoint(x)
                assert np.isfinite(z).all() and np.isfinite(m).all()
                logits.append(z)
                margins.append(m)
        errors[:, j] = np.square(x.astype(float) - clean).sum(axis=(1,2,3))
    return errors, flag, logits, margins


def run(h, raw, ids, users, pilot):
    t, c = time.monotonic(), time.process_time()
    with prior(h) as f:
        src, rails = f["source_ids"], f["rails"]
        np.testing.assert_array_equal(src, old.source(h,ids,users))
        calibration = raw[src]
        np.testing.assert_array_equal(rails,np.median(np.quantile(abs(calibration),.95,axis=(2,3)),axis=0).astype(raw.dtype))
        levels = scalar_levels(calibration, rails)
        if pilot:
            query = np.array([i for u in sorted(set(users)-{h,h%6+1}) for i in
                              sorted(ids[users==u], key=lambda i:old.digest("source",i))[32:64]])
            assert len(query)==128 and not set(query)&set(src)
        else:
            query = f["ids"]
            np.testing.assert_array_equal(query, ids[users==h])
        views, _ = old.assignment(query)
        if not pilot:
            np.testing.assert_array_equal(views, f["affected"])
        # Time all three native calls also in the source pilot.
        host = old.Host(h)
        errors, flags, logits, margins = [], [], [], []
        for j in range(0,len(query),32):
            sl = slice(j,j+32)
            e,fl,z,m = infer_batch(raw,query[sl],views[sl],rails,levels,host)
            errors.extend(e)
            flags.extend(fl)
            logits.extend(np.stack(z,axis=1))
            margins.extend(np.stack(m,axis=1))
        errors = np.stack(errors)
        outputs = dict(ids=query, source_ids=src, rails=rails, levels=levels, affected=views,
                       flags=flags, errors=errors, logits=logits, margin=margins, base=host.base)
        if not pilot:
            np.testing.assert_array_equal(flags, f["flags"][:,1])
            new = old.release_decision(host.base,np.asarray(logits),np.asarray(margins))
            outputs.update(action=np.column_stack([f["action"][:,1,0], new]),clean=f["action"][:,0,0])
        np.savez_compressed(OUT/("pilot.npz" if pilot else f"held{h}.npz"), **outputs)
    sums = errors.sum(axis=0)
    return dict(n=len(query), ratio=(sums/sums[0]).tolist(), wall_s=time.monotonic()-t,cpu_s=time.process_time()-c)


def main():
    pilot = sys.argv[1] == "pilot"
    assert pilot or sys.argv[1]=="produce"
    resource.setrlimit(resource.RLIMIT_CPU,(1200,1200))
    OUT.mkdir(mode=0o700,exist_ok=True)
    assert not (OUT/"FREEZE.json").exists()
    for f,k in [(old.RAW,"raw"),(old.IDS,"ids")]:
        assert old.sha(f)==PINS["source_sha"][k]
    old.jedan.init()
    raw = np.load(old.RAW,mmap_mode="r")
    with np.load(old.IDS) as f:
        ids, users = f["ids"], f["users"]
    assert len(np.unique(ids))==len(ids)==6900 and set(users)==set(range(1,7))
    if pilot:
        result = run(1,raw,ids,users,True)
        result["projected_cpu_s"] = result["cpu_s"]*6900/128
        result["pass"] = result["ratio"][-1]<1 and result["projected_cpu_s"]<1200
        old.write(OUT/"pilot.json",result)
    else:
        assert old.read(OUT/"pilot.json")["pass"]
        result = {str(h):run(h,raw,ids,users,False) for h in range(1,7)}
        old.write(OUT/"production.json",result)


if __name__=="__main__":
    main()
