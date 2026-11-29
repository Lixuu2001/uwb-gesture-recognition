"""Perform one simultaneous held-label release after private raw readback."""
import json
import time
from worker import np, IDS, RAW, OUT, HERE, ARMS, CONDITIONS, sha, read, write


def proportion(events):
    return float(np.mean(events)) if len(events) else None


def metrics(y, action, base):
    known = np.isin(y, base[base != 11])
    unknown = ~np.isin(y, base)
    idle = y == 11
    hit = proportion(action[known] == y[known])
    false = proportion(action[unknown] >= 0)
    recalls = {int(k): proportion(action[y==k] == k) for k in base if k != 11 and np.any(y==k)}
    return dict(utility=(hit+1-false)/2, correct_known=hit, false_unknown=false,
                wrong_known=proportion((action[known] >= 0) & (action[known] != y[known])),
                false_idle=proportion(action[idle] >= 0), macro_known=float(np.mean(list(recalls.values()))),
                known_recall=recalls)


def describe(y, f, rows):
    flags, changed, view = (f[k][rows] for k in ("flags","changed","affected"))
    base, action = f["base"], f["action"][rows]
    modified = changed > 0
    return dict(n=len(y), support={int(k):int(v) for k,v in zip(*np.unique(y,return_counts=True))},
                modified=int(modified.sum()), changed_fraction=float(np.mean(changed)/17010),
                correct_view_count=int(np.sum(modified & (flags[:,1] == view))),
                localized=proportion(flags[modified,1] == view[modified]),
                clean_flags=int((flags[:,0]>=0).sum()), clean_flag_rate=proportion(flags[:,0]>=0),
                fault_flags=int((flags[:,1]>=0).sum()), wrong_view_flags=int(((flags[:,1]>=0)&(flags[:,1]!=view)).sum()),
                results={s:{a:metrics(y,action[:,i,j],base) for j,a in enumerate(ARMS)}
                         for i,s in enumerate(CONDITIONS)})


def main():
    manifest = read(OUT/"FREEZE.json")
    receipt = read(OUT/"PRIVATE_READBACK.json")
    assert receipt["raw_readback_verified"] and receipt["owner_only"] and sha(OUT/receipt["name"]) == receipt["sha256"]
    import tarfile
    with tarfile.open(OUT/receipt["name"]) as archive:
        import hashlib
        for n in [*manifest["files"], "FREEZE.json"]:
            assert hashlib.sha256(archive.extractfile(n).read()).hexdigest() == sha(OUT/n)
    for names, directory in ((manifest["files"],OUT), (manifest["code"],HERE)):
        assert all(sha(directory/n) == pin for n,pin in names.items())
    assert sha(IDS)==manifest["source_sha"]["ids"] and sha(RAW)==manifest["source_sha"]["raw"]
    with (OUT/"score_once.lock").open("x") as lock:
        lock.write(f"{time.time()}\n")
    with np.load(IDS) as f:
        ids,y,users = f["ids"],f["labels"],f["users"]
    folds = {}
    for h in range(1,7):
        rows = users == h
        with np.load(OUT/f"held{h}.npz") as f:
            np.testing.assert_array_equal(f["ids"],ids[rows])
            labels = y[rows]
            summary = describe(labels,f,slice(None))
            summary["by_affected_view"] = {i:describe(labels[f["affected"]==i],f,f["affected"]==i) for i in range(3)}
            folds[h] = summary
    def values(state,arm,key):
        return np.array([f["results"][state][arm][key] for f in folds.values()], dtype=float)
    rates = ("utility","correct_known","false_unknown","wrong_known","false_idle","macro_known")
    means = {s:{a:{k:float(np.nanmean(values(s,a,k))) for k in rates} for a in ARMS} for s in CONDITIONS}
    def diff(s,a,k):
        return values(s,"targeted",k)-values(s,a,k)
    d = diff("clipped","retain","utility")
    b = diff("clipped","blind","utility")
    clean = diff("clean","retain","utility")
    hit = diff("clipped","retain","correct_known")
    loc = np.mean([f["localized"] for f in folds.values()])
    fp = np.mean([f["clean_flag_rate"] for f in folds.values()])
    write(OUT/"SUMMARY.json", dict(folds=folds, means=means, paired=dict(target_minus_retain=d.tolist(),
          target_minus_blind=b.tolist(), clean_target_minus_retain=clean.tolist(), known_hit_delta=hit.tolist()),
          localization=float(loc), clean_flag_rate=float(fp),
          pass_localization=bool(loc>=.90 and fp<=.01),
          pass_repair=bool(d.mean()>=.02 and sum(d>0)>=4 and hit.mean()>=-.01 and clean.mean()>=-.005),
          pass_targeting=bool(b.mean()>=.01 and sum(b>0)>=4)))


if __name__ == "__main__":
    main()
