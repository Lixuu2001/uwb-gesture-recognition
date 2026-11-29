"""Simultaneous scoring of archived, independently replayed predictions."""
import hashlib
import importlib.util
import tarfile
import time
from campaign import np, old, HERE, OUT, ARMS, PINS
metric_path = HERE.parent / "cloud_20261129_clipped_view" / "release.py"
spec = importlib.util.spec_from_file_location("clipped_view_metrics", metric_path)
clipped_metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clipped_metrics)


def main():
    manifest, receipt = [old.read(OUT/n) for n in ("FREEZE.json","PRIVATE_READBACK.json")]
    assert receipt["raw_readback_verified"] and receipt["owner_only"] and old.sha(OUT/receipt["name"])==receipt["sha256"]
    assert old.sha(old.IDS)==PINS["source_sha"]["ids"]
    assert old.sha(old.RESULTS/"cloud_20261129_clipped_view/FREEZE.json")==manifest["parent_freeze"]
    with tarfile.open(OUT/receipt["name"]) as archive:
        for n in [*manifest["files"],"FREEZE.json"]:
            assert hashlib.sha256(archive.extractfile(n).read()).hexdigest()==old.sha(OUT/n)
    for directory,files in ((OUT,manifest["files"]),(HERE,manifest["code"])):
        assert all(old.sha(directory/n)==value for n,value in files.items())
    with (OUT/"score_once.lock").open("x") as lock:
        lock.write(f"{time.time()}\n")
    with np.load(old.IDS) as meta:
        ids, users, labels = meta["ids"], meta["users"], meta["labels"]
    folds, arms = {}, ("clean",*ARMS)
    for h in range(1,7):
        with np.load(OUT/f"held{h}.npz") as f:
            test = users==h
            np.testing.assert_array_equal(f["ids"],ids[test])
            y = labels[test]
            decisions = np.column_stack([f["clean"],f["action"]])
            total_errors = f["errors"].sum(axis=0)
            folds[h] = dict(n=len(y),support=np.bincount(y,minlength=12).tolist(),
                            sse=total_errors.tolist(), relative_sse=(total_errors/total_errors[0]).tolist(),
                            outputs={arm:clipped_metrics.metrics(y,decisions[:,j],f["base"]) for j,arm in enumerate(arms)})
    fields = ("utility","correct_known","macro_known","false_unknown","wrong_known","false_idle")
    means = {arm:{k:float(np.mean([f["outputs"][arm][k] for f in folds.values() if f["outputs"][arm][k] is not None]))
                  for k in fields} for arm in arms}
    delta = {a:[f["outputs"]["aligned"]["utility"]-f["outputs"][a]["utility"] for f in folds.values()]
             for a in ("retain","scalar","shifted")}
    def passes(a,threshold):
        return bool(np.mean(delta[a])>=threshold and np.sum(np.array(delta[a])>0)>=4)
    pooled = np.sum([f["sse"] for f in folds.values()],axis=0)
    old.write(OUT/"SUMMARY.json",dict(folds=folds,means=means,paired_utility=delta,
              relative_sse_pooled=(pooled/pooled[0]).tolist(),
              practical=passes("retain",.01) and means["aligned"]["correct_known"]>=means["retain"]["correct_known"]-.01,
              mechanism=passes("scalar",.005) and passes("shifted",.005)))


if __name__=="__main__":
    main()
