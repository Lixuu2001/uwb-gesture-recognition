"""Freeze verified runs, then release the six-person comparison once."""
import hashlib
import math
import sys
import tarfile

from experiment_vos import ARMS, HERE, OUT, host, np

ARCHIVE = OUT / "case1_virtual_outliers_v1.tgz"
FREEZE = OUT / "freeze.json"
RATES = ("oscr", "unknown_far", "correct_known", "known_coverage", "macro_correct_known")


def freeze():
    names = ["pilot.json", "production.json", "replay.json", "audit.json"] + [f"held{h}.npz" for h in range(1, 7)]
    assert not FREEZE.exists() and not ARCHIVE.exists()
    for stage in ("production", "replay"):
        times = host.read(OUT / (stage + ".json"))
        assert set(times) == set(map(str, range(1, 7))) and sum(t["total"][1] for t in times.values()) < 720
    assert host.read(OUT / "audit.json")["decision_checks"] == 288
    sources = {}
    for h in range(1, 7):
        path = host.DET / f"held{h}/production.npz"
        host.bound(path, f"held{h}/production.npz", "cloud_20261128_jedan_transfer")
        sources[h] = dict(host_checkpoint=host.sha(host.HOST / f"host{h}.pt"), reference=host.sha(path))
        with np.load(OUT / f"held{h}.npz") as f, np.load(path) as ref:
            np.testing.assert_equal(f["scores"][:, :2], ref["scores"][:, [0, 3]])
            np.testing.assert_equal(f["cuts"][:2], ref["cuts"][[0, 3]])
            np.testing.assert_equal(f["accepted"], f["scores"] >= f["cuts"])
            n = len(f["validation"])
            index = n - math.ceil(.95 * n)
            for i, col in enumerate(f["validation_scores"].T):
                assert sorted(col)[index] == f["cuts"][i + 2]
            assert np.all(np.isfinite(f["scores"])) and f["accepted"].shape == (len(f["ids"]), len(ARMS))
    host.write(FREEZE, dict(files={n: host.sha(OUT / n) for n in names}, inputs=sources,
               code={n: host.sha(HERE / n) for n in ("PROTOCOL.md", "experiment_vos.py", "release_vos.py", "audit_distance.py")},
               ids_sha=host.sha(host.IDS), raw_sha=host.sha(host.RAW)))
    with tarfile.open(ARCHIVE, "x:gz") as archive:
        for n in names + [FREEZE.name]:
            archive.add(OUT / n, arcname=n)


def metrics(y, pred, scores, accepted):
    known = np.isin(y, host.BASE)
    correct = pred == y
    unknown = np.sort(scores[~known])
    ranks = (np.searchsorted(unknown, scores[known], "left") +
             np.searchsorted(unknown, scores[known], "right")) / (2 * len(unknown))
    ok = accepted & correct
    return dict(oscr=float(np.mean(ranks * correct[known])), unknown_far=float(accepted[~known].mean()),
                correct_known=float(ok[known].mean()), known_coverage=float(accepted[known].mean()),
                macro_correct_known=float(np.mean([ok[y == k].mean() for k in host.BASE if np.any(y == k)])),
                correct_by_class=np.bincount(y[ok], minlength=12).tolist())


def release():
    receipt = host.read(OUT / "PRIVATE_READBACK.json")
    manifest = host.read(FREEZE)
    assert receipt["owner_only"] and receipt["raw_readback_verified"] and receipt["sha256"] == host.sha(ARCHIVE)
    assert manifest["ids_sha"] == host.sha(host.IDS)
    assert all(host.sha(HERE / n) == v for n, v in manifest["code"].items())
    with tarfile.open(ARCHIVE) as archive:
        expected = dict(manifest["files"], **{FREEZE.name: host.sha(FREEZE)})
        assert set(archive.getnames()) == set(expected)
        for n, v in expected.items():
            assert hashlib.sha256(archive.extractfile(n).read()).hexdigest() == v == host.sha(OUT / n)
    (OUT / "score_once.lock").touch(exist_ok=False)
    rows = []
    with np.load(host.IDS) as meta:
        for h in range(1, 7):
            take = meta["users"] == h
            y = meta["labels"][take]
            known = np.isin(y, host.BASE)
            with np.load(OUT / f"held{h}.npz") as f:
                np.testing.assert_equal(meta["ids"][take], f["ids"])
                arms = {a: metrics(y, f["pred"], f["scores"][:, i], f["accepted"][:, i])
                        for i, a in enumerate(ARMS)}
                rows.append(dict(held=h, train=len(f["train"]), validation=len(f["validation"]),
                                 known=int(known.sum()), unknown=int((~known).sum()),
                                 class_support=np.bincount(y, minlength=12).tolist(), arms=arms,
                                 sampled_squared_radii=f["radii"].tolist()))
    means = {a: {k: float(np.mean([r["arms"][a][k] for r in rows])) for k in RATES} for a in ARMS}
    paired = {a: {k: [100 * (r["arms"]["tail"][k] - r["arms"][a][k]) for r in rows]
                  for k in RATES} for a in ARMS[:-1]}
    practical = paired["Inspector"]
    specificity = {}
    for a in ("random", "mix", "nearest"):
        d = np.array(paired[a]["oscr"])
        specificity[a] = bool(d.mean() >= 1 - 1e-10 and (d > 1e-10).sum() >= 4)
    host.write(OUT / "SUMMARY.json", dict(rows=rows, means=means, paired_tail_minus_other_pp=paired,
               practical=bool(np.mean(practical["unknown_far"]) <= -2 + 1e-10 and
                              sum(v < -1e-10 for v in practical["unknown_far"]) >= 4 and
                              np.mean(practical["correct_known"]) >= -1 - 1e-10),
               specificity=specificity, tail_specific=all(specificity.values())))


if __name__ == "__main__":
    {"freeze": freeze, "release": release}[sys.argv[1]]()
