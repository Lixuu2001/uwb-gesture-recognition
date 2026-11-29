"""Rebuild the experiment on a fixed unlabeled subset with scalar condition construction."""
import hashlib
import resource
import time

from worker import (np, Path, HERE, Host, IDS, RAW, OUT, RESULTS, jedan, sha, read, write,
                    previous)


def main():
    import subprocess
    resource.setrlimit(resource.RLIMIT_CPU, (300, 300))
    assert (OUT / "production.json").is_file() and not (OUT / "FREEZE.json").exists()
    started = time.monotonic(), time.process_time()
    jedan.init()
    raw = np.load(RAW, mmap_mode="r")
    with np.load(IDS) as meta:
        ids, users = meta["ids"], meta["users"]
    report = {}
    for h in range(1, 7):
        host = Host(h)
        with np.load(OUT / f"held{h}.npz") as f:
            query = f["ids"]
            np.testing.assert_array_equal(query, ids[users == h])
            def rank(key, i):
                return hashlib.sha256(f"clipping-{key}-v1/{i}".encode()).hexdigest()
            src = [i for u in range(1, 7) if u not in (h, h % 6 + 1)
                   for i in sorted(ids[users == u], key=lambda i: rank("source", i))[:32]]
            np.testing.assert_array_equal(src, f["source_ids"])
            rails = np.median([[np.percentile(abs(view), 95) for view in raw[i]] for i in src], axis=0)
            np.testing.assert_allclose(rails, f["rails"], rtol=1e-6)
            order = sorted(query, key=lambda i: rank("view", i))
            assignment = {int(i): j % 3 for j, i in enumerate(order)}
            subset = np.arange(len(query))[::max(1, len(query)//8)][:8]
            signals = []
            for j in subset:
                i = int(query[j])
                target, blind = assignment[i], int(rank("control", i), 16) % 3
                assert (target, blind) == (f["affected"][j], f["blind"][j])
                clean = raw[i]
                broken = clean.copy()
                broken[target] = np.minimum(np.maximum(clean[target], -f["rails"][target]), f["rails"][target])
                assert np.count_nonzero(clean != broken) == f["changed"][j]
                for s, state in enumerate((clean, broken)):
                    occ = [np.count_nonzero(abs(v) == abs(v).max()) / v.size if np.any(v) else 0 for v in state]
                    det = int(np.argmax(occ)) if max(occ) >= .005 else -1
                    np.testing.assert_array_equal(f["occupancy"][j, s], occ)
                    assert det == f["flags"][j, s]
                    for arm in (None, det, blind):
                        x = state.copy()
                        if arm is not None and det >= 0:
                            x[arm] = 0
                        signals.append(x)
            outputs = [host.checkpoint(np.stack(signals[j:j+16])) for j in range(0, len(signals), 16)]
            z = np.concatenate([a for a,b in outputs]).reshape(len(subset), 2, 3, 6)
            m = np.concatenate([b for a,b in outputs]).reshape(len(subset), 2, 3)
            pred = host.base[z.argmax(-1)]
            action = np.where((m < 0) | (pred == 11), -1, pred)
            np.testing.assert_array_equal(action, f["action"][subset])
            np.testing.assert_allclose(z, f["logits"][subset], rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(m, f["margin"][subset], rtol=1e-4, atol=1e-4)
            report[str(h)] = dict(ids=query[subset].tolist(), decisions=int(action.size),
                                  max_logit_error=float(abs(z-f["logits"][subset]).max()),
                                  max_margin_error=float(abs(m-f["margin"][subset]).max()))
    write(OUT/"replay.json", dict(folds=report, wall_s=time.monotonic()-started[0],
                                   cpu_s=time.process_time()-started[1]))
    names = ["pilot.json", "pilot.npz", "production.json", "replay.json"] + [f"held{h}.npz" for h in range(1,7)]
    code = ["worker.py", "replay.py", "release.py", "PROTOCOL.md"]
    pins = read(RESULTS / "cloud_20261129_open_prevalence/FREEZE.json")["pins"]
    write(OUT/"FREEZE.json", dict(files={n:sha(OUT/n) for n in names}, code={n:sha(HERE/n) for n in code},
          source_sha={k:pins[k] for k in ("raw","ids")}, host_audits={name:sha(RESULTS/name/"AUDIT.json")
          for name in ("cloud_20261128_early_open","cloud_20261128_inspector_transport","cloud_20261128_registration_transport")},
          implementation=subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip()))


if __name__ == "__main__":
    main()
