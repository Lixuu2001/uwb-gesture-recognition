"""Check held distance scores against direct quadratic forms on fixed, label-blind IDs."""
import time

from experiment_vos import OUT, host, np, score


def main():
    assert (OUT / "production.json").exists() and not (OUT / "freeze.json").exists()
    start = host.clock()
    runs = []
    raw = np.load(host.RAW, mmap_mode="r")
    for h in range(1, 7):
        cfg, net = host.model_for(h)
        with np.load(OUT / f"held{h}.npz") as f:
            pos = np.arange(12) * len(f["ids"]) // 12
            ids = f["ids"][pos]
            feat = host.extract(net, host.dataset(raw, ids), cfg, "cpu")[0].numpy().reshape(len(ids), -1)
            factor = f["factor"]
            centers = f["white"] @ factor.T
            precision = np.linalg.inv(factor @ factor.T)
            distances = []
            for row in feat:
                delta = row - centers
                distances.append(sorted(np.sqrt(np.diag(delta @ precision @ delta.T))))
            distance = np.array(distances)
            q = (distance - f["center"]) / f["scale"]
            ref = np.column_stack((-distance[:, 0], np.column_stack([b[0] + q @ b[1:] for b in f["beta"]])))
            np.testing.assert_allclose(ref, f["scores"][pos, 2:], rtol=3e-5, atol=1e-4)
            np.testing.assert_equal(ref >= f["cuts"][2:], f["accepted"][pos, 2:])
            model = {k: f[k] for k in ("factor", "white", "center", "scale", "beta")}
            begin = time.process_time()
            for _ in range(100):
                score(feat, model)
            cpu_us = (time.process_time()-begin) * 1e6 / (100*len(feat))
            runs.append(dict(held=h, ids=ids.tolist(), four_scores_cpu_us_per_clip_batch12=cpu_us,
                             max_abs_error=float(np.max(np.abs(ref-f["scores"][pos, 2:])))))
    host.write(OUT / "audit.json", dict(runs=runs, decision_checks=6*12*4, wall_cpu=(host.clock()-start).tolist()))


if __name__ == "__main__":
    main()
