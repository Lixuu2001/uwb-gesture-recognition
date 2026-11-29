"""Fit fixed-capacity virtual-outlier detectors on frozen source embeddings."""
import argparse
import math
import resource
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cloud_20261128_registration_route"))
import route as host
from uwb_osr.inspector import _make_mixup_negatives

OUT = Path("/workspace/uwb-virtual-outliers")
SEED = 20261129
ARMS = ("Inspector", "Inspector+JEDAN", "nearest", "mix", "random", "tail")


def fit_logit(real, virtual):
    rows = np.vstack((real, virtual))
    design = np.column_stack((np.ones(len(rows)), rows))
    truth = np.arange(len(rows)) < len(real)
    weights = np.where(truth, .5 / len(real), .5 / len(virtual))
    penalty = np.diag([0.] + [.01] * rows.shape[1])
    beta = np.zeros(design.shape[1])
    for _ in range(20):
        prob = expit(design @ beta)
        gradient = design.T @ (weights * (prob - truth)) + penalty @ beta
        hessian = design.T @ ((weights * prob * (1 - prob))[:, None] * design) + penalty
        beta -= np.linalg.solve(hessian, gradient)
    assert np.isfinite(beta).all() and np.linalg.norm(gradient) < 1e-7
    return beta


def transform(x, factor, centers_white):
    white = solve_triangular(factor, x.T, lower=True).T
    return np.sort(cdist(white, centers_white), axis=1)


def learn(train, labels, cfg):
    train = train.astype(float)
    centers = np.stack([train[labels == k].mean(0) for k in host.BASE])
    residual = train - centers[np.searchsorted(host.BASE, labels)]
    cov = residual.T @ residual / len(train)
    cov.flat[::1 + len(cov)] += .01 * cov.diagonal().mean()
    factor = np.linalg.cholesky(cov)
    white = solve_triangular(factor, centers.T, lower=True).T
    rng = np.random.default_rng(SEED)
    proposals = rng.normal(size=(len(centers), 64, 32, len(factor)))
    radii = np.sum(proposals ** 2, axis=-1)
    selected = radii.argmax(2)
    tails = proposals[np.arange(len(centers))[:, None], np.arange(64), selected]
    def synth(z):
        return (centers[:, None] + z @ factor.T).reshape(-1, len(factor))
    cfg.n_neg_syn = 384
    assert (cfg.ood_mix_low, cfg.ood_mix_high) == (.4, .6)
    torch.manual_seed(SEED)
    mix = _make_mixup_negatives(torch.from_numpy(train), labels, cfg).numpy()
    real = transform(train, factor, white)
    center = real.mean(0)
    scale = np.maximum(real.std(0), 1e-6)
    real = (real - center) / scale
    weights = []
    for virtual in (mix, synth(proposals[:, :, 0]), synth(tails)):
        virtual_features = (transform(virtual, factor, white) - center) / scale
        weights.append(fit_logit(real, virtual_features))
    radius = np.array([radii[:, :, 0].mean(), radii.max(2).mean()])
    assert radius[1] > radius[0]
    return dict(factor=factor, white=white, center=center, scale=scale, beta=np.stack(weights), radii=radius)


def score(z, model):
    dist = transform(z, model["factor"], model["white"])
    standardized = (dist - model["center"]) / model["scale"]
    b = model["beta"]
    return np.column_stack((-dist[:, 0], standardized @ b[:, 1:].T + b[:, 0]))


def run(h, raw, phase):
    start = host.clock()
    name = f"held{h}/production.npz"
    path = host.DET / name
    host.bound(path, name, "cloud_20261128_jedan_transfer")
    with np.load(path) as ref, np.load(host.IDS) as meta:
        tr, ca, te = (ref[k] for k in ("train", "validation", "test"))
        ids, users = meta["ids"], meta["users"]
        assert np.all(ids[1:] > ids[:-1])
        train_rows, val_rows = np.searchsorted(ids, tr), np.searchsorted(ids, ca)
        np.testing.assert_array_equal(ids[train_rows], tr)
        np.testing.assert_array_equal(ids[val_rows], ca)
        assert set(users) == set(range(1, 7)) and len(ids) == 6900
        assert not np.isin(users[train_rows], [h, h % 6 + 1]).any()
        assert np.all(users[val_rows] == h % 6 + 1)
        np.testing.assert_array_equal(te, ids[users == h])
        labels = meta["labels"][train_rows]
        assert set(labels) == set(host.BASE) and len(set(tr)) == len(tr)
        cfg, net = host.model_for(h)
        if phase == "pilot":
            chosen = np.concatenate([np.flatnonzero(labels == k)[:16] for k in host.BASE])
            tr, labels = tr[chosen], labels[chosen]
            query_ids = tr
        else:
            query_ids = np.r_[ca, te]
        tick = host.clock()
        # Disjoint source/query in production; the pilot queries its source examples.
        all_ids = tr if phase == "pilot" else np.r_[tr, query_ids]
        feat, logits, _ = host.extract(net, host.dataset(raw, all_ids), cfg, "cpu")
        matrix = feat.numpy().reshape(len(all_ids), -1)
        assert matrix.shape[1] == 192
        encoded = host.clock()
        model = learn(matrix[:len(tr)], labels, cfg)
        fitted = host.clock()
        scores = score(matrix[-len(query_ids):], model)
        assert np.isfinite(scores).all()
        if phase == "pilot":
            assert max(host.clock() - start) < 60 and len(tr) == 96
            host.write(OUT / "pilot.json", dict(ids=tr.tolist(), radii=model["radii"].tolist(),
                       wall_cpu=(host.clock()-start).tolist()))
            return
        n = len(ca)
        cuts = np.sort(scores[:n], axis=0)[n - math.ceil(.95 * n)]
        assert np.all((scores[:n] >= cuts).mean(0) >= .95)
        pred = host.BASE[logits[-len(te):].argmax(1)]
        np.testing.assert_array_equal(pred, ref["pred"])
        paired_scores = np.column_stack((ref["scores"][:, [0, 3]], scores[n:]))
        paired_cuts = np.r_[ref["cuts"][[0, 3]], cuts]
        result = dict(**model, train=tr, validation=ca, ids=te, pred=pred, validation_scores=scores[:n],
                      cuts=paired_cuts, scores=paired_scores, accepted=paired_scores >= paired_cuts)
        dest = OUT / f"held{h}.npz"
        if phase == "production":
            assert not dest.exists()
            np.savez_compressed(dest, **result)
        else:
            with np.load(dest) as saved:
                assert set(result) == set(saved.files)
                for k, v in result.items():
                    np.testing.assert_array_equal(v, saved[k])
        return dict(encode=(encoded-tick).tolist(), fit=(fitted-encoded).tolist(),
                    score_and_io=(host.clock()-fitted).tolist(), total=(host.clock()-start).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["pilot", "production", "replay"])
    phase = parser.parse_args().phase
    OUT.mkdir(mode=0o700, exist_ok=True)
    assert not (OUT / "freeze.json").exists()
    resource.setrlimit(resource.RLIMIT_CPU, (720, 720))
    pins = host.read(host.PROJECT / "results/cloud_20261128_registration_route/pilot.json")["input_sha"]
    assert host.sha(host.RAW) == pins["raw"] and host.sha(host.IDS) == pins["ids"]
    raw = np.load(host.RAW, mmap_mode="r")
    if phase == "pilot":
        assert not (OUT / "pilot.json").exists()
        run(1, raw, phase)
        return
    assert (OUT / "pilot.json").exists()
    if phase == "replay":
        assert (OUT / "production.json").exists()
    with (OUT / (phase + ".lock")).open("x"):
        times = {}
        for h in range(1, 7):
            times[h] = run(h, raw, phase)
            print(phase, h, times[h]["total"], flush=True)
        host.write(OUT / (phase + ".json"), times)


if __name__ == "__main__":
    main()
