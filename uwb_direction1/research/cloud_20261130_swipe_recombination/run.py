"""Train and replay the preregistered eight-swipe classifiers."""
from pathlib import Path
import json
import resource
import sys
import numpy as np
from scipy.linalg import solve

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "cloud_20261130_ordered_subspace"))
from geometry import RAW, RAW_SHA, IDS, IDS_SHA, sha, save, clock

OUT = Path("/workspace/uwb-swipe-recombination")
CACHE = Path("/workspace/uwb-bit-private/production")
CODES = np.array([[0,2],[1,2],[2,0],[2,1],[0,0],[0,1],[1,0],[1,1]])
ARMS = ("placement", "reversed", "permuted", "attribute", "supervised", "native")


def describe(raw, ids, replay):
    result = np.empty((len(ids), 3, 54))
    for lo in range(0, len(ids), 16):
        sl = slice(lo, lo+16)
        x = raw[ids[sl]].astype(float).reshape(-1, 3, 6, 15, 9, 21)
        if replay:
            power = np.stack([np.var(x[:,:,t], axis=2).sum(-1)*15 for t in range(6)], axis=2)
        else:
            centered = x - x.mean(3, keepdims=True)
            power = np.square(centered).sum((3,5))
        vec = power.reshape(-1, 3, 54)
        norm = vec.sum(-1, keepdims=True)
        assert np.all(norm > 0)
        result[sl] = np.sqrt(vec / norm)
    return result


def pairing(ids, users, labels):
    pairs, targets = [], []
    for u in np.unique(users):
        for h in range(2):
            for v in range(2):
                def indices(k):
                    ix = np.flatnonzero((users==u) & (labels==k))
                    return ix[np.argsort(ids[ix])]
                matches = list(zip(indices(h), indices(v+2)))
                pairs.extend(matches)
                targets.extend([4+2*h+v] * len(matches))
    return np.array(pairs), np.array(targets)


def fit(x, target, users, classes):
    x = x.reshape(len(x), -1)
    _, inverse, counts = np.unique(np.column_stack((users, classes)), axis=0, return_inverse=True, return_counts=True)
    w = 1.0 / (len(counts) * counts[inverse])
    mu = w @ x
    scale = np.sqrt(w @ np.square(x - mu))
    scale[scale < 1e-12] = 1
    z = (x-mu)/scale
    bias = w @ target
    coef = solve(z.T @ (w[:,None]*z) + .1*np.eye(x.shape[1]), z.T @ (w[:,None]*(target-bias)), assume_a="pos")
    return dict(mu=mu, scale=scale, bias=bias, coef=coef)


def fold(h, ids, users, labels, x, pin, replay):
    start = clock()
    source = ~np.isin(users, [h,h%6+1])
    card = source & (labels < 4)
    sup = source & (labels < 8)
    held = users == h
    cx, cy, cu, ci = x[card], labels[card], users[card], ids[card]
    pairs, sy = pairing(ci, cu, cy)
    left, top = pairs.T
    assert np.all(cu[left] == cu[top]) and np.all(cy[left] < 2) and np.all(cy[top] >= 2)
    state = dict(train_card=ci, train_reference=ids[sup], validation=ids[users==h%6+1], test=ids[held],
                 donors=ci[pairs], synthetic_classes=sy)
    q = x[held].reshape(held.sum(), -1)
    costs = {}
    for arm in ARMS[:-1]:
        begin = clock()
        if arm == "attribute":
            X, U, Y = cx, cu, cy
            T = np.column_stack([np.eye(3)[CODES[cy, axis]] for axis in range(2)])
        elif arm == "supervised":
            X, U, Y = x[sup], users[sup], labels[sup]
            T = np.eye(8)[Y]
        else:
            a,b = (top,left) if arm == "reversed" else (left,top)
            mixed = cx[a].copy()
            mixed[:,1] = cx[b,1]
            X = np.concatenate((cx, mixed))
            U = np.r_[cu, cu[left]]
            Y = np.r_[cy, sy^1 if arm=="permuted" else sy]
            T = np.eye(8)[Y]
        model = fit(X,T,U,Y)
        midpoint = clock()
        preds = ((q-model["mu"])/model["scale"]) @ model["coef"] + model["bias"]
        if arm == "attribute":
            preds = preds[:,CODES[:,0]] + preds[:,3+CODES[:,1]]
        state[arm] = preds
        state.update({arm+"_"+key: val for key,val in model.items()})
        costs[arm] = dict(fit=(midpoint-begin).tolist(), infer=(clock()-midpoint).tolist())
    cache = CACHE/f"features{h}.npz"
    assert sha(cache) == pin
    with np.load(cache) as f:
        np.testing.assert_equal(f["test"], ids[held])
        np.testing.assert_equal(f["train"], ids[source])
        np.testing.assert_equal(f["validation"], ids[users==h%6+1])
        state["native"] = f["test_logits"][:,:8]
    path = OUT/f"held{h}.npz"
    assert all(np.isfinite(a).all() for a in state.values())
    if replay:
        with np.load(path) as f:
            assert set(f.files) == set(state)
            for k, val in state.items():
                np.testing.assert_allclose(val, f[k], atol=1e-9, rtol=1e-9)
                if k in ARMS:
                    np.testing.assert_equal(val.argmax(1), f[k].argmax(1))
                    np.testing.assert_equal(val[:,4:].argmax(1), f[k][:,4:].argmax(1))
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **state)
    return dict(n_card=len(ci), n_synthetic=len(sy), n_reference=int(sup.sum()), cache_sha=pin, heads=costs, wall_cpu=(clock()-start).tolist())


def run(mode):
    assert mode in ("pilot","production","replay")
    resource.setrlimit(resource.RLIMIT_CPU, (180,180))
    start = clock()
    OUT.mkdir(mode=0o700, exist_ok=True)
    assert sha(RAW)==RAW_SHA and sha(IDS)==IDS_SHA
    raw = np.load(RAW,mmap_mode="r")
    with np.load(IDS) as f:
        ids, users, labels = (f[k] for k in ("ids","users","labels"))
    assert len(set(ids))==6900 and set(users)==set(range(1,7))
    if mode=="pilot":
        sample=np.concatenate([np.sort(ids[(users==u)&(labels==k)])[:5] for u in range(3,7) for k in range(4)])
        x=describe(raw,sample,False)
        err=float(np.max(abs(x-describe(raw,sample,True))))
        assert err < 1e-12
        result=dict(n=len(sample),max_abs_error=err)
    else:
        assert (OUT/"pilot.json").exists() and not (OUT/"freeze.json").exists()
        (OUT/(mode+".lock")).touch(exist_ok=False)
        x=describe(raw,ids,mode=="replay")
        extracted=clock()
        pins=json.loads((PROJECT/"results/cloud_20261128_bit_error_dependence/BLIND_AUDIT.json").read_text())
        result=dict(extract_checks=(extracted-start).tolist(),folds={})
        for h in range(1,7):
            result["folds"][h]=fold(h,ids,users,labels,x,pins[h-1]["hashes"]["features"],mode=="replay")
    result["wall_cpu"]=(clock()-start).tolist()
    assert max(result["wall_cpu"]) < 180
    save(OUT/(mode+".json"),result)


if __name__=="__main__":
    run(sys.argv[1])
