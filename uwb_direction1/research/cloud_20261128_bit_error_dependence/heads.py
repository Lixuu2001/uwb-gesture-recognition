"""Probability heads and source-person error metrics. Outer labels never enter fitting."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path("/workspace/uwb-bit-private")
IDS = Path("/workspace/uwb-motif-private/production/source_ids.npz")
SEED = 20261029
METRICS = ("person", "diagonal", "uniform", "pooled", "shuffled")
ARMS = (*METRICS, "onehot", "native")


def codebook():
    diff = (np.arange(11)[:, None] - np.arange(11)) % 11
    bottom = np.isin(diff, [1, 3, 4, 5, 9])
    code = np.vstack([np.ones(11), bottom])
    assert (code.sum(0) == 6).all()
    d = (code[:, None] != code).sum(2)
    assert np.array_equal(d, 6 * (1-np.eye(12)))
    return code


def blocks_and_weights(y, users):
    rng = np.random.default_rng(SEED)
    blocks = np.empty(len(y), dtype=int)
    weights = np.zeros(len(y))
    for c in np.unique(y):
        present = np.unique(users[y == c])
        for u in present:
            idx = np.flatnonzero((y == c) & (users == u))
            blocks[rng.permutation(idx)] = np.arange(len(idx)) % 4
            weights[idx] = 1 / (len(np.unique(y)) * len(present) * len(idx))
    return blocks, weights


def fit(x, y, users, code):
    _, weights = blocks_and_weights(y, users)
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(0)
    scale = x.std(0).clip(min=1e-6)
    design = np.column_stack(((x-mean)/scale, np.ones(len(x))))
    targets = code[y]
    shape = (design.shape[1], code.shape[1])
    def objective(v):
        w = v.reshape(shape)
        s = design @ w
        losses = np.logaddexp(0, s) - targets*s
        value = weights @ losses.sum(1) + 0.005 * np.sum(w[:-1]**2)
        grad = design.T @ (weights[:,None]*(expit(s)-targets))
        grad[:-1] += 0.01*w[:-1]
        return value, grad.ravel()
    opt = minimize(objective, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B",
                   options={"maxiter":300,"ftol":1e-12,"gtol":1e-7})
    assert opt.success, opt.message
    return mean, scale, opt.x.reshape(shape), opt.nit


def probabilities(model, x):
    mean, scale, w, _ = model
    return expit(((x-mean)/scale) @ w[:-1] + w[-1])


def scatter(r, y, users):
    between, pooled, shifts = [], [], []
    for c in np.unique(y):
        cells = [r[(y==c)&(users==u)] for u in np.unique(users[y==c])]
        means = np.stack([cell.mean(0) for cell in cells])
        center = means.mean(0)
        delta = means-center
        shifts.append(delta)
        between.append(delta.T @ delta / len(cells))
        pooled.append(np.mean([(v-center).T @ (v-center) / len(v) for v in cells],axis=0))
    return np.mean(between,axis=0), np.mean(pooled,axis=0), np.concatenate(shifts)


def precisions(residual, y, users):
    b, pooled, _ = scatter(residual, y, users)
    shuffled = users.copy()
    rng = np.random.default_rng(SEED)
    for c in np.unique(y):
        shuffled[y==c] = rng.permutation(users[y==c])
    sham, _, _ = scatter(residual,y,shuffled)
    identity = np.eye(b.shape[0])
    out = {}
    for name, m in zip(METRICS, [b, np.diag(np.diag(b)), identity, pooled, sham]):
        magnitude = m.diagonal().mean()
        regular = (identity+m/magnitude)/2 if magnitude > 0 else identity
        out[name] = np.linalg.inv(regular)
    return out


def decode(probs, code, precision):
    # Omit the class-independent term in the squared distance.
    return 2 * probs @ precision @ code.T - np.sum((code@precision)*code,axis=1)


def generated_check():
    rng = np.random.default_rng(SEED)
    code = codebook()
    y = np.repeat(np.arange(12),40)
    users = np.tile(np.repeat(np.arange(4),10),12)
    residual = rng.normal(0,0.02,(len(y),11)) + (users[:,None]-1.5)*rng.normal(0,0.1,(1,11))
    metrics = precisions(residual,y,users)
    p = rng.uniform(size=(1024,11))
    decisions = {a:decode(p,code,m).argmax(1) for a,m in metrics.items()}
    for arm,m in metrics.items():
        delta = p[:,None,:]-code
        brute = -np.einsum("nki,ij,nkj->nk",delta,m,delta)
        np.testing.assert_array_equal(brute.argmax(1),decisions[arm])
    diff = {a:int(sum(d!=decisions["person"])) for a,d in decisions.items() if a!="person"}
    assert min(diff.values()) > 0
    return diff


def run(stage):
    dest = ROOT/stage
    with np.load(IDS) as z:
        ids, users, labels = z["ids"], z["users"], z["labels"]
    lookup = {int(i):j for j,i in enumerate(ids)}
    code = codebook()
    for h in ([1] if stage=="pilot" else range(1,7)):
        start = time.monotonic(),time.process_time()
        with np.load(dest/f"features{h}.npz") as z:
            train = z["train"]
            indices = np.array([lookup[int(i)] for i in train])
            x, y, u = z["train_x"], labels[indices], users[indices]
            assert set(u)==set(range(1,7))-{h,h%6+1}
            if stage=="pilot":
                model = fit(x,y,u,code)
                assert np.isfinite(probabilities(model,x)).all()
                (dest/"head1.json").write_text(json.dumps(dict(wall=time.monotonic()-start[0],
                        cpu=time.process_time()-start[1],iterations=model[-1])))
                return
            np.testing.assert_array_equal(train,ids[~np.isin(users,[h,h%6+1])])
            np.testing.assert_array_equal(z["test"],ids[users==h])
            np.testing.assert_array_equal(z["validation"],ids[users==h%6+1])
            blocks,_ = blocks_and_weights(y,u)
            oof = np.empty((len(y),11))
            states = dict(code=code,train=train,validation=z["validation"],test=z["test"],blocks=blocks)
            for k in range(4):
                use = blocks!=k
                model = fit(x[use],y[use],u[use],code)
                oof[~use] = probabilities(model,x[~use])
                for key,arr in zip(("mean","scale","w","iterations"),model):
                    states[f"inner{k}_{key}"] = arr
            residual = oof-code[y]
            metrics = precisions(residual,y,u)
            halves = [scatter(residual[blocks%2==k],y[blocks%2==k],u[blocks%2==k])[2] for k in (0,1)]
            states["split_half_cosine"] = np.vdot(*halves) / np.prod([np.linalg.norm(m) for m in halves])
            states["oof"] = oof
            for name,target in [("bits",code),("onehot",np.eye(12))]:
                model = fit(x,y,u,target)
                for key,arr in zip(("mean","scale","w","iterations"),model):
                    states[name+"_"+key] = arr
            fit_cpu = time.process_time()-start[1]
            infer = time.process_time()
            p = probabilities(tuple(states["bits_"+s] for s in ("mean","scale","w","iterations")), z["test_x"])
            outputs = {"onehot":probabilities(model,z["test_x"]), "native":z["test_logits"]}
            for a,m in metrics.items():
                states["precision_"+a] = m
                outputs[a] = decode(p,code,m)
            assert all(np.isfinite(s).all() for s in outputs.values())
            infer_cpu = time.process_time()-infer
            np.savez_compressed(dest/f"state{h}.npz", **states)
            np.savez_compressed(dest/f"blind{h}.npz",test=z["test"],**outputs)
        (dest/f"head{h}.json").write_text(json.dumps(dict(wall=time.monotonic()-start[0],cpu=time.process_time()-start[1],fit_cpu=fit_cpu,infer_cpu=infer_cpu)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["generated","pilot","production","replay"])
    stage=p.parse_args().stage
    if stage=="generated": print(json.dumps(generated_check()))
    else: run(stage)
