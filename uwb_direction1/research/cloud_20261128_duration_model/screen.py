"""Fit shared ordered emissions and evaluate interior durations on excluded source people."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import softmax

RAW = Path("/workspace/uwb-range-private/X_clutterremoved.npy")
ROLES = Path("/workspace/uwb-motif-private/production/source_ids.npz")
OUT = Path("/workspace/uwb-duration-private")
PEOPLE = (3, 4, 5, 6)
CUTS = np.array([(i, j) for i in range(1, 14) for j in range(i+1, 15)])
I, J = CUTS.T
SEED = 20261029


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sample(n):
    assert sha(RAW) == "3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    assert sha(ROLES) == "d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50"
    with np.load(ROLES) as z:
        use = np.isin(z["users"], PEOPLE)
        ids, u, y = (z[name][use] for name in ("ids", "users", "labels"))
    rng = np.random.default_rng(SEED)
    classes = sorted(set.intersection(*(set(y[u == v]) for v in PEOPLE)))
    selected = np.concatenate([rng.choice(np.flatnonzero((u == v) & (y == g)), n, replace=False)
                               for v in PEOPLE for g in classes])
    halves = np.tile(np.repeat([0, 1], n//2), len(classes)*len(PEOPLE))
    raw = np.load(RAW, mmap_mode="r")
    features = []
    for chunk in np.array_split(ids[selected], (len(selected)+31)//32):
        power = np.square(raw[chunk], dtype=np.float64)
        scale = power.mean((2,3), keepdims=True)
        power = np.divide(power, scale, out=np.zeros_like(power), where=scale>0)
        bands = power.reshape(-1,3,15,6,7,27).mean((3,5))
        features.extend(np.log1p(bands.transpose(0,2,1,3).reshape(-1,15,21)))
    return ids[selected], u[selected], y[selected], halves, np.stack(features)


def decode(x, centers):
    costs = ((x[:,:,None,:]-centers)**2).sum(-1)
    prefix = np.pad(costs.cumsum(1), ((0,0),(1,0),(0,0)))
    total = prefix[:,I,0] + prefix[:,J,1] - prefix[:,I,1] + prefix[:,[15],2] - prefix[:,J,2]
    return CUTS[np.argmin(total, 1)]


def fit(x):
    mean, scale = x.mean((0,1)), np.maximum(x.std((0,1)),1e-8)
    z = (x-mean)/scale
    centers = z.reshape(len(z),3,5,21).mean((0,2))
    for _ in range(8):
        a,b = decode(z,centers).T
        t = np.arange(15)
        stage = (t >= a[:,None]).astype(int) + (t >= b[:,None])
        centers = np.stack([z[stage == s].mean(0) for s in range(3)])
    return mean,scale,centers


def tilt(base, support, mean):
    def law(theta):
        return softmax(np.log(base)+theta*support)
    theta = brentq(lambda t:law(t)@support-mean, -60, 60)
    prob = law(theta)
    np.testing.assert_allclose(prob@support, mean, atol=1e-9)
    return prob


def gains(train, y, test, truth, minimum):
    support = np.arange(1,16-2*minimum)
    def interior(bounds):
        use = (bounds[:,0]>=minimum) & (15-bounds[:,1]>=minimum)
        return use, (bounds[:,1]-bounds[:,0])[use]
    tr,d = interior(train)
    te,q = interior(test)
    def histogram(values):
        return np.bincount(values,minlength=support[-1]+1)[1:]+1.
    pooled = histogram(d)
    delta = []
    missing = []
    for c in np.unique(truth):
        sample = d[y[tr]==c]
        obs = q[truth[te]==c]
        if not len(sample) or not len(obs):
            missing.append(int(c))
            continue
        h = histogram(sample)
        h /= h.sum()
        mu = h @ support
        for_null = (16-2*minimum-support, pooled)
        delta.append([np.mean(np.log(h[obs-1])-np.log(tilt(base,support,mu)[obs-1])) for base in for_null])
    return dict(coverage=float(te.mean()), duration_blocks=float(q.mean()) if len(q) else None,
                missing=missing, gain=(np.mean(delta,axis=0).tolist() if delta else [None,None]))


def main(stage):
    dest = OUT/stage
    dest.mkdir(parents=True,exist_ok=False)
    ids,u,y,half,x = sample(4 if stage=="pilot" else 20)
    states = dict(ids=ids,people=u,labels=y,halves=half)
    people=[]
    for person in PEOPLE:
        reserve = u == person
        bounds, comparisons = [], []
        for split in (0,1):
            use = ~reserve & (half==split)
            mean,scale,centers = fit(x[use])
            key = f"u{person}_half{split}"
            train = decode((x[use]-mean)/scale,centers)
            test = decode((x[reserve]-mean)/scale,centers)
            states.update({key+"_"+name:value for name,value in dict(mean=mean,scale=scale,centers=centers,
                          train_ids=ids[use],query_ids=ids[reserve],train_cuts=train,query_cuts=test).items()})
            bounds.append(test)
            comparisons.append({k:gains(train,y[use],test,y[reserve],k) for k in (1,2)})
        perm = np.arange(reserve.sum())
        for g in np.unique(y[reserve]):
            ix = np.flatnonzero(y[reserve]==g)
            perm[ix] = np.roll(ix,-1)
        people.append(dict(person=person,match_error=float(np.abs(bounds[0]-bounds[1]).mean()),
                           sham_error=float(np.abs(bounds[0]-bounds[1][perm]).mean()),halves=comparisons))
    true,sham = [float(np.mean([r[k] for r in people])) for k in ("match_error","sham_error")]
    coverage = min(q[2]["coverage"] for r in people for q in r["halves"])
    complete = all(not q[k]["missing"] for r in people for q in r["halves"] for k in (1,2))
    effect, wins = [], []
    for k in (1,2):
        rows = [q[k] for r in people for q in r["halves"]]
        if any(row["missing"] for row in rows):
            effect.append(None)
            wins.append(None)
            continue
        people_gain = np.array([row["gain"] for row in rows]).reshape(4,2,2).mean(1)
        effect.append(people_gain.mean(0).tolist())
        wins.append((people_gain>0).sum(0).tolist())
    passing = (complete and true<=1 and sham-true>=0.5 and coverage>=0.70
               and np.all(np.array(effect)>=.02) and np.all(np.array(wins)>=3))
    result = dict(records=len(ids),people=people,boundary_mae=true,mismatched_mae=sham,minimum_trim_coverage=coverage,
                  all_cells_present=complete,gain_by_k=effect,positive_people_by_k=wins,passed=bool(passing))
    np.savez_compressed(dest/"materials.npz",**states)
    (dest/"RESULT.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("pilot","production","replay"))
    main(parser.parse_args().stage)
