import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler

ARMS = ('amplitude', 'difference', 'mass', 'cumulative', 'supervised')
IDS_HASH = 'd932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50'
RAW_HASH = '3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4194304), b''):
            h.update(chunk)
    return h.hexdigest()


def profiles(raw):
    tiles = raw.reshape(-1, 3, 10, 9, 9, 21)
    first, last = tiles[:, :, :, :4], tiles[:, :, :, 4:]
    return tuple(fn(part).mean(axis=3) for fn in (np.abs, np.square) for part in (first, last))


def tokens(profs):
    a, b, e, f = profs
    tile = np.concatenate([a,b], axis=-1)
    pad = np.pad(tile, ((0,0),(0,0),(1,1),(1,1),(0,0)))
    x = np.concatenate([pad[:,:,0:-2,1:-1], pad[:,:,2:,1:-1],
                        pad[:,:,1:-1,0:-2], pad[:,:,1:-1,2:]], axis=-1)
    scale = np.sqrt(np.mean(x*x, axis=-1, keepdims=True)).clip(min=1e-8)
    def mass(p):
        den = p.sum(axis=-1, keepdims=True)
        return np.divide(p, den, out=np.full_like(p, 1/21), where=den > 0)
    delta = mass(f) - mass(e)
    targets = (b/scale, (b-a)/scale, delta, np.cumsum(delta,axis=-1))
    return x/scale, targets


def fit_encoder(profs, train, labels):
    # Centering and reduced-rank ridge from batch sufficient statistics.
    rng = np.random.default_rng(20261029)
    sx = np.zeros(168)
    sy = np.zeros((5,21))
    xx = np.zeros((168,168))
    xy = np.zeros((168,105))
    masks = []
    n = 0
    for start in range(0,len(train),24):
        idx = train[start:start+24]
        x,t = tokens([p[idx] for p in profs])
        centers = np.stack([rng.choice(270,27,replace=False) for i in idx])
        masks.append(centers)
        pos = np.arange(len(idx))[:,None]
        x = x.reshape(len(idx),270,168)[pos,centers].reshape(-1,168).astype('d')
        y = [z.reshape(len(idx),270,21)[pos,centers].reshape(-1,21) for z in t]
        y.append(np.repeat(np.eye(21)[labels[start:start+len(idx)]],27,axis=0))
        y = np.concatenate(y,axis=1).astype('d')
        n += len(x)
        sx += x.sum(0)
        sy += y.sum(0).reshape(5,21)
        xx += x.T@x
        xy += x.T@y
    mx,my = sx/n,sy/n
    gram = xx/n - np.outer(mx,mx)
    cov = xy/n - np.outer(mx,my.ravel())
    chol = np.linalg.cholesky(gram + .001*np.eye(168))
    white = solve_triangular(chol,cov,lower=True)
    weights, decoders = [], []
    for block in np.split(white,5,axis=1):
        u,s,vt = np.linalg.svd(block,full_matrices=False)
        weights.append(solve_triangular(chol.T,u[:,:8],lower=False))
        decoders.append(s[:8,None]*vt[:8])
    return dict(center=mx,weights=np.stack(weights),targets_mean=my,
                decoders=np.stack(decoders),masks=np.concatenate(masks))


def features(profs, idx, encoder):
    out = []
    w = np.concatenate(encoder['weights'],axis=1).astype('f')
    bias = (encoder['center']@w).astype('f')
    for start in range(0,len(idx),24):
        selected = idx[start:start+24]
        x,_ = tokens([p[selected] for p in profs])
        z = (x@w-bias).reshape(len(selected),3,5,2,3,3,5,8)
        both = np.concatenate([np.maximum(z,0),np.maximum(-z,0)],axis=-1)
        out.append(both.mean(axis=(3,5)).transpose(0,4,1,2,3,5).reshape(len(selected),5,-1))
    return np.concatenate(out)


def clock():
    return np.array([time.monotonic(),time.process_time()])


def run(data, ids_path, out, pilot):
    out.mkdir(mode=0o700,exist_ok=False)
    assert sha(ids_path)==IDS_HASH
    with np.load(ids_path) as z:
        ids,u,y = z['ids'],z['users'],z['labels']
    assert sha(data)==RAW_HASH
    raw = np.load(data,mmap_mode='r')
    assert raw.shape==(9593,3,90,189) and raw.dtype==np.float32
    if pilot:
        ix = np.flatnonzero((u!=1)&(u!=2))
        rng = np.random.default_rng(20261029)
        ix = np.concatenate([rng.choice(ix[y[ix]==c],5+(c<4),replace=False) for c in range(12)])
        ids,u,y = ids[ix],u[ix],y[ix]
    timer = clock()
    pieces = [profiles(raw[ids[i:i+32]]) for i in range(0,len(ids),32)]
    ps = tuple(np.concatenate(col) for col in zip(*pieces))
    del pieces
    costs = {'profiles': (clock()-timer).tolist()}
    for h in ([1] if pilot else range(1,7)):
        tr = np.flatnonzero(~np.isin(u,[h,h%6+1]))
        val = np.flatnonzero(u==h%6+1)
        te = tr if pilot else np.flatnonzero(u==h)
        t = clock()
        state = fit_encoder(ps,tr,y[tr])
        ft = features(ps,tr,state)
        costs[f'{h}/encoder_and_train_features_all'] = (clock()-t).tolist()
        t = clock()
        fe = features(ps,te,state)
        costs[f'{h}/inference_features_all'] = (clock()-t).tolist()
        state.update(train=ids[tr],validation=ids[val],test=ids[te])
        for i,arm in enumerate(ARMS):
            t = clock()
            scaler = StandardScaler().fit(ft[:,i])
            clf = RidgeClassifier(alpha=1,solver='cholesky').fit(scaler.transform(ft[:,i]),y[tr])
            costs[f'{h}/{arm}_fit'] = (clock()-t).tolist()
            t = clock()
            state[arm] = clf.decision_function(scaler.transform(fe[:,i]))
            state[arm+'_coef'] = clf.coef_
            state[arm+'_intercept'] = clf.intercept_
            state[arm+'_mean'] = scaler.mean_
            state[arm+'_scale'] = scaler.scale_
            np.testing.assert_array_equal(clf.classes_,np.arange(12))
            costs[f'{h}/{arm}_infer'] = (clock()-t).tolist()
        np.savez_compressed(out/f'h{h}.npz',**state)
    costs['analysis_total'] = (clock()-timer).tolist()
    (out/'costs.json').write_text(json.dumps(costs,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('data','ids','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    run(a.data,a.ids,a.out,a.pilot)
