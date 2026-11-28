"""Greedy representative queues for a fixed 12-command audit."""
from scipy.spatial.distance import pdist,squareform
from review import ARCHIVE,HERE,ROOT,IDS,previous,clock,read,sha,write
import numpy as np
import tarfile
from pathlib import Path

FINAL=ROOT/'uwb_command_review_both_endpoints_v1.tgz'
FEATURES=Path('/workspace/uwb-centered-inverse/production/features.npz')
COVER=('random','risk','round_robin','probability','echo')


def select(feature,pred):
    dis=squareform(pdist(feature,'sqeuclidean'))
    same=pred[:,None]==pred
    nonzero=dis[same&(dis>0)]
    width=float(np.median(nonzero)) if len(nonzero) else 1.
    sim=np.exp(-dis/width)*same
    best=np.zeros(len(same))
    used=[]
    for _ in range(12):
        gain=np.maximum(sim-best[:,None],0).sum(axis=0)
        gain[used]=-np.inf
        i=int(gain.argmax())
        best=np.maximum(best,sim[:,i])
        used.append(i)
    return used


def subset(f,x):
    risk=f['order'][5]; pool=risk[:(len(risk)+1)//2]
    pred=f['pred'][pool]
    groups=[list(pool[pred==k]) for k in dict.fromkeys(pred.tolist())]
    robin=[]
    while len(robin)<12:
        for group in groups:
            if group:robin.append(group.pop(0))
    z=f['logits'][pool]
    p=np.exp(z-z.max(1,keepdims=True))
    p/=p.sum(1,keepdims=True)
    echo=x[pool].astype('d')
    echo/=np.maximum(echo.std(0),1e-8)
    choices=np.array([f['order'][0,:12],risk[:12],robin[:12],pool[select(p,pred)],pool[select(echo,pred)]])
    assert all(len(set(a))==12 for a in choices)
    return choices


def build():
    start=clock()
    (ROOT/'coverage.lock').touch(exist_ok=False)
    freeze=read(ROOT/'freeze.json')
    pin=read(previous.PROJECT/'results/cloud_20261128_centered_inverse/PRIVATE_READBACK.json')['members']['production/features.npz']
    assert sha(FEATURES)==pin and sha(IDS)==freeze['inputs']['ids']
    with np.load(IDS) as meta,np.load(FEATURES) as f:
        np.testing.assert_array_equal(meta['ids'],f['ids'])
        index=dict(zip(f['ids'],range(len(f['ids']))))
        feat=f['center'].reshape(len(index),126)
    values={}
    for c in range(2,6):
        for h in range(1,7):
            name=f'case{c}_held{h}'
            path=ROOT/(name+'.npz')
            assert sha(path)==freeze['files'][path.name]
            with np.load(path) as f:
                row=[index[i] for i in f['ids']]
                values[name]=subset(f,feat[row])
    np.savez_compressed(ROOT/'coverage.npz',**values)
    write(ROOT/'coverage_freeze.json',dict(primary_archive=sha(ARCHIVE),choices=sha(ROOT/'coverage.npz'),
        feature=pin,protocol=sha(HERE/'COVERAGE.md'),code=sha(Path(__file__)),wall_cpu=(clock()-start).tolist()))
    with tarfile.open(FINAL,'x:gz') as tar:
        for path in [ARCHIVE,ROOT/'coverage.npz',ROOT/'coverage_freeze.json']:
            tar.add(path,arcname=path.name)


if __name__=='__main__':build()
