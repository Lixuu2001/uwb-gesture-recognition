"""Source-only, single-radar erasure test for the existing Inspector/JEDAN model."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_early_open'))
from prefix_worker import Host, IDS, RAW, previous, read, sha, write, clock, jedan


def extrapolate(observed, length):
    center = observed.mean(0)
    x = observed - center
    a = np.column_stack([x[1:-1].ravel(), x[:-2].ravel()])
    normal = a.T @ a
    ridge = max(.001 * np.diag(normal).mean(), 1e-12)
    coeff = np.linalg.solve(normal + ridge*np.eye(2), a.T @ x[2:].ravel())
    last, current = x[-2:]
    forecast = []
    for _ in range(length):
        last, current = current, coeff[0]*current + coeff[1]*last
        forecast.append(current + center)
    return np.array(forecast)


def fill(observed, method):
    before, after = observed[:39].astype('d'), observed[51:].astype('d')
    weight = np.arange(1,13)[:,None]/13
    if method == 'hold':
        return np.broadcast_to(before[-1], (12, before.shape[1]))
    if method == 'linear':
        return (1-weight)*before[-1] + weight*after[0]
    return (1-weight)*extrapolate(before,12) + weight*extrapolate(after[::-1],12)[::-1]


def run():
    tick = clock()
    inputs=read(previous.PROJECT/'results/cloud_20261128_registration_transport/PILOT.json')['inputs']
    assert sha(IDS)==inputs['ids'] and sha(RAW)==inputs['raw']
    with np.load(IDS) as f:
        rows=np.flatnonzero(f['users']==3)
        y=f['labels'][rows]
        ids=np.concatenate([f['ids'][rows[y==k][:8]] for k in range(12)])
    assert len(set(ids))==96
    raw=np.load(RAW,mmap_mode='r')[ids]
    host=Host(1)
    pred, error={}, {}
    for method in ('intact','hold','linear','ar'):
        x=raw.copy()
        losses=[]
        if method!='intact':
            for i,example in enumerate(x):
                view=i%3
                truth=raw[i,view,39:51].astype('d')
                example[view,39:51]=np.nan
                example[view,39:51]=fill(example[view],method)
                repaired=example[view,39:51].astype('d')
                losses.append(np.mean((repaired-truth)**2)/max(np.mean(truth**2),1e-12))
            assert np.isfinite(x).all()
            error[method]=float(np.mean(losses))
        parts=[]
        for i in range(0,len(x),32):
            logits,m=host.checkpoint(x[i:i+32])
            top=host.base[logits.argmax(1)]
            parts.extend(np.where((m>=0)&(top!=11),top,-1).tolist())
        pred[method]=parts
    identical={key:int(np.sum(np.array(cmd)==pred['intact'])) for key,cmd in pred.items()}
    checks=[96-identical['hold']>=5,error['ar']<=.9*error['linear'],identical['ar']>identical['linear']]
    return dict(source_person=3,held_model=1,case=2,ids=ids.tolist(),predictions=pred,
                normalized_mse=error,matches_intact=identical,checks=checks,passed=all(checks),
                wall_cpu=(clock()-tick).tolist())


if __name__=='__main__':
    dest=Path('/workspace/uwb-echo-gap-source')
    dest.mkdir(exist_ok=True)
    (dest/'run.lock').touch(exist_ok=False)
    jedan.init()
    write(dest/'source.json',run())
