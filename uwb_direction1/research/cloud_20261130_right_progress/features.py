"""Right-only analytic motion, inverse activity coordinates and source diagnostics."""
from pathlib import Path
import json
import sys
import time

import numpy as np
from scipy.signal import hilbert

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
P1 = PROJECT/"original/project/experiments/p1_20260905"
sys.path.insert(0, str(HERE.parent/"cloud_20261130_ordered_subspace"))
from geometry import RAW, RAW_SHA, IDS, IDS_SHA, sha, clock, save

OUT = Path("/workspace/uwb-right-progress")
T = np.arange(90, dtype=float)
ARMS = ("uniform", "amplitude", "phase")


def components(rf):
    z = hilbert(rf.astype(np.float64), axis=-1)
    z -= z.mean(axis=-2, keepdims=True)
    d = z[..., 1:, :] * z[..., :-1, :].conj()
    signed = (np.sqrt(np.abs(d))*np.angle(d)).astype("f")
    masses = np.stack((np.abs(np.diff(np.abs(z), axis=-2)).sum(-1),
                       np.abs(signed).sum(-1, dtype=float)), axis=-2)
    signed = np.concatenate((signed[..., :1, :], signed), axis=-2)
    def standard(a):
        return (a-a.mean(axis=(-2,-1),keepdims=True))/(a.std(axis=(-2,-1),keepdims=True)+1e-6)
    channels = np.concatenate((standard(np.abs(rf)), standard(signed)), axis=-1)
    return channels, masses


def coordinates(mass, fallback):
    if fallback or mass.sum() <= 1e-12:
        return T.copy(), T.copy()
    cdf=np.r_[0., mass.cumsum()/mass.sum()]
    p=(T+89*cdf)/2
    p[-1]=89.
    assert np.diff(p).min() >= .5-1e-10
    return p, np.interp(T,p,T)


def interpolate(x, time):
    lo=time.astype(int)
    alpha=(time-lo)[:,None]
    return ((1-alpha)*x[lo]+alpha*x[np.minimum(lo+1,89)]).astype("f")


def panel(raw, ids, users, labels):
    sys.path.insert(0,str(P1))
    sys.path.insert(0,str(P1/"temporal_style_diagnostic"))
    import pipeline
    from core import dtw_map, distance, time_map
    ix=np.concatenate([np.flatnonzero((users==u)&(labels==k))[:2] for u in range(3,7) for k in range(12)])
    rx=raw[ids[ix],2]
    chan,mass=components(rx)
    threshold=float(np.quantile(mass[labels[ix]==11,1].mean(-1),.95))
    active=labels[ix]!=11
    fallback=mass[:,1].mean(-1)<=threshold
    truth=time_map(90,4)
    warped_rf=np.stack([interpolate(r,truth) for r in rx])
    wchan,wmass=components(warped_rf)
    errs=[]; distinct=[]; movement=[]; difference=[]
    for i,(r,x,e) in enumerate(zip(rx,chan,mass)):
        reference=pipeline.transform(r[None,None],"concat")[0,0]
        np.testing.assert_allclose(x,reference,atol=2e-5,rtol=2e-5)
        np.testing.assert_array_equal(interpolate(x,T),x)
        dtw=dtw_map(distance(wchan[i].reshape(90,42,9).mean(-1),x.reshape(90,42,9).mean(-1)))
        maps=[]; errors=[]
        for j in (0,1):
            p,it=coordinates(e[j],fallback[i])
            wp,_=coordinates(wmass[i,j],wmass[i,1].mean()<=threshold)
            assert it[0]==0 and it[-1]==89 and np.all(np.diff(it)>0)
            maps.append(it)
            errors.append(np.abs(np.interp(wp,p,T)-truth)[5:85].mean())
        errs.append([np.abs(T-truth)[5:85].mean(),*errors,np.abs(dtw-truth)[5:85].mean()])
        movement.append(float(np.abs(maps[1]-T).max()))
        difference.append(float(np.abs(maps[1]-maps[0]).max()))
        distinct.append(movement[-1]>=1 and difference[-1]>=.25)
    empty=components(np.zeros((90,189),dtype="f"))
    np.testing.assert_array_equal(coordinates(empty[1][1],False)[1],T)
    frac=float(np.mean(np.array(distinct)[active]))
    return dict(ids=ids[ix].tolist(),n=len(ix),active=int(active.sum()),fraction_passing=frac,
                idle_threshold=threshold,active_fallback=int(fallback[active].sum()),empty_fallback=int(fallback[~active].sum()),
                median_max_displacement=float(np.median(np.array(movement)[active])),
                median_max_map_difference=float(np.median(np.array(difference)[active])),
                active_known_warp_MAE=dict(zip(("uniform","amplitude","phase","paired_DTW"),np.mean(np.array(errs)[active],axis=0).tolist())),
                passed=frac>=.5)


def main(mode):
    start=clock()
    OUT.mkdir(mode=0o700,exist_ok=True)
    assert sha(RAW)==RAW_SHA and sha(IDS)==IDS_SHA
    raw=np.load(RAW,mmap_mode="r")
    with np.load(IDS) as f:
        ids,users,labels=(f[k] for k in ("ids","users","labels"))
    assert len(set(ids))==6900 and set(users)==set(range(1,7))
    if mode=="source":
        result=panel(raw,ids,users,labels)
    else:
        assert mode=="prepare" and json.loads((OUT/"source.json").read_text())["passed"]
        result={}
        for arm in ARMS:
            assert not (OUT/(arm+".npy")).exists()
        arrays={a:np.lib.format.open_memmap(OUT/(a+".npy"),"w+",dtype="f",shape=(len(ids),42,90)) for a in ARMS}
        strength=np.empty(len(ids))
        for start_id in range(0,len(ids),16):
            sl=slice(start_id,start_id+16)
            channels,m=components(raw[ids[sl],2])
            strength[sl]=m[:,1].mean(-1)
            x=channels.reshape(len(channels),90,42,9).mean(-1)
            for a in ARMS:
                for j in range(len(x)):
                    times=T if a=="uniform" else coordinates(m[j,ARMS.index(a)-1],False)[1]
                    arrays[a][start_id+j]=interpolate(x[j],times).T
        np.save(OUT/"strength.npy",strength)
        for a,v in arrays.items():
            v.flush()
            result[a]=sha(OUT/(a+".npy"))
        result["strength"]=sha(OUT/"strength.npy")
    result["wall_cpu"]=(clock()-start).tolist()
    save(OUT/(mode+".json"),result)


if __name__=="__main__":
    main(sys.argv[1])
