"""Within-cell, unseen-person check of the range-amplitude power law."""
import argparse
import json
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import hilbert

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT/"original/project"))
from uwb_osr.trajectory import BIN_M, _analytic, viterbi_track

RAW=Path("/workspace/uwb-range-private/X_clutterremoved.npy")
CELLS=Path("/workspace/uwb-duration-private/production/materials.npz")


def write(p, obj):
    with p.open("x") as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def clock():
    return np.array([time.monotonic(),time.process_time()])


def collect(raw,ids):
    logs=np.full((len(ids),3,2),np.nan)
    counts=np.zeros((len(ids),3),dtype=int)
    for j,idx in enumerate(ids):
        for v,frames in enumerate(raw[idx]):
            dist, conf=viterbi_track(frames)
            amp=abs(_analytic(frames.astype(np.float64)))
            if j==0:
                np.testing.assert_allclose(amp,abs(hilbert(frames.astype(float),axis=-1)),rtol=1e-9,atol=1e-13)
            retained=[]
            for t in range(0,90,5):
                m=round(dist[t]/BIN_M)
                if m<24 or m+24>=189 or conf[t]<.5 or not .25<dist[t]<1.1:
                    continue
                a=amp[t,m-24:m+25].max()
                if a>0: retained.append((dist[t],a))
            counts[j,v]=len(retained)
            if len(retained)>=3: logs[j,v]=np.median(np.log(retained),axis=0)
    return logs,counts


def evaluate(ids,u,y,logs):
    cells={}
    diagnostic=[]
    for p in np.unique(u):
        for g in np.unique(y):
            for v in range(3):
                ix=np.flatnonzero((u==p)&(y==g)&np.isfinite(logs[:,v,0]))
                ix=ix[np.argsort(ids[ix])]
                z=logs[ix,v]
                centered=z-z.mean(0) if len(ix) else z
                ok=len(ix)>=8 and (centered[:,1]**2).sum()>0
                diagnostic.append(dict(person=int(p),gesture=int(g),receiver=v,n=len(ix),eligible=bool(ok)))
                if ok: cells[int(p),int(g),v]=centered
    rows=[]
    for p in range(3,7):
        slopes=[]
        for v in range(3):
            training=[z for (s,g,view),z in cells.items() if s!=p and view==v]
            if not training: slopes.append(None);continue
            var=sum(np.mean(z[:,0]**2) for z in training)
            slopes.append(float(sum(np.mean(z[:,0]*z[:,1]) for z in training)/var) if var>0 else None)
        scores=[]
        for (s,g,v),z in cells.items():
            if s!=p or slopes[v] is None:continue
            x,target=z.T
            pred=np.stack((np.zeros_like(x),-2*x,slopes[v]*x,slopes[v]*np.roll(x,1)))
            mse=np.mean((pred-target)**2,axis=1)/np.mean(target**2)
            scores.append(dict(gesture=g,receiver=v,nmse=mse.tolist()))
        mean=np.mean([s['nmse'] for s in scores],0).tolist() if scores else None
        rows.append(dict(person=p,slopes=slopes,cells=scores,mean=mean,coverage=len(scores)/(len(np.unique(y))*3)))
    flat=logs.reshape(-1,2)
    flat=flat[np.isfinite(flat).all(axis=1)]
    pooled=float(np.polyfit(flat[:,0],flat[:,1],1)[0])
    result=dict(rows=rows,eligibility=diagnostic,pooled_slope=pooled,arms=['zero','fixed','fitted','swapped'])
    if any(r['mean'] is None for r in rows):
        return dict(**result,passed=False,incomplete=True)
    m=np.array([r['mean'] for r in rows])
    delta=np.stack((m[:,0]-m[:,1],m[:,0]-m[:,2],m[:,3]-m[:,2]),axis=1)
    wins=(delta>0).sum(axis=0)
    return dict(**result,mean_nmse=m.mean(0).tolist(),mean_gains=delta.mean(0).tolist(),positive_people=wins.tolist(),
                passed=bool(min(r['coverage'] for r in rows)>=.75 and np.all((delta.mean(0)>=.05)&(wins>=3))))


def run(dest,pilot):
    dest.mkdir(exist_ok=False,parents=True)
    start=clock()
    for f,expected in [(RAW,"3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"),
                       (CELLS,"1be498eecee8adc41a5fb60db64a01da1902c2771727c342d29da1ae894e2624")]:
        with f.open("rb") as stream: assert hashlib.file_digest(stream,"sha256").hexdigest()==expected
    with np.load(CELLS) as z: ids,u,y=[z[k] for k in ("ids","people","labels")]
    assert len(np.unique(ids))==880 and set(u)=={3,4,5,6}
    active=y!=11
    ids,u,y=ids[active],u[active],y[active]
    groups=[np.flatnonzero((u==p)&(y==g)) for p in np.unique(u) for g in np.unique(y)]
    assert all(len(g)==20 for g in groups)
    if pilot:
        ix=np.concatenate([rows[:8] for rows in groups])
        ids,u,y=ids[ix],u[ix],y[ix]
    raw=np.load(RAW,mmap_mode="r")
    begin=clock()
    logs,counts=collect(raw,ids)
    end=clock()
    if not pilot:
        write(dest/"summary.json",evaluate(ids,u,y,logs))
        np.savez_compressed(dest/"materials.npz",ids=ids,people=u,labels=y,log_range_amplitude=logs,valid_frame_counts=counts)
    write(dest/"cost.json",dict(total=(clock()-start).tolist(),extraction=(end-begin).tolist(),clip_count=len(ids)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dest",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.dest,args.pilot)
