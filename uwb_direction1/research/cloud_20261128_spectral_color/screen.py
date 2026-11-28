"""Repeatability across gestures and held-person selectivity of fast-time spectra."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

RAW = Path("/workspace/uwb-range-private/X_clutterremoved.npy")
CELLS = Path("/workspace/uwb-duration-private/production/materials.npz")
WINDOW = np.hanning(189)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def now():
    return np.array([time.monotonic(), time.process_time()])


def features(records):
    power = (abs(np.fft.rfft(records * WINDOW, axis=-1)[..., 1:])**2).mean(axis=-2)
    floor = 1e-12 * power.mean(axis=-1, keepdims=True)
    assert np.all(floor > 0)
    log_power = np.log(np.maximum(power, floor))
    gain = log_power.mean(axis=-1)
    shape = log_power - gain[..., None]
    return shape.reshape(len(records), -1), gain, power


def basis(profiles):
    centered = profiles - profiles.mean(axis=0)
    _, singular, directions = np.linalg.svd(centered, full_matrices=False)
    rank = min(2, int((singular > singular[0]*1e-10).sum()))
    q = directions[:rank].T
    np.testing.assert_allclose(q.T@q, np.eye(rank), atol=1e-12)
    return q


def fraction(x, q):
    energy = np.square(x).sum()
    assert energy > 0
    proj = x@q
    removed = np.square(proj).sum() / energy
    retained = np.square(x-proj@q.T).sum() / energy
    np.testing.assert_allclose(removed+retained, 1, atol=1e-12)
    return float(removed)


def evaluate(cell):
    rows, state = [], {}
    for h in range(4):
        parts = []
        for split in range(2):
            train = np.arange(split, cell.shape[1], 2)
            test = np.arange(1-split, cell.shape[1], 2)
            template = cell[:,train].mean(1)
            template -= template.mean(0)
            obs = cell[h,test] - cell[:,test].mean(0)
            norm = np.square(obs).sum()
            assert norm > 0
            errors = np.square(obs[None,:,:]-template[:,None,:]).sum(axis=(1,2))/norm
            other = np.delete(cell,h,axis=0)
            q = basis(other[:,train].mean(1))
            person = fraction(cell[h,test] - other[:,test].mean(0), q)
            gesture = fraction(cell[h,test] - cell[h,test].mean(0), q)
            state[f"h{h+3}_split{split}_basis"] = q
            state[f"split{split}_templates"] = template
            parts.append(dict(recovered=1-errors[h], mismatch_gain=np.delete(errors,h).mean()-errors[h],
                       person_removed=person, gesture_removed=gesture, rank=q.shape[1]))
        rows.append(dict(person=h+3,splits=parts,means={k:float(np.mean([p[k] for p in parts])) for k in parts[0] if k!='rank'}))
    vals={k:np.array([r["means"][k] for r in rows]) for k in rows[0]["means"]}
    avg={k:float(v.mean()) for k,v in vals.items()}
    repeat=all(avg[k]>=.10 and (vals[k]>0).sum()>=3 for k in ("recovered","mismatch_gain"))
    count=int((vals["person_removed"]>vals["gesture_removed"]).sum())
    select=avg["person_removed"]>=.20 and avg["gesture_removed"]<=.10 and count>=3
    return dict(rows=rows,mean=avg,selective_people=count,repeatability_pass=bool(repeat),
                selectivity_pass=bool(select),passed=bool(repeat and select)), state


def run(dest, pilot):
    start=now()
    dest.mkdir(parents=True,exist_ok=False)
    assert sha(RAW)=="3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    assert sha(CELLS)=="1be498eecee8adc41a5fb60db64a01da1902c2771727c342d29da1ae894e2624"
    with np.load(CELLS) as f:
        ids,people,labels=[f[k] for k in ("ids","people","labels")]
    assert len(np.unique(ids))==880 and set(people)=={3,4,5,6}
    groups=[np.flatnonzero((people==p)&(labels==g)) for p in np.unique(people) for g in np.unique(labels)]
    assert len(groups)==44 and all(len(rows)==20 for rows in groups)
    if pilot:
        keep=np.concatenate([rows[:4] for rows in groups])
        ids,people,labels=ids[keep],people[keep],labels[keep]
    raw=np.load(RAW,mmap_mode="r")
    begin=now()
    x,gain=[],[]
    for begin_idx in range(0,len(ids),16):
        shape,offset,_=features(raw[ids[begin_idx:begin_idx+16]])
        x.append(shape)
        gain.append(offset)
    x,gain=np.concatenate(x),np.concatenate(gain)
    cell=np.stack([[x[(people==p)&(labels==g)].mean(0) for g in np.unique(labels)] for p in np.unique(people)])
    result,state=evaluate(cell)
    sample=raw[ids[:1]].astype(float)
    shape,offset,power=features(sample)
    shape2,_,_=features(sample*np.array([.5,2.,4.])[None,:,None,None])
    np.testing.assert_allclose(shape,shape2,rtol=0,atol=1e-11)
    freq=np.array([1,17,49,94])
    direct=(sample*WINDOW)@np.exp(-2j*np.pi*np.arange(189)[:,None]*freq[None,:]/189)
    np.testing.assert_allclose((abs(direct)**2).mean(-2),power[...,freq-1],rtol=1e-9,atol=1e-16)
    rebuilt=shape.reshape(1,3,94)+offset[...,None]
    np.testing.assert_allclose(rebuilt,np.log(np.maximum(power,1e-12*power.mean(-1,keepdims=True))),atol=1e-12)
    if not pilot:
        write(dest/"summary.json",result)
        np.savez_compressed(dest/"materials.npz",ids=ids,people=people,labels=labels,shape=x,gain=gain,cell=cell,**state)
    end=now()
    write(dest/"cost.json",dict(wall_cpu=(end-start).tolist(),compute=(end-begin).tolist(),numpy=np.__version__))


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("dest",type=Path)
    arg.add_argument("--pilot",action="store_true")
    args=arg.parse_args()
    run(args.dest,args.pilot)
