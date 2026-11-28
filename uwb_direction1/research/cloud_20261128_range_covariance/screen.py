"""Source-person covariance filters and independent within-bin time-shift controls."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import eigh

RAW = Path("/workspace/uwb-range-private/X_clutterremoved.npy")
CELLS = Path("/workspace/uwb-duration-private/production/materials.npz")
R = 189
ARMS = ("intact", "diagonal", "shifted")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def matrices(x, idx, radar):
    x = np.asarray(x, dtype=float)
    centered = x - x.mean(axis=0)
    offsets = np.random.default_rng([20261029, int(idx), radar]).integers(90, size=R)
    shifted = np.take_along_axis(centered, (np.arange(90)[:, None] + offsets) % 90, axis=0)
    power = np.sum(centered**2, axis=0)
    scale = power.max()
    if not scale > 0:
        raise ValueError("No time-varying energy")
    power_error = np.max(abs(power - np.sum(shifted**2, axis=0))) / scale
    def autocorr(z):
        return np.fft.irfft(abs(np.fft.rfft(z,axis=0))**2, n=90, axis=0)
    ac_error = np.max(abs(autocorr(centered)-autocorr(shifted))) / scale
    if max(power_error, ac_error)>1e-10:
        raise ValueError("Shift changed a univariate invariant")
    return np.stack((centered.T@centered,shifted.T@shifted))/power.sum(), max(power_error, ac_error)


def basis(pos, neg, arm):
    if arm == "diagonal":
        eig = (.9 * pos.diagonal() + .1/R) / (.9 * neg.diagonal() + .1/R)
        order = np.argsort(eig)
        eig, vec = eig[order], np.eye(R)[:,order]
    else:
        identity = np.eye(R)*(.1/R)
        eig, vec = eigh(.9*pos+identity,.9*neg+identity,check_finite=True)
    tied = eig >= eig[-1] - 1e-9*max(abs(eig[-1]),1.)
    q = np.linalg.qr(vec[:,tied])[0]
    return q, float(eig[-1]-eig[-2])


def compare(cells):
    stats, filters = [], {}
    # [person, class, half, view, covariance type, range, range]
    for h in range(4):
        src = np.delete(cells,h,axis=0).mean(axis=0)
        test = cells[h].mean(axis=1)
        rows=[]
        for g in range(src.shape[0]):
            src_other=np.delete(src,g,axis=0).mean(axis=0)
            test_other=np.delete(test,g,axis=0).mean(axis=0)
            for radar in range(3):
                for arm in ARMS:
                    typ = int(arm=="shifted")
                    bases, effects, gaps = [], [], []
                    for half in range(2):
                        q,gap=basis(src[g,half,radar,typ],src_other[half,radar,typ],arm)
                        pos=np.sum(q*(test[g,radar,typ]@q))
                        neg=np.sum(q*(test_other[radar,typ]@q))
                        effects.append(float(np.log2(pos/neg)))
                        bases.append(q)
                        gaps.append(gap)
                        filters[f"h{h}_g{g}_v{radar}_{arm}_{half}"]=q
                    q1,q2=bases
                    overlap=float(np.sum((q1.T@q2)**2)/max(q1.shape[1],q2.shape[1]))
                    rows.append(dict(gesture_index=g,radar=radar,arm=arm,effects=effects,gaps=gaps,ranks=[q.shape[1] for q in bases],overlap=overlap))
        stats.append(rows)
    return stats, filters


def run(dest, pilot):
    start,cpu=time.monotonic(),time.process_time()
    dest.mkdir(exist_ok=False)
    assert digest(RAW)=="3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    assert digest(CELLS)=="1be498eecee8adc41a5fb60db64a01da1902c2771727c342d29da1ae894e2624"
    with np.load(CELLS) as z:
        ids,people,labels,halves=(z[k] for k in ("ids","people","labels","halves"))
    assert len(np.unique(ids))==880 and set(people)=={3,4,5,6}
    raw=np.load(RAW,mmap_mode="r")
    classes=np.unique(labels)
    counts=np.zeros((4,len(classes),2),dtype=int)
    cells=np.zeros((4,len(classes),2,3,2,R,R)) if not pilot else None
    worst=0.
    for i,idx in enumerate(ids[:20] if pilot else ids):
        key=(people[i]-3, np.searchsorted(classes,labels[i]), halves[i])
        counts[key]+=1
        for radar in range(3):
            pair,err=matrices(raw[idx,radar],idx,radar)
            worst=max(worst,err)
            if pilot:
                if i==0:
                    for arm in ARMS:
                        basis(pair[int(arm=="shifted")],np.eye(R)/R,arm)
            else:
                cells[key+(radar,)]+=pair
    if not pilot:
        assert np.all(counts==10)
        cells/=10
        stats,filters=compare(cells)
        np.savez(dest/"filters.npz",ids=ids,people=people,labels=labels,halves=halves,classes=classes,**filters)
        np.save(dest/"cells.npy",cells)
        write(dest/"detail.json",stats)
        rows=[{a:float(np.mean([v["effects"] for v in group if v["arm"]==a])) for a in ARMS} for group in stats]
        delta={a:np.array([v["intact"]-v[a] for v in rows]) for a in ARMS[1:]}
        contrasts={a:dict(mean=float(d.mean()),wins=int((d>0).sum()),delta=d.tolist()) for a,d in delta.items()}
        ok=np.mean([r["intact"] for r in rows])>0 and all(c["mean"]>=.10 and c["wins"]>=3 for c in contrasts.values())
        write(dest/"summary.json",dict(source_people=[3,4,5,6],rows=rows,contrasts=contrasts,passed=bool(ok),largest_relative_invariant_error=worst))
    write(dest/"cost.json",dict(wall=time.monotonic()-start,cpu=time.process_time()-cpu))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dest",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.dest,args.pilot)
