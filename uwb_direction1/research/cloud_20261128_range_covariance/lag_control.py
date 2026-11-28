"""Test source CSP against a positive-semidefinite lag-only range correlation."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.linalg import toeplitz
from screen import CELLS, RAW, R, basis, digest, write


def run(dest):
    start,cpu=time.monotonic(),time.process_time()
    dest.mkdir(exist_ok=False)
    assert digest(RAW)=="3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    assert digest(CELLS)=="1be498eecee8adc41a5fb60db64a01da1902c2771727c342d29da1ae894e2624"
    with np.load(CELLS) as z:
        ids,people,labels,halves=(z[k] for k in ("ids","people","labels","halves"))
    classes=np.unique(labels)
    cells=np.zeros((4,len(classes),2,3,R,R))
    raw=np.load(RAW,mmap_mode="r")
    saved={}
    diagonal_error=0.
    minimum=1.
    checked=set()
    powers=np.empty((len(ids),3,R))
    lags=np.empty_like(powers)
    for i,idx in enumerate(ids):
        g=np.searchsorted(classes,labels[i])
        key=(people[i]-3,g,halves[i])
        first=(people[i],g) not in checked
        for v,x in enumerate(raw[idx]):
            x=x.astype(float)
            x-=x.mean(0)
            norm=np.linalg.norm(x,axis=0)
            active=norm>0
            u=np.divide(x,norm,out=np.zeros_like(x),where=active)
            d=norm/np.linalg.norm(norm)
            k=np.fft.irfft((abs(np.fft.rfft(u,n=2*R,axis=1))**2).sum(0),n=2*R)[:R]/sum(active)
            c=d[:,None]*toeplitz(k)*d
            if first:
                direct=np.array([np.sum(u[:,:R-j]*u[:,j:])/sum(active) for j in range(R)])
                np.testing.assert_allclose(k,direct,atol=1e-12,rtol=1e-12)
                minimum=min(minimum,float(np.linalg.eigvalsh(c)[0]))
            diagonal_error=max(diagonal_error,float(abs(np.diag(c)-d**2).max()))
            cells[key+(v,)]+=c/10
            powers[i,v],lags[i,v]=d**2,k
        checked.add((people[i],g))
    assert diagonal_error<1e-12 and minimum>=-1e-12 and len(checked)==44
    rows=[]
    for h in range(4):
        src=np.delete(cells,h,axis=0).mean(0)
        test=cells[h].mean(1)
        effects=[]
        for g in range(len(classes)):
            other=np.delete(src,g,axis=0).mean(0)
            rest=np.delete(test,g,axis=0).mean(0)
            for half in range(2):
                for v in range(3):
                    q,gap=basis(src[g,half,v],other[half,v],"intact")
                    saved[f"h{h}_g{g}_v{v}_half{half}"]=q
                    ratio=np.sum(q*(test[g,v]@q))/np.sum(q*(rest[v]@q))
                    effects.append(float(np.log2(ratio)))
        rows.append(float(np.mean(effects)))
        saved[f"h{h}_effects"]=np.array(effects)
    source=Path("/workspace/uwb-rangecov-private")
    assert digest(source/"production/summary.json")==digest(source/"replay/summary.json")
    ref=json.loads((source/"production/summary.json").read_text())
    delta=np.array([r["intact"] for r in ref["rows"]])-rows
    np.savez(dest/"materials.npz",ids=ids,people=people,labels=labels,halves=halves,powers=powers,lags=lags,**saved)
    write(dest/"summary.json",dict(surrogate=rows,deltas=delta.tolist(),mean=float(delta.mean()),wins=int((delta>0).sum()),
          passed=bool(delta.mean()>=.1 and (delta>0).sum()>=3),max_diagonal_error=diagonal_error,min_checked_eigenvalue=minimum,
          source_summary_sha256=digest(source/"production/summary.json")))
    write(dest/"cost.json",dict(wall=time.monotonic()-start,cpu=time.process_time()-cpu))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dest",type=Path)
    run(parser.parse_args().dest)
