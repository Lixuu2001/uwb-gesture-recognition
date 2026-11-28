"""Descriptive post-release check of how often adjacent bands share a delay."""
import argparse
from pathlib import Path

import numpy as np
from experiment import RAW, SEED, sha, standard, synth, write


def agreement(trace):
    # For each block all delays use the same central 24 reference observations.
    blocks=[]
    for t in (0,30,60):
        center=np.arange(t+3,t+27)
        products=np.stack([(trace[:,:-1,center]*trace[:,1:,center+dt]).mean(-1)
                           for dt in range(-3,4)],axis=-1)
        local=products.argmax(axis=-1)
        shared=products.mean(1).argmax(1)
        blocks.append(np.column_stack(((local==shared[:,None]).mean(1),shared-3)))
    return np.stack(blocks,axis=1)


def main(dest):
    cells=Path("/workspace/uwb-duration-private/production/materials.npz")
    assert sha(cells)=="1be498eecee8adc41a5fb60db64a01da1902c2771727c342d29da1ae894e2624"
    assert sha(RAW)=="3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    a,b,y=synth(np.random.default_rng([SEED,1]),560)
    sims=[agreement(x.numpy()[:,0]) for x in (a,b)]
    with np.load(cells) as z:
        ids,u,g=[z[k] for k in ("ids","people","labels")]
    assert len(np.unique(ids))==880 and set(u)=={3,4,5,6} and len(np.unique(g))==11
    for p in np.unique(u): assert set(np.unique(g[u==p],return_counts=True)[1])=={20}
    raw=np.load(RAW,mmap_mode="r")
    stats=[]
    for rows in np.array_split(ids,32):
        power=np.square(raw[rows],dtype=np.float64).reshape(-1,3,90,9,21).mean(-1)
        traces=standard(power.transpose(0,1,3,2)).reshape(-1,9,90)
        stats.append(agreement(traces).reshape(len(rows),3,3,2))
    stats=np.concatenate(stats)
    real=[dict(person=p,agreement=float(stats[u==p,...,0].mean()),
               zero_lag_fraction=float((stats[u==p,...,1]==0).mean())) for p in (3,4,5,6)]
    write(dest,dict(real_by_source_person=real,real_agreement=float(stats[...,0].mean()),
          real_zero_lag_fraction=float((stats[...,1]==0).mean()),
          synthetic_ordered_and_shuffled_agreement=[float(s[...,0].mean()) for s in sims],
          synthetic_ordered_and_shuffled_zero_lag_fraction=[float((s[...,1]==0).mean()) for s in sims],
          ordered_synthetic_shared_lag_matches_generator=float((sims[0][...,1]==(y.numpy()-3)[:,None]).mean())))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)
