"""Measure support sensitivity under transformations of source-only real pulses."""
import numpy as np

from worker import FEATURES, IDS, RAW, ROOT, SEED, DistanceGate, clock, roles, write
from gate import descriptors


def main():
    tick=clock()
    ids,_,_,samples,train,_,_=roles(2,1)
    with np.load(IDS) as meta:
        people=meta['users']
    with np.load(FEATURES) as cache:
        np.testing.assert_array_equal(ids,cache['ids'])
        features=cache['center'].reshape(len(ids),126)
    raw=np.load(RAW,mmap_mode='r')
    rng=np.random.default_rng(SEED)
    order=np.concatenate([rng.permutation(30)+30*i for i in range(3)])
    gains=np.array([.5,2,4])[None,:,None,None]
    pattern=np.cos(2*np.pi*np.arange(189)/189)
    rows=[]
    error_energy=0.
    error_affine=0.
    for person in (3,4,5,6):
        ref=train[people[train]!=person]
        query=samples[people[samples]==person]
        assert set(people[ref])=={3,4,5,6}-{person}
        gate=DistanceGate(features[ref])
        original,shuffled=[],[]
        for start in range(0,len(query),8):
            subset=query[start:start+8]
            x=raw[ids[subset]].astype(np.float64)
            f=descriptors(x)
            np.testing.assert_allclose(f,features[subset],rtol=1e-11,atol=1e-12)
            offset=np.sqrt(np.square(x).mean((2,3),keepdims=True))*pattern
            changed=descriptors(gains*x+offset)
            error_affine=max(error_affine,float(np.abs(changed-f).max()))
            shuffled_f=descriptors(x[:,:,order,:])
            error_energy=max(error_energy,float(np.abs(shuffled_f[:,::2]-f[:,::2]).max()))
            original.extend(-gate.distance_confidence(f))
            shuffled.extend(-gate.distance_confidence(shuffled_f))
        diff=np.subtract(shuffled,original)
        rows.append(dict(person=person,n=len(query),reference_count=len(ref),source_ids=ids[query].tolist(),
                         original_distances=original,shuffled_distances=shuffled,median_delta=float(np.median(diff)),
                         increases=int((diff>0).sum())))
    assert error_energy<1e-10 and error_affine<1e-10
    positive_people=sum(row['median_delta']>0 for row in rows)
    increases=sum(row['increases'] for row in rows)
    n=sum(row['n'] for row in rows)
    write(ROOT/'signal_check.json',dict(rows=rows,positive_people=positive_people,
          order_increases=increases,n=n,prediction_met=positive_people>=3 and increases/n>.5,
          max_abs_affine_error=error_affine,max_abs_energy_error=error_energy,
          elapsed_wall_cpu=(clock()-tick).tolist()))
    print(positive_people,increases,n,error_energy,error_affine)


if __name__=='__main__': main()
