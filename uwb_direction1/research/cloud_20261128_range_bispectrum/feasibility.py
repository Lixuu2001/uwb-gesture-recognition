"""Label-free fast-time bispectrum checks on a fixed sample of source users."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np

RAW = Path("/workspace/uwb-range-private/X_clutterremoved.npy")
IDS = Path("/workspace/uwb-motif-private/production/source_ids.npz")
K,L = np.triu_indices(94)
K,L = K+1,L+1
valid=K+L<=94
K,L=K[valid],L[valid]


def shape_change(f):
    b = f[:,K]*f[:,L]*np.conj(f[:,K+L])
    prod = b[1:]*np.conj(b[:-1])
    n = np.linalg.norm(prod,axis=1,keepdims=True)
    return prod/np.where(n>0,n,1), int(np.count_nonzero(n==0))


def main():
    started=time.monotonic(),time.process_time()
    with IDS.open("rb") as fd:
        assert hashlib.file_digest(fd,"sha256").hexdigest()=="d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50"
    with np.load(IDS) as s:
        ids,users=s["ids"],s["users"]
    rng=np.random.default_rng(20261029)
    sample=np.concatenate([rng.choice(ids[users==u],24,replace=False) for u in (3,4,5,6)])
    with RAW.open("rb") as fd:
        assert hashlib.file_digest(fd,"sha256").hexdigest()=="3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    raw=np.load(RAW,mmap_mode="r")
    errors={k:[] for k in ("circular","polarity","cropped","random_phase")}
    zero_rows=0
    for i in sample:
        for x in raw[i].astype(np.float64):
            f=np.fft.rfft(x)
            ref,zeros=shape_change(f)
            zero_rows+=zeros
            phase=np.exp(1j*rng.uniform(-np.pi,np.pi,f.shape))
            phase[:,0]=1
            randomized=f*phase
            np.testing.assert_allclose(abs(randomized),abs(f),rtol=1e-12,atol=1e-12)
            cycle=np.roll(x,1,axis=1)
            cropped=cycle.copy()
            cropped[:,0]=0
            for k,alt in (("circular",np.fft.rfft(cycle)),("polarity",-f),("cropped",np.fft.rfft(cropped)),("random_phase",randomized)):
                feature,_=shape_change(alt)
                value=np.linalg.norm(feature-ref)/max(np.linalg.norm(ref),1e-30)
                assert np.isfinite(value)
                errors[k].append(float(value))
    stats={k:dict(median=float(np.median(v)),p90=float(np.quantile(v,.9)),maximum=max(v)) for k,v in errors.items()}
    passed=max(stats[k]["maximum"] for k in ("circular","polarity"))<=1e-9 and stats["cropped"]["median"]<stats["random_phase"]["median"] and zero_rows==0
    print(json.dumps(dict(passed=bool(passed),clips=len(sample),views=3,triads=len(K),zero_reference_rows=zero_rows,
        finite_pairs=len(errors["circular"]),relative_change=stats,wall=time.monotonic()-started[0],cpu=time.process_time()-started[1]),indent=2))


if __name__=="__main__":
    main()
