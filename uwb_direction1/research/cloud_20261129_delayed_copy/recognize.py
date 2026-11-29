"""Frozen native GAP evaluation of single-view delayed-copy correction."""
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from screen import RAW, LAGS, descriptors, sha

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'cloud_20261128_echo_adaptation'))
import worker as gap

OUT = Path('/workspace/uwb-copy-recognition')
ARMS = ('untouched', 'cepstrum', 'autocorrelation', 'sham', 'oracle')


def key(prefix, i):
    return hashlib.sha256(f'{prefix}:{i}'.encode()).digest()


def events(x, stats):
    center, scale, cut = stats
    z = ((descriptors(x) - center)/scale).reshape(len(x), 2, -1)
    return np.where(z.max(-1) > cut, z.argmax(-1), -1)


def inverse(x, indices):
    corrected = x.copy()
    for i, code in enumerate(indices):
        if code >= 0:
            v, k = divmod(int(code), len(LAGS))
            denom = np.zeros(LAGS[k]+1)
            denom[0], denom[-1] = 1, .5
            corrected[i, v] = lfilter([1.], denom, x[i, v], axis=-1)
    return corrected


@gap.torch.no_grad()
def classify(model, x):
    t = gap.torch.from_numpy(x.astype('f'))
    norm = t.square().mean(dim=(2, 3), keepdim=True).sqrt().clamp_min(1e-8)
    return model((t/norm).permute(0, 2, 1, 3).reshape(len(t), 90, 567)).numpy()


def run_batch(model, x, ids, stats):
    hashes = [key('echo-path-v1', i) for i in ids]
    truth = np.array([(int.from_bytes(k[:4], 'big')%3)*len(LAGS) + int.from_bytes(k[4:8], 'big')%len(LAGS) for k in hashes])
    fault = x.copy()
    for i, code in enumerate(truth):
        v, offset = divmod(code, len(LAGS))
        lag = LAGS[offset]
        fault[i, v, :, lag:] += .5*x[i, v, :, :-lag]
    restored = inverse(fault, truth)
    np.testing.assert_array_equal(restored.astype('f'), x.astype('f'))
    all_logits, alarms = [], []
    for condition, values in enumerate((x, fault)):
        flags = events(values, stats)
        alarms.append(flags)
        plain = classify(model, values)
        logits = [plain]
        sham = np.where(flags[:, 0] < 0, -1, (flags[:, 0] + len(LAGS))%(3*len(LAGS)))
        for codes in (flags[:, 0], flags[:, 1], sham):
            rows = np.flatnonzero(codes >= 0)
            z = plain.copy()
            if len(rows):
                z[rows] = classify(model, inverse(values[rows], codes[rows]))
            logits.append(z)
        # Waveform equality above makes the oracle reuse of clean logits exact.
        logits.append(all_logits[0][:, 0] if condition else plain)
        all_logits.append(np.stack(logits, axis=1))
    return np.stack(all_logits, axis=1), np.stack(alarms, axis=1), truth


def run(h, pilot, raw, ids, users, phase):
    start = time.monotonic(), time.process_time()
    source = sorted(set(users)-{h,h%6+1})
    groups = [sorted(ids[users == u], key=lambda i: key('copy-cal', i)) for u in source]
    cal = np.concatenate([g[:128] for g in groups])
    te = np.concatenate([g[128:144] for g in groups]) if pilot else ids[users == h]
    assert len(source)==4 and len(set(cal))==512 and not set(cal)&set(te)
    bdir = gap.ROOT/'base'/f'h{h}'
    refdir = gap.PROJECT/'results'
    records = json.loads((refdir/'cloud_20261106_mmd_loso6_preparation/BASELINE_NATIVE_AUDIT.json').read_text())['folds']
    record = (json.loads((refdir/'cloud_20261030_timemil_final/gap_ARM_COMPLETE.json').read_text()) if h == 1
              else next(r for r in records if r['held']==h))
    pt = bdir/'best.pt'
    pred = bdir/'predictions_unscored.npz'
    assert sha(pt)==record['checkpoint_sha256'] and sha(pred)==record['prediction_sha256']
    model = gap.make_model('gap',gap.SEED)
    model.load_state_dict(gap.torch.load(pt,map_location='cpu',weights_only=False)['model'])
    model.eval()
    src = np.concatenate([descriptors(raw[cal[i:i+8]]) for i in range(0,len(cal),8)])
    center = np.median(src,axis=0)
    scale = np.maximum(1e-6,1.4826*np.median(abs(src-center),axis=0))
    cut = np.quantile(((src-center)/scale).max(axis=(-2,-1)),.99,axis=0,method='higher')
    parts = [run_batch(model,raw[q].astype(float),q,(center,scale,cut)) for q in np.array_split(te, (len(te)+15)//16)]
    logits, flags, truth = [np.concatenate(v) for v in zip(*parts)]
    assert np.isfinite(logits).all()
    if not pilot:
        with np.load(pred) as frozen:
            np.testing.assert_equal(te, frozen['ids'])
            np.testing.assert_allclose(logits[:,0,0], frozen['logits'], atol=2e-4,rtol=2e-5)
            np.testing.assert_equal(logits[:,0,0].argmax(-1), frozen['logits'].argmax(-1))
    payload = dict(ids=te, cal=cal, center=center, scale=scale, cut=cut, scores=logits, flags=flags, injected=truth)
    path = OUT/('pilot.npz' if pilot else f'held{h}.npz')
    if phase == 'replay':
        with np.load(path) as f:
            for k,v in payload.items(): np.testing.assert_equal(v,f[k])
    else:
        with path.open('xb') as f: np.savez_compressed(f,**payload)
    return dict(n=len(te),checkpoint=record['checkpoint_sha256'],native_prediction=record['prediction_sha256'],
                wall_cpu=[time.monotonic()-start[0],time.process_time()-start[1]])


def main():
    phase = sys.argv[1]
    assert phase in ('pilot','production','replay')
    resource.setrlimit(resource.RLIMIT_CPU,(900,900))
    OUT.mkdir(mode=0o700,exist_ok=True)
    gap.setup()
    assert sha(RAW)=='3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519'
    raw=np.load(RAW,mmap_mode='r')
    with np.load(gap.IDS) as f: ids,users=f['ids'],f['users']
    assert len(set(ids))==6900 and set(users)==set(range(1,7))
    if phase=='pilot':
        result=run(1,True,raw,ids,users,phase)
        assert result['n']==64 and result['wall_cpu'][1]<45
    else:
        assert (OUT/'pilot.json').exists() and not (OUT/'freeze.json').exists()
        if phase=='replay': assert (OUT/'production.json').exists()
        (OUT/(phase+'.lock')).touch(exist_ok=False)
        result={}
        for h in range(1,7):
            result[h]=run(h,False,raw,ids,users,phase)
            print(phase,h,result[h]['wall_cpu'],flush=True)
    gap.dump(OUT/(phase+'.json'),result)


if __name__=='__main__': main()
