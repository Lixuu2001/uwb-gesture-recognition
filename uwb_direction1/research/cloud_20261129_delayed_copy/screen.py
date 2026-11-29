"""Label-blind detection and localization of a controlled fast-time copy."""
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path("/workspace/uwb-delayed-copy")
RAW = Path("/workspace/uwb-range-private/X_clutterremoved.npy")
PANEL = Path("/workspace/uwb-duration-private/production/materials.npz")
LAGS = np.arange(6, 25)
WINDOW = np.hanning(189)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def descriptors(x):
    amp = np.abs(np.fft.rfft(x * WINDOW, n=512, axis=-1))
    floor = np.maximum(amp.max(axis=-1, keepdims=True) * 1e-6, 1e-30)
    cepstrum = np.fft.irfft(np.log(np.maximum(amp, floor)), n=512, axis=-1)
    correlation = np.fft.irfft(amp ** 2, n=512, axis=-1)
    correlation /= np.maximum(correlation[..., :1], 1e-30)
    return np.stack([z[..., LAGS].mean(axis=-2) for z in (cepstrum, correlation)], axis=1)


def screen(data, people, views, lags):
    rows = []
    actions = []
    for h in np.unique(people):
        take = people == h
        source = data[0, ~take]
        center = np.median(source, axis=0)
        scale = np.maximum(1e-6, 1.4826 * np.median(np.abs(source-center), axis=0))
        ref = ((source-center)/scale).max(axis=(-2, -1))
        cut = np.quantile(ref, .99, axis=0, method="higher")
        v = ((data[:, take]-center)/scale).reshape(2, sum(take), 2, -1)
        winner = v.argmax(axis=-1)
        alarm = v.max(axis=-1) > cut
        event = np.where(alarm, winner, -1)
        actions.append(event)
        target = (views[take]*len(LAGS)+lags[take]-LAGS[0])[:, None]
        rows.append(dict(person=int(h), clips=int(sum(take)), cut=cut.tolist(),
                         clean_alarms=alarm[0].sum(0).tolist(), detected=alarm[1].sum(0).tolist(),
                         exact=(event[1] == target).sum(0).tolist()))
    rates = {k: np.mean([np.array(r[k])/r["clips"] for r in rows], axis=0).tolist()
             for k in ("clean_alarms", "detected", "exact")}
    passed = rates["exact"][0] >= .8 and rates["clean_alarms"][0] <= .05 and rates["exact"][0]-rates["exact"][1] >= .05
    return dict(rows=rows, rates=rates, passed=passed), np.concatenate(actions, axis=1)


def run(phase):
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    OUT.mkdir(mode=0o700, exist_ok=True)
    assert phase in ("production", "replay")
    start = time.monotonic(), time.process_time()
    assert sha(RAW) == "3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    assert sha(PANEL) == "1be498eecee8adc41a5fb60db64a01da1902c2771727c342d29da1ae894e2624"
    with np.load(PANEL) as m:
        ids, people = m["ids"], m["people"]
    assert len(np.unique(ids)) == 880 and set(people) == {3, 4, 5, 6}
    order = np.argsort(people, kind="stable")
    ids, people = ids[order], people[order]
    raw = np.load(RAW, mmap_mode="r")
    hashes = [hashlib.sha256(f"echo-path-v1:{i}".encode()).digest() for i in ids]
    views = np.array([int.from_bytes(x[:4], "big") % 3 for x in hashes])
    lags = np.array([6 + int.from_bytes(x[4:8], "big") % 19 for x in hashes])
    both = []
    for lo in range(0, len(ids), 8):
        end = min(lo + 8, len(ids))
        clean = raw[ids[lo:end]].astype(float)
        modified = clean.copy()
        for j, (view, lag) in enumerate(zip(views[lo:end], lags[lo:end])):
            modified[j, view, :, lag:] += .5*clean[j, view, :, :-lag]
        both.append(np.stack((descriptors(clean), descriptors(modified))))
    data = np.concatenate(both, axis=1)
    assert data.shape == (2, 880, 2, 3, 19) and np.isfinite(data).all()
    summary, event = screen(data, people, views, lags)
    payload = dict(ids=ids, people=people, view=views, lag=lags, descriptors=data, assigned=event)
    if phase == "production":
        with (OUT/"source.npz").open("xb") as file:
            np.savez_compressed(file, **payload)
        (OUT/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    else:
        assert summary == json.loads((OUT/"summary.json").read_text())
        with np.load(OUT/"source.npz") as file:
            for k, v in payload.items():
                np.testing.assert_equal(v, file[k])
    cost = [time.monotonic()-start[0], time.process_time()-start[1]]
    (OUT/(phase+".json")).write_text(json.dumps(dict(wall_cpu=cost, raw=sha(RAW), panel=sha(PANEL),
                                 code=sha(HERE/"screen.py"), protocol=sha(HERE/"SCREEN.md")), indent=2)+"\n")


if __name__ == "__main__":
    run(sys.argv[1])
