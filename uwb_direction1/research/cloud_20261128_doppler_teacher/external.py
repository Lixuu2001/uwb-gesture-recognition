"""Freeze range-only predictions of short-aperture Doppler width in the public mID source."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat

COMMIT = "b8a3b5beedbb9cbf4bf96c0f83ec08f6c30fb2f2"
PEOPLE = ["BXW6", "CXX", "CXY-TEST1", "DKL-TEST1", "DM", "GHY-TEST1", "HHY"]
ARMS = ["full", "total", "center", "shuffled"]
EPS = 1e-20


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def moments(power):
    freq = np.fft.fftshift(np.fft.fftfreq(power.shape[0]))
    weights = power / power.sum(axis=0).clip(min=EPS)
    mean = freq @ weights
    return np.sqrt(np.sum(weights * (freq[:, None] - mean) ** 2, axis=0))


def observe(path):
    data = loadmat(path, variable_names=["dataAll"])["dataAll"]
    if data.shape != (128, 3, 15, 60) or not np.isfinite(data).all():
        raise ValueError(f"Invalid ADC tensor in {path}")
    ranges = np.fft.fft(data * np.hanning(128)[:, None, None, None], axis=0)[2:25]
    ranges -= ranges.mean(axis=(2, 3), keepdims=True)
    windowed = ranges * np.hanning(15)[None, None, :, None]
    spectrum = np.fft.fftshift(np.fft.fft(windowed, axis=2), axes=2)
    power = np.sum(np.abs(spectrum) ** 2, axis=1)
    profile = power.sum(axis=1)
    np.testing.assert_allclose(profile, 15 * (np.abs(windowed)**2).sum(axis=(1, 2)), rtol=1e-11)
    np.testing.assert_allclose(profile, power[:, ::-1].sum(axis=1), rtol=1e-11)
    total = profile.sum(axis=0)
    if not (total > EPS).all():
        raise ValueError(f"Silent frame in {path}")
    features = np.column_stack((profile.T / total[:, None], np.log(total)))
    return features, moments(power.sum(axis=0))


def design(features):
    center = np.arange(2, 58)
    window = center[:, None] + np.arange(-2, 3)
    ordered = features[:, window, :]
    shuffled = ordered.copy()
    rng = np.random.default_rng(20261029)
    for clip in range(len(features)):
        for i, times in enumerate(window):
            others = np.setdiff1d(np.arange(60), times)
            shuffled[clip, i, [0, 1, 3, 4]] = features[clip, rng.choice(others, 4, replace=False)]
    time_fraction = np.broadcast_to(center / 59, (len(features), len(center)))
    clock = np.stack((time_fraction, time_fraction**2), axis=2)
    arms = [ordered, ordered[:, :, :, -1], features[:, center, :], shuffled]
    return {name: np.concatenate((x.reshape(*clock.shape[:2], -1), clock), axis=-1)
            for name, x in zip(ARMS, arms)}


def predict(train, truth, test):
    x = train.reshape(-1, train.shape[-1])
    y = truth.ravel()
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1
    z = (x - mean) / scale
    bias = y.mean()
    coef = np.linalg.solve(z.T @ z / len(y) + 0.1*np.eye(z.shape[1]), z.T @ (y-bias) / len(y))
    pred = ((test - mean) / scale) @ coef + bias
    return pred, dict(mean=mean, scale=scale, bias=bias, coef=coef)


def execute(root, output):
    start, cpu = time.perf_counter(), time.process_time()
    if subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip() != COMMIT:
        raise ValueError("Unexpected mID source revision")
    output.mkdir(exist_ok=False)
    all_x, all_y, splits, manifest = [], [], [], []
    for person, user in enumerate(PEOPLE):
        for repeat in range(2, 14):
            rel = Path("AuthenRaw/D1") / f"{user}_data_file_128-15" / f"{user}_{repeat}.mat"
            raw = (root/rel).read_bytes()
            blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            expected = subprocess.check_output(["git","-C",root,"rev-parse",f"{COMMIT}:{rel}"],text=True).strip()
            if expected != blob:
                raise ValueError(f"Raw source mismatch {rel}")
            x, y = observe(root/rel)
            manifest.append(dict(path=str(rel), blob=blob, sha256=hashlib.sha256(raw).hexdigest()))
            all_x.append(x)
            all_y.append(y[2:58])
            splits.append(person)
    users = np.array(splits)
    truth = np.stack(all_y)
    x = np.stack(all_x)
    np.savez(output/"signals.npz", profiles=x, widths=truth, users=users)
    arms = design(x)
    for person in range(len(PEOPLE)):
        tr, te = np.nonzero(users != person)[0], np.nonzero(users == person)[0]
        heads, blind = {}, {"test_ids":te, "constant":np.full((len(te), 56), truth[tr].mean())}
        for name, features in arms.items():
            blind[name], state = predict(features[tr], truth[tr], features[te])
            heads.update({name+"_"+k:v for k,v in state.items()})
        np.savez(output/f"fold{person}.npz",train_ids=tr,**heads,**blind)
    write(output/"manifest.json",manifest)
    write(output/"cost.json",dict(wall=time.perf_counter()-start,cpu=time.process_time()-cpu))


def pilot(path, output):
    start, cpu = time.perf_counter(), time.process_time()
    observe(path)
    narrow, broad = np.zeros((15, 1)), np.zeros((15, 1))
    narrow[7] = 2
    broad[[3, 11]] = 1
    assert narrow.sum() == broad.sum() and moments(narrow)[0] == 0
    np.testing.assert_allclose(moments(broad), 4/15)
    wall, used = time.perf_counter()-start, time.process_time()-cpu
    estimate = max(wall, used)*84*3+60
    write(output,dict(wall=wall,cpu=used,projection_seconds=estimate,cap=300,admitted=estimate<300))
    if estimate >= 300:
        raise RuntimeError("Pilot exceeds budget")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["pilot","run"])
    parser.add_argument("source",type=Path)
    parser.add_argument("dest",type=Path)
    args = parser.parse_args()
    if args.mode=="pilot":
        pilot(args.source,args.dest)
    else:
        execute(args.source,args.dest)
