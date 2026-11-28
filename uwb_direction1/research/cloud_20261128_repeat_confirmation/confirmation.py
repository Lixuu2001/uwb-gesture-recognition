"""Selective repeat confirmation for the archived case-2 command endpoint."""
from pathlib import Path
import hashlib
import json
import resource
import sys
import tarfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ROOT = Path('/workspace/uwb-repeat-confirm/sixfold')
ARCHIVE = ROOT / 'uwb_selective_confirmation_case2_v1.tgz'
ARMS = ('native', 'strict', 'matched', 'selective', 'always')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def pairs(ids, labels, person):
    groups = []
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        rows = rows[np.argsort(ids[rows])]
        rng = np.random.default_rng(np.random.SeedSequence([20261128, person, int(label)]))
        ordered = rng.permutation(rows)
        groups.append(ordered[:len(ordered)//2*2].reshape(-1, 2))
    selected = np.concatenate(groups)
    assert len(set(ids[selected].ravel())) == selected.size
    np.testing.assert_array_equal(labels[selected[:, 0]], labels[selected[:, 1]])
    return selected


def policies(cmd, margin, pair, high, matched):
    i, j = pair.T
    first = cmd[i]
    accepted = first >= 0
    weak = accepted & (margin[i] < high)
    consistent = first == cmd[j]
    keep = [accepted, accepted & ~weak, accepted & (margin[i] >= matched),
            accepted & (~weak | consistent), accepted & consistent]
    requests = np.zeros((len(i), len(ARMS)), dtype=bool)
    requests[:, 3], requests[:, 4] = weak, accepted
    return np.column_stack([np.where(k, first, -1) for k in keep]), requests


def calibrate(cmd, margin, pair, labels):
    high = float(np.median(margin[cmd >= 0]))
    pred, _ = policies(cmd, margin, pair, high, 0)
    first = pair[:, 0]
    wrong = (cmd[first] >= 0) & (cmd[first] != labels[first])
    target = int(((pred[:, 3] >= 0) & wrong).sum())
    levels = np.r_[0., np.nextafter(np.unique(margin[first][cmd[first] >= 0]).astype('float64'), np.inf)]
    for level in levels:
        if np.count_nonzero(wrong & (margin[first] >= level)) <= target:
            return high, float(level), target
    raise AssertionError('no feasible single-attempt cutoff')


def prepare():
    sys.path.insert(0, str(HERE.parent/'cloud_20261128_early_open'))
    from prefix_worker import Host, IDS, RAW, TRAINED, HOST, previous, jedan

    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT/'prepare.lock').touch(exist_ok=False)
    tick, cpu = time.monotonic(), time.process_time()
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
    inputs = read(PROJECT/'results/cloud_20261128_registration_transport/PILOT.json')['inputs']
    assert digest(IDS) == inputs['ids'] and digest(RAW) == inputs['raw']
    with np.load(IDS) as f:
        ids, people = f['ids'], f['users']
    assert len(set(ids)) == len(ids) == 6900 and set(people) == set(range(1, 7))
    raw = np.load(RAW, mmap_mode='r')
    files = []
    settings = []
    jedan.init()
    for h in range(1, 7):
        name = f'case2_held{h}'
        val = h % 6 + 1
        host = Host(h)
        src = HOST/name/'production.npz'
        previous.bound(src, name+'/production.npz', 'cloud_20261128_inspector_transport')
        with np.load(src) as p, np.load(TRAINED/name/'detector.npz') as d:
            cal, test = p['calibration'], p['test']
            pos = np.flatnonzero(people == val)
            with np.load(IDS) as f:
                labels = f['labels'][pos]
            known = np.isin(labels, host.base)
            y = labels[known]
            np.testing.assert_array_equal(cal, ids[pos][known])
            np.testing.assert_array_equal(test, ids[people == h])
            assert set(p['train']).isdisjoint(set(cal) | set(test))
            assert set(p['train']) <= set(ids[~np.isin(people, [h,val])])
            np.testing.assert_array_equal(p['known'], host.base)
            margins = d['scores'].astype('float64') - float(d['cut'])
            held_top = p['pred']
        cal_m, held_m = np.split(margins, [len(cal)])
        top = []
        for start in range(0, len(cal), 32):
            _, logits = host.classifier(raw[cal[start:start+32]])
            top.extend(host.base[logits.argmax(1)])
        cal_cmd = np.where((cal_m >= 0) & (np.asarray(top) != 11), top, -1)
        held_cmd = np.where((held_m >= 0) & (held_top != 11), held_top, -1)
        with np.load(TRAINED/name/'routing.npz') as archive:
            native = archive['decisions'][0, :, 0]
            np.testing.assert_array_equal(held_cmd, np.where(native == 11, -1, native))
        assert np.isfinite(margins).all()
        pair = pairs(cal, y, val)
        high, matched, target = calibrate(cal_cmd, cal_m, pair, y)
        sample = ROOT/f'fold{h}.npz'
        np.savez_compressed(sample, ids=test, cmd=held_cmd, margin=held_m, base=host.base,
                            cal=cal, cal_cmd=cal_cmd, cal_margin=cal_m, cal_pairs=cal[pair],
                            high=high, matched=matched)
        settings.append(dict(held=h, validation=val, high=high, matched=matched,
                             calibration_pairs=len(pair), calibration_error_budget=target))
        files.append(sample)
    write(ROOT/'freeze.json', dict(settings=settings, files={p.name:digest(p) for p in files},
          inputs=inputs, code=digest(Path(__file__)), protocol=digest(HERE/'PROTOCOL.md'),
          cpu_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick))
    assert time.monotonic()-tick < 900
    with tarfile.open(ARCHIVE, 'x:gz') as archive:
        for p in [*files, ROOT/'freeze.json']:
            archive.add(p, arcname=p.name)


def metrics(outputs, requests, y, base):
    idle = y == 11
    known = np.isin(y, base) & ~idle
    unknown = ~np.isin(y, base)
    result = {}
    for j,name in enumerate(ARMS):
        active = outputs[:, j] >= 0
        correct = active & (y == outputs[:, j])
        wrong = active & ~correct
        ask = requests[:, j]
        def rate(event, group):
            return float(event[group].mean()) if group.any() else None
        result[name] = dict(correct_known=rate(correct, known),wrong_known=rate(wrong, known),
                            unknown_false=rate(active, unknown),idle_false=rate(active, idle),
                            request_rate=float(ask.mean()),asks=int(ask.sum()),
                            correct_per_request=rate(correct, ask),wrong_per_request=rate(wrong, ask))
    return result


def score():
    sys.path.insert(0, str(HERE.parent/'cloud_20261128_early_open'))
    from prefix_worker import IDS
    receipt = read(ROOT/'PRIVATE_READBACK.json')
    freeze = read(ROOT/'freeze.json')
    assert receipt['owner_only'] and receipt['raw_readback_verified'] and digest(ARCHIVE)==receipt['sha256']
    assert freeze['code']==digest(Path(__file__)) and freeze['protocol']==digest(HERE/'PROTOCOL.md')
    with tarfile.open(ARCHIVE) as archive:
        for name,sha in {**freeze['files'],'freeze.json':digest(ROOT/'freeze.json')}.items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest()==sha==digest(ROOT/name)
    assert digest(IDS)==freeze['inputs']['ids']
    (ROOT/'score_once.lock').touch(exist_ok=False)
    tick, cpu = time.monotonic(), time.process_time()
    with np.load(IDS) as f:
        ids, people, labels=f['ids'], f['users'], f['labels']
    rows=[]
    for h in range(1,7):
        test=people==h
        with np.load(ROOT/f'fold{h}.npz') as f:
            np.testing.assert_array_equal(f['ids'],ids[test])
            y=labels[test]
            pair=pairs(ids[test],y,h)
            truth=y[pair[:,0]]
            out,req=policies(f['cmd'],f['margin'],pair,f['high'],f['matched'])
            np.savez_compressed(ROOT/f'pairs{h}.npz',pair_ids=ids[test][pair],outputs=out,requests=req,truth=truth)
            rows.append(dict(person=h,n=len(pair),dropped=int(test.sum()-pair.size),
                        support=np.bincount(truth,minlength=12).tolist(),arms=metrics(out,req,truth,f['base'])))
    means={}
    for arm in ARMS:
        means[arm]={}
        for key in rows[0]['arms'][arm]:
            vals=[r['arms'][arm][key] for r in rows if r['arms'][arm][key] is not None]
            means[arm][key]=sum(vals) if key=='asks' else float(np.mean(vals)) if vals else None
    candidate, comp=means['selective'],means['matched']
    diffs={k:candidate[k]-comp[k] for k in ('correct_known','wrong_known','unknown_false','idle_false')}
    wins=sum(r['arms']['selective']['correct_known']>r['arms']['matched']['correct_known'] for r in rows)
    checks=dict(correct=diffs['correct_known']>=.02,wins=wins>=4,
                risk=all(diffs[k]<=.01 for k in ('wrong_known','unknown_false','idle_false')),
                burden=candidate['request_rate']<=.20,
                recovered=candidate['correct_known']>means['strict']['correct_known'])
    write(ROOT/'SUMMARY.json',dict(arms=ARMS,rows=rows,means=means,differences=diffs,wins=wins,
          checks=checks,passed=all(checks.values()),score_cpu_seconds=time.process_time()-cpu,
          score_wall_seconds=time.monotonic()-tick))


if __name__=='__main__':
    {'prepare':prepare, 'score':score}[sys.argv[1]]()
