from pathlib import Path
import resource
import sys
import tarfile
import numpy as np
from family_hint import attach, proposals, temperature, thresholds

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'cloud_20261128_command_alternative'))
from prepare import IDS, RAW, HOST, TRAINED, clock, host_logits, jedan, previous, read, sha, write
RESULTS = previous.PROJECT/'results'
ROOT = Path('/workspace/uwb-family-feedback')
ARCHIVE = ROOT/'family_feedback_v1.tgz'
ALT = Path('/workspace/uwb-command-alternative')


def run():
    ROOT.mkdir(exist_ok=True, mode=0o700)
    (ROOT/'prepare.lock').touch(exist_ok=False)
    resource.setrlimit(resource.RLIMIT_CPU, (900, 900))
    jedan.init()
    old = read(RESULTS/'cloud_20261128_command_alternative/FREEZE.json')
    pin = read(RESULTS/'cloud_20261128_registration_transport/AUDIT.json')['members']
    assert sha(IDS) == old['inputs']['ids'] and sha(RAW) == old['inputs']['raw']
    with np.load(IDS) as data:
        ids, people = data['ids'], data['users']
    assert len(set(ids)) == len(ids) == 6900 and set(people) == set(range(1, 7))
    raw = np.load(RAW, mmap_mode='r')
    start = clock()
    for case in range(2, 6):
        for h in range(1, 7):
            cell = f'case{case}_held{h}'
            then = clock()
            path = ALT/(cell+'.npz')
            det = TRAINED/cell/'detector.npz'
            prod = HOST/cell/'production.npz'
            previous.bound(prod, cell+'/production.npz', 'cloud_20261128_inspector_transport')
            assert sha(path) == old['files'][path.name] and sha(det) == pin[cell+'/detector.npz']
            with np.load(path) as f, np.load(det) as d, np.load(prod) as p:
                base, test, cal, train = f['classes'], f['ids'], f['calibration'], f['train']
                for x, y in [(p['known'], base), (p['train'], train), (p['test'], test),
                             (p['calibration'], cal), (test, ids[people == h])]:
                    np.testing.assert_array_equal(x, y)
                assert set(cal) <= set(ids[people == h%6+1])
                assert set(train) <= set(ids[~np.isin(people, [h, h%6+1])])
                vz = f['cal_logits']
                vd, td = np.split(d['d'], [len(cal)])
                vs = ~f['cal_active']
                silent = ~f['active']
                native = np.where(silent, -1, f['native'])
                np.testing.assert_equal(vs, (base[vz.argmax(1)] == 11) | (d['scores'][:len(cal)] < d['cut']))
                if case == 2 and h == 1:
                    t = clock()
                    for _ in range(10):
                        temp = temperature(vd)
                        names, confidence = proposals(base, vz, vd, temp)
                        attach(cal, vs, names, confidence, thresholds(confidence, vs))
                    write(ROOT/'pilot.json', dict(person=h%6+1, validation_rows=len(cal), repetitions=10,
                         wall_cpu=(clock()-t).tolist()))
                scale = temperature(vd)
                cuts = thresholds(proposals(base, vz, vd, scale)[1], vs)
                z = host_logits(case, h, raw, test, base)
                np.testing.assert_equal(base[z.argmax(1)], p['pred'])
                np.testing.assert_equal(native, np.where((p['pred'] != 11) & (d['scores'][len(cal):] >= d['cut']), p['pred'], -1))
                t = clock()
                names, conf = proposals(base, z, td, scale)
                online, matched = attach(test, silent, names, conf, cuts)
                overhead = clock()-t
                np.savez_compressed(ROOT/path.name, ids=test, validation=cal, train=train, base=base, native=native,
                    vz=vz, vd=vd, vs=vs, logits=z, distances=td, scale=scale, cuts=cuts, online=online, matched=matched,
                    overhead=overhead, total=clock()-then)
            print(cell, flush=True)
    files = sorted(ROOT.glob('case*.npz')) + [ROOT/'pilot.json']
    assert len(files) == 25
    write(ROOT/'FREEZE.json', dict(files={f.name:sha(f) for f in files}, ids=sha(IDS),
        code={n:sha(HERE/n) for n in ['PROTOCOL.md','campaign.py','family_hint.py']}, wall_cpu=(clock()-start).tolist()))
    with tarfile.open(ARCHIVE, 'x:gz') as tar:
        for f in files+[ROOT/'FREEZE.json']:
            tar.add(f, arcname=f.name)


if __name__ == '__main__':
    run()
