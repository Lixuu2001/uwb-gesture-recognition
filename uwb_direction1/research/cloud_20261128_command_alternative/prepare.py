"""Recover native validation logits and freeze all online proposals without held intents."""
from pathlib import Path
import sys
import tarfile
import numpy as np
import torch
from alternative import calibrate, propose

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'cloud_20261128_command_review'))
import review
from review import IDS, RAW, HOST, TRAINED, previous, jedan, clock, read, sha, write
ROOT = Path('/workspace/uwb-command-alternative')
ARCHIVE = ROOT/'uwb_command_alternatives_v1.tgz'
OLD = previous.PROJECT/'results/cloud_20261128_command_review'


def host_logits(case, h, raw, ids, classes):
    path = HOST/f'case{case}_held{h}'/'host.pt'
    previous.bound(path, f'case{case}_held{h}/host.pt', 'cloud_20261128_inspector_transport')
    cfg = previous.config()
    net = previous.MultiViewOSRNet(cfg, len(classes))
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
    return previous.extract(net, previous.dataset(raw, ids), cfg, 'cpu')[1]


def main():
    ROOT.mkdir(exist_ok=True)
    (ROOT/'prepare.lock').touch(exist_ok=False)
    old = read(OLD/'FREEZE.json')
    pins = read(previous.PROJECT/'results/cloud_20261128_registration_transport/AUDIT.json')['members']
    assert sha(IDS) == old['inputs']['ids'] and sha(RAW) == old['inputs']['raw']
    with np.load(IDS) as f:
        ids, users = f['ids'], f['users']
    assert set(users) == set(range(1, 7)) and len(set(ids)) == len(ids) == 6900
    raw = np.load(RAW, mmap_mode='r')
    jedan.init()
    source = read(OLD/'SOURCE_PILOT.json')['ids']
    assert len(source) == 96 and set(source) <= set(ids[users == 3])
    t = clock()
    q = review.Host(1)
    x = raw[source]
    z, m = q.checkpoint(x)
    d = jedan.extract(q.det, jedan.maps(x, np.arange(len(x))).numpy(), np.arange(len(x)))[0]
    pred = q.base[z.argmax(1)]
    active = (pred != 11) & (m >= 0)
    cut = calibrate(pred[active], d[active], q.base)
    suggested = propose(pred[active], d[active], q.base, cut)
    assert (suggested >= 0).sum() <= active.sum()//10
    pilot = dict(ids=source, source_person=3, active=int(active.sum()), wall_cpu=(clock()-t).tolist())
    write(ROOT/'pilot.json', pilot)
    start = clock()
    files = ['pilot.json']
    costs = []
    for c in range(2, 6):
        for h in range(1, 7):
            t = clock()
            name = f'case{c}_held{h}'
            host = HOST/name/'production.npz'
            previous.bound(host, name+'/production.npz', 'cloud_20261128_inspector_transport')
            det = TRAINED/name/'detector.npz'
            routing = TRAINED/name/'routing.npz'
            assert sha(det) == pins[name+'/detector.npz'] and sha(routing) == pins[name+'/routing.npz']
            queue = review.ROOT/(name+'.npz')
            assert sha(queue) == old['files'][queue.name]
            with np.load(host) as p, np.load(det) as de, np.load(queue) as f, np.load(routing) as route:
                ca, te, tr, classes = p['calibration'], p['test'], p['train'], p['known']
                for x1, x2 in [(ca,route['validation']), (te,route['test']), (tr,route['train']),
                               (classes,f['base']), (classes,route['classes']), (te,ids[users==h])]:
                    np.testing.assert_array_equal(x1,x2)
                assert set(ca) <= set(ids[users==h%6+1]) and set(tr) <= set(ids[~np.isin(users,[h,h%6+1])])
                cal_logits = host_logits(c,h,raw,ca,classes)
                cal_pred = classes[cal_logits.argmax(1)]
                n = len(ca)
                cal_active = (cal_pred!=11) & (de['scores'][:n]>=de['cut'])
                dist = de['d'][:n][cal_active]
                issued = cal_pred[cal_active]
                threshold = calibrate(issued, dist, classes)
                native = route['decisions'][0,:,0]
                active = (native>=0) & (native!=11)
                np.testing.assert_array_equal(te[active], f['ids'])
                np.testing.assert_array_equal(native[active], f['pred'])
                np.testing.assert_array_equal(de['d'][n:][active], f['dist'])
                proposal = propose(f['pred'], f['dist'], classes, threshold)
                runner_scores = np.where((classes!=11) & (classes!=f['pred'][:,None]), f['logits'], -np.inf)
                outfile = ROOT/(name+'.npz')
                np.savez_compressed(outfile, train=tr, calibration=ca, cal_logits=cal_logits,
                    cal_active=cal_active, cal_dist=dist, cal_issued=issued, threshold=threshold,
                    classes=classes, ids=te, native=native, active=active, proposal=proposal,
                    closest=classes[f['dist'].argmin(1)], runner=classes[runner_scores.argmax(1)])
                files.append(outfile.name)
                costs.append(dict(case=c,person=h,wall_cpu=(clock()-t).tolist()))
    write(ROOT/'freeze.json', dict(protocol=sha(HERE/'PROTOCOL.md'), adapter=sha(HERE/'alternative.py'),
          worker=sha(Path(__file__)), inputs=old['inputs'], files={n:sha(ROOT/n) for n in files},
          costs=costs, wall_cpu=(clock()-start).tolist()))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for name in files+['freeze.json']:
            tar.add(ROOT/name, arcname=name)


if __name__ == '__main__':
    main()
