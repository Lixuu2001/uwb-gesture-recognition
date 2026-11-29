"""Freeze source references and unlabelled deployment observations before evaluation."""
import hashlib
from pathlib import Path
import resource
import sys
import tarfile
import numpy as np
import torch
from scipy.optimize import minimize
from mixture import histogram, observations, project, reference, views

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'cloud_20261128_command_review'))
from review import IDS, RAW, HOST, TRAINED, clock, jedan, previous, read, sha, write
from prefix_worker import Host, Inspector

ROOT = Path('/workspace/uwb-open-prevalence')
FAMILY = Path('/workspace/uwb-family-feedback')
RESULTS = previous.PROJECT/'results'
ARCHIVE = ROOT/'open_prevalence_v1.tgz'


class Receiver(Host):
    def __init__(self, key, pins):
        path = HOST/key/'host.pt'
        previous.bound(path, key+'/host.pt', 'cloud_20261128_inspector_transport')
        self.cfg = previous.config()
        state = torch.load(path, map_location='cpu', weights_only=True)
        self.model = previous.MultiViewOSRNet(self.cfg, 6)
        self.model.load_state_dict(state['model'])
        self.bank = {}
        for k,(weights,phi,sigma) in state['bank'].items():
            head = Inspector(self.cfg.dim*2, self.cfg.inspector_hidden, self.cfg.inspector_latent, self.cfg.inspector_dropout)
            head.load_state_dict(weights)
            self.bank[k] = head.eval(), phi, sigma
        directory = TRAINED/key
        for name in ('best.pt', 'routing.npz', 'detector.npz'):
            assert sha(directory/name) == pins[key+'/'+name]
        self.det = jedan.Detector()
        self.det.load_state_dict(torch.load(directory/'best.pt', map_location='cpu', weights_only=True))
        with np.load(directory/'detector.npz') as d:
            self.center, self.scale, self.cut = d['center'], d['scale'], float(d['cut'])


def check_solver(obs, cuts, ref):
    for y, s in zip(views(histogram(obs,cuts)), views(ref)):
        w = project(y,s)
        assert min(w)>=0 and abs(sum(w)-1)<1e-10
        obj = lambda a: ((a@s-y)**2).sum()
        fit = minimize(obj, np.full(3,1/3), method='SLSQP', bounds=[(0,1)]*3,
                       constraints=[dict(type='eq', fun=lambda a:a.sum()-1)], tol=1e-12)
        assert fit.success and abs(obj(w)-fit.fun)<1e-8


def cell(case, h, data, raw, pins, family, pilot=False):
    start = clock()
    key = f'case{case}_held{h}'
    receiver = Receiver(key,pins)
    path = FAMILY/(key+'.npz')
    assert sha(path)==family[path.name]
    ids, people = data['ids'], data['users']
    source = ~np.isin(people,[h,h%6+1])
    source_ids, source_people, source_labels = ids[source], people[source], data['labels'][source]
    with np.load(path) as f, np.load(TRAINED/key/'routing.npz') as r, np.load(TRAINED/key/'detector.npz') as d:
        cal, held, base, novel = f['validation'], f['ids'], f['base'], r['novel']
        assert set(cal)<=set(ids[people==h%6+1]) and set(f['train'])<=set(source_ids)
        for a,b in ((cal,r['validation']),(held,r['test']),(base,r['classes']),(held,ids[people==h]),(f['train'],r['train'])):
            np.testing.assert_array_equal(a,b)
        assert novel.shape==(2,3) and len(set(np.r_[base,novel.ravel()]))==12
        val_margin, held_margin = np.split(d['scores']-float(d['cut']), [len(cal)])
        vz, hz = f['vz'], f['logits']
        np.testing.assert_array_equal(f['vs'], (val_margin<0)|(base[vz.argmax(1)]==11))
        pred = base[hz.argmax(1)]
        np.testing.assert_array_equal(f['native'], np.where((held_margin>=0)&(pred!=11),pred,-1))
    check = np.linspace(0,len(cal)-1,6,dtype=int)
    z,m = receiver.checkpoint(raw[cal[check]])
    np.testing.assert_allclose(z,vz[check],atol=1e-4,rtol=1e-4)
    np.testing.assert_allclose(m,val_margin[check],atol=1e-4,rtol=1e-4)
    if pilot:
        return dict(validation_ids=cal[check].tolist(), wall_cpu=(clock()-start).tolist(),
                    max_margin_difference=float(np.abs(m-val_margin[check]).max()))
    id_to_row = {v:i for i,v in enumerate(ids)}
    val_y = data['labels'][[id_to_row[i] for i in cal]]
    assert np.isin(val_y,base).all()
    active = val_y!=11
    val_obs = observations(vz,val_margin)
    src_ids, src_y = [], []
    for person in sorted(set(source_people)):
        for k in np.unique(np.r_[novel.ravel(),11]):
            group = source_ids[(source_people==person)&(source_labels==k)]
            chosen = sorted(group,key=lambda i:hashlib.sha256(f'prevalence-reference-v1/{i}'.encode()).digest())[:12]
            src_ids.extend(chosen)
            src_y.extend([k]*len(chosen))
    src_ids, src_y = np.array(src_ids), np.array(src_y)
    src_obs = np.concatenate([observations(*receiver.checkpoint(raw[batch])) for batch in np.array_split(src_ids,(len(src_ids)+31)//32)])
    idle = src_obs[src_y==11]
    assert len(idle)>0 and set(src_ids).isdisjoint(cal) and set(src_ids).isdisjoint(held)
    params = []
    for role in range(2):
        proxies = novel[role][novel[role]!=11]
        parts = [val_obs[active], idle, src_obs[np.isin(src_y,proxies)]]
        cuts, components, rates = reference(parts)
        check_solver(val_obs[::7],cuts,components)
        params.append((cuts,components,rates))
    cuts,components,rates = map(np.stack,zip(*params))
    return dict(ids=held, obs=observations(hz,held_margin), base=base, novel=novel, val_ids=cal[active],
                val_obs=val_obs[active], src_ids=src_ids, src_labels=src_y, src_obs=src_obs,
                cuts=cuts, components=components, rates=rates)


def run(mode):
    resource.setrlimit(resource.RLIMIT_CPU,(900,900))
    ROOT.mkdir(exist_ok=True)
    jedan.init()
    tick = clock()
    pins = read(RESULTS/'cloud_20261129_unknown_discovery/FREEZE.json')['pins']
    assert sha(RAW)==pins['raw'] and sha(IDS)==pins['ids']
    raw = np.load(RAW,mmap_mode='r')
    family = read(RESULTS/'cloud_20261129_family_feedback/FREEZE.json')['files']
    model_pins = read(RESULTS/'cloud_20261128_registration_transport/AUDIT.json')['members']
    files, costs = [], []
    with np.load(IDS) as data:
        assert set(data['users'])==set(range(1,7)) and len(set(data['ids']))==6900
        if mode=='pilot':
            write(ROOT/'pilot.json',cell(2,1,data,raw,model_pins,family,True))
            return
        assert mode in ('prepare','replay') and (ROOT/'pilot.json').exists()
        for case in range(2,6):
            for h in range(1,7):
                t = clock()
                values = cell(case,h,data,raw,model_pins,family)
                dest = ROOT/f'case{case}_held{h}.npz'
                if mode=='prepare':
                    with dest.open('xb') as fp:
                        np.savez_compressed(fp,**values)
                else:
                    with np.load(dest) as original:
                        assert set(original)==set(values)
                        for k in values: np.testing.assert_array_equal(original[k],values[k])
                costs.append((clock()-t).tolist())
                files.append(dest)
    summary = dict(wall_cpu=(clock()-tick).tolist(), cells=costs)
    if mode=='prepare':
        write(ROOT/'production.json',summary)
        return
    write(ROOT/'replay.json',summary)
    files += [ROOT/n for n in ('pilot.json','production.json','replay.json')]
    write(ROOT/'FREEZE.json',dict(files={p.name:sha(p) for p in files}, pins=pins,
          code={n:sha(HERE/n) for n in ('PROTOCOL.md','campaign.py','mixture.py','release.py')}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for p in files+[ROOT/'FREEZE.json']:tar.add(p,arcname=p.name)


if __name__=='__main__':run(sys.argv[1])
