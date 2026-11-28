"""Replay a causal command-emission module after the frozen X4 recognizer."""
from pathlib import Path
import resource
import sys
import tarfile
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'cloud_20261128_early_open'))
from prefix_worker import Host, IDS, RAW, TRAINED, previous, jedan, sha, read, write, clock

ROOT = Path('/workspace/uwb-event-rearm')
ARMS = ('timer','abstention','permanent','motion')
TICKS = np.arange(4,180,5)
ARCHIVE = ROOT/'uwb_event_rearm_six_inputs_v1.tgz'


def energy(frames):
    a = frames.astype('float64')
    diff = np.sqrt(np.mean(np.diff(a,axis=1)**2,axis=2))
    scale = np.maximum(1e-8,np.sqrt(np.mean(a[:,:-1]**2,axis=2)))
    return np.median(diff/scale,axis=0)


def sequences(ids, y, person, base, pilot):
    pools = {}
    for c in np.unique(y):
        rng = np.random.default_rng(np.random.SeedSequence([20261128,person,int(c),44]))
        pools[int(c)] = rng.permutation(np.sort(ids[y==c]))
    active = sorted((set(base)-{11}) & set(pools))
    same, different, negative = [], [], []
    for k,c in enumerate(active):
        rows = pools[c]
        same.extend(rows[:8].reshape(4,2))
        different.extend(zip(rows[8:12], pools[active[(k+1)%len(active)]][12:16]))
    for c in sorted(set(pools)-set(active)):
        negative.extend(pools[c][:8].reshape(4,2))
    pairs = np.array([same[0],different[0],negative[0]] if pilot else same+different+negative)
    warm = pools[0][8:8+len(pairs)]
    result = np.column_stack([warm,pairs])
    assert len(set(result.ravel()))==result.size
    return result


def decode(cmd, raw_energy, cutoff):
    releases = np.full((4,len(cmd)),-1,int)
    locked = dict.fromkeys(ARMS,-1)
    run, last, prior, silent, quiet = 0, -1000, -1, 0, 0
    for i,(end,c) in enumerate(zip(TICKS,cmd)):
        for e in raw_energy[end-4:end+1]:
            quiet = quiet+1 if e<=cutoff else 0
            if quiet>=5:
                locked['motion']=-1
        silent = silent+1 if c<0 else 0
        if silent>=2:
            locked['abstention']=-1
        if c>=0:
            run = run+1 if c==prior else 1
        else:
            run = 0
        prior = c
        if run<2 or end-last<=15:
            continue
        last, run = end, 0
        for j,key in enumerate(ARMS):
            if c!=locked[key]:
                releases[j,i]=c
                if key!='timer':
                    locked[key]=c
                if key=='motion':
                    quiet=0
    return releases


def replay(h,pilot,raw,ids,people):
    start=clock()
    person=3 if pilot else h
    host=Host(h)
    source=~np.isin(people,[h,h%6+1])
    with np.load(IDS) as manifest:
        y_source=manifest['labels'][source]
        y_person=manifest['labels'][people==person]
    train=ids[source]
    cal=np.concatenate([np.sort(train[(people[source]==u)&(y_source==c)])[:8]
                        for u in np.unique(people[source]) for c in host.base if c!=11])
    with np.load(TRAINED/f'case2_held{h}/routing.npz') as output:
        assert set(cal)<=set(output['train'])
        expected={int(k):int(v) for k,v in zip(output['test'],output['decisions'][0,:,0])}
        if not pilot:
            np.testing.assert_array_equal(ids[people==h],output['test'])
    cutoff=np.quantile(np.concatenate([energy(raw[row]) for row in cal]),.25)
    triplets=sequences(ids[people==person],y_person,person,host.base,pilot)
    cmds=[]; margins=[]; tops=[]; energies=[]; decisions=[]
    for warm,first,second in triplets:
        stream=np.concatenate([raw[warm],raw[first],raw[second]],axis=1)
        signal=energy(stream)[89:]
        assert signal.shape==(180,)
        windows=np.stack([stream[:,t+1:t+91] for t in TICKS])
        np.testing.assert_array_equal(windows[17],raw[first])
        np.testing.assert_array_equal(windows[-1],raw[second])
        top=[]; margin=[]
        for k in range(0,len(windows),32):
            z,m=host.checkpoint(windows[k:k+32])
            top.extend(host.base[z.argmax(1)])
            margin.extend(m)
        c=np.where((np.array(margin)>=0)&(np.array(top)!=11),top,-1)
        if not pilot:
            np.testing.assert_array_equal(c[[17,-1]],[(-1 if expected[j]==11 else expected[j]) for j in (first,second)])
        releases=decode(c,signal,cutoff)
        cmds.append(c); margins.append(margin); tops.append(top); energies.append(signal); decisions.append(releases)
    np.savez_compressed(ROOT/('pilot.npz' if pilot else f'fold{h}.npz'),ids=triplets,
                        calibration_ids=cal,base=host.base,cmd=cmds,margin=margins,top=tops,
                        energy=energies,release=decisions,cutoff=cutoff)
    return dict(person=person,sequences=len(triplets),windows=len(triplets)*len(TICKS),
                calibration_frames=len(cal)*89,wall_cpu=(clock()-start).tolist())


def main(mode):
    ROOT.mkdir(exist_ok=True)
    (ROOT/f'{mode}.lock').touch(exist_ok=False)
    resource.setrlimit(resource.RLIMIT_CPU,(900,900))
    start=clock()
    inputs=read(previous.PROJECT/'results/cloud_20261128_registration_transport/PILOT.json')['inputs']
    assert sha(IDS)==inputs['ids'] and sha(RAW)==inputs['raw']
    with np.load(IDS) as f:
        ids,people=f['ids'],f['users']
    assert len(ids)==len(set(ids))==6900 and set(people)==set(range(1,7))
    raw=np.load(RAW,mmap_mode='r')
    jedan.init()
    if mode=='pilot':
        write(ROOT/'pilot.json',replay(1,True,raw,ids,people))
        return
    assert mode=='prepare' and read(ROOT/'pilot.json')['sequences']==3
    costs=[replay(h,False,raw,ids,people) for h in range(1,7)]
    elapsed=clock()-start
    assert max(elapsed)<900
    files=[ROOT/f'fold{h}.npz' for h in range(1,7)]+[ROOT/'pilot.npz',ROOT/'pilot.json']
    write(ROOT/'freeze.json',dict(inputs=inputs,file_hashes={p.name:sha(p) for p in files},
        costs=costs,total_wall_cpu=elapsed.tolist(),protocol=sha(HERE/'PROTOCOL.md'),worker=sha(Path(__file__))))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for p in files+[ROOT/'freeze.json']:tar.add(p,arcname=p.name)


if __name__=='__main__':
    main(sys.argv[1])
