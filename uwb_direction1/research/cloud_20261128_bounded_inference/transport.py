"""Prospective case-3 comparison of both mathematically admissible orders."""
import hashlib
import resource
import sys
import tarfile
import numpy as np
import torch
from benchmark import HERE,ROOT,TRAINED,IDS,RAW,Host,previous,jedan,anomaly_scores,conditional,validate,clock,sha,read,write
from prefix_worker import HOST,Inspector

OUT=ROOT.parent/'case3'
ARCHIVE=OUT/'uwb_bounded_inference_case3_v1.tgz'


class CaseThree(Host):
    def __init__(self,h):
        name=f'case3_held{h}'
        src=HOST/name/'host.pt'
        previous.bound(src,name+'/host.pt','cloud_20261128_inspector_transport')
        self.cfg=previous.config()
        state=torch.load(src,map_location='cpu',weights_only=True)
        self.model=previous.MultiViewOSRNet(self.cfg,6)
        self.model.load_state_dict(state['model'])
        self.bank={}
        for k,(weights,phi,sigma) in state['bank'].items():
            head=Inspector(self.cfg.dim*2,self.cfg.inspector_hidden,self.cfg.inspector_latent,self.cfg.inspector_dropout)
            head.load_state_dict(weights)
            self.bank[k]=head.eval(),phi,sigma
        folder=TRAINED/name
        pins=read(previous.PROJECT/'results/cloud_20261128_registration_transport/AUDIT.json')['members']
        for fn in ['best.pt','routing.npz','detector.npz']:
            assert sha(folder/fn)==pins[name+'/'+fn]
        with np.load(folder/'routing.npz') as f:
            self.base=f['classes']
        self.det=jedan.Detector()
        self.det.load_state_dict(torch.load(folder/'best.pt',weights_only=True))
        with np.load(folder/'detector.npz') as f:
            self.center,self.scale,self.cut=f['center'],f['scale'],float(f['cut'])


def reverse(host,x):
    feat,z=host.classifier(x)
    k=z.argmax(1)
    if host.base[k[0]]==11:
        return -1,1
    native=-anomaly_scores(host.bank,list(range(3)),feat,k,host.cfg,'cpu')
    assert np.isfinite(native).all() and (native<=0).all()
    upper=jedan.combine(np.c_[native,np.zeros(len(x))],host.center,host.scale)[0,1]-host.cut
    if upper < -1e-8:
        return -1,2
    ii=np.array([0])
    _,re,ed=jedan.extract(host.det,jedan.maps(x,ii).numpy(),ii)
    score=jedan.combine(np.c_[native,-(.2*ed+.8*re)],host.center,host.scale)[0,1]
    return int(host.base[k[0]]) if score>=host.cut else -1,0


def replay(host,x,mode):
    cmd=np.empty(len(x),int)
    skips=np.zeros(len(x),np.int8)
    tick=clock()
    for i in range(len(x)):
        item=x[i:i+1]
        if mode=='reverse':
            cmd[i],skips[i]=reverse(host,item)
        else:
            pred,upper=conditional(host,item)
            cmd[i],skips[i]=pred[0],int(upper[0]<-1e-8)
    return cmd,skips,(clock()-tick).tolist()


def run():
    assert read(ROOT/'SUMMARY.json')['passed']
    OUT.mkdir(exist_ok=True)
    (OUT/'run.lock').touch(exist_ok=False)
    start=clock()
    resource.setrlimit(resource.RLIMIT_CPU,(600,600))
    jedan.init()
    pins=read(ROOT/'freeze.json')['inputs']
    assert sha(IDS)==pins['ids'] and sha(RAW)==pins['raw']
    with np.load(IDS) as f:
        people,ids=f['users'],f['ids']
    raw=np.load(RAW,mmap_mode='r')
    files=[];times={}
    for h in range(1,7):
        host=CaseThree(h)
        validate(host)
        with np.load(TRAINED/f'case3_held{h}/routing.npz') as f:
            tests=f['test'];expected=f['decisions'][0,:,0];warm=f['train'][:1]
        np.testing.assert_array_equal(tests,ids[people==h])
        assert warm[0] in ids[~np.isin(people,[h,h%6+1])]
        inputs=raw[tests]
        order=['bound','reverse'] if h%2 else ['reverse','bound']
        for mode in order:replay(host,raw[warm],mode)
        arrays=dict(ids=tests,base=host.base,expected=np.where(expected==11,-1,expected))
        times[h]=[]
        for i,mode in enumerate(order+order[::-1]):
            cmd,skip,dt=replay(host,inputs,mode)
            j=1 if i<2 else 2
            arrays[f'{mode}{j}_cmd']=cmd
            arrays[f'{mode}{j}_skip']=skip
            times[h].append(dict(mode=mode,wall_cpu=dt))
        file=OUT/f'fold{h}.npz'
        np.savez_compressed(file,**arrays)
        files.append(file)
    elapsed=(clock()-start).tolist()
    assert elapsed[0]<750 and elapsed[1]<600
    write(OUT/'freeze.json',dict(times=times,wall_cpu=elapsed,worker=sha(Path(__file__)),
          shared=sha(HERE/'screen.py'),protocol=sha(HERE/'REVERSE_ABLATION.md'),files={p.name:sha(p) for p in files}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for p in files+[OUT/'freeze.json']:tar.add(p,arcname=p.name)


def score():
    receipt=read(OUT/'PRIVATE_READBACK.json');freeze=read(OUT/'freeze.json')
    assert receipt['raw_readback_verified'] and receipt['owner_only'] and sha(ARCHIVE)==receipt['sha256']
    assert sha(HERE/'screen.py')==freeze['shared'] and sha(Path(__file__))==freeze['worker']
    assert sha(HERE/'REVERSE_ABLATION.md')==freeze['protocol']
    with tarfile.open(ARCHIVE) as tar:
        for name,exp in {**freeze['files'],'freeze.json':sha(OUT/'freeze.json')}.items():
            assert sha(OUT/name)==exp==hashlib.sha256(tar.extractfile(name).read()).hexdigest()
    (OUT/'score_once.lock').touch(exist_ok=False)
    rows=[]
    for h in range(1,7):
        with np.load(OUT/f'fold{h}.npz') as f:
            n=len(f['ids'])
            timing=freeze['times'][str(h)]
            cpu={a:float(np.median([v['wall_cpu'][1] for v in timing if v['mode']==a])) for a in ('bound','reverse')}
            wall={a:float(np.median([v['wall_cpu'][0] for v in timing if v['mode']==a])) for a in ('bound','reverse')}
            mismatches={a:[int(np.sum(f[f'{a}{j}_cmd']!=f['expected'])) for j in (1,2)] for a in ('bound','reverse')}
            masks=all(np.array_equal(f[f'{a}1_skip'],f[f'{a}2_skip']) for a in ('bound','reverse'))
            rows.append(dict(person=h,n=n,cpu_ms={k:1000*s/n for k,s in cpu.items()},wall_ms={k:1000*s/n for k,s in wall.items()},
                        saving=1-cpu['bound']/cpu['reverse'],wall_saving=1-wall['bound']/wall['reverse'],
                        mismatches=mismatches,mask_replays_match=masks,
                        host_skips=int(np.count_nonzero(f['bound1_skip'])),detector_idle_skips=int(np.sum(f['reverse1_skip']==1)),
                        detector_bound_skips=int(np.sum(f['reverse1_skip']==2))))
    wins=sum(r['saving']>0 for r in rows)
    saving=float(np.mean([r['saving'] for r in rows]))
    exact=all(r['mask_replays_match'] and not any(sum(v) for v in r['mismatches'].values()) for r in rows)
    write(OUT/'SUMMARY.json',dict(rows=rows,exact=exact,wins=wins,mean_saving=saving,passed=exact and wins>=4 and saving>=.05))


if __name__=='__main__':{'run':run,'score':score}[sys.argv[1]]()
