"""Single-query command benchmark on the original six disjoint held folds."""
import platform
import resource
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch

from screen import (HERE, Host, IDS, RAW, anomaly_scores, clock, conditional, jedan,
                    previous, read, sha, validate, write)
from prefix_worker import TRAINED

ROOT=Path('/workspace/uwb-bounded-inference/sixfold')
ARMS=('full','idle','bound')
ARCHIVE=ROOT/'uwb_bounded_inference_six_v1.tgz'


def eager(host,x):
    z,m=host.checkpoint(x)
    top=host.base[z.argmax(1)]
    return np.where((m>=0)&(top!=11),top,-1),m


def idle_first(host,x):
    feat,z=host.classifier(x)
    k=z.argmax(1)
    if host.base[k[0]]==11:
        return -1,True
    native=-anomaly_scores(host.bank,list(range(3)),feat,k,host.cfg,'cpu')
    row=np.array([0])
    _,re,ed=jedan.extract(host.det,jedan.maps(x,row).numpy(),row)
    side=-(.2*ed+.8*re)
    score=jedan.combine(np.c_[native,side],host.center,host.scale)[0,1]
    return int(host.base[k[0]]) if score>=host.cut else -1,False


def measure(host,inputs,arm):
    n=len(inputs)
    cmd=np.empty(n,np.int16)
    aux=np.empty(n,float)
    start=clock()
    for i in range(n):
        x=inputs[i:i+1]
        if arm=='idle':
            cmd[i],aux[i]=idle_first(host,x)
        else:
            pred,val=eager(host,x) if arm=='full' else conditional(host,x)
            cmd[i],aux[i]=pred[0],val[0]
    return cmd,aux,(clock()-start).tolist()


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    (ROOT/'run.lock').touch(exist_ok=False)
    start=clock()
    resource.setrlimit(resource.RLIMIT_CPU,(900,900))
    jedan.init()
    assert torch.get_num_threads()==1
    pins=read(previous.PROJECT/'results/cloud_20261128_registration_transport/PILOT.json')['inputs']
    assert sha(IDS)==pins['ids'] and sha(RAW)==pins['raw']
    with np.load(IDS) as f:
        people,ids=f['users'],f['ids']
    assert set(people)==set(range(1,7)) and len(set(ids))==len(ids)==6900
    raw=np.load(RAW,mmap_mode='r')
    costs={}
    files=[]
    for h in range(1,7):
        host=Host(h)
        validate(host)
        with np.load(TRAINED/f'case2_held{h}/routing.npz') as f:
            tests=f['test']; warm=f['train'][:1]
            np.testing.assert_array_equal(tests,ids[people==h])
            assert warm[0] in ids[~np.isin(people,[h,h%6+1])]
            archived=f['decisions'][0,:,0]
        offset=(h-1)%3
        forward=ARMS[offset:]+ARMS[:offset]
        x=raw[tests]
        for arm in forward:measure(host,raw[warm],arm)
        arrays=dict(ids=tests,archived=np.where(archived==11,-1,archived))
        times=[]
        for j,arm in enumerate(forward+forward[::-1]):
            cmd,aux,duration=measure(host,x,arm)
            rep=1 if j<3 else 2
            arrays[f'{arm}{rep}_cmd']=cmd
            arrays[f'{arm}{rep}_aux']=aux
            times.append(dict(arm=arm,rep=rep,wall_cpu=duration))
        costs[str(h)]=times
        path=ROOT/f'fold{h}.npz'
        np.savez_compressed(path,**arrays)
        files.append(path)
    elapsed=(clock()-start).tolist()
    assert elapsed[0]<1200 and elapsed[1]<900
    cpu_info=Path('/proc/cpuinfo').read_text().splitlines()
    cpu=next((s.split(':',1)[1].strip() for s in cpu_info if s.startswith('model name')),platform.machine())
    write(ROOT/'freeze.json',dict(times=costs,total_wall_cpu=elapsed,torch=torch.__version__,
        threads=torch.get_num_threads(),numpy=np.__version__,python=sys.version,cpu=cpu,
        files={p.name:sha(p) for p in files},inputs=pins,source=sha(HERE/'screen.py'),
        worker=sha(Path(__file__)),protocol=sha(HERE/'PROTOCOL.md')))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for p in files+[ROOT/'freeze.json']:tar.add(p,arcname=p.name)


if __name__=='__main__':main()
