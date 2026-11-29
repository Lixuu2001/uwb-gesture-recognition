import hashlib
import sys
import tarfile
from pathlib import Path
import numpy as np

from scheduler import reconstruct
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_command_review'))
from review import Host,RAW,IDS,TRAINED,previous,jedan,clock,read,sha,write

ROOT=Path('/workspace/uwb-view-schedule')
ARCHIVE=ROOT/'uwb_view_schedule_freeze_v1.tgz'
RESULTS=previous.PROJECT/'results'
ARMS=('full','fixed','cyclic','adaptive','donor')


def ordered(ids,h):
    return np.array(sorted(ids,key=lambda i:hashlib.sha256(f'view-schedule-v1/{h}/{i}'.encode()).digest()))


def forward(host,x):
    z,m=host.checkpoint(x)
    k=host.base[z.argmax(1)]
    return np.where((m>=0)&(k!=11),k,-1)


def acquire(raw,ids,schedule=None):
    calls=[]
    def read_frame(t,views):
        if t!=len(calls):raise RuntimeError('Nonchronological read')
        calls.append(views)
        return raw[ids,views,t,:]
    out,trace=reconstruct(len(ids),read_frame,schedule)
    np.testing.assert_equal(trace,np.stack(calls,axis=1))
    return out,trace


def fixed_schedule(ids,k):
    return np.full((len(ids),90),k,dtype=np.int8)


def pilot(raw,host):
    ids=np.array(read(RESULTS/'cloud_20261128_command_review/SOURCE_PILOT.json')['ids'])
    with np.load(IDS) as m:assert len(ids)==96 and set(ids)<=set(m['ids'][m['users']==3])
    start=clock()
    traces=[];act=[]
    for batch in np.array_split(ids,3):
        x,tr=acquire(raw,batch)
        poisoned=np.full(x.shape,np.nan,dtype='f4')
        rr=np.arange(len(batch))[:,None];tt=np.arange(90)[None,:]
        poisoned[rr,tr,tt]=raw[batch[:,None],tr,tt]
        replay,retraced=acquire(poisoned,np.arange(len(batch)))
        np.testing.assert_equal(x,replay);np.testing.assert_equal(tr,retraced)
        base=forward(host,raw[batch]); candidate=forward(host,x)
        cyclic=np.tile(np.arange(90)%3,(len(batch),1))
        other,_=acquire(raw,batch,cyclic)
        for v in range(3):
            np.testing.assert_equal(other[:,v,v::3],raw[batch,v,v::3])
            if v:assert not np.any(other[:,v,:v])
        fixed,_=acquire(raw,batch,fixed_schedule(batch,0))
        np.testing.assert_equal(fixed[:,0],raw[batch,0])
        assert not fixed[:,1:].any()
        traces.extend(tr);act.extend(zip(base,candidate))
    np.savez_compressed(ROOT/'source.npz',ids=ids,trace=traces,actions=act,wall_cpu=clock()-start)


def cell(raw,h,manifest,host):
    start=clock()
    ids,u=manifest['ids'],manifest['users']
    path=TRAINED/f'case2_held{h}'/'routing.npz'
    assert sha(path)==read(RESULTS/'cloud_20261128_registration_transport/AUDIT.json')['members'][f'case2_held{h}/routing.npz']
    with np.load(path) as f:
        test=f['test'];val=f['validation'];train=f['train']
        assert set(test)==set(ids[u==h]) and set(val)<=set(ids[u==h%6+1]) and set(train)<=set(ids[~np.isin(u,[h,h%6+1])])
        native=dict(zip(test,np.where(f['decisions'][0,:,0]==11,-1,f['decisions'][0,:,0])))
    val=ordered(val,h%6+1)[:96]
    cal=[]
    for batch in np.array_split(val,3):
        columns=[forward(host,raw[batch])]
        for v in range(3):
            columns.append(forward(host,acquire(raw,batch,fixed_schedule(batch,v))[0]))
        cal.extend(np.stack(columns,axis=1))
    cal=np.array(cal)
    best=int((cal[:,1:]==cal[:,[0]]).sum(axis=0).argmax())
    first=int(train[0])
    last=acquire(raw,np.array([first]))[1][0]
    warm=clock()
    test=ordered(test,h);scores=[];traces=[];stages=np.zeros((4,2,2))
    for i in range(0,len(test),32):
        batch=test[i:i+32]
        columns=[np.array([native[j] for j in batch])]
        spec=[fixed_schedule(batch,best),np.tile(np.arange(90)%3,(len(batch),1)),None]
        for a in range(4):
            tick=clock()
            x,trace=acquire(raw,batch,spec[a])
            if a==2:
                spec.append(np.concatenate([last[None],trace[:-1]]))
                last=trace[-1].copy()
                traces.extend(trace)
            stages[a,0]+=clock()-tick
            tick=clock()
            columns.append(forward(host,x))
            stages[a,1]+=clock()-tick
        scores.extend(np.stack(columns,axis=1))
    np.savez_compressed(ROOT/f'held{h}.npz',ids=test,train=train,val=val,first=first,cal=cal,fixed=best,
                        actions=scores,trace=traces,stages=stages,validation_cpu_wall=(warm-start),wall_cpu=clock()-start)
    print('Frozen',h,flush=True)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    (ROOT/'prepare.lock').touch(exist_ok=False)
    pins=read(RESULTS/'cloud_20261128_command_review/FREEZE.json')['inputs']
    assert sha(RAW)==pins['raw'] and sha(IDS)==pins['ids']
    raw=np.load(RAW,mmap_mode='r');jedan.init()
    with np.load(IDS) as m:
        assert len(set(m['ids']))==len(m['ids'])==6900 and set(m['users'])==set(range(1,7))
        host=Host(1);pilot(raw,host)
        for h in range(1,7):
            cell(raw,h,m,host if h==1 else Host(h))
    files=sorted(ROOT.glob('*.npz'))
    write(ROOT/'FREEZE.json',dict(members={p.name:sha(p) for p in files},inputs=pins,
          code={n:sha(HERE/n) for n in ('PROTOCOL.md','campaign.py','scheduler.py')}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for p in files+[ROOT/'FREEZE.json']:tar.add(p,arcname=p.name)
