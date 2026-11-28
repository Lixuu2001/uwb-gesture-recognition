"""A command-only lazy evaluator for a sum of two standardized anomaly scores."""
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_early_open'))
from prefix_worker import Host,IDS,RAW,anomaly_scores,previous,jedan,clock,sha,read,write


def validate(host):
    assert np.isfinite(host.center).all() and np.isfinite(host.scale).all()
    assert (host.scale>0).all() and np.isfinite(host.cut) and host.cfg.osr_beta>=0
    assert all(np.isfinite(sigma) and sigma>=0 for _,_,sigma in host.bank.values())


def conditional(host,x):
    ids=np.arange(len(x))
    _,re,ed=jedan.extract(host.det,jedan.maps(x,ids).numpy(),ids)
    side=-(.2*ed+.8*re)
    assert np.isfinite(side).all() and (side<=0).all()
    upper=jedan.combine(np.c_[np.zeros(len(x),dtype=float),side],host.center,host.scale)[:,1]-host.cut
    run=np.flatnonzero(upper>=-1e-8)
    commands=np.full(len(x),-1,int)
    if len(run):
        features,logits=host.classifier(x[run])
        top=logits.argmax(1)
        native=-anomaly_scores(host.bank,list(range(3)),features,top,host.cfg,'cpu')
        assert np.isfinite(native).all() and (native<=0).all()
        fused=jedan.combine(np.c_[native,side[run]],host.center,host.scale)[:,1]-host.cut
        commands[run]=np.where((fused>=0)&(host.base[top]!=11),host.base[top],-1)
    return commands,upper


def run():
    inputs=read(previous.PROJECT/'results/cloud_20261128_registration_transport/PILOT.json')['inputs']
    assert sha(IDS)==inputs['ids'] and sha(RAW)==inputs['raw']
    with np.load(IDS) as f:
        pos=np.flatnonzero(f['users']==3)
        ids=np.concatenate([f['ids'][pos[f['labels'][pos]==c][:8]] for c in range(12)])
    assert len(set(ids))==96
    x=np.load(RAW,mmap_mode='r')[ids]
    host=Host(1)
    validate(host)
    host.checkpoint(x[:1])
    conditional(host,x[:1])
    pass_times=[]
    eager_cmd=[]; eager_margin=[]; lazy_cmd=[]; upper=[]
    for mode in ('full','conditional','conditional','full'):
        commands=[]; margins=[]
        start=clock()
        for i in range(len(x)):
            item=x[i:i+1]
            if mode=='full':
                z,m=host.checkpoint(item)
                top=host.base[z.argmax(1)]
                cmd=np.where((m>=0)&(top!=11),top,-1)
            else:
                cmd,m=conditional(host,item)
            commands.extend(cmd.tolist())
            margins.extend(m.tolist())
        pass_times.append((clock()-start).tolist())
        if mode=='full':
            eager_cmd.append(commands); eager_margin.append(margins)
        else:
            lazy_cmd.append(commands); upper.append(margins)
    for a in [eager_cmd[1],*lazy_cmd]:
        np.testing.assert_array_equal(eager_cmd[0],a)
    np.testing.assert_array_equal(upper[0],upper[1])
    np.testing.assert_array_equal(eager_margin[0],eager_margin[1])
    assert np.all(np.array(eager_margin[0])<=np.array(upper[0])+1e-12)
    saved=int(np.sum(np.array(upper[0]) < -1e-8))
    times=np.array(pass_times)
    ratio=float(np.median(times[1:3,1])/np.median(times[[0,3],1]))
    return dict(person=3,ids=ids.tolist(),case=2,held_model=1,n=len(ids),skipped=saved,
                commands=eager_cmd[0],upper_margin=upper[0],eager_margin=eager_margin[0],
                mode=['full','conditional','conditional','full'],wall_cpu=pass_times,
                cpu_ratio=ratio,all_commands_equal=True,passed=bool(saved>=.1*len(ids) and ratio<=.95))


if __name__=='__main__':
    root=Path('/workspace/uwb-bounded-inference')
    root.mkdir(exist_ok=True)
    (root/'source.lock').touch(exist_ok=False)
    jedan.init()
    write(root/'SOURCE.json',run())
