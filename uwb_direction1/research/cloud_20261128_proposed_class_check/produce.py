from pathlib import Path
import sys
import tarfile
import resource
import numpy as np
import torch
from verify_class import fit, decide

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_command_alternative'))
import prepare as alt
from prepare import RAW,IDS,HOST,TRAINED,previous,jedan,read,write,sha,clock
from prefix_worker import Inspector,anomaly_scores
ROOT = Path('/workspace/uwb-proposed-class-check')
ARCHIVE = ROOT/'uwb_proposed_class_check_v1.tgz'
ARMS = ('blanket','host_plus_distance','proposed_plus_distance','distance','proposed_head','host_head')


def build(case,h,base):
    name=f'case{case}_held{h}'
    path=HOST/name/'host.pt'
    previous.bound(path,name+'/host.pt','cloud_20261128_inspector_transport')
    state=torch.load(path,map_location='cpu',weights_only=True)
    cfg=previous.config()
    model=previous.MultiViewOSRNet(cfg,len(base))
    model.load_state_dict(state['model'])
    bank={}
    for key,(weight,phi,sigma) in state['bank'].items():
        head=Inspector(cfg.dim*2,cfg.inspector_hidden,cfg.inspector_latent,cfg.inspector_dropout)
        head.load_state_dict(weight)
        bank[key]=head.eval(),phi,sigma
    return cfg,model.eval(),bank


@torch.no_grad()
def components(state,raw,ids,dist):
    cfg,model,bank=state
    feat,z,_=previous.extract(model,previous.dataset(raw,ids),cfg,'cpu')
    host=z.argmax(1)
    near=dist.argmin(1)
    def score(col):
        return -anomaly_scores(bank,[0,1,2],feat,col,cfg,'cpu')
    return np.column_stack((score(host),score(near),-dist.min(1))),host,near


def main():
    ROOT.mkdir(exist_ok=True)
    (ROOT/'production.lock').touch(exist_ok=False)
    resource.setrlimit(resource.RLIMIT_CPU,(900,900))
    old=read(previous.PROJECT/'results/cloud_20261128_command_alternative/FREEZE.json')
    pins=read(previous.PROJECT/'results/cloud_20261128_registration_transport/AUDIT.json')['members']
    assert sha(RAW)==old['inputs']['raw'] and sha(IDS)==old['inputs']['ids']
    raw=np.load(RAW,mmap_mode='r')
    with np.load(IDS) as f:
        ids,users=f['ids'],f['users']
    assert len(set(ids))==len(ids)==6900 and set(users)==set(range(1,7))
    jedan.init()
    source=read(alt.ROOT/'pilot.json')['ids']
    assert len(source)==96 and set(source)<=set(ids[users==3])
    tick=clock()
    host=alt.review.Host(1)
    x=raw[source]
    dist,_,_=jedan.extract(host.det,jedan.maps(x,np.arange(len(x))).numpy(),np.arange(len(x)))
    v,_,_=components(build(2,1,host.base),raw,source,dist)
    result=decide(v,fit(v))
    assert result.shape==(96,5) and (result.mean(0)>=.95).all()
    write(ROOT/'pilot.json',dict(ids=source,wall_cpu=(clock()-tick).tolist()))
    tick=clock()
    members=['pilot.json']
    costs=[]
    for c in range(2,6):
        for h in range(1,7):
            t=clock()
            name=f'case{c}_held{h}'
            prior=alt.ROOT/(name+'.npz')
            assert sha(prior)==old['files'][prior.name]
            archive=HOST/name/'production.npz'
            previous.bound(archive,name+'/production.npz','cloud_20261128_inspector_transport')
            detector=TRAINED/name/'detector.npz'
            assert sha(detector)==pins[name+'/detector.npz']
            with np.load(prior) as paths,np.load(archive) as p,np.load(detector) as de:
                ca,te,base=p['calibration'],p['test'],p['known']
                assert set(ca)<=set(ids[users==h%6+1]) and set(p['train'])<=set(ids[~np.isin(users,[h,h%6+1])])
                np.testing.assert_array_equal(te,ids[users==h])
                query=np.r_[ca,te]
                v,hostcol,near=components(build(c,h,base),raw,query,de['d'])
                n=len(ca)
                np.testing.assert_array_equal(base[hostcol[n:]],p['pred'])
                np.testing.assert_array_equal(hostcol[:n],paths['cal_logits'].argmax(1))
                np.testing.assert_allclose(v[:,0],np.r_[p['cal_host'],p['scores'][:,0]],rtol=1e-5,atol=1e-6)
                live=(base[hostcol]!=11)&(de['scores']>=de['cut'])
                eligible=live&(base[near]!=11)
                np.testing.assert_array_equal(live[n:],paths['active'])
                np.testing.assert_array_equal(base[near[n:]][live[n:]],paths['closest'])
                cal=fit(v[:n][eligible[:n]])
                accepted=eligible[n:,None]&decide(v[n:],cal)
                out=ROOT/prior.name
                np.savez_compressed(out,cal_ids=ca,ids=te,classes=base,host=base[hostcol],near=base[near],
                    eligible=eligible,components=v,center=cal[0],scale=cal[1],cutoffs=cal[2],accepted=accepted)
                members.append(out.name)
                costs.append(dict(case=c,person=h,wall_cpu=(clock()-t).tolist()))
    elapsed=(clock()-tick).tolist()
    assert max(elapsed)<900
    write(ROOT/'freeze.json',dict(files={n:sha(ROOT/n) for n in members},inputs=old['inputs'],costs=costs,
         wall_cpu=elapsed,code={n:sha(HERE/n) for n in ('PROTOCOL.md','verify_class.py','produce.py')}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for n in members+['freeze.json']:
            tar.add(ROOT/n,arcname=n)


if __name__=='__main__':main()
