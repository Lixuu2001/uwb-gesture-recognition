import hashlib
from pathlib import Path
import resource
import sys
import tarfile
import numpy as np
import torch
from selector import select

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_command_review'))
from review import IDS,RAW,HOST,TRAINED,clock,jedan,previous,read,sha,write
ROOT=Path('/workspace/uwb-unknown-discovery')
ARCHIVE=ROOT/'unknown_discovery_v1.tgz'
RESULTS=previous.PROJECT/'results'
FAMILY=Path('/workspace/uwb-family-feedback')


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def inputs(raw,case,h,manifest,do_pilot=False):
    cell=f'case{case}_held{h}'
    fam=FAMILY/(cell+'.npz'); det=TRAINED/cell/'detector.npz'
    assert sha(fam)==read(RESULTS/'cloud_20261129_family_feedback/FREEZE.json')['files'][fam.name]
    assert sha(det)==read(RESULTS/'cloud_20261128_registration_transport/AUDIT.json')['members'][cell+'/detector.npz']
    cfg=previous.config()
    ck=HOST/cell/'host.pt';previous.bound(ck,cell+'/host.pt','cloud_20261128_inspector_transport')
    model=previous.MultiViewOSRNet(cfg,6)
    model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['model'])
    def encode(rows):
        feat,z,_=previous.extract(model,previous.dataset(raw,rows),cfg,'cpu')
        return feat.numpy(),z
    with np.load(fam) as f,np.load(det) as d:
        ids,persons=manifest['ids'],manifest['users']
        val,train,test,base=f['validation'],f['train'],f['ids'],f['base']
        assert set(val)<=set(ids[persons==h%6+1]) and set(train)<=set(ids[~np.isin(persons,[h,h%6+1])])
        np.testing.assert_equal(test,ids[persons==h])
        vs,ts=np.split(d['scores'],[len(val)])
        if do_pilot:
            tick=clock()
            count=min(96,len(val))
            feat,z=encode(val[:count])
            np.testing.assert_equal(z.argmax(1),f['vz'][:count].argmax(1))
            select(feat,val[:count],-vs[:count],case,h)
            write(ROOT/'pilot.json',dict(person=h%6+1,n=count,ids=val[:count].tolist(),wall_cpu=(clock()-tick).tolist()))
        named=base[f['logits'].argmax(1)]
        native=np.where((ts>=d['cut'])&(named!=11),named,-1)
        np.testing.assert_equal(native,f['native'])
        quiet=native<0; pool=test[quiet]
        feat,z=encode(pool)
        np.testing.assert_equal(z.argmax(1),f['logits'][quiet].argmax(1))
        return feat,dict(pool=pool,novelty=-ts[quiet],base=base,train=train,validation=val,total_ids=test)


if __name__=='__main__':
    ROOT.mkdir(mode=0o700,exist_ok=True)
    (ROOT/'prepare.lock').touch(exist_ok=False)
    resource.setrlimit(resource.RLIMIT_CPU,(900,900))
    jedan.init()
    pin=read(RESULTS/'cloud_20261128_command_review/FREEZE.json')['inputs']
    assert sha(RAW)==pin['raw'] and sha(IDS)==pin['ids']
    raw=np.load(RAW,mmap_mode='r'); t=clock()
    with np.load(IDS) as manifest:
        assert len(set(manifest['ids']))==len(manifest['ids'])==6900 and set(manifest['users'])==set(range(1,7))
        for c in range(2,6):
            for h in range(1,7):
                tick=clock()
                feat,cell=inputs(raw,c,h,manifest,c==2 and h==1)
                after_encode=clock()
                selected,bw,w=select(feat,cell['pool'],cell['novelty'],c,h)
                np.savez_compressed(ROOT/f'case{c}_held{h}.npz',**cell,selected=selected,bandwidth=bw,weights=w,
                    feature_digest=digest(feat),encoder_and_input_cost=after_encode-tick,selection_cost=clock()-after_encode)
            print('Frozen vocabulary',c,flush=True)
    files=sorted(ROOT.glob('case*.npz'))+[ROOT/'pilot.json']
    assert len(files)==25
    write(ROOT/'FREEZE.json',dict(files={f.name:sha(f) for f in files},pins=pin,wall_cpu=(clock()-t).tolist(),
          code={s:sha(HERE/s) for s in ['PROTOCOL.md','selector.py','campaign.py']}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for f in files+[ROOT/'FREEZE.json']:tar.add(f,arcname=f.name)
