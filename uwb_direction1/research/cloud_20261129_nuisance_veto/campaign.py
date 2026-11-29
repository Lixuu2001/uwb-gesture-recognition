from pathlib import Path
import resource
import sys
import tarfile
import numpy as np
import torch
from veto import decisions, evidence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'cloud_20261128_command_review'))
from review import IDS, RAW, HOST, TRAINED, clock, previous, read, sha, write, jedan
RESULTS = previous.PROJECT/'results'
FAMILY = Path('/workspace/uwb-family-feedback')
ROOT = Path('/workspace/uwb-nuisance-veto')
ARCHIVE = ROOT/'uwb_nuisance_veto_v1.tgz'


def distances(queries, exemplars, centers):
    positive = np.linalg.norm(queries - centers, axis=-1)
    negative = np.stack([np.stack([np.linalg.norm(queries-e, axis=-1) for e in bank], axis=1)
                         for bank in exemplars])
    assert np.isfinite(positive).all() and np.isfinite(negative).all()
    return positive, negative


def run_cell(case, h, raw, m, frozen, registration):
    t = clock()
    key = f'case{case}_held{h}'
    bankfile = TRAINED/key/'routing.npz'
    familyfile = FAMILY/(key+'.npz')
    assert sha(bankfile) == registration[key+'/routing.npz']
    assert sha(familyfile) == frozen['files'][familyfile.name]
    with np.load(bankfile) as bank, np.load(familyfile) as f:
        base, cal, test, train = (f[k] for k in ('base','validation','ids','train'))
        for a,b in [(base,bank['classes']), (cal,bank['validation']), (test,bank['test']), (train,bank['train'])]:
            np.testing.assert_array_equal(a,b)
        ids,people=m['ids'],m['users']
        np.testing.assert_equal(test,ids[people==h])
        valid = people==h%6+1
        source = ~np.isin(people,[h,h%6+1])
        assert set(cal)<=set(ids[valid]) and set(train)<=set(ids[source])
        truth_source = dict(zip(ids[source],m['labels'][source]))
        truth_val = dict(zip(ids[valid],m['labels'][valid]))
        classes = bank['novel'].ravel()
        use = classes != 11
        shots = bank['support'][use]
        nuisance = classes[use]
        assert set(nuisance)==set(range(11))-set(base)
        assert shots.shape==(len(nuisance),5) and len(set(shots.ravel()))==shots.size
        assert all(truth_source[i]==k for k,row in zip(nuisance,shots) for i in row)
        assert set(train).isdisjoint(shots.ravel())
        native = f['native']; active = native>=0
        np.testing.assert_equal(native,np.where(np.isin(bank['decisions'][0,:,0],[-1,11]),-1,bank['decisions'][0,:,0]))
        val_pred = base[f['vz'].argmax(1)]
        correct = ~f['vs'] & (val_pred==np.array([truth_val[i] for i in cal]))
        cfg=previous.config()
        model=previous.MultiViewOSRNet(cfg,len(base))
        ck=HOST/key/'host.pt'
        previous.bound(ck,key+'/host.pt','cloud_20261128_inspector_transport')
        model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['model'])
        def encode(rows):
            feat, logits, _=previous.extract(model,previous.dataset(raw,rows),cfg,'cpu')
            return feat.numpy(),base[logits.argmax(1)]
        support,_=encode(shots.ravel())
        support=support.reshape(len(nuisance),5,*support.shape[1:])
        np.testing.assert_allclose(support.mean(1),bank['centers'][6:][use],rtol=2e-4,atol=1e-4)
        cv,cp=encode(cal[correct])
        np.testing.assert_equal(cp,val_pred[correct])
        vp,vn=distances(cv,support,bank['centers'][np.searchsorted(base,cp)])
        if case==2 and h==1:
            tick=clock()
            for k,neg in zip(nuisance,vn):
                sc=evidence(vp,neg)
                decisions(cal[correct],cp,sc,sc,key,k)
            write(ROOT/'pilot.json',dict(validation_person=h%6+1,correct_active_rows=len(cv),banks=len(vn),
                                         wall_cpu=(clock()-tick).tolist()))
        query,pred=encode(test[active])
        np.testing.assert_equal(pred,native[active])
        tick=clock()
        tp,tn=distances(query,support,bank['centers'][np.searchsorted(base,pred)])
        cuts=[]; online=[]; matched=[]
        for k,vneg,tneg in zip(nuisance,vn,tn):
            cut,op,match=decisions(test[active],pred,evidence(vp,vneg),evidence(tp,tneg),key,k)
            cuts.append(cut);online.append(op);matched.append(match)
        np.savez_compressed(ROOT/familyfile.name,ids=test,train=train,val=cal,cal_ids=cal[correct],
             cal_pred=cp,base=base,nuisance=nuisance,shots=shots,native=native,vp=vp,vn=vn,tp=tp,tn=tn,
             cuts=cuts,online=online,matched=matched,attachment=(clock()-tick),total=(clock()-t))
    print(key,flush=True)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True,mode=0o700)
    (ROOT/'prepare.lock').touch(exist_ok=False)
    resource.setrlimit(resource.RLIMIT_CPU,(900,900))
    jedan.init()
    frozen=read(RESULTS/'cloud_20261129_family_feedback/FREEZE.json')
    reg=read(RESULTS/'cloud_20261128_registration_transport/AUDIT.json')['members']
    rawpin=read(RESULTS/'cloud_20261128_command_alternative/FREEZE.json')['inputs']
    assert sha(IDS)==frozen['ids']==rawpin['ids'] and sha(RAW)==rawpin['raw']
    raw=np.load(RAW,mmap_mode='r')
    t=clock()
    with np.load(IDS) as m:
        assert set(m['users'])==set(range(1,7)) and len(set(m['ids']))==len(m['ids'])==6900
        for case in range(2,6):
            for h in range(1,7):
                run_cell(case,h,raw,m,frozen,reg)
    files=sorted(ROOT.glob('case*.npz'))+[ROOT/'pilot.json']
    assert len(files)==25
    write(ROOT/'FREEZE.json',dict(files={f.name:sha(f) for f in files},ids=sha(IDS),
          code={s:sha(HERE/s) for s in ('veto.py','campaign.py','PROTOCOL.md')},wall_cpu=(clock()-t).tolist()))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for f in files+[ROOT/'FREEZE.json']:
            tar.add(f,arcname=f.name)
