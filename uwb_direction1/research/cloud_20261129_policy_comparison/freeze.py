import sys
import tarfile
from pathlib import Path
import numpy as np
from comparison import ARMS,strata

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_command_review'))
from review import IDS,ROOT as QUEUES,previous,sha,read,write,clock

ROOT=Path('/workspace/uwb-policy-comparison')
ARCHIVE=ROOT/'uwb_policy_comparison_freeze_v1.tgz'
POLICIES=Path('/workspace/uwb-command-alternative')
RESULTS=previous.PROJECT/'results'


def pinned_inputs():
    q=read(RESULTS/'cloud_20261128_command_review/FREEZE.json')
    p=read(RESULTS/'cloud_20261128_command_alternative/FREEZE.json')
    assert q['inputs']['ids']==p['inputs']['ids']==sha(IDS)
    return q,p


def freeze(c,h,ids,users,qpin,ppin):
    name=f'case{c}_held{h}.npz'
    assert sha(QUEUES/name)==qpin['files'][name] and sha(POLICIES/name)==ppin['files'][name]
    with np.load(QUEUES/name) as q,np.load(POLICIES/name) as f:
        test=f['ids']
        np.testing.assert_array_equal(test,ids[users==h])
        assert set(f['train'])<=set(ids[~np.isin(users,[h,h%6+1])])
        assert set(f['calibration'])<=set(ids[users==h%6+1])
        native=np.where(f['native']==11,-1,f['native'])
        active=native>=0
        np.testing.assert_array_equal(q['ids'],test[active])
        np.testing.assert_array_equal(q['pred'],native[active])
        nearest=q['base'][q['dist'].argmin(axis=1)]
        np.testing.assert_array_equal(nearest,f['closest'])
        alt=native.copy()
        alt[active]=np.where(nearest==11,-1,nearest)
        delta=np.partition(q['dist'],1,axis=1)
        gap=np.zeros(len(test))
        gap[active]=delta[:,1]-delta[:,0]
        data=dict(ids=test,base=q['base'],native=native,challenger=alt,gap=gap)
    for j,arm in enumerate(ARMS):
        groups=strata(arm,test,native!=alt,gap)
        rng=np.random.Generator(np.random.PCG64([20261129,c,h,j]))
        for s,(pool,n) in enumerate(groups):
            data[f'{arm}_pool{s}']=pool
            draws=np.stack([rng.choice(pool,n,replace=False) for _ in range(2048)])
            data[f'{arm}_draw{s}']=draws.astype(np.int32)
    np.savez_compressed(ROOT/name,**data)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    (ROOT/'freeze.lock').touch(exist_ok=False)
    tick=clock()
    q,p=pinned_inputs()
    with np.load(IDS) as f:
        ids,users=f['ids'],f['users']
    assert set(users)==set(range(1,7)) and len(set(ids))==len(ids)==6900
    for c in range(2,6):
        for h in range(1,7):
            freeze(c,h,ids,users,q,p)
    files=sorted(ROOT.glob('*.npz'))
    write(ROOT/'FREEZE.json',dict(members={p.name:sha(p) for p in files}, wall_cpu=(clock()-tick).tolist(),
          parents={d:sha(RESULTS/d/'FREEZE.json') for d in ['cloud_20261128_command_alternative','cloud_20261128_command_review']},
          code={n:sha(HERE/n) for n in ('PROTOCOL.md','comparison.py','freeze.py')}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for file in files+[ROOT/'FREEZE.json']:
            tar.add(file,arcname=file.name)
