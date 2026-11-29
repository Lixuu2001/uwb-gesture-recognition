import sys
import tarfile
from pathlib import Path
import numpy as np
from dispatch import calibrate,dispatch,menus

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_command_review'))
from review import IDS,ROOT as QUEUES,previous,read,write,sha,clock

ROOT=Path('/workspace/uwb-enabled-commands')
ARCHIVE=ROOT/'uwb_enabled_commands_v1.tgz'
POLICY=Path('/workspace/uwb-command-alternative')
RESULTS=previous.PROJECT/'results'
QDIR='cloud_20261128_command_review'
PDIR='cloud_20261128_command_alternative'


def cell(c,h,manifest,qpin,ppin):
    name=f'case{c}_held{h}.npz'
    assert sha(POLICY/name)==ppin['files'][name] and sha(QUEUES/name)==qpin['files'][name]
    ids,users=manifest['ids'],manifest['users']
    with np.load(POLICY/name) as f,np.load(QUEUES/name) as q:
        classes=f['classes']; np.testing.assert_equal(classes,q['base'])
        test=f['ids']; native=f['native'];active=f['active']; val=f['calibration'];tr=f['train']
        np.testing.assert_equal(test,ids[users==h])
        np.testing.assert_equal(test[active],q['ids'])
        np.testing.assert_equal(native[active],q['pred'])
        assert set(val)<=set(ids[users==h%6+1]) and set(tr)<=set(ids[~np.isin(users,[h,h%6+1])])
        vp=users==h%6+1
        label=dict(zip(ids[vp],manifest['labels'][vp]))
        y=np.asarray([label[i] for i in val])
        va=f['cal_active']; issued=f['cal_issued']; dist=f['cal_dist']; logits=f['cal_logits']
        np.testing.assert_equal(classes[logits[va].argmax(axis=1)],issued)
        radius,cuts,count=calibrate(classes,y,va,issued,dist)
        vs=np.full(len(val),-1);vs[va]=issued
        extra=np.zeros(2,int);outputs=[]
        for menu in menus(classes):
            v=dispatch(classes,menu,vs,dist,logits[va],radius,cuts)
            disabled=np.isin(y,classes)&(y!=11)&~np.isin(y,menu)
            extra+=np.sum((v[3:]>=0)&(v[0]<0)&disabled,axis=1)
            action=dispatch(classes,menu,native,q['dist'],q['logits'],radius,cuts)
            assert np.isin(action,[-1,*menu]).all()
            outputs.append(action)
        assert np.all(extra<=count//100)
        np.savez_compressed(ROOT/name,ids=test,native=native,classes=classes,menus=menus(classes),
                            output=np.array(outputs,dtype=np.int16),radius=radius,cuts=cuts,train=tr,
                            validation=val,disabled_validation=count,validation_extra=extra)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    (ROOT/'freeze.lock').touch(exist_ok=False)
    tick=clock()
    q=read(RESULTS/QDIR/'FREEZE.json');p=read(RESULTS/PDIR/'FREEZE.json')
    assert sha(IDS)==q['inputs']['ids']==p['inputs']['ids']
    with np.load(IDS) as manifest:
        assert len(set(manifest['ids']))==len(manifest['ids'])==6900 and set(manifest['users'])==set(range(1,7))
        for c in range(2,6):
            for h in range(1,7):cell(c,h,manifest,q,p)
    files=sorted(ROOT.glob('*.npz'))
    write(ROOT/'FREEZE.json',dict(members={f.name:sha(f) for f in files},wall_cpu=(clock()-tick).tolist(),
          parent={d:sha(RESULTS/d/'FREEZE.json') for d in [QDIR,PDIR]}, ids=sha(IDS),
          code={n:sha(HERE/n) for n in ('PROTOCOL.md','dispatch.py','freeze.py')}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for f in files+[ROOT/'FREEZE.json']:tar.add(f,arcname=f.name)
