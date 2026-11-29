"""Audit the wire receiver and frozen predictions before one label join."""
import hashlib
import json
import tarfile
import numpy as np
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location

spec=spec_from_file_location('erasure_campaign',Path(__file__).with_name('experiment.py'))
campaign=module_from_spec(spec)
spec.loader.exec_module(campaign)
ARCHIVE,HERE,ROOT=campaign.ARCHIVE,campaign.HERE,campaign.ROOT
Host,old,roles=campaign.Host,campaign.old,campaign.roles
clock,sha,read,write=campaign.clock,campaign.sha,campaign.read,campaign.write
from wire import MODES,REGIMES,recipes,encode,decode,apply_link
from codec import quantize,TABLES


def independent(clip,mode,keep):
    scales,codes,fine=quantize(clip,True)
    level=codes.astype(int)-7
    magnitude=2*(np.abs(level)//2)
    table=TABLES[1][7:]
    coarse=np.where(magnitude==0,0,(table[magnitude]+table[magnitude+1])*.5)
    coarse=np.asarray(coarse*np.where(level<0,-1.,1.).astype('f4')*scales[...,None],dtype='f4')
    out=np.zeros_like(fine)
    for b,valid in enumerate(keep):
        avail=valid[:4].copy()
        protected=3 if mode==2 else 4
        if valid[4] and np.count_nonzero(~avail[:protected])==1:
            avail[:protected]=True
        good=[t for t in range(6) if avail[t%3 if mode else t//2]]
        values=fine if avail[3] else coarse
        for t in range(6):
            if good:
                s=min(good,key=lambda u:(abs(u-t),u))
                out[:,6*b+t]=values[:,6*b+s]
    return out


def audit():
    start=clock()
    old.jedan.init()
    m=read(ROOT/'FREEZE.json')
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['raw_readback_verified'] and sha(ARCHIVE)==receipt['sha256'] and m['inputs']==old.inputs()
    for n,d in m['code'].items():assert sha(HERE/n)==d
    raw=np.load(old.RAW,mmap_mode='r')
    with tarfile.open(ARCHIVE) as tar:
        assert set(tar.getnames())==set(m['members'])|{'FREEZE.json'}
        assert json.load(tar.extractfile('FREEZE.json'))==m
        for name,digest in m['members'].items():
            assert sha(ROOT/name)==digest==hashlib.sha256(tar.extractfile(name).read()).hexdigest()
            if not name.endswith('.npz'):continue
            with np.load(ROOT/name) as f:
                ids=f['ids']
                h=1 if name=='source.npz' else int(name[4:-4])
                if name!='source.npz':
                    _,test,_=roles(h)
                    expected=sorted(test,key=lambda i:hashlib.sha256(f'wire-erasure-v1/{h}/{i}'.encode()).digest())[:192]
                    np.testing.assert_equal(expected,ids)
                np.testing.assert_equal(f['keep'],np.stack([recipes(i) for i in ids]))
                host=Host(h)
                i=int(ids[0]);clip=raw[i]
                mask=recipes(i)
                examples=[]
                for mode in range(3):
                    words=encode(clip,i,mode)
                    assert sum(len(p) for block in words for p in block)==34275
                    for state in range(4):
                        ref=independent(clip,mode,mask[state])
                        np.testing.assert_array_equal(decode(apply_link(words,mask[state]),i,mode),ref)
                        examples.append(ref)
                z,margin=host.checkpoint(np.stack(examples))
                k=host.base[z.argmax(axis=1)]
                np.testing.assert_equal(np.where((margin>=0)&(k!=11),k,-1),f['decisions'][0].ravel())
    return (clock()-start).tolist()


def fraction(mask,event):
    return float(event[mask].mean()) if mask.any() else None


def evaluate(f,y):
    active=np.array([1,4,5,7,10])
    known=np.isin(y,active);idle=y==11;unknown=~(known|idle)
    decisions=f['decisions'];clean=decisions[:,0,0]
    correct=known&(clean==y)
    result={}
    for j,regime in enumerate(REGIMES):
        result[regime]={}
        for i,mode in enumerate(MODES):
            out=decisions[:,i,j]
            result[regime][mode]=dict(agreement=float((out==clean).mean()),known=fraction(known,out==y),
                macro=float(np.mean([np.mean(out[y==k]==k) for k in active if np.any(y==k)])),
                lost=fraction(correct,out!=y), new_unknown=fraction(unknown,(clean<0)&(out>=0)),
                unknown=fraction(unknown,out>=0),idle=fraction(idle,out>=0),
                mse=float(f['mse'][:,i,j].mean()))
    return dict(support=np.bincount(y,minlength=12).tolist(),clean_correct_known=int(correct.sum()),
        stats=result,wall_cpu=f['wall_cpu'].tolist(),stages=f['stages'].tolist())


def average(values):
    v=[x for x in values if x is not None]
    return float(np.mean(v)) if v else None


if __name__=='__main__':
    audit_time=audit()
    if not read(ROOT/'SCREEN.json')['pass_screen']:
        write(ROOT/'AUDIT.json',dict(audit_wall_cpu=audit_time,source_only=True))
    else:
        (ROOT/'score_once.lock').touch(exist_ok=False)
        tick=clock()
        with np.load(old.IDS) as m:
            truth=dict(zip(m['ids'],m['labels']))
        persons=[]
        for h in range(1,7):
            with np.load(ROOT/f'held{h}.npz') as f:
                persons.append(evaluate(f,np.array([truth[k] for k in f['ids']])))
        means={r:{a:{k:average([p['stats'][r][a][k] for p in persons]) for k in persons[0]['stats'][r][a]} for a in MODES} for r in REGIMES}
        paired={}
        for a in MODES[:2]:
            deltas={}
            for r in REGIMES:
                deltas[r]={}
                for k in ('agreement','new_unknown','known','lost'):
                    v=[p['stats'][r]['coarse'][k]-p['stats'][r][a][k] for p in persons]
                    deltas[r][k]=dict(mean=average(v),min=min(v),max=max(v),wins=sum(x>0 for x in v))
            paired[a]=deltas
        gate=all(v['severe']['agreement']['mean']>=.01 and v['severe']['agreement']['wins']>=4 and
                 v['severe']['new_unknown']['mean']<=.01 and min(v[r]['agreement']['mean'] for r in ('single','sparse'))>=-.01
                 for v in paired.values())
        write(ROOT/'SUMMARY.json',dict(practical=gate,persons=persons,means=means,paired=paired,
              audit_wall_cpu=audit_time,score_wall_cpu=(clock()-tick).tolist()))
