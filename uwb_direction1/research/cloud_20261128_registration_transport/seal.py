"""Check all output decisions before joining held labels and build a raw-readback archive."""
import io
import math
import tarfile
import numpy as np
from cell import HERE, ROOT, HOST, read, write, sha, split

ARCHIVE=ROOT/'uwb_registration_cases2to5_v1.tgz'


def audit_cell(case,h):
    ids,base,new,tr,ca,te,shots,_,yv=split(case,h)
    name=f'case{case}_held{h}'
    d=ROOT/name
    with np.load(HOST/name/'production.npz') as host, np.load(d/'routing.npz') as r, np.load(d/'detector.npz') as det:
        for k,idx in [('train',tr),('validation',ca),('support',shots),('test',te)]:
            np.testing.assert_array_equal(r[k],ids[idx])
        np.testing.assert_array_equal(r['classes'],base)
        np.testing.assert_array_equal(r['novel'],new)
        soft=np.exp(-(det['d']-det['d'].min(1,keepdims=True))/.7)
        ed=(soft*det['d']).sum(1)/soft.sum(1)
        native=np.r_[host['cal_host'],host['scores'][:,0]]
        pair=np.c_[native,-(.2*ed+.8*det['re'])]
        lo,med,hi=np.percentile(pair[:len(ca)],[25,50,75],axis=0)
        score=((pair-med)/np.maximum(hi-lo,1e-8)).sum(1)
        ix=len(ca)-math.ceil(.95*len(ca))
        threshold=np.sort(score[:len(ca)])[ix]
        np.testing.assert_allclose(score,det['scores'],rtol=4e-5,atol=3e-5)
        released=(det['scores'][len(ca):]>=det['cut'])
        # Two independent floating-point implementations may differ within roundoff at the cutoff.
        assert np.all((released==(score[len(ca):]>=threshold))|(abs(score[len(ca):]-threshold)<3e-5))
        old=np.where(released,host['pred'],-1)
        q=np.sort(r['cal_dist'][np.arange(len(ca)),yv])[math.ceil(.95*(len(ca)+1))-1]
        np.testing.assert_allclose(q,r['q'])
        for i,reg in enumerate(new):
            cols=np.r_[0:6,6+i*3:9+i*3]
            x=r['dist'][:,cols]
            def nearest(a,classes):
                return np.where(a.min(1)<=q,classes[np.argmin(a,axis=1)],-1)
            newpred=nearest(x[:,6:],reg)
            bp=nearest(x[:,:6],base)
            reference=np.column_stack([old, nearest(x,np.r_[base,reg]),np.where(old==-1,newpred,old),
                                       np.where(newpred==-1,old,newpred),np.where(bp==-1,newpred,bp)])
            np.testing.assert_array_equal(reference,r['decisions'][i])
    hist=read(d/'history.json')
    losses=np.asarray(hist['epochs'])
    assert np.isfinite(losses).all() and 1<=len(losses)<=53 and hist['best']==losses[:,2].argmin()+1
    assert len(losses)==53 or len(losses)-hist['best']==10
    return ids[te].tolist()


def seal():
    files=[ROOT/'pilot.json',ROOT/'campaign.json']
    for case in range(2,6):
        ids=[]
        for h in range(1,7):
            ids.extend(audit_cell(case,h))
            d=ROOT/f'case{case}_held{h}'
            files.extend(d/n for n in ['routing.npz','detector.npz','cost.json','best.pt','history.json'])
            files.append(ROOT/f'log_{case}_{h}.txt')
        assert len(set(ids))==len(ids)==6900
    cpu=sum(read(p)['total'][1] for p in files if p.name=='cost.json')
    assert cpu<=9600 and read(ROOT/'campaign.json')['wall_seconds']<=10800
    write(ROOT/'audit.json',dict(cells=24,distinct_queries=6900,settings=48,cpu_seconds=cpu,
        members={str(p.relative_to(ROOT)):sha(p) for p in files},
        source={p.name:sha(p) for p in [HERE/f for f in ['cell.py','campaign.py','seal.py','release.py','PROTOCOL.md']]}))
    files.append(ROOT/'audit.json')
    with tarfile.open(ARCHIVE,'x:gz',compresslevel=2) as tar:
        for path in files:
            tar.add(path,arcname=str(path.relative_to(ROOT)))
    parts=[]
    with ARCHIVE.open('rb') as f:
        while block:=f.read(8*1024*1024):
            part=ROOT/(ARCHIVE.name+f'.part{len(parts):02d}')
            part.write_bytes(block)
            parts.append(dict(name=part.name,size=len(block),sha256=sha(part)))
    write(ROOT/'index.json',dict(name=ARCHIVE.name,bytes=ARCHIVE.stat().st_size,sha256=sha(ARCHIVE),
                                 audit_sha256=sha(ROOT/'audit.json'),parts=parts))


if __name__=='__main__':
    seal()
