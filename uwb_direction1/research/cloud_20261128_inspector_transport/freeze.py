"""Audit blinded splits and scores, then pack trained hosts for private readback."""
import json
import math
from pathlib import Path
import tarfile

import numpy as np
from worker import HERE, ROOT, IDS, FEATURES, roles, sha, write
from gate import descriptors
from experiment import RAW


def audit():
    with np.load(FEATURES) as f:
        desc=f['center'].reshape(-1,126)
        all_ids=f['ids']
    raw=np.load(RAW,mmap_mode='r')
    with np.load(IDS) as z:
        people=z['users']
        ids=z['ids']
    assert len(all_ids)==len(set(all_ids))==6900
    np.testing.assert_array_equal(ids,all_ids)
    records={}
    for case in range(2,6):
        for held in range(1,7):
            d=ROOT/f'case{case}_held{held}'
            done=json.loads((d/'done.json').read_text())
            for name,digest in done['digests'].items():
                assert sha(d/name)==digest
            assert done['digests']['production.npz']==done['digests']['replay.npz']
            ids,known,labels,warm,tr,ca,te=roles(case,held)
            assert set(people[tr])==set(range(1,7))-{held,held%6+1}
            assert set(people[ca])=={held%6+1} and set(people[te])=={held}
            assert set(labels)==set(known) and set(warm)<=set(tr)
            assert len(set(np.r_[ids[tr],ids[ca],ids[te]]))==len(tr)+len(ca)+len(te)
            with np.load(d/'production.npz') as p, np.load(d/'controls.npz') as c, np.load(d/'gate.npz') as g:
                for name,idx in [('warm',warm),('train',tr),('calibration',ca),('test',te)]:
                    np.testing.assert_array_equal(p[name],ids[idx])
                np.testing.assert_array_equal(p['known'],known)
                np.testing.assert_array_equal(p['pred'],c['pred'])
                np.testing.assert_array_equal(p['test'],c['test'])
                assert set(p['pred'])<=set(known)
                assert np.isfinite(c['scores']).all() and np.isfinite(p['scores']).all()
                np.testing.assert_array_equal(p['decision'],np.where(p['scores']>=p['thresholds'],p['pred'][:,None],-1))
                train=desc[tr]
                mean=train.mean(0)
                sd=np.maximum(train.std(0),1e-8)
                np.testing.assert_array_equal(g['reference'],(train-mean)/sd)
                def distance(row):
                    delta=(train-row)/sd
                    return -np.sqrt(np.square(delta).sum(1).min())
                cal_d=np.asarray([distance(desc[row]) for row in ca])
                pair=np.c_[p['cal_host'],cal_d]
                q1,center,q3=np.percentile(pair,[25,50,75],axis=0)
                iqr=np.maximum(q3-q1,1e-8)
                cut=len(ca)-math.ceil(.95*len(ca))
                thresholds=np.sort(np.c_[pair[:,0],((pair-center)/iqr).sum(1),cal_d],axis=0)[cut]
                np.testing.assert_allclose(p['thresholds'],thresholds,rtol=1e-10,atol=1e-10)
                np.testing.assert_array_equal(c['thresholds'],np.sort(c['calibration_scores'],axis=0)[cut])
                sample=np.arange(0,len(te),83)
                direct_desc=descriptors(raw[ids[te[sample]]])
                np.testing.assert_allclose(direct_desc,desc[te[sample]],rtol=1e-11,atol=1e-12)
                dist=np.asarray([distance(row) for row in direct_desc])
                np.testing.assert_allclose(p['scores'][sample,2],dist,rtol=1e-10,atol=1e-10)
                np.testing.assert_allclose(p['scores'][sample,1],
                    ((np.c_[p['scores'][sample,0],dist]-center)/iqr).sum(1),rtol=1e-10,atol=1e-10)
            records[d.name]=done['digests']
    write(ROOT/'audit.json',dict(folds=records,matched_inference_archives=len(records),
         checked_known_calibration='all clips',held_operating_decisions='all native and attached',
         held_descriptor_and_explicit_distance_check='every 83rd held clip in every cell'))


def pack():
    dest=ROOT/'archive'
    dest.mkdir(exist_ok=True)
    if (dest/'index.json').exists():
        raise FileExistsError(dest/'index.json')
    archive=dest/'uwb_inspector_cases2to5_v1.tgz'
    members={}
    with tarfile.open(archive,'w:gz',compresslevel=2) as tar:
        for path in [ROOT/'audit.json',ROOT/'origin.txt',ROOT/'signal_check.json',*sorted(ROOT.glob('case*_held*/*')),
                     *(HERE/n for n in ('PROTOCOL.md','worker.py','campaign.py','freeze.py','release.py','SIGNAL_CHECK.md','signal_check.py','RELATED_WORK.md'))]:
            name=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else 'source/'+path.name
            if path.name=='replay.npz': continue  # same bytes as archived production, bound by audit
            members[name]=sha(path)
            tar.add(path,arcname=name)
    chunks=[]
    with archive.open('rb') as f:
        while data:=f.read(12*1024*1024):
            part=dest/(archive.name+f'.part{len(chunks):02d}')
            part.write_bytes(data)
            chunks.append(dict(name=part.name,bytes=len(data),sha256=sha(part)))
    write(dest/'index.json',dict(name=archive.name,bytes=archive.stat().st_size,
         sha256=sha(archive),members=members,chunks=chunks,audit_sha256=sha(ROOT/'audit.json')))


if __name__=='__main__':
    audit()
    pack()
