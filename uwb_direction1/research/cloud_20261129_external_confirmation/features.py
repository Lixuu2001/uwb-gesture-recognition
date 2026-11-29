"""Read public MAT blobs at a pinned revision. Keep labels in the separate index."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from scipy.io import loadmat

REV='b8a3b5beedbb9cbf4bf96c0f83ec08f6c30fb2f2'
SOURCE=Path('/tmp/uwb-mid-meta')
ROOT=Path('/workspace/uwb-external-confirmation')
HERE=Path(__file__).resolve().parent


def git(*args, inp=None):
    return subprocess.check_output(['git','-C',str(SOURCE),*args],input=inp)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name,value):
    dest=ROOT/name
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(dest)


def read(name):
    return json.loads((ROOT/name).read_text())


def clock():
    return np.array([time.monotonic(),time.process_time()])


def pool(x):
    if x.shape!=(100,9,60) or x.dtype.kind not in 'fiu' or not np.isfinite(x).all():
        raise ValueError(f'Unexpected source tensor {x.shape} {x.dtype}')
    x=x.astype(float)
    return (x/max(np.sqrt(np.mean(x*x)),1e-12)).reshape(10,10,9,6,10).mean(axis=(1,4)).ravel()


def manifest():
    rows=[]
    for line in git('ls-tree','-r',REV+':AuthenFeatures/D3').decode().splitlines():
        fields,path=line.split('\t')
        repetition=int(path[:-4].rsplit('_',1)[1])
        if repetition not in range(2,60,4):continue
        owner,gesture=path.split('/')[0].removesuffix('_S_feature').split('-RED-')
        rows.append(dict(group=owner,gesture=gesture,rep=repetition,path=path,blob=fields.split()[2],
                         id=hashlib.sha256(path.encode()).hexdigest()))
    rows.sort(key=lambda r:r['id'])
    assert len(rows)==len({r['id'] for r in rows})==1260
    assert len({r['group'] for r in rows})==6 and len({r['gesture'] for r in rows})==14
    return rows


def prefetch(rows):
    local=set(git('cat-file','--batch-all-objects','--batch-check=%(objectname)').decode().splitlines())
    missing=[r['blob'] for r in rows if r['blob'] not in local]
    for i in range(0,len(missing),60):
        batch=missing[i:i+60]
        git('-c','fetch.negotiationAlgorithm=noop','-c','maintenance.auto=false','fetch','origin',
            '--no-tags','--no-write-fetch-head','--recurse-submodules=no','--filter=blob:none','--stdin',
            inp=''.join(b+'\n' for b in batch).encode())


def prepare():
    ROOT.mkdir(exist_ok=True,mode=0o700)
    t=clock()
    rows=manifest()
    prefetch(rows)
    features=[]
    stamps=set()
    for i in range(0,len(rows),60):
        part=rows[i:i+60]
        request=''.join(r['blob']+'\n' for r in part).encode()
        # cat-file lets Git retrieve missing promised blobs on demand.
        stream=io.BytesIO(git('cat-file','--batch',inp=request))
        for row in part:
            obj,kind,size=stream.readline().split()
            assert obj.decode()==row['blob'] and kind==b'blob'
            buf=stream.read(int(size))
            assert stream.read(1)==b'\n' and hashlib.sha1(b'blob '+size+b'\0'+buf).hexdigest()==row['blob']
            x=loadmat(io.BytesIO(buf))['gesture_feature']
            digest=hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
            if digest in stamps:raise ValueError('Duplicate decoded recording: '+row['id'])
            stamps.add(digest)
            row['tensor_sha256']=digest
            features.append(pool(x))
        assert not stream.read()
    save('index.json',rows)
    np.save(ROOT/'features.npy',np.stack(features))
    save('source.json',dict(revision=REV,n=len(rows),unique=len(stamps),wall_cpu=(clock()-t).tolist(),
          feature_sha256=sha(ROOT/'features.npy'),manifest_sha256=sha(ROOT/'index.json'),
          cpu_scope='Python process; wall time includes Git subprocesses and download'))


if __name__=='__main__':prepare()
