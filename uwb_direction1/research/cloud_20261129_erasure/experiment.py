import hashlib
from pathlib import Path
import sys
import tarfile
import numpy as np

from wire import MODES,REGIMES,apply_link,decode,encode,recipes,receive
from codec import encode_batch,decode_batch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261129_packet_refinement'))
import run as prior
from run import Host,old,roles,clock,sha,read,write

ROOT=Path('/workspace/uwb-erasure')
ARCHIVE=ROOT/'uwb_erasure_freeze_v1.tgz'


def check_packets(clip,event,reference):
    for mode in range(3):
        blocks=encode(clip,event,mode)
        assert sum(len(w) for block in blocks for w in block)==34275
        np.testing.assert_array_equal(decode(blocks,event,mode),reference)
        for b,block in enumerate(blocks):
            expected=receive(block,event,b,mode)
            for s in range(5):
                got=receive(block[:s]+block[s+1:],event,b,mode)
                for j in range(4):
                    if mode==2 and s==j==3:
                        assert got[j] is None
                    else:
                        np.testing.assert_array_equal(got[j],expected[j])
            if mode==2:
                for s in range(3):
                    got=receive([p for i,p in enumerate(block) if i not in (3,s)],event,b,mode)
                    for j in range(3):np.testing.assert_array_equal(got[j],expected[j])


def capture(host,raw,ids,path):
    start=clock()
    stages=np.zeros((3,2))
    decisions=[]; errors=[]; masks=[]
    def infer(x):
        z,m=host.checkpoint(x)
        k=host.base[z.argmax(1)]
        return np.where((m>=0)&(k!=11),k,-1)
    for offset in range(0,len(ids),16):
        batch=ids[offset:offset+16]
        x=raw[batch]
        ref=decode_batch(encode_batch(x,'mulaw'))
        mask=np.stack([recipes(k) for k in batch])
        masks.append(mask)
        tick=clock()
        clean=infer(ref)
        stages[2]+=clock()-tick
        acts=np.empty((len(batch),3,4),int)
        mse=np.empty(acts.shape,float)
        for mode in range(3):
            tick=clock()
            wires=[encode(clip,int(i),mode) for clip,i in zip(x,batch)]
            stages[0]+=clock()-tick
            for regime in range(4):
                tick=clock()
                decoded=np.stack([decode(apply_link(blocks,flags[regime]),int(i),mode)
                                  for blocks,flags,i in zip(wires,mask,batch)])
                mse[:,mode,regime]=np.square(decoded-ref,dtype='d').mean(axis=(1,2,3))
                stages[1]+=clock()-tick
                tick=clock()
                if regime==0 or (mode!=2 and regime==1):
                    np.testing.assert_array_equal(decoded,ref)
                    acts[:,mode,regime]=clean
                else:
                    acts[:,mode,regime]=infer(decoded)
                stages[2]+=clock()-tick
        decisions.append(acts);errors.append(mse)
    np.savez_compressed(path,ids=ids,decisions=np.concatenate(decisions),mse=np.concatenate(errors),
                        keep=np.concatenate(masks),stages=stages,wall_cpu=clock()-start)


def main():
    ROOT.mkdir(exist_ok=True)
    (ROOT/'run.lock').touch(exist_ok=False)
    pins=old.inputs()
    old.jedan.init()
    raw=np.load(old.RAW,mmap_mode='r')
    ids=np.asarray(read(old.HISTORY/'cloud_20261128_command_review/SOURCE_PILOT.json')['ids'])
    with np.load(old.IDS) as m:assert len(ids)==96 and set(ids)<=set(m['ids'][m['users']==3])
    check_packets(raw[ids[0]],int(ids[0]),decode_batch(encode_batch(raw[ids[:1]],'mulaw'))[0])
    capture(Host(1),raw,ids,ROOT/'source.npz')
    with np.load(ROOT/'source.npz') as f:
        err=f['mse'][:,:,3].mean(axis=0)
        out=f['decisions']
        passed=bool(err[2]<err[1])
        write(ROOT/'SCREEN.json',dict(severe_mse=err.tolist(),pass_screen=passed,wall_cpu=f['wall_cpu'].tolist(),
              agreement=(out==out[:,:,[0]]).mean(axis=0).tolist()))
    print('Source screen',passed,flush=True)
    if passed:
        frozen=read(old.HISTORY/'cloud_20261129_packet_refinement/FREEZE.json')['members']
        for h in range(1,7):
            _,test,_=roles(h)
            ordered=sorted(test,key=lambda i:hashlib.sha256(f'wire-erasure-v1/{h}/{i}'.encode()).digest())
            selected=np.array(ordered[:192])
            dest=ROOT/f'held{h}.npz'
            capture(Host(h),raw,selected,dest)
            path=prior.ROOT/f'held{h}/test/outputs.npz'
            assert sha(path)==frozen[str(path.relative_to(prior.ROOT))]
            with np.load(path) as ref,np.load(dest) as f:
                mapping=dict(zip(ref['ids'],ref['four']))
                np.testing.assert_equal(f['decisions'][:,0,0],[mapping[i] for i in selected])
            print('Frozen held',h,flush=True)
    files=sorted(ROOT.glob('*.npz'))+[ROOT/'SCREEN.json']
    write(ROOT/'FREEZE.json',dict(members={f.name:sha(f) for f in files},inputs=pins,
        code={n:sha(HERE/n) for n in ('PROTOCOL.md','wire.py','experiment.py')}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for f in files+[ROOT/'FREEZE.json']:tar.add(f,arcname=f.name)


if __name__=='__main__':main()
