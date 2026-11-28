"""Run the four byte-identical-rate attachments with frozen case-2 LOSO hosts."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import resource
import tarfile
import hashlib
import numpy as np
from codec import MODES,encode_batch,decode_batch
from audit_codec import unpack_batch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_command_review'))
from review import RAW,IDS,TRAINED,Host,previous,jedan,clock,read,sha,write
ROOT=Path('/workspace/uwb-echo-codec')
ARCHIVE=ROOT/'uwb_echo_codec_six_folds_v1.tgz'
HISTORY=previous.PROJECT/'results'
STAGES=('raw_receiver','encode','decode','decoder_check','compressed_receiver')


def run(host,x,folder,prefix=False):
    costs=np.zeros((len(MODES),len(STAGES),2))
    start=clock()
    z,m=host.checkpoint(x)
    raw=np.where(m>=0,host.base[z.argmax(1)],-1)
    costs[0,0]=clock()-start
    pred=[];digest=[];sse=[];flags=[];length=[]
    for i,mode in enumerate(MODES):
        start=clock()
        packets=encode_batch(x,mode)
        costs[i,1]=clock()-start
        start=clock()
        values=decode_batch(packets)
        costs[i,2]=clock()-start
        start=clock()
        check,signs=unpack_batch(packets)
        np.testing.assert_array_equal(check,values)
        costs[i,3]=clock()-start
        if not (folder/(mode+'.bin')).exists():(folder/(mode+'.bin')).write_bytes(packets[0])
        if prefix:
            for short,full in zip(encode_batch(x[:2,:,:17],mode),packets[:2]):
                assert short[8:]==full[8:len(short)]
        start=clock()
        z,m=host.checkpoint(values)
        pred.append(np.where(m>=0,host.base[z.argmax(1)],-1))
        costs[i,4]=clock()-start
        digest.append([hashlib.sha256(p).digest() for p in packets])
        length.append([len(p) for p in packets])
        flags.append(signs.sum((1,2)))
        sse.append(np.square(values-x,dtype='d').sum((1,2,3)))
    assert np.all(np.array(length)==8+x.shape[1]*x.shape[2]*(4+(x.shape[3]+1)//2))
    return dict(raw=raw,pred=np.array(pred).T,digests=np.array(digest,dtype='V32').T,
                length=np.array(length).T,predictive=np.array(flags).T,sse=np.array(sse).T,
                energy=np.square(x,dtype='d').sum((1,2,3)),cost=costs)


def inputs():
    pins=read(HISTORY/'cloud_20261128_command_review/FREEZE.json')['inputs']
    assert sha(RAW)==pins['raw'] and sha(IDS)==pins['ids']
    return pins


def pilot():
    ROOT.mkdir(exist_ok=True)
    folder=ROOT/'pilot'
    folder.mkdir(exist_ok=False)
    inputs()
    source=read(HISTORY/'cloud_20261128_command_review/SOURCE_PILOT.json')['ids']
    with np.load(IDS) as f:
        assert len(source)==96 and set(source)<=set(f['ids'][f['users']==3])
    data=np.load(RAW,mmap_mode='r')
    host=Host(1)
    start=clock()
    batches=[run(host,data[row],folder,True) for row in np.array_split(source,3)]
    elapsed=clock()-start
    costs=np.sum([b['cost'] for b in batches],axis=0)
    # Explicit packet probes include a negative-zero predictor and real future perturbation via prefix checks.
    for mode in MODES:
        zeros=np.zeros((1,3,7,189),dtype='f4')
        packet=encode_batch(zeros,mode)
        check,signs=unpack_batch(packet)
        assert np.array_equal(check,zeros) and signs.all()==(mode=='dpcm')
        np.testing.assert_array_equal(decode_batch(packet),zeros)
    projected=float(elapsed[1]*6900/96)
    write(ROOT/'pilot.json',dict(ids=source,source=3,wall_cpu=elapsed.tolist(),projected_cpu=projected,
          costs=costs.tolist(),stages=STAGES,packet_bytes=int(batches[0]['length'][0,0]),
          raw_bytes=int(data[source[0]].nbytes),within_budget=projected<=1500))


def fold(h):
    resource.setrlimit(resource.RLIMIT_CPU,(240,240))
    folder=ROOT/f'held{h}'
    folder.mkdir(exist_ok=False)
    tick=clock()
    pins=read(HISTORY/'cloud_20261128_registration_transport/AUDIT.json')['members']
    path=TRAINED/f'case2_held{h}'/'routing.npz'
    assert sha(path)==pins[f'case2_held{h}/routing.npz']
    with np.load(IDS) as f,np.load(path) as r:
        people,ids=f['users'],f['ids']
        assert len(ids)==len(set(ids))==6900 and set(people)==set(range(1,7))
        test=r['test']; val=r['validation']; train=r['train']; native=r['decisions'][0,:,0]
        np.testing.assert_array_equal(test,ids[people==h])
        assert set(val)<=set(ids[people==h%6+1]) and set(train)<=set(ids[~np.isin(people,[h,h%6+1])])
    host=Host(h);data=np.load(RAW,mmap_mode='r')
    batches=[run(host,data[test[start:start+32]],folder) for start in range(0,len(test),32)]
    arrays={k:np.concatenate([b[k] for b in batches]) for k in batches[0] if k!='cost'}
    np.testing.assert_array_equal(arrays['raw'],native)
    np.savez_compressed(folder/'outputs.npz',ids=test,train=train,validation=val,base=host.base,**arrays)
    write(folder/'cost.json',dict(stages=STAGES,modes=MODES,wall_cpu=(clock()-tick).tolist(),
            costs=np.sum([b['cost'] for b in batches],axis=0).tolist()))


def campaign():
    assert read(ROOT/'pilot.json')['within_budget']
    (ROOT/'start.lock').touch(exist_ok=False)
    tick=clock()
    pins=inputs()
    def worker(h):
        subprocess.run([sys.executable,__file__,str(h)],check=True,timeout=900)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(worker,range(1,7)))
    files=['pilot.json']+[str(p.relative_to(ROOT)) for p in sorted(ROOT.glob('held*/*'))]
    elapsed=(clock()-tick).tolist()
    cpu=sum(read(ROOT/f'held{h}/cost.json')['wall_cpu'][1] for h in range(1,7))
    assert cpu<1500 and elapsed[0]<1500
    write(ROOT/'freeze.json',dict(files={n:sha(ROOT/n) for n in files},inputs=pins,cpu=cpu,wall=elapsed[0],
          code={n:sha(HERE/n) for n in ['experiment.py','codec.py','audit_codec.py','PROTOCOL.md']}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for n in files+['freeze.json']:tar.add(ROOT/n,arcname=n)


if __name__=='__main__':
    jedan.init()
    action=sys.argv[1]
    if action=='pilot':pilot()
    elif action=='campaign':campaign()
    else:fold(int(action))
