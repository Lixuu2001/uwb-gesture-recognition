from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import resource
import subprocess
import sys
import tarfile

import numpy as np
from packets import encode, decode, request, send_refinement
from codec import encode_batch,decode_batch
from worker_import import producer as old
from trigger import calibrate,evidence,requests

HERE=Path(__file__).resolve().parent
ROOT=Path('/workspace/uwb-packet-refinement')
ARCHIVE=ROOT/'uwb_packet_refinement_v1.tgz'
Host,clock,read,write,sha=old.Host,old.clock,old.read,old.write,old.sha
STAGES=('encode','base_decode','base_infer','request_decode','second_infer','mixed_decode_infer','raw_infer','four_bit_audit')
ARMS=('base','four','mixed','select','margin','random')


def capture(host,raw,ids,folder):
    times=np.zeros((len(STAGES),2))
    rows=[]
    def timed(i,fn,*args):
        start=clock()
        value=fn(*args)
        times[i]+=clock()-start
        return value
    def forward(samples):
        z,m=host.checkpoint(samples)
        decision=np.where(m>=0,host.base[z.argmax(1)],-1)
        decision=np.where(decision==11,-1,decision)
        return z,m,decision
    for i in range(0,len(ids),32):
        batch=ids[i:i+32]
        x=raw[batch]
        b,f,m=timed(0,encode,x,batch)
        low=timed(1,decode,b)
        z,margin,base=timed(2,forward,low)
        def enhance():
            responses=[send_refinement(request(int(key)),pkt) for key,pkt in zip(batch,f)]
            return decode(b,responses)
        high=timed(3,enhance)
        fine=timed(4,forward,high)[2]
        mixed=timed(5,lambda:forward(decode(m))[2])
        native=timed(6,forward,x)[2]
        def check_full():
            original=encode_batch(x,'mulaw')
            np.testing.assert_array_equal(high,decode_batch(original))
            return [len(p) for p in original]
        four_sizes=timed(7,check_full)
        v,eligible=evidence(z,margin,host.base)
        sizes=[[len(ba),len(re),len(request(int(key))),len(mi),sz] for key,ba,re,mi,sz in zip(batch,b,f,m,four_sizes)]
        hashes=[[hashlib.sha256(p).digest() for p in group] for group in zip(b,f,m)]
        rows.append(dict(ids=batch,raw=native,base=base,four=fine,mixed=mixed,values=v,eligible=eligible,
                         sizes=np.array(sizes),digests=np.array(hashes,dtype='V32'),logits=z,margin=margin))
        if i==0:
            for name,buf in [('base',b[0]),('refine',f[0]),('mixed',m[0]),('request',request(int(batch[0])))]:
                (folder/(name+'.bin')).write_bytes(buf)
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]},times


def select(data,reference,cuts,h):
    req=requests(data['values'],data['eligible'],reference,cuts)
    rank=lambda i:hashlib.sha256(f'20261129/{h}/{i}'.encode()).digest()
    random=np.zeros(len(req),bool)
    random[sorted(range(len(req)),key=lambda j:rank(data['ids'][j]))[:int(req[:,0].sum())]]=True
    return np.column_stack((req,random))


def metrics(data,req):
    native=data['raw']
    ok=data['base']==native
    delta=(data['four']==native).astype(int)-ok.astype(int)
    sizes=data['sizes']
    assert (sizes==sizes[:1]).all()
    base_bytes,refine_bytes,request_bytes,mixed_bytes,four_bytes=map(int,sizes[0])
    fraction=float(req[:,0].mean())
    ret={}
    for j,a in enumerate(ARMS):
        take=req[:,j-3] if j>=3 else np.zeros(len(ok),bool)
        pred=np.where(take,data['four'],data['base']) if j>=3 else data[a]
        sub=delta[take]
        cost={'mixed':mixed_bytes,'four':four_bytes}.get(a,base_bytes)
        ret[a]=dict(agreement=float((pred==native).mean()),different=int((pred!=native).sum()),
                    requests=int(take.sum()),rescues=int((sub>0).sum()),breaks=int((sub<0).sum()),
                    bytes=cost*len(ok)+int(take.sum())*(refine_bytes+request_bytes))
    expected=fraction*delta.sum()
    return dict(n=len(ok),arms=ret,packet_sizes=sizes[0].tolist(),net_rescues=int(delta[req[:,0]].sum()),
        random_expected_net=float(expected),random_expected_agreement=float(ok.mean()+expected/len(ok)),
        beneficial_available=int((delta>0).sum()),harmful_available=int((delta<0).sum()))


def roles(h):
    routing=old.TRAINED/f'case2_held{h}'/'routing.npz'
    pins=read(old.HISTORY/'cloud_20261128_registration_transport/AUDIT.json')['members']
    assert sha(routing)==pins[f'case2_held{h}/routing.npz']
    with np.load(routing) as f,np.load(old.IDS) as meta:
        ids,u=meta['ids'],meta['users']
        assert len(ids)==len(set(ids))==6900 and set(u)==set(range(1,7))
        cal,test,train=f['validation'],f['test'],f['train']
        assert set(cal)<=set(ids[u==h%6+1]) and set(train)<=set(ids[~np.isin(u,[h,h%6+1])])
        np.testing.assert_array_equal(test,ids[u==h])
        return cal,test,train


def save_phase(h,phase,raw,ids,host):
    folder=ROOT/f'held{h}'/phase
    folder.mkdir(parents=True,exist_ok=False)
    data,times=capture(host,raw,ids,folder)
    np.savez_compressed(folder/'outputs.npz',**data)
    write(folder/'cost.json',dict(stages=STAGES,wall_cpu=times.tolist()))
    return data


def screen():
    ROOT.mkdir(exist_ok=True)
    old.inputs()
    raw=np.load(old.RAW,mmap_mode='r')
    h=1
    host=Host(h);cal,_,train=roles(h)
    ids=np.asarray(read(old.HISTORY/'cloud_20261128_command_review/SOURCE_PILOT.json')['ids'])
    with np.load(old.IDS) as f:assert set(ids)<=set(f['ids'][f['users']==3]) and len(ids)==96
    tick=clock()
    source=save_phase(h,'source',raw,ids,host)
    t=clock()-tick
    tick=clock()
    val=save_phase(h,'cal',raw,cal,host)
    ref,cuts=calibrate(val['values'],val['eligible'])
    req=select(val,ref,cuts,h)
    report=metrics(val,req);a=report['arms']
    report.update(source_n=len(source['ids']),source_wall_cpu=t.tolist(),validation_wall_cpu=(clock()-tick).tolist(),
        pass_screen=bool(report['net_rescues']>=1 and report['net_rescues']>report['random_expected_net'] and
                         a['select']['agreement']>=a['four']['agreement']-.025 and a['select']['bytes']<a['four']['bytes']),
        cuts=cuts.tolist(),users=dict(source=3,validation=2),held_processed=False)
    write(ROOT/'SCREEN.json',report)
    print('Validation',report['n'],report['net_rescues'],report['random_expected_net'],report['pass_screen'],flush=True)


def fold(h):
    resource.setrlimit(resource.RLIMIT_CPU,(240,240))
    raw=np.load(old.RAW,mmap_mode='r')
    cal,test,train=roles(h);host=Host(h)
    if h==1:
        with np.load(ROOT/'held1/cal/outputs.npz') as f:val={k:f[k] for k in f.files}
        np.testing.assert_array_equal(val['ids'],cal)
    else:val=save_phase(h,'cal',raw,cal,host)
    ref,cuts=calibrate(val['values'],val['eligible'])
    data=save_phase(h,'test',raw,test,host)
    prev=old.ROOT/f'held{h}/outputs.npz'
    assert sha(prev)==read(old.HISTORY/'cloud_20261128_echo_codec/FREEZE.json')['files'][f'held{h}/outputs.npz']
    with np.load(prev) as f:
        np.testing.assert_array_equal(test,f['ids'])
        np.testing.assert_array_equal(data['raw'],np.where(f['raw']==11,-1,f['raw']))
        mu=f['pred'][:,list(old.MODES).index('mulaw')]
        np.testing.assert_array_equal(data['four'],np.where(mu==11,-1,mu))
    np.savez_compressed(ROOT/f'held{h}/decisions.npz',requests=select(data,ref,cuts,h),reference=ref,cuts=cuts,train=train)


def freeze():
    files=[p for p in sorted(ROOT.glob('held*/*/*')) if p.is_file()]+sorted(ROOT.glob('held*/decisions.npz'))+[ROOT/'SCREEN.json']
    write(ROOT/'freeze.json',dict(members={str(p.relative_to(ROOT)):sha(p) for p in files},
          code={n:sha(HERE/n) for n in ('packets.py','trigger.py','run.py','PROTOCOL.md')},inputs=old.inputs()))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for p in files+[ROOT/'freeze.json']:tar.add(p,arcname=str(p.relative_to(ROOT)))


def campaign():
    assert read(ROOT/'SCREEN.json')['pass_screen']
    (ROOT/'campaign.lock').touch(exist_ok=False)
    def worker(h):subprocess.run([sys.executable,__file__,str(h)],timeout=900,check=True)
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(worker,range(1,7)))
    freeze()


if __name__=='__main__':
    old.jedan.init()
    action=sys.argv[1]
    if action=='screen':screen()
    elif action=='campaign':campaign()
    elif action=='close':
        assert not read(ROOT/'SCREEN.json')['pass_screen']
        freeze()
    else:fold(int(action))
