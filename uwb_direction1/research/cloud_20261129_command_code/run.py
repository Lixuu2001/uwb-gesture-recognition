import sys
import tarfile
from pathlib import Path
import numpy as np
from pairing import evaluate,order
from commands import design

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_command_review'))
from review import Host,RAW,IDS,TRAINED,previous,jedan,clock,read,sha,write
HISTORY=previous.PROJECT/'results'
ROOT=Path('/workspace/uwb-command-code')
ARCHIVE=ROOT/'uwb_command_code_v1.tgz'


def inputs():
    pins=read(HISTORY/'cloud_20261128_command_review/FREEZE.json')['inputs']
    assert sha(RAW)==pins['raw'] and sha(IDS)==pins['ids']
    return pins


def native(host,raw,ids):
    out=[]
    for i in range(0,len(ids),32):
        z,m=host.checkpoint(raw[ids[i:i+32]])
        k=host.base[z.argmax(1)]
        out.extend(np.where((k!=11)&(m>=0),k,-1))
    return np.array(out)


def roles(h):
    path=TRAINED/f'case2_held{h}'/'routing.npz'
    pins=read(HISTORY/'cloud_20261128_registration_transport/AUDIT.json')['members']
    assert sha(path)==pins[f'case2_held{h}/routing.npz']
    with np.load(path) as f,np.load(IDS) as d:
        ids,users=d['ids'],d['users']
        assert len(set(ids))==len(ids)==6900 and set(users)==set(range(1,7))
        keep=~np.isin(users,[h,h%6+1])
        np.testing.assert_array_equal(f['test'],ids[users==h])
        assert set(f['train'])<=set(ids[keep]) and set(f['validation'])<=set(ids[users==h%6+1])
        cmd=f['decisions'][0,:,0]
        return ids[keep],users[keep],d['labels'][keep],f['test'],f['validation'],np.where(cmd==11,-1,cmd)


def prepare(h,raw,screen=False):
    folder=ROOT/('source' if screen else f'held{h}')
    folder.mkdir(exist_ok=False)
    tick=clock()
    tr,u,y,test,val,frozen=roles(h)
    host=Host(h); active=host.base[host.base!=11]
    ix={i:j for j,i in enumerate(tr)}
    source=sorted(set(u)-({3} if screen else set()))
    chosen=np.array([ix[i] for who in source for c in active for i in order(tr[(u==who)&(y==c)],who)[:32]])
    train=tr[chosen]; p=native(host,raw,train)
    maps,matrix=design(active,u[chosen],y[chosen],p)
    np.savez_compressed(folder/'source.npz',ids=train,persons=u[chosen],truth=y[chosen],pred=p,categories=active,confusion=matrix)
    write(folder/'maps.json',maps)
    if screen:
        sel=u==3;ids=tr[sel]
        pred=native(host,raw,ids)
        result,pairs=evaluate(ids,y[sel],pred,3,active,maps)
        np.savez_compressed(folder/'audit.npz',ids=ids,labels=y[sel],pred=pred,**pairs)
        a=result['arms']
        result['pass_screen']=bool(result['common']==result['anchors'] and a['designed']['known_rate']>=.4
                         and a['designed']['same_unknown']['rate']<a['repeat']['same_unknown']['rate'])
        write(ROOT/'SCREEN.json',result)
    else:
        # Archived outcomes depend only on waveforms. Held intents are used in release().
        np.savez_compressed(folder/'frozen.npz',ids=test,pred=frozen,validation=val)
    write(folder/'cost.json',dict(wall_cpu=(clock()-tick).tolist(),n_fit=len(train)))


def archive():
    files=[p for p in sorted(ROOT.glob('*/*')) if p.is_file()]+[ROOT/'SCREEN.json']
    write(ROOT/'freeze.json',dict(members={str(p.relative_to(ROOT)):sha(p) for p in files},inputs=inputs(),
        code={n:sha(HERE/n) for n in ('PROTOCOL.md','commands.py','pairing.py','run.py')}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for p in files+[ROOT/'freeze.json']:tar.add(p,arcname=str(p.relative_to(ROOT)))


if __name__=='__main__':
    jedan.init()
    ROOT.mkdir(exist_ok=True)
    action=sys.argv[1]
    if action=='screen':
        inputs()
        prepare(1,np.load(RAW,mmap_mode='r'),screen=True)
        print('source screen',read(ROOT/'SCREEN.json')['pass_screen'])
    elif action=='campaign':
        assert read(ROOT/'SCREEN.json')['pass_screen']
        raw=np.load(RAW,mmap_mode='r')
        for h in range(1,7):prepare(h,raw)
        archive()
    elif action=='close':
        assert not read(ROOT/'SCREEN.json')['pass_screen']
        archive()
