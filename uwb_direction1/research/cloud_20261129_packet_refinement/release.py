"""Verify packets, sample IDs, decisions and readback before joining gesture intents."""
import hashlib
import tarfile
import numpy as np
from run import ROOT,HERE,ARCHIVE,old,read,sha,write,metrics,roles,ARMS,clock

def audit():
    freeze=read(ROOT/'freeze.json')
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['owner_only'] and receipt['raw_readback_verified'] and receipt['sha256']==sha(ARCHIVE)
    assert all(sha(HERE/n)==v for n,v in freeze['code'].items())
    assert sha(old.IDS)==freeze['inputs']['ids']
    files=dict(freeze['members'],**{'freeze.json':sha(ROOT/'freeze.json')})
    with tarfile.open(ARCHIVE) as tar:
        assert set(tar.getnames())==set(files)
        for n,v in files.items():assert sha(ROOT/n)==v==hashlib.sha256(tar.extractfile(n).read()).hexdigest()
    for h in range(1,7):
        folder=ROOT/f'held{h}'
        cal,test,train=roles(h)
        live=read(folder/'replay.json')
        with np.load(folder/'test/outputs.npz') as f,np.load(folder/'cal/outputs.npz') as v,np.load(folder/'decisions.npz') as d:
            for x,y in [(test,f['ids']),(cal,v['ids']),(train,d['train'])]:np.testing.assert_array_equal(x,y)
            outcomes=metrics(f,d['requests'])
            assert live['id_and_command_agreement'] and live['total_bytes']==[outcomes['arms'][a]['bytes'] for a in ('select','four')]
            assert live['requests']==outcomes['arms']['select']['requests']==outcomes['arms']['random']['requests']
            assert outcomes['arms']['random']['bytes']==outcomes['arms']['select']['bytes']
            for kind,obj in [('test',f),('cal',v)]:
                for j,n in enumerate(('base','refine','mixed')):
                    assert hashlib.sha256((folder/kind/(n+'.bin')).read_bytes()).digest()==bytes(obj['digests'][0,j])


def ablations(data,routes,h):
    ref=routes['reference']
    v=data['values']
    proportions=np.stack([np.searchsorted(col,x,side='right')/len(col) for col,x in zip(ref.T,v.T)])
    n=int(routes['requests'][:,0].sum())
    keys=[hashlib.sha256(f'20261129/{h}/{i}'.encode()).digest() for i in data['ids']]
    out={}
    for arm,score in [('absolute_margin',v[:,0]),('logit_gap',v[:,1]),('unconditional_min',proportions.min(0))]:
        selected=sorted(range(len(keys)),key=lambda j:(score[j],keys[j]))[:n]
        decision=data['base'].copy()
        decision[selected]=data['four'][selected]
        out[arm]=dict(agreement=float(np.mean(decision==data['raw'])),requests=n)
    return out


def evaluate(h,labels):
    folder=ROOT/f'held{h}'
    with np.load(folder/'test/outputs.npz') as f, np.load(folder/'decisions.npz') as frozen, np.load(old.TRAINED/f'case2_held{h}/routing.npz') as r:
        req=frozen['requests']; data={k:f[k] for k in f.files}
        y=np.array([labels[i] for i in f['ids']])
        known=np.isin(y,r['classes'])&(y!=11); unknown=~np.isin(y,r['classes'])&(y!=11);idle=y==11
        result=metrics(data,req)
        result['ablations']=ablations(data,frozen,h)
        result.update(h=h,known=int(known.sum()),unknown=int(unknown.sum()),idle=int(idle.sum()),
                      class_support=np.bincount(y,minlength=12).tolist(),cuts=frozen['cuts'].tolist())
        for j,a in enumerate(ARMS):
            pred=f[a] if j<3 else np.where(req[:,j-3],f['four'],f['base'])
            result['arms'][a].update(correct_known=float((pred[known]==y[known]).mean()),
                unknown_false=float((pred[unknown]>=0).mean()),idle_false=float((pred[idle]>=0).mean()) if idle.any() else None)
        result['raw_correct_known']=float((f['raw'][known]==y[known]).mean())
        result['raw_unknown_false']=float((f['raw'][unknown]>=0).mean())
        return result


def main():
    start=clock()
    audit()
    (ROOT/'score_once.lock').touch(exist_ok=False)
    with np.load(old.IDS) as f:labels=dict(zip(f['ids'],f['labels']))
    rows=[evaluate(h,labels) for h in range(1,7)]
    means={}
    for a in ARMS:
        means[a]={k:float(np.mean([r['arms'][a][k] for r in rows])) for k in ('agreement','correct_known','unknown_false')}
        for k in ('bytes','requests'):
            means[a][k+'_per_clip']=float(np.mean([r['arms'][a][k]/r['n'] for r in rows]))
    selected=means['select']; four=means['four']; mixed=means['mixed']
    dif=[r['arms']['select']['agreement']-r['arms']['four']['agreement'] for r in rows]
    vs_random=[r['arms']['select']['agreement']-r['random_expected_agreement'] for r in rows]
    savings=1-selected['bytes_per_clip']/four['bytes_per_clip']
    practical=dict(savings=savings,mean_agreement_change=float(np.mean(dif)),worst=min(dif),
        known_change=selected['correct_known']-four['correct_known'],unknown_change=selected['unknown_false']-four['unknown_false'])
    practical['pass_gate']=bool(savings>=.15 and practical['mean_agreement_change']>=-.005 and min(dif)>=-.02
                         and practical['known_change']>=-.01 and practical['unknown_change']<=.01)
    added=dict(random_gain=float(np.mean(vs_random)),paired=vs_random,wins=sum(x>1e-12 for x in vs_random),
               mixed_gain=selected['agreement']-mixed['agreement'],mixed_extra_bytes=selected['bytes_per_clip']/mixed['bytes_per_clip']-1)
    added['pass_gate']=bool(added['random_gain']>=.005 and added['wins']>=4 and added['mixed_gain']>0 and added['mixed_extra_bytes']<=.02)
    diff={k:[r['arms']['select']['agreement']-r['ablations'][k]['agreement'] for r in rows]
          for k in rows[0]['ablations']}
    wins=sum(min(d[i] for d in diff.values())>1e-12 for i in range(6))
    mechanism=dict(mean={k:float(np.mean(v)) for k,v in diff.items()},paired=diff,wins_all=wins,
                   pass_gate=bool(wins>=4 and min(np.mean(v) for v in diff.values())>=.0025))
    write(ROOT/'SUMMARY.json',dict(mechanism=mechanism,rows=rows,user_equal=means,practical=practical,added=added,
            random_expected_agreement=float(np.mean([r['random_expected_agreement'] for r in rows])),
            audit_release_wall_cpu=(clock()-start).tolist()))


if __name__=='__main__':main()
