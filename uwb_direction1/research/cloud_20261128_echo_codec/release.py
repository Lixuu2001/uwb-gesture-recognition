"""Check the serialized evidence and release all six paired evaluations at once."""
import hashlib
import tarfile
import numpy as np
from worker_import import producer
from codec import MODES,encode,decode
from review import RAW,IDS,TRAINED,Host,jedan,read,write,sha,clock
ARCHIVE,HERE,ROOT=producer.ARCHIVE,producer.HERE,producer.ROOT
HISTORY,STAGES=producer.HISTORY,producer.STAGES
from audit_codec import unpack_batch

ARMS=('raw',)+MODES


def audit():
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    freeze=read(ROOT/'freeze.json')
    assert receipt['owner_only'] and receipt['raw_readback_verified'] and sha(ARCHIVE)==receipt['sha256']
    assert sha(RAW)==freeze['inputs']['raw'] and sha(IDS)==freeze['inputs']['ids']
    for file,value in freeze['code'].items():assert sha(HERE/file)==value
    members=dict(freeze['files'],**{'freeze.json':sha(ROOT/'freeze.json')})
    with tarfile.open(ARCHIVE) as tar:
        assert set(members)==set(tar.getnames())
        for name,digest in members.items():
            assert sha(ROOT/name)==hashlib.sha256(tar.extractfile(name).read()).hexdigest()==digest
    x=np.load(RAW,mmap_mode='r')
    seen=set()
    with np.load(IDS) as f:
        ids,users=f['ids'],f['users']
    for h in range(1,7):
        folder=ROOT/f'held{h}'
        host=Host(h)
        with np.load(folder/'outputs.npz') as f,np.load(TRAINED/f'case2_held{h}/routing.npz') as archived:
            np.testing.assert_array_equal(f['ids'],ids[users==h])
            np.testing.assert_array_equal(f['raw'],archived['decisions'][0,:,0])
            assert not seen.intersection(f['ids'])
            seen.update(f['ids'])
            for j,mode in enumerate(MODES):
                p=(folder/(mode+'.bin')).read_bytes()
                assert encode(x[f['ids'][0]],mode)==p and hashlib.sha256(p).digest()==bytes(f['digests'][0,j])
                independent,_=unpack_batch([p])
                np.testing.assert_array_equal(independent[0],decode(p))
                z,margin=host.checkpoint(independent)
                np.testing.assert_array_equal(np.where(margin>=0,host.base[z.argmax(1)],-1),f['pred'][:1,j])
    assert seen==set(ids)


def stats(raw,sem,y,base):
    native=np.where(raw==11,-1,raw)
    pred=np.where(sem==11,-1,sem)
    active=native>=0
    known=np.isin(y,base)&(y!=11)
    unknown=(~np.isin(y,base))&(y!=11)
    idle=y==11
    correct=pred==y
    return dict(agreement=float(np.mean(pred==native)),semantic_agreement=float(np.mean(sem==raw)),
        active_agreement=float(np.mean(pred[active]==native[active])),
        correct_known=float(correct[known].mean()),unknown_false=float((pred[unknown]>=0).mean()),
        idle_false=float((pred[idle]>=0).mean()) if idle.any() else None,
        correct_known_n=int(correct[known].sum()),unknown_false_n=int((pred[unknown]>=0).sum()),
        active_to_silence=int((active&(pred<0)).sum()),silence_to_active=int((~active&(pred>=0)).sum()),
        changed_active_name=int((active&(pred>=0)&(pred!=native)).sum()),changed=int((pred!=native).sum()))


def main():
    start=clock()
    jedan.init()
    audit()
    (ROOT/'score_once.lock').touch(exist_ok=False)
    with np.load(IDS) as f:truth=dict(zip(f['ids'],f['labels']))
    rows=[]
    for h in range(1,7):
        folder=ROOT/f'held{h}'
        with np.load(folder/'outputs.npz') as f:
            y=np.array([truth[i] for i in f['ids']])
            raw=f['raw'];base=f['base']
            known=np.isin(y,base)&(y!=11)
            costs=np.array(read(folder/'cost.json')['costs'])
            arms={'raw':stats(raw,raw,y,base)}
            for i,mode in enumerate(MODES):
                arms[mode]=stats(raw,f['pred'][:,i],y,base)
                error=float(f['sse'][:,i].sum())
                energy=float(f['energy'].sum())
                arms[mode].update(error_energy=error,signal_energy=energy,snr_db=10*np.log10(energy/error),
                    bytes=int(f['length'][:,i].sum()),predictive_frames=int(f['predictive'][:,i].sum()),
                    stage_wall_cpu={stage:costs[i,j].tolist() for j,stage in enumerate(STAGES) if j>0})
            rows.append(dict(h=h,n=len(y),known_n=int(known.sum()),idle_n=int((y==11).sum()),
                unknown_n=int(((~np.isin(y,base))&(y!=11)).sum()),class_support=np.bincount(y,minlength=12).tolist(),
                native_active=int(((raw>=0)&(raw!=11)).sum()),raw_receiver_wall_cpu=costs[0,0].tolist(),arms=arms))
    fields=('agreement','semantic_agreement','active_agreement','correct_known','unknown_false')
    means={a:{k:float(np.mean([r['arms'][a][k] for r in rows])) for k in fields} for a in ARMS}
    paired={}
    for other in MODES[:-1]:
        dif=[r['arms']['adaptive']['agreement']-r['arms'][other]['agreement'] for r in rows]
        paired[other]=dict(paired=dif,mean=float(np.mean(dif)),wins=sum(d>1e-12 for d in dif),worst=min(dif))
    wins=sum(min(v['paired'][h] for v in paired.values())>1e-12 for h in range(6))
    incremental=wins>=4 and all(v['mean']>=.005 for v in paired.values())
    pilot=read(ROOT/'pilot.json')
    ratio=pilot['raw_bytes']/pilot['packet_bytes']
    applicable={}
    for a in MODES:
        worst=min(r['arms'][a]['agreement'] for r in rows)
        dg=means[a]['correct_known']-means['raw']['correct_known']
        df=means[a]['unknown_false']-means['raw']['unknown_false']
        applicable[a]=dict(worst=worst,correct_known_change=dg,unknown_false_change=df,
            pass_gate=ratio>=6 and means[a]['agreement']>=.97 and worst>=.95 and dg>=-.01 and df<=.01)
    write(ROOT/'SUMMARY.json',dict(rows=rows,user_equal=means,ratio=ratio,practical=applicable,
          adaptive_minus_control=paired,wins_all=wins,incremental=incremental,audit_release_wall_cpu=(clock()-start).tolist()))


if __name__=='__main__':main()
