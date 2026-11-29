"""Time the on-demand receiver and check the frozen requests independently of truth."""
import hashlib
import numpy as np
from run import ROOT,old,Host,clock,read,write,roles,ARMS
from packets import encode,decode,request,send_refinement
from codec import encode_batch,decode_batch

def score(host,x):
    logits,margin=host.checkpoint(x)
    top=host.base[logits.argmax(1)]
    active=(top!=11)&(margin>=0)
    return np.where(active,top,-1),logits,margin


def metrics(z,m,classes):
    top=classes[np.argmax(z,axis=1)]
    sorted_z=np.sort(z,axis=1)
    return abs(m),sorted_z[:,-1]-sorted_z[:,-2],top


def live_trigger(z,m,classes,cal):
    a,b,top=metrics(z,m,classes)
    ca,cb,ct=metrics(cal['logits'],cal['margin'],classes)
    def priority(a,b,top,margin):
        pa=np.array([(ca<=v).mean() for v in a])
        pb=np.array([(cb<=v).mean() for v in b])
        pa[top==11]=1.
        pb[margin<0]=1.
        return np.minimum(pa,pb),pa
    fit=priority(ca,cb,ct,cal['margin'])
    now=priority(a,b,top,m)
    return np.array([v<sorted(r)[len(r)//5] for v,r in zip(now,fit)]).T


def run(h):
    raw=np.load(old.RAW,mmap_mode='r')
    _,test,_=roles(h)
    folder=ROOT/f'held{h}'
    host=Host(h)
    total=[0,0]; count=0; costs=np.zeros((5,2))
    with np.load(folder/'cal/outputs.npz') as c, np.load(folder/'test/outputs.npz') as expected, np.load(folder/'decisions.npz') as frozen:
        cal={k:c[k] for k in ('logits','margin')}
        for j in range(0,len(test),32):
            ids=test[j:j+32];x=raw[ids]
            tick=clock()
            base,extra,_=encode(x,ids)
            costs[0]+=clock()-tick
            tick=clock()
            first,z,m=score(host,decode(base))
            ask=live_trigger(z,m,host.base,cal)
            costs[1]+=clock()-tick
            req=ask[:,0]
            np.testing.assert_array_equal(ask,frozen['requests'][j:j+len(ids),:2])
            sent=sum(map(len,base))
            tick=clock()
            if req.any():
                selected=np.flatnonzero(req)
                queries=[request(int(ids[i])) for i in selected]
                replies=[send_refinement(q,extra[i]) for q,i in zip(queries,selected)]
                sent+=sum(map(len,queries))+sum(map(len,replies))
                received=decode([base[i] for i in selected],replies)
                first[req]=score(host,received)[0]
            costs[2]+=clock()-tick
            ref=np.where(req,expected['four'][j:j+len(ids)],expected['base'][j:j+len(ids)])
            np.testing.assert_array_equal(first,ref)
            total[0]+=sent;count+=int(req.sum())
            tick=clock()
            fixed=encode_batch(x,'mulaw')
            costs[3]+=clock()-tick
            tick=clock()
            four=score(host,decode_batch(fixed))[0]
            costs[4]+=clock()-tick
            np.testing.assert_array_equal(four,expected['four'][j:j+len(ids)])
            total[1]+=sum(map(len,fixed))
    write(folder/'replay.json',dict(h=h,requests=count,total_bytes=total,
            stages=['sender_build_nested','receiver_base_and_independent_trigger','requested_exchange_and_second_infer',
                    'fixed_four_encode','fixed_four_decode_and_infer'],wall_cpu=costs.tolist(),id_and_command_agreement=True))


if __name__=='__main__':
    import sys
    old.jedan.init()
    run(int(sys.argv[1]))
