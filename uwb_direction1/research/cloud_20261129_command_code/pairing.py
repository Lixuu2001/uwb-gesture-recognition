"""Construct disjoint within-person trials only for outcome evaluation."""
import hashlib
import numpy as np
from commands import TwoGestureCommand


def order(ids,u):
    return sorted(ids,key=lambda i:hashlib.sha256(f'20261129-code/{u}/{i}'.encode()).digest())


def trials(ids,y,u,active,maps):
    pools={t:order(ids[y==t],u) for t in np.unique(y)}
    first={t:p[:len(p)//2] for t,p in pools.items()}
    second={t:p[len(p)//2:] for t,p in pools.items()}
    known=sorted(set(active)&set(pools))
    unknown=sorted(set(pools)-set(active)-{11})
    n=min(min(len(first[k]) for k in known),min(len(second[k]) for k in known)//len(known))
    if n<=0 or len(unknown)<2:raise ValueError('Insufficient gesture support')
    anchors=np.array([i for t in known for i in first[t][:n]])
    truth=np.repeat(known,n)
    partners={}
    for arm,targets in maps.items():
        used={k:0 for k in second}
        result=[]
        for t in known:
            s=targets[list(active).index(t)]
            if s not in second:
                result.extend([-1]*n)
            else:
                i=used[s]; result.extend(second[s][i:i+n]);used[s]+=n
        partners[arm]=np.array(result,int)
        assert len(result)==len(anchors)
        used_ids=[i for i in result if i!=-1]+list(anchors)
        assert len(set(used_ids))==len(used_ids)
    same=[(i,j) for t in unknown for i,j in zip(first[t],second[t])]
    n2=min(min(len(first[t]),len(second[t])) for t in unknown)
    diff=[(i,j) for pos,t in enumerate(unknown) for i,j in zip(first[t][:n2],second[unknown[(pos+1)%len(unknown)]][:n2])]
    n3=min(min(len(first[t]) for t in unknown)//len(known),min(len(second[t]) for t in known)//len(unknown))
    mixed=[(first[t][j*n3+i],second[k][p*n3+i]) for p,t in enumerate(unknown) for j,k in enumerate(known) for i in range(n3)]
    negative=dict(same_unknown=same,different_unknown=diff,unknown_known=mixed,idle=list(zip(first.get(11,[]),second.get(11,[]))))
    for pairs in negative.values():assert len(set(np.asarray(pairs).ravel()))==2*len(pairs)
    return anchors,truth,partners,negative


def dispatch(first,second,active,mapping):
    controller=TwoGestureCommand(active,mapping)
    result=[]
    for a,b in zip(first,second,strict=True):
        controller.begin(a)
        result.append(controller.finish(b))
        assert controller.finish(b)==-1
    lookup=dict(zip(active,mapping))
    ref=[a if a in lookup and lookup[a]==b else -1 for a,b in zip(first,second)]
    np.testing.assert_array_equal(result,ref)
    return np.asarray(result,dtype=int)


def evaluate(ids,y,pred,u,active,maps):
    first,truth,partners,negative=trials(ids,y,u,active,maps)
    by_id=dict(zip(ids,pred))
    cmd=lambda xs:np.array([by_id.get(i,-1) for i in xs],int)
    common=np.logical_and.reduce([p>=0 for p in partners.values()])
    results={}
    for arm,mapping in maps.items():
        valid=partners[arm]>=0
        out=dispatch(cmd(first),cmd(partners[arm]),active,mapping)
        hit=out==truth
        stats=dict(available=int(valid.sum()),correct=int(hit[valid].sum()),missing=int((~valid).sum()),
              correct_common=int(hit[common].sum()),wrong_common=int(((out>=0)&~hit&common).sum()),
              known_rate=float(hit[common].mean()) if common.any() else None,
              lower=float((hit&valid).mean()),upper=float(((hit&valid)|~valid).mean()))
        for tag,pairs in negative.items():
            a,b=np.asarray(pairs,int).reshape(-1,2).T
            decision=dispatch(cmd(a),cmd(b),active,mapping)
            stats[tag]=dict(n=len(a),issued=int((decision>=0).sum()),rate=float((decision>=0).mean()) if len(a) else None)
        results[arm]=stats
    return dict(person=u,anchors=len(first),common=int(common.sum()),active_support={str(c):int((y==c).sum()) for c in active},
                per_class_anchors={str(c):int((truth==c).sum()) for c in active},arms=results),dict(
                anchors=first,intent=truth,common=common,**partners,**{k:np.asarray(v,int).reshape(-1,2) for k,v in negative.items()})
