"""Sequential selection after the receiver has identified an eligible alternative."""
import numpy as np

BLOCK=40
CAP=2
ARMS=('reserve','first','paced','static','matched_spacing','matched_top','unrestricted','none')


def values(distances,proposal,classes,scale):
    scores=np.zeros(len(proposal))
    rows=np.flatnonzero(proposal>=0)
    col=np.array([list(classes).index(c) for c in proposal[rows]],dtype=int)
    scores[rows]=1/(1+distances[rows,col]/scale[col])
    assert np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
    return scores


def calibrate(distances,labels,proposal,classes):
    col=np.array([list(classes).index(c) for c in labels])
    own=distances[np.arange(len(labels)),col]
    fallback=np.median(own)
    scale=np.maximum(1e-8,[np.median(own[labels==c]) if (labels==c).any() else fallback for c in classes])
    s=values(distances,proposal,classes,scale)
    v=np.zeros((BLOCK+1,CAP+1))
    for t in range(1,BLOCK+1):
        for k in range(1,CAP+1):
            skip=v[t-1,k]
            v[t,k]=np.maximum(skip,s+v[t-1,k-1]).mean()
            np.testing.assert_allclose(v[t,k],skip+np.maximum(0,s-(skip-v[t-1,k-1])).mean())
    cutoff=np.sort(s)[len(s)-1-len(s)//20]
    return scale,v,cutoff


class PromptQuota:
    def __init__(self,mode,table,cutoff):
        if mode not in ARMS[:4]:raise ValueError(mode)
        self.mode,self.table,self.cutoff=mode,table,cutoff
        self.position=0
        self.spent=0

    def ask(self,score):
        pos=self.position
        if pos==0:self.spent=0
        remaining=CAP-self.spent
        take=False
        if remaining and score>0:
            if self.mode=='reserve':
                t=BLOCK-pos-1
                take=score>=self.table[t,remaining]-self.table[t,remaining-1]
            elif self.mode=='paced':
                take=self.spent<1+pos//20
            elif self.mode=='static':
                take=score>self.cutoff
            else:take=True
        self.spent+=int(take)
        self.position=(pos+1)%BLOCK
        return bool(take)


def select(scores,order,table,cutoff):
    seq=scores[order]
    picks=np.zeros((len(ARMS),len(seq)),dtype=bool)
    for j,mode in enumerate(ARMS[:4]):
        controller=PromptQuota(mode,table,cutoff)
        picks[j]=[controller.ask(s) for s in seq]
    picks[6]=seq>0
    for start in range(0,len(seq),BLOCK):
        block=slice(start,start+BLOCK)
        eligible=np.flatnonzero(seq[block]>0)
        count=picks[0,block].sum()
        if count:
            rank=((2*np.arange(count)+1)*len(eligible))//(2*count)
            picks[4,start+eligible[rank]]=True
            top=np.argsort(-seq[block][eligible],kind='stable')[:count]
            picks[5,start+eligible[top]]=True
        assert np.all(picks[:6,block].sum(1)<=CAP)
        np.testing.assert_equal(picks[4:6,block].sum(1),[count,count])
    assert not picks[:,seq==0].any()
    return picks[:,np.argsort(order)]
