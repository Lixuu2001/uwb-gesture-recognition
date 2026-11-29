"""One-shot cross-person search with a gallery-side local similarity penalty."""
import numpy as np

ARMS=('cosine','pooled_correction','view_correction','left','top','right')
K=8


def normalized(x):
    a=x.astype(float)
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)


def components(queries,background,gallery):
    g=normalized(gallery).transpose(1,2,0)
    q=normalized(queries).transpose(1,0,2)@g
    b=normalized(background).transpose(1,0,2)@g
    def topmean(s):
        return np.partition(s,-10,axis=-2)[...,-10:,:].mean(axis=-2)
    return q,topmean(b).mean(0),topmean(b.mean(0))


def scores(q,view_bias,pooled_bias):
    mean=q.mean(0)
    return np.stack([mean,2*mean-pooled_bias,2*mean-view_bias,*q])


def thresholds(validation_scores):
    arms,n,items=validation_scores.shape
    if items==0:
        return np.full(arms,np.inf)
    maxima=validation_scores.max(axis=2)
    return np.sort(maxima,axis=1)[:,-(n//20+1)]
