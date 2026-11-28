"""Post-classification rejection using absolute support distance in radar space."""
import math
import numpy as np
from scipy.spatial.distance import cdist


def descriptors(raw):
    """Raw signed echo, (batch, three receivers, 90 time frames, 189 bins)."""
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim != 4 or x.shape[1:] != (3, 90, 189):
        raise ValueError('expected raw samples of shape (3,90,189)')
    x = x - x.mean(axis=2, keepdims=True)
    tiles = x.reshape(len(x),3,3,30,7,27)
    energy = np.einsum('nvitbr,nvitbr->nvib',tiles,tiles)
    total = energy.sum(axis=(2,3),keepdims=True)
    share = np.divide(energy,total,out=np.zeros_like(energy),where=total>0)
    left,right = tiles[:,:,:,:-1],tiles[:,:,:,1:]
    product = np.einsum('nvitbr,nvitbr->nvib',left,right)
    den = np.sqrt(np.einsum('nvitbr,nvitbr->nvib',left,left)*np.einsum('nvitbr,nvitbr->nvib',right,right))
    corr = np.divide(product,den,out=np.zeros_like(product),where=den>0)
    return np.stack((share,corr),axis=-1).reshape(len(x),126)


def fit_calibration(host, side):
    values = np.column_stack((host,side))
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('expected finite known calibration scores')
    lo, median, hi = np.quantile(values,[.25,.5,.75],axis=0)
    scale = np.maximum(hi-lo, 1e-8)
    scores = combine(values,median,scale)
    thresholds = np.sort(scores,axis=0)[len(values)-math.ceil(.95*len(values))]
    return median,scale,thresholds


def combine(pair, median, scale):
    return np.column_stack((pair[:,0],((pair-median)/scale).sum(1),pair[:,1]))


class DistanceGate:
    """Scores in column order: original host, host + distance, distance only."""
    def __init__(self, reference):
        ref = np.asarray(reference,dtype=float)
        if ref.ndim != 2 or ref.shape[1] != 126 or not len(ref) or not np.isfinite(ref).all():
            raise ValueError('expected finite training descriptors')
        self.mean = ref.mean(0)
        self.sd = np.maximum(ref.std(0),1e-8)
        self.reference = (ref-self.mean)/self.sd

    def distance_confidence(self, x):
        x = (np.asarray(x,dtype=float)-self.mean)/self.sd
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError('invalid query descriptors')
        out = np.empty(len(x))
        for i in range(0,len(x),128):
            out[i:i+128] = -cdist(x[i:i+128],self.reference).min(1)
        return out

    def calibrate(self, host_confidence, x):
        self.median,self.scale,self.thresholds = fit_calibration(host_confidence,self.distance_confidence(x))
        return self

    def decide(self, predicted, host_confidence, x):
        """Return original class IDs on acceptance and -1 on rejection, with all ablations."""
        pred = np.asarray(predicted)
        values = np.column_stack((host_confidence,self.distance_confidence(x)))
        if pred.shape != (len(values),) or not np.issubdtype(pred.dtype,np.integer) or (pred<0).any() or not np.isfinite(values).all():
            raise ValueError('expected original nonnegative integer labels and finite host scores')
        scores = combine(values,self.median,self.scale)
        return np.where(scores >= self.thresholds, pred.astype(np.int64)[:,None], -1), scores
