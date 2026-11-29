"""Calibration and single-event request priorities using only the first receiver output."""
import numpy as np


def evidence(logits,margin,classes):
    z=np.asarray(logits)
    top=np.sort(z,axis=1)
    return np.column_stack((np.abs(margin),top[:,-1]-top[:,-2])),np.column_stack((classes[z.argmax(1)]!=11,margin>=0))


def priorities(values,relevant,reference):
    rank=np.column_stack([np.searchsorted(ref,v,side='right')/len(ref) for ref,v in zip(reference.T,values.T)])
    rank=np.where(relevant,rank,1.)
    return np.column_stack((rank.min(1),rank[:,0]))


def calibrate(values,relevant):
    reference=np.sort(values,axis=0)
    scores=priorities(values,relevant,reference)
    cuts=np.sort(scores,axis=0)[len(scores)//5]
    return reference,cuts


def requests(values,relevant,reference,cuts):
    return priorities(values,relevant,reference)<cuts
