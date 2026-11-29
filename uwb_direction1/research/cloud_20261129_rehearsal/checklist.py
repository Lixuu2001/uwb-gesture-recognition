"""One presence decision per configured gesture from five segmented attempts."""
from itertools import permutations
import numpy as np

ARMS = ('native','host_max','host_linear','detector_max','mixed_max','host_assignment','mixed_assignment')
TRIPLES = np.array(list(permutations(range(5),3))).T
PAIRS = np.array(list(permutations(range(5),2))).T


def assignment(evidence):
    """Batched maximum distinct-clip evidence lost when each command is removed."""
    i,j,k = TRIPLES
    full = (evidence[:,i,0]+evidence[:,j,1]+evidence[:,k,2]).max(axis=1)
    i,j = PAIRS
    others = [(evidence[:,i,a]+evidence[:,j,b]).max(axis=1) for a,b in ((1,2),(0,2),(0,1))]
    return full[:,None] - np.stack(others,axis=1)


def scores(host, detector, native, classes, menu):
    # Inputs have axes session, clip, and (for probabilities) full vocabulary.
    cols = [list(classes).index(c) for c in menu]
    h = host[:,:,cols]
    d = detector[:,:,cols]
    mixed = (h+d)/2
    denom = h.sum(axis=1)
    linear = np.divide((h*h).sum(axis=1),denom,out=np.zeros_like(denom),where=denom>0)
    return np.stack([(native[:,:,None]==np.array(menu)).any(axis=1),h.max(1),linear,d.max(1),
                     mixed.max(1),assignment(h),assignment(mixed)],axis=1)
