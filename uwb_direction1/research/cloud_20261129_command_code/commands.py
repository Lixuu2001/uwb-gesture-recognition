"""Map two independently recognized movements to a single command."""
import itertools
import numpy as np


class TwoGestureCommand:
    def __init__(self, active_ids, confirmation_ids):
        self.confirmation = dict(zip(map(int,active_ids),map(int,confirmation_ids),strict=True))
        if len(self.confirmation)!=len(active_ids) or not set(self.confirmation.values())<=self.confirmation.keys():
            raise ValueError('Expected a confirmation gesture for each unique active command.')
        self.pending = None

    def begin(self, recognized):
        """Start a new two-movement attempt. No command is dispatched yet."""
        self.pending = int(recognized) if recognized in self.confirmation else None

    def finish(self, recognized):
        """A timeout or an unrecognized second movement cancels the pending action."""
        first,self.pending = self.pending,None
        if first is not None and recognized==self.confirmation[first]:
            return first
        return -1


def design(classes,people,y,pred):
    k=len(classes)
    matrix=np.empty((k,k))
    for i,t in enumerate(classes):
        rates=[]
        for u in np.unique(people):
            samples=pred[(people==u)&(y==t)]
            if samples.size:
                rates.append([((samples==c).sum()+.5)/(len(samples)+.5*(k+1)) for c in classes])
        if not rates:raise ValueError(f'No source examples for gesture {t}')
        matrix[i]=np.mean(rates,axis=0)
    diag=matrix.diagonal()
    def utility(choice):
        idx=list(choice)
        hit=np.mean(diag*diag[idx])
        false=np.mean(np.sum(matrix*matrix[:,idx],axis=1))
        return float(hit-false)
    idx=tuple(range(k))
    derangements=[p for p in itertools.permutations(idx) if all(a!=b for a,b in zip(idx,p))]
    shared=[(i,)*k for i in idx]
    maps={'repeat':idx,'delimiter':max(shared,key=utility),'cyclic':idx[1:]+idx[:1],
          'designed':max(derangements,key=utility)}
    return {name:classes[list(assignment)].tolist() for name,assignment in maps.items()},matrix
