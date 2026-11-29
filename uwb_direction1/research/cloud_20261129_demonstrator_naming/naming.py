"""Rank registered gesture names with a source-demonstrator-matched comparison."""
import hashlib
import itertools
import numpy as np

ARMS=("ordinary","nearest","pooled","matched","independent","sham")


def sham_owners(ids,owners):
    indices=[[j for j in sorted(range(5),key=lambda i:hashlib.sha256(
        f"naming-sham-v1/{row[i]}".encode()).digest())] for row in ids]
    return np.take_along_axis(owners,np.asarray(indices),axis=1)


def contrast(a,b):
    return (b-a)/(b+a+1e-6)


def pair_scores(distances,owners,independent=False):
    scores=np.zeros((len(distances),3))
    counts=[]
    for a,b in itertools.combinations(range(3),2):
        common=np.intersect1d(owners[a],owners[b])
        counts.append(len(common))
        if len(common):
            da=np.stack([distances[:,a,owners[a]==u].mean(1) for u in common],axis=1)
            db=np.stack([distances[:,b,owners[b]==u].mean(1) for u in common],axis=1)
            if independent:
                vote=contrast(da[:,:,None],db[:,None,:]).mean(axis=(1,2))
            else:
                vote=contrast(da,db).mean(1)
        else:
            vote=contrast(distances[:,a].mean(1),distances[:,b].mean(1))
        scores[:,a]+=vote
        scores[:,b]-=vote
    return scores,np.asarray(counts)


def names(query,support,ids,owners,classes):
    """Return alternate names for admitted queries. Inputs contain no held labels."""
    distances=np.stack([np.linalg.norm(query[:,None]-group,axis=-1).mean(-1)
                        for group in support],axis=1).astype(float)
    matched,counts=pair_scores(distances,owners)
    independent=pair_scores(distances,owners,True)[0]
    sham=pair_scores(distances,sham_owners(ids,owners))[0]
    winners=[distances.min(2).argmin(1),distances.mean(2).argmin(1),
             matched.argmax(1),independent.argmax(1),sham.argmax(1)]
    return classes[np.stack(winners)],counts
