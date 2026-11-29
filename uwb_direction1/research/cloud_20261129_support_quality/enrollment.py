"""Inspect a three-gesture bank with five examples per gesture and three radar views."""
import hashlib
import numpy as np

ARMS = ("ordinary", "competitor", "blind", "within", "medoid", "oracle")


def hashed(key):
    return hashlib.sha256(("support-quality-v1/" + key).encode()).digest()


def inspect_bank(features):
    """Return one slot per nominal class to exclude, or -1 to keep all five."""
    x = np.asarray(features, dtype=float)
    if x.shape[:3] != (3, 5, 3) or x.ndim != 4 or not np.isfinite(x).all():
        raise ValueError("expected finite [3 classes, 5 examples, 3 radar views, D] features")
    distance = np.linalg.norm(x[:, :, None, None] - x[None, None, :, :], axis=-1)
    score, within = np.empty((3,5)), np.empty((3,5))
    for k in range(3):
        own = distance[k,:,k].copy()
        own[np.arange(5), np.arange(5)] = np.nan
        local = np.nanmedian(own, axis=1)
        within[k] = local.mean(axis=1)
        competitors = []
        for other in range(3):
            if other != k:
                rival = np.median(distance[k,:,other], axis=1)
                competitors.append(np.median(np.log((local+1e-6)/(rival+1e-6)), axis=1))
        score[k] = np.max(competitors, axis=0)
    return np.where(score.max(1)>0, score.argmax(1), -1), within, score


def prototype(points, floor, robust=False):
    if robust:
        distance = np.linalg.norm(points[:,None]-points[None,:],axis=-1)
        idx = distance.sum(axis=1).argmin(axis=0)
        center = points[idx,np.arange(3)]
    else:
        center = points.mean(axis=0)
    radius = np.sqrt(((points-center)**2).sum(-1).mean(axis=0))
    return center, np.where(radius<.001, floor, radius)


def make_banks(x, ids, floor, injected):
    selected, within, scores = inspect_bank(x)
    masks = np.full((len(ARMS),3), -1, int)
    masks[1] = selected
    masks[5] = injected
    for k in np.flatnonzero(selected>=0):
        masks[2,k] = min(range(5),key=lambda j:hashed(f"blind/{ids[k,j]}"))
        masks[3,k] = within[k].argmax()
    centers, spreads = [], []
    for arm, removed in zip(ARMS,masks):
        bank = [prototype(group[np.arange(5)!=slot],floor,arm=="medoid") for group,slot in zip(x,removed)]
        centers.append([a for a,b in bank])
        spreads.append([b for a,b in bank])
    return np.array(centers), np.array(spreads), masks, scores


def route(query, native, classes, centers, spreads, q):
    distances = np.column_stack([np.linalg.norm(query-p,axis=-1).mean(1)/(s.mean()+1e-6)
                                 for p,s in zip(centers,spreads)])
    choice = distances.argmin(axis=1)
    novel = np.where(distances[np.arange(len(query)),choice]<=q, classes[choice], -1)
    return np.where(native>=0,native,novel)
