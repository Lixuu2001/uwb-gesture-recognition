"""Re-encode subsets, reconstruct source spread ratios independently, and replay all six policies."""
import hashlib
import itertools
import resource
import subprocess
import time
from radius_campaign import OUT,HERE,prior,FROZEN,np


def source_ratios(x,floor):
    ratios=[]
    for ix in itertools.combinations(range(5),3):
        triple=x[list(ix)].astype(float)
        for k,group in enumerate(triple):
            scores=[]
            for i,point in enumerate(group):
                own=np.median(np.linalg.norm(np.delete(group,i,axis=0)-point,axis=2),axis=0)
                other=[np.median(np.linalg.norm(g-point,axis=2),axis=0) for j,g in enumerate(triple) if j!=k]
                scores.append(max(np.median(np.log((own+1e-6)/(v+1e-6))) for v in other))
            kept=np.delete(group,np.argmax(scores),axis=0) if max(scores)>0 else group
            def radius(z):
                r=np.sqrt(np.sum(np.var(z,axis=0),axis=1))
                return np.mean(np.where(r<.001,floor,r))
            ratios.append(radius(kept)/radius(group))
    return np.array(ratios)


def verify(name,h,raw,meta):
    fname=name+".npz"
    with np.load(OUT/fname) as f,np.load(prior.OUT/fname) as prev:
        ss=f["source_ids"];idx=np.arange(len(f["ids"]))[::max(1,len(f["ids"])//8)][:8]
        test=f["ids"][idx]
        ids,owners=meta["ids"],meta["users"]
        train=~np.isin(owners,[h,h%6+1])
        source,users,labels=ids[train],owners[train],meta["labels"][train]
        for k,row in zip(f["base"][f["base"]!=11],ss):
            queues={u:sorted(source[(users==u)&(labels==k)],key=lambda i:hashlib.sha256(f"radius-source-v1/{i}".encode()).digest())
                    for u in np.unique(users)}
            count={u:0 for u in queues}
            for chosen in row:
                owner=min((u for u in queues if queues[u]),key=lambda u:(count[u],hashlib.sha256(f"radius-source-v1/{queues[u][0]}".encode()).digest()))
                assert queues[owner].pop(0)==chosen
                count[owner]+=1
        feats=prior.encoder(name,raw)(np.r_[ss.ravel(),test])
        ratios=source_ratios(feats[:25].reshape(5,5,3,-1),prev["floor"])
        np.testing.assert_allclose(ratios,f["ratios"],atol=1e-5)
        np.testing.assert_allclose(min(1.,ratios.mean()),float(f["scale"]),atol=1e-5)
        cc=prev["center"][:,:,:2];rs=prev["spread"][:,:,:2];classes=f["registered"]
        native=f["native"][idx];pred=f["action"][:,:,:,idx];names=f["names"][:,:,:,idx]
        for r,g,a in itertools.product(range(2),range(4),range(6)):
            center=cc[r,g,int(a in (1,3))]
            rad=rs[r,g,int(a in (2,3,4))].mean(axis=1)
            if a==5: rad=rad*f["scale"]
            for j,point in enumerate(feats[25:]):
                length=np.linalg.norm(point-center,axis=2).mean(axis=1)
                distances=length/(rad+1e-6)
                nearest=np.argmin(length/(rs[r,g,0].mean(1)+1e-6)) if a==4 else np.argmin(distances)
                pred_new=classes[r,nearest] if distances[nearest]<=f["q"] else -1
                assert names[r,g,a,j]==classes[r,nearest]
                assert pred[r,g,a,j]==(native[j] if native[j]>=0 else pred_new)
        return dict(ids=test.tolist(),decisions=int(pred.size),scale=float(f["scale"]))


def main():
    assert (OUT/"production.json").exists() and not (OUT/"FREEZE.json").exists()
    resource.setrlimit(resource.RLIMIT_CPU,(180,180));prior.jedan.init()
    t,c=time.monotonic(),time.process_time()
    raw=np.load(prior.RAW,mmap_mode="r")
    with np.load(prior.IDS) as m:
        checks={f"case{k}_held{h}":verify(f"case{k}_held{h}",h,raw,m) for k in range(2,5) for h in range(1,7)}
    prior.write(OUT/"replay.json",dict(checks=checks,cpu_s=time.process_time()-c,wall_s=time.monotonic()-t))
    files=[n+".npz" for n in checks]+["pilot.json","pilot.npz","production.json","replay.json"]
    code=["PROTOCOL.md","radius_campaign.py","radius.py","audit_radius.py","score_radius.py"]
    prior.write(OUT/"FREEZE.json",dict(files={n:prior.sha(OUT/n) for n in files},code={n:prior.sha(HERE/n) for n in code},
              pins=FROZEN["pins"],prior_freeze=prior.sha(prior.RESULTS/"cloud_20261129_support_quality/FREEZE.json"),
              implementation=subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip()))


if __name__=="__main__":
    main()
