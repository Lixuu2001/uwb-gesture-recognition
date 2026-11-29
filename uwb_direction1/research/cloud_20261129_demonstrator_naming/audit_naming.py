"""Rebuild predictions per query using scalar pair comparisons and fresh embeddings."""
import hashlib
import itertools
import resource
import subprocess
import time
from run_naming import np,prior,OUT,HERE,PINS


def ranked(d,owners,independent):
    scores=[0.,0.,0.]
    rel=lambda left,right:(right-left)/(left+right+1e-6)
    for a,b in [(0,1),(0,2),(1,2)]:
        both=sorted(set(owners[a]) & set(owners[b]))
        votes=[]
        for i,j in (itertools.product(both,repeat=2) if independent else zip(both,both)):
            votes.append(rel(np.mean(d[a,owners[a]==i]),np.mean(d[b,owners[b]==j])))
        v=np.mean(votes) if votes else rel(d[a].mean(),d[b].mean())
        scores[a]+=v
        scores[b]-=v
    return int(np.argmax(scores))


def verify(name,raw):
    with np.load(OUT/(name+".npz")) as f,np.load(prior.OUT/(name+".npz")) as old:
        act=f["action"];native=f["native"];ids=f["ids"]
        np.testing.assert_array_equal(act[:,:,0],old["action"][:,:,0])
        gates=(act[:,:,0]>=0)&(native<0)
        assert np.all((act>=0)==(act[:,:,0:1]>=0))
        assert np.all((act==act[:,:,0:1])|gates[:,:,None])
        sets=[]
        for mask in gates.reshape(8,-1):
            pool=np.flatnonzero(mask)
            sets.append(pool[::max(1,len(pool)//8)][:8])
        pick=np.unique(np.concatenate(sets));supp=np.unique(f["support"])
        encoded=prior.encoder(name,raw)(np.r_[supp,ids[pick]])
        bank,query=np.split(encoded,[len(supp)])
        counts=0
        centers=old["center"][:,:,0];spreads=old["spread"][:,:,0]
        for i,subset in enumerate(sets):
            r,g=divmod(i,4)
            classes=f["registered"][r];ex=f["support"][r,g];ow=f["owners"][r,g]
            perm=np.stack([[ow[k,j] for j in sorted(range(5),key=lambda t:hashlib.sha256(
                f"naming-sham-v1/{ex[k,t]}".encode()).hexdigest())] for k in range(3)])
            for row in subset:
                x=query[np.searchsorted(pick,row)].astype(float)
                distance=np.linalg.norm(bank[np.searchsorted(supp,ex)]-x,axis=-1).mean(axis=2)
                proto=np.linalg.norm(centers[r,g]-x,axis=-1).mean(1)/(spreads[r,g].mean(1)+1e-6)
                winners=[proto.argmin(),distance.min(1).argmin(),distance.mean(1).argmin(),
                         ranked(distance,ow,False),ranked(distance,ow,True),ranked(distance,perm,False)]
                np.testing.assert_array_equal(act[r,g,:,row],classes[winners])
                counts+=len(winners)
        return dict(ids=ids[pick].tolist(),checks=counts)


def main():
    assert (OUT/"production.json").exists() and not (OUT/"FREEZE.json").exists()
    resource.setrlimit(resource.RLIMIT_CPU,(180,180))
    t,c=time.monotonic(),time.process_time();prior.jedan.init()
    raw=np.load(prior.RAW,mmap_mode="r")
    checks={f"case{k}_held{h}":verify(f"case{k}_held{h}",raw) for k in range(2,5) for h in range(1,7)}
    prior.write(OUT/"replay.json",dict(checks=checks,cpu_s=time.process_time()-c,wall_s=time.monotonic()-t))
    files=[n+".npz" for n in checks]+["pilot.json","pilot.npz","production.json","replay.json"]
    code=["PROTOCOL.md","naming.py","run_naming.py","audit_naming.py","score_naming.py"]
    prior.write(OUT/"FREEZE.json",dict(files={n:prior.sha(OUT/n) for n in files},code={n:prior.sha(HERE/n) for n in code},
               pins=PINS["pins"],parent_freeze=prior.sha(prior.RESULTS/"cloud_20261129_support_quality/FREEZE.json"),
               implementation=subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip()))


if __name__=="__main__":main()
