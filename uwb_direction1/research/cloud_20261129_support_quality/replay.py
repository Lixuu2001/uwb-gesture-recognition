"""Reconstruct enrollment decisions with explicit peer lists; replay fresh encoder outputs."""
import hashlib
import resource
import subprocess
import time
from campaign import np, HERE, OUT, PINS, RESULTS, RAW, IDS, ARMS, encoder, jedan, sha, write


def peer_rules(x,ids,injected):
    x = x.astype(float)
    scores = np.zeros((3,5))
    within = np.zeros_like(scores)
    for k in range(3):
        for j,p in enumerate(x[k]):
            own = np.median(np.linalg.norm(np.delete(x[k],j,axis=0)-p,axis=2),axis=0)
            within[k,j] = np.mean(own)
            other = [np.median(np.linalg.norm(group-p,axis=2),axis=0) for l,group in enumerate(x) if k!=l]
            scores[k,j] = max(np.median(np.log((1e-6+own)/(1e-6+r))) for r in other)
    remove = np.full((len(ARMS),3),-1,int)
    for k in range(3):
        if np.max(scores[k])>0:
            remove[1,k] = np.argmax(scores[k])
            remove[2,k] = min(range(5),key=lambda j:hashlib.sha256(f"support-quality-v1/blind/{ids[k,j]}".encode()).digest())
            remove[3,k] = np.argmax(within[k])
    remove[-1] = injected
    return scores, remove


def check(name, raw):
    with np.load(OUT/(name+".npz")) as f:
        subset=np.arange(len(f["ids"]))[::max(1,len(f["ids"])//8)][:8]
        unique=f["source_ids"]
        encoded=encoder(name,raw)(np.r_[unique,f["ids"][subset]])
        support,query=np.split(encoded,[len(unique)])
        count=0
        for role in range(2):
            for scenario in range(4):
                ids=f["support_ids"][role,scenario]
                clean=f["support_ids"][role,0]
                injected=f["injected"][role,scenario]
                expected=np.zeros_like(ids,dtype=bool)
                for k,j in enumerate(injected):
                    if j>=0: expected[k,j]=True
                np.testing.assert_array_equal(ids!=clean,expected)
                assert int(expected.sum())==int(scenario>0) and len(np.unique(ids))==15
                x=support[np.searchsorted(unique,ids)]
                scores,remove=peer_rules(x,ids,injected)
                np.testing.assert_allclose(scores,f["scores"][role,scenario],atol=2e-5)
                np.testing.assert_array_equal(remove,f["remove"][role,scenario])
                for arm,exclude in enumerate(remove):
                    distances=[]
                    for k,slot in enumerate(exclude):
                        retained=x[k] if slot<0 else np.delete(x[k],slot,axis=0)
                        cn=[];rad=[]
                        for v in range(3):
                            points=retained[:,v].astype(float)
                            if ARMS[arm]=="medoid":
                                total=[np.linalg.norm(points-z,axis=-1).sum() for z in points]
                                center=points[int(np.argmin(total))]
                            else:
                                center=np.mean(points,axis=0)
                            spread=np.sqrt(np.mean(np.sum((points-center)**2,axis=1)))
                            cn.append(center)
                            rad.append(float(f["floor"]) if spread<.001 else spread)
                        np.testing.assert_allclose(cn,f["center"][role,scenario,arm,k],atol=3e-5)
                        np.testing.assert_allclose(rad,f["spread"][role,scenario,arm,k],atol=3e-5)
                        distances.append(np.mean(np.linalg.norm(query-cn,axis=2),axis=1)/(np.mean(rad)+1e-6))
                    d=np.array(distances)
                    pred=f["registered"][role,d.argmin(0)]
                    pred[d.min(0)>float(f["q"])]=-1
                    base=f["native"][subset]
                    pred=np.where(base>=0,base,pred)
                    np.testing.assert_array_equal(pred,f["action"][role,scenario,arm,subset])
                    count+=len(subset)
        return dict(ids=f["ids"][subset].tolist(),decisions=count)


def main():
    assert (OUT/"production.json").exists() and not (OUT/"FREEZE.json").exists()
    resource.setrlimit(resource.RLIMIT_CPU,(180,180))
    t,c=time.monotonic(),time.process_time()
    jedan.init()
    raw=np.load(RAW,mmap_mode="r")
    names=[f"case{k}_held{h}" for k in range(2,5) for h in range(1,7)]
    detail={n:check(n,raw) for n in names}
    write(OUT/"replay.json",dict(checks=detail,wall_s=time.monotonic()-t,cpu_s=time.process_time()-c))
    files=[n+".npz" for n in names]+["pilot.json","pilot.npz","production.json","replay.json"]
    code=["PROTOCOL.md","enrollment.py","campaign.py","replay.py","score.py"]
    write(OUT/"FREEZE.json",dict(files={n:sha(OUT/n) for n in files},code={n:sha(HERE/n) for n in code},
          pins={k:PINS[k] for k in ("ids","raw")},native_routing=sha(RESULTS/"cloud_20261128_registration_transport/AUDIT.json"),
          implementation=subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip()))


if __name__=="__main__":
    main()
