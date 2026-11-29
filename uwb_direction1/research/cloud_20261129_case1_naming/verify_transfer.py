"""Independently reconstruct support geometry and all four rules on fresh embeddings."""
import resource
import subprocess
import time
from transfer import host,OUT,HERE,PINS,STUDY,np,encode


def replay(h,raw):
    name=f"held{h}.npz"
    with np.load(OUT/name) as f,np.load(host.ROOT/name) as old:
        act=f["action"]
        native=old["base"]
        ordinary=old["decisions"][:,:,2]
        np.testing.assert_equal(act[:,0],ordinary)
        gates=(native<0)&(ordinary>=0)
        assert np.all((act>=0)==(ordinary[:,None]>=0)) and np.all((act==ordinary[:,None])|gates[:,None])
        picks=[rows[::max(1,len(rows)//8)][:8] for rows in map(np.flatnonzero,gates)]
        subset=np.unique(np.concatenate(picks));ids=f["ids"]
        feats=encode(h,raw,np.r_[f["support"].ravel(),ids[subset]]).astype(float)
        x=feats[:30].reshape(2,3,5,3,-1)
        checks=0
        all_dist=f["distances"]
        lookup=dict(zip(f["encoded"],range(len(f["encoded"]))))
        for r in range(2):
            for j in picks[r]:
                query=feats[30+np.searchsorted(subset,j)]
                values=[]
                for k in range(3):
                    shots=x[r,k]
                    center=shots.mean(0)
                    rms=np.sqrt(np.square(shots-center).sum(-1).mean(0))
                    radius=np.mean(np.where(rms<.001,old["spreads"][:6].mean(),rms))+1e-6
                    dc=np.mean([np.linalg.norm(v-w) for v,w in zip(query,center)])
                    de=np.mean([np.linalg.norm(v-w) for clip in shots for v,w in zip(query,clip)])
                    values.append([dc/radius,dc,de/radius,de])
                ds=np.array(values).T
                np.testing.assert_allclose(ds,all_dist[r,:,lookup[ids[j]]],rtol=3e-5,atol=3e-5)
                np.testing.assert_array_equal(host.NEW[r,ds.argmin(1)],act[r,:,j])
                checks+=4
        return dict(admitted_ids=[ids[sel].tolist() for sel in picks],checks=checks)


def main():
    t,c=time.monotonic(),time.process_time()
    assert (OUT/"production.json").exists() and not (OUT/"FREEZE.json").exists()
    resource.setrlimit(resource.RLIMIT_CPU,(120,120))
    raw=np.load(host.RAW,mmap_mode="r")
    runs={str(h):replay(h,raw) for h in range(1,7)}
    host.write(OUT/"replay.json",dict(folds=runs,wall_s=time.monotonic()-t,cpu_s=time.process_time()-c))
    files=["pilot.npz","pilot.json","production.json","replay.json"]+[f"held{h}.npz" for h in range(1,7)]
    code=["PROTOCOL.md","transfer.py","verify_transfer.py","release_transfer.py"]
    host.write(OUT/"FREEZE.json",dict(files={n:host.sha(OUT/n) for n in files},
              code={n:host.sha(HERE/n) for n in code},pins=PINS,parent_receipt=host.sha(STUDY/"PRIVATE_READBACK.json"),
              implementation=subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip()))


if __name__=="__main__":main()
