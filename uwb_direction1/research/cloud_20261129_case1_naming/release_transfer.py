"""Single six-fold release of labels after byte-for-byte private readback."""
import hashlib
import tarfile
import time
from transfer import host,OUT,HERE,STUDY,ARMS,np

RATES=("conditional","new_correct","macro_new","base_correct","unknown_false","utility")


def evaluate(y,p,orig,take,base,reg,residual):
    b,n,u=[np.isin(y,k) for k in (base,reg,residual)]
    assert np.all(b.astype(int)+n+u==1)
    correct=p==y
    bc,nc,far=correct[b].mean(),correct[n].mean(),(p[u]>=0).mean()
    return dict(conditional=float(correct[take].mean()) if take.any() else None,
                new_correct=float(nc),base_correct=float(bc),unknown_false=float(far),
                macro_new=float(np.mean([correct[y==k].mean() for k in reg if np.any(y==k)])),
                utility=float((bc+nc+1-far)/3),fixed=int(np.sum(take & (orig!=y) & correct)),
                broken=int(np.sum(take & (orig==y) & ~correct)))


def combine(stats):
    def mean(vals):
        present=[v for v in vals if v is not None]
        return float(np.mean(present)) if present else None
    return {a:{k:mean([x[a][k] for x in stats]) for k in RATES} for a in ARMS}


def decomposition(stats,key):
    sc,rc,se,re=[stats[a][key] for a in ARMS]
    return dict(pooling=((se-sc)+(re-rc))/2,unscaling=((rc-sc)+(re-se))/2,
                joint=re-sc,interaction=re-rc-se+sc)


def main():
    freeze=host.read(OUT/"FREEZE.json");receipt=host.read(OUT/"PRIVATE_READBACK.json")
    assert receipt["raw_readback_verified"] and receipt["owner_only"] and host.sha(OUT/receipt["name"])==receipt["sha256"]
    with tarfile.open(OUT/receipt["name"]) as arc:
        assert set(arc.getnames())==set(freeze["files"])|{"FREEZE.json"}
        for n in arc.getnames():
            assert hashlib.sha256(arc.extractfile(n).read()).hexdigest()==host.sha(OUT/n)
    for root,files in ((HERE,freeze["code"]),(OUT,freeze["files"])):
        assert all(host.sha(root/n)==v for n,v in files.items())
    assert host.sha(host.IDS)==freeze["pins"]["ids"] and host.sha(STUDY/"PRIVATE_READBACK.json")==freeze["parent_receipt"]
    with (OUT/"score_once.lock").open("x") as lock:lock.write(f"{time.time()}\n")
    with np.load(host.IDS) as m:truth=dict(zip(m["ids"],m["labels"]))
    rows=[]
    for h in range(1,7):
        with np.load(OUT/f"held{h}.npz") as f:
            y=np.asarray([truth[i] for i in f["ids"]])
            for r,reg in enumerate(host.NEW):
                actions=f["action"][r]; orig=actions[0]
                admitted=(f["native"]<0)&(orig>=0)
                take=admitted & np.isin(y,reg)
                stats={a:evaluate(y,p,orig,take,host.BASE,reg,host.NEW[1-r]) for a,p in zip(ARMS,actions)}
                rows.append(dict(h=h,role=r,support=np.bincount(y,minlength=12).tolist(),
                         eligible=int(np.isin(y,reg).sum()),admitted=int(admitted.sum()),true_admitted=int(take.sum()),stats=stats))
    people=[combine([row["stats"] for row in rows if row["h"]==h]) for h in range(1,7)]
    means=combine(people)
    def delta(a,k):
        return [p["pooled_raw"][k]-p[a][k] for p in people]
    d=delta("center_scaled","conditional");pool=delta("center_raw","conditional")
    host.write(OUT/"SUMMARY.json",dict(means=means,people=people,rows=rows,paired=dict(transfer=d,pooling_raw=pool,
        all_new=delta("center_scaled","new_correct")),effects={k:decomposition(means,k) for k in ["conditional","new_correct","utility"]},
        transport=bool(np.mean(d)>=.02 and sum(x>0 for x in d)>=4 and np.mean(delta("center_scaled","new_correct"))>0),
        specificity=bool(np.mean(pool)>=.005 and sum(x>0 for x in pool)>=4)))


if __name__=="__main__":main()
