"""Release the 36 intact and 108 contaminated banks together after raw readback."""
import hashlib
import tarfile
import time
from campaign import np, OUT, IDS, HERE, ARMS, read, write, sha


def evaluate(y,p,base,new,residual):
    b,n,u=[np.isin(y,k) for k in (base,new,residual)]
    assert np.all(b.astype(int)+n+u==1)
    correct=p==y
    bc,nc,far=correct[b].mean(),correct[n].mean(),(p[u]>=0).mean()
    return dict(utility=float((bc+nc+1-far)/3),base_correct=float(bc),new_correct=float(nc),
                unknown_false=float(far),macro_new=float(np.mean([correct[y==k].mean() for k in new if np.any(y==k)])))


def cell(case,h,labels):
    with np.load(OUT/f"case{case}_held{h}.npz") as f:
        y=np.asarray([labels[i] for i in f["ids"]])
        rows=[]
        for role in range(2):
            for scenario in range(4):
                remove=f["remove"][role,scenario]
                wrong=f["injected"][role,scenario]
                contaminated=wrong>=0
                pred=f["action"][role,scenario]
                by_arm={}
                for j,a in enumerate(ARMS):
                    measures=evaluate(y,pred[j],f["base"],f["registered"][role],f["registered"][1-role])
                    measures.update(false_delete=float(np.mean(remove[j,~contaminated]>=0)),
                                    any_delete=float(np.any(remove[j]>=0)),
                                    changed_action=float(np.mean(pred[j]!=pred[0])))
                    if scenario:
                        measures["localized"]=float(remove[j,contaminated][0]==wrong[contaminated][0])
                    by_arm[a]=measures
                rows.append(dict(case=case,h=h,role=role,scenario=scenario,support=np.bincount(y,minlength=12).tolist(),
                                 base=f["base"].tolist(),registered=f["registered"][role].tolist(),
                                 injected=wrong.tolist(), donor_class=int(f["donor_class"][role,scenario]),
                                 measures=by_arm))
    return rows


def aggregate(rows):
    # Each intact cell has one observation and each damaged cell has three.
    return {a:{k:float(np.mean([r["measures"][a][k] for r in rows])) for k in rows[0]["measures"][a]} for a in ARMS}


def main():
    freeze=read(OUT/"FREEZE.json")
    receipt=read(OUT/"PRIVATE_READBACK.json")
    assert receipt["owner_only"] and receipt["raw_readback_verified"] and sha(OUT/receipt["name"])==receipt["sha256"]
    with tarfile.open(OUT/receipt["name"]) as arc:
        assert set(arc.getnames())==set(freeze["files"])|{"FREEZE.json"}
        for n in arc.getnames():
            assert hashlib.sha256(arc.extractfile(n).read()).hexdigest()==sha(OUT/n)
    for root,files in ((HERE,freeze["code"]),(OUT,freeze["files"])):
        assert all(sha(root/n)==v for n,v in files.items())
    assert sha(IDS)==freeze["pins"]["ids"]
    with (OUT/"score_once.lock").open("x") as lock:
        lock.write(f"{time.time()}\n")
    with np.load(IDS) as f:
        truth=dict(zip(f["ids"],f["labels"]))
    rows=[r for c in range(2,5) for h in range(1,7) for r in cell(c,h,truth)]
    averages,by_person,by_case={},{},{}
    for name,flag in [("clean",False),("corrupt",True)]:
        group=[r for r in rows if bool(r["scenario"])==flag]
        by_person[name]=[aggregate([r for r in group if r["h"]==h]) for h in range(1,7)]
        by_case[name]=[aggregate([r for r in group if r["case"]==c]) for c in range(2,5)]
        averages[name]=aggregate(group)
    def difference(state,control):
        return [p["competitor"]["utility"]-p[control]["utility"] for p in by_person[state]]
    paired={state:{a:difference(state,a) for a in ARMS if a!="competitor"} for state in averages}
    def clears(a,gain):
        v=np.array(paired["corrupt"][a])
        return bool(v.mean()>=gain and np.sum(v>0)>=4)
    clean,corrupt=[averages[state]["competitor"] for state in ("clean","corrupt")]
    write(OUT/"SUMMARY.json",dict(means=averages,by_person=by_person,by_case=by_case,paired=paired,rows=rows,
            detection=corrupt["localized"]>=.60 and clean["false_delete"]<=.10,
            practical=clears("ordinary",.01) and bool(np.mean(paired["clean"]["ordinary"])>=-.005),
            specificity=all(clears(a,.005) for a in ("medoid","blind","within"))))


if __name__=="__main__":
    main()
