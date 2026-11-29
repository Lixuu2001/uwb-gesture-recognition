import hashlib
import importlib.util
import tarfile
import time
from run_naming import np,prior,OUT,HERE,ARMS

spec=importlib.util.spec_from_file_location("support_metrics",HERE.parent/"cloud_20261129_support_quality"/"score.py")
metrics=importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)


def cell(k,h,truth):
    rows=[]
    with np.load(OUT/f"case{k}_held{h}.npz") as f:
        y=np.array([truth[i] for i in f["ids"]])
        for r,regs in enumerate(f["registered"]):
            eligible=np.isin(y,regs)
            for g in range(4):
                p=f["action"][r,g]; orig=p[0]
                gate=(f["native"]<0)&(orig>=0);take=gate & eligible
                stats={}
                for a,pred in zip(ARMS,p):
                    x=metrics.evaluate(y,pred,f["base"],regs,f["registered"][1-r])
                    x["conditional"]=float(np.mean(pred[take]==y[take])) if take.any() else None
                    x["fix"]=int(np.sum(take & (orig!=y) & (pred==y)))
                    x["break"]=int(np.sum(take & (orig==y) & (pred!=y)))
                    x["correct_admitted"]=int(np.sum(take & (pred==y)))
                    stats[a]=x
                rows.append(dict(case=k,held=h,role=r,scenario=g,eligible=int(eligible.sum()),
                                 true_admitted=int(take.sum()),all_admitted=int(gate.sum()),
                                 common_owners=f["common"][r,g].tolist(),support=np.bincount(y,minlength=12).tolist(),stats=stats))
    return rows


RATES=("utility","conditional","base_correct","new_correct","macro_new","unknown_false")


def average(stats):
    def mean(xs):
        vals=[x for x in xs if x is not None]
        return float(np.mean(vals)) if vals else None
    return {a:{k:mean([x[a][k] for x in stats]) for k in RATES} for a in ARMS}


def main():
    freeze=prior.read(OUT/"FREEZE.json");receipt=prior.read(OUT/"PRIVATE_READBACK.json")
    assert receipt["owner_only"] and receipt["raw_readback_verified"] and prior.sha(OUT/receipt["name"])==receipt["sha256"]
    with tarfile.open(OUT/receipt["name"]) as arc:
        assert set(arc.getnames())==set(freeze["files"])|{"FREEZE.json"}
        for n in arc.getnames():
            assert hashlib.sha256(arc.extractfile(n).read()).hexdigest()==prior.sha(OUT/n)
    for root,files in ((HERE,freeze["code"]),(OUT,freeze["files"])):
        assert all(prior.sha(root/n)==v for n,v in files.items())
    assert prior.sha(prior.IDS)==freeze["pins"]["ids"]
    with (OUT/"score_once.lock").open("x") as f:f.write(f"{time.time()}\n")
    with np.load(prior.IDS) as m:truth=dict(zip(m["ids"],m["labels"]))
    rows=[r for k in range(2,5) for h in range(1,7) for r in cell(k,h,truth)]
    states={}
    for state,flag in [("clean",False),("corrupt",True)]:
        group=[r for r in rows if bool(r["scenario"])==flag]
        people=[];case_means={k:[] for k in range(2,5)}
        for h in range(1,7):
            host_means=[]
            for k in case_means:
                host=average([average([r["stats"] for r in group if (r["held"],r["case"],r["role"])==(h,k,j)]) for j in range(2)])
                host_means.append(host);case_means[k].append(host)
            people.append(average(host_means))
        means=average(people)
        delta={a:[p["matched"]["conditional"]-p[a]["conditional"] for p in people] for a in ARMS if a!="matched"}
        counts={k:sum(r[k] for r in group) for k in ("true_admitted","eligible","all_admitted")}
        counts.update({k:sum(r["stats"]["matched"][k] for r in group) for k in ("fix","break")})
        states[state]=dict(means=means,people=people,by_case={k:average(v) for k,v in case_means.items()},
                           paired=delta,counts=counts,undefined=sum(not r["true_admitted"] for r in group))
    clean=states["clean"];delta=clean["paired"]
    def passes(a,goal):
        return bool(np.mean(delta[a])>=goal and np.sum(np.array(delta[a])>0)>=4)
    prior.write(OUT/"SUMMARY.json",dict(states=states,rows=rows,
              practical=passes("ordinary",.02) and clean["means"]["matched"]["new_correct"]>clean["means"]["ordinary"]["new_correct"],
              specificity=all(passes(a,.005) for a in ("pooled","independent","sham"))))


if __name__=="__main__":main()
