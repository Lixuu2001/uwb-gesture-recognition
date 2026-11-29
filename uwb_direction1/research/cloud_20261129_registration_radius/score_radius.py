"""Score the pinned, private-readback-verified crossover predictions once."""
import hashlib
import importlib.util
import tarfile
import time
from radius_campaign import np, OUT,HERE,prior
from radius import ARMS

path=HERE.parent/"cloud_20261129_support_quality"/"score.py"
spec=importlib.util.spec_from_file_location("support_metrics",path)
metrics=importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)


def cell(k,h,truth):
    result=[]
    with np.load(OUT/f"case{k}_held{h}.npz") as f:
        y=np.asarray([truth[i] for i in f["ids"]])
        actions,names=f["action"],f["names"]
        fallback=f["native"]<0
        for r in range(2):
            for g in range(4):
                orig=actions[r,g,0]; stats={}
                for j,a in enumerate(ARMS):
                    pred=actions[r,g,j]
                    stats[a]=metrics.evaluate(y,pred,f["base"],f["registered"][r],f["registered"][1-r])
                    stats[a].update(renamed_on_fallback=float((names[r,g,0,fallback]!=names[r,g,j,fallback]).mean()),
                             issue_to_reject=float(((orig>=0)&(pred<0)).mean()),
                             reject_to_issue=float(((orig<0)&(pred>=0)).mean()),
                             issued_name_change=float(((orig>=0)&(pred>=0)&(orig!=pred)).mean()))
                result.append(dict(case=k,held=h,role=r,scenario=g,stats=stats,scale=float(f["scale"]),
                         support=np.bincount(y,minlength=12).tolist(),registered=f["registered"][r].tolist()))
    return result


def average(rows):
    return {a:{k:float(np.mean([row["stats"][a][k] for row in rows])) for k in rows[0]["stats"][a]} for a in ARMS}


def effects(values):
    result={}
    for k in ("utility","new_correct","unknown_false"):
        o,c,r,b=[values[a][k] for a in ARMS[:4]]
        result[k]=dict(center=(c-o+b-r)/2,radius=(r-o+b-c)/2,interaction=b-c-r+o,both=b-o)
        assert abs(result[k]["center"]+result[k]["radius"]-(b-o))<1e-12
    return result


def main():
    freeze=prior.read(OUT/"FREEZE.json")
    receipt=prior.read(OUT/"PRIVATE_READBACK.json")
    assert receipt["owner_only"] and receipt["raw_readback_verified"] and prior.sha(OUT/receipt["name"])==receipt["sha256"]
    with tarfile.open(OUT/receipt["name"]) as arc:
        assert set(arc.getnames())==set(freeze["files"])|{"FREEZE.json"}
        for n in arc.getnames():
            assert hashlib.sha256(arc.extractfile(n).read()).hexdigest()==prior.sha(OUT/n)
    for root,files in ((HERE,freeze["code"]),(OUT,freeze["files"])):
        assert all(prior.sha(root/n)==v for n,v in files.items())
    assert prior.sha(prior.IDS)==freeze["pins"]["ids"]
    with (OUT/"score_once.lock").open("x") as f: f.write(f"{time.time()}\n")
    with np.load(prior.IDS) as m: truth=dict(zip(m["ids"],m["labels"]))
    rows=[r for k in range(2,5) for h in range(1,7) for r in cell(k,h,truth)]
    states={}
    for state,flag in [("clean",False),("corrupt",True)]:
        group=[r for r in rows if bool(r["scenario"])==flag]
        people=[average([r for r in group if r["held"]==h]) for h in range(1,7)]
        means=average(group)
        diffs={a:[p[a]["utility"]-p["ordinary"]["utility"] for p in people] for a in ARMS[1:]}
        contrast=[effects(p)["utility"]["radius"]-effects(p)["utility"]["center"] for p in people]
        states[state]=dict(means=means,people=people,by_case=[average([r for r in group if r["case"]==k]) for k in range(2,5)],
                           effects=effects(means),paired=diffs,radius_minus_center=contrast)
    clean,corr=states["clean"],states["corrupt"]
    delta=corr["paired"]["source_scale"]
    src,o=[corr["means"][a] for a in ("source_scale","ordinary")]
    contrast=np.array(corr["radius_minus_center"])
    practical=np.mean(delta)>=.01 and np.sum(np.array(delta)>0)>=4 and src["new_correct"]>=o["new_correct"]-.02 and src["unknown_false"]<o["unknown_false"] and np.mean(clean["paired"]["source_scale"])>=-.005
    prior.write(OUT/"SUMMARY.json",dict(states=states,rows=rows,practical=bool(practical),
                                        dominance=bool(contrast.mean()>=.005 and sum(contrast>0)>=4)))


if __name__=="__main__":
    main()
