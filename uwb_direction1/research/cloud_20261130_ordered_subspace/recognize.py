"""Build cross-person template scores and fit each frozen ridge head."""
import json
import resource
import sys
from pathlib import Path

import numpy as np
from geometry import ARMS, HERE, OUT, RAW, RAW_SHA, IDS, IDS_SHA, clock, extract, matches, person_cells, save, sha, templates

PROJECT = HERE.parents[1]
sys.path.insert(0,str(PROJECT/"tools"))
from second_order_core import fit_family, score

CACHE = Path("/workspace/uwb-bit-private/production")
CLASSES = np.arange(12)
LEARNED = (*ARMS, "gap")
ALL = (*LEARNED,"native","standalone")


def fold(h, ids, users, basis, power, pin, phase):
    begin = clock()
    training = ~np.isin(users,[h,h%6+1])
    held = users==h
    train_ids = ids[training]
    source = users[training]
    with np.load(IDS) as f:
        targets = f["labels"][training]
    cells = person_cells(basis[training],power[training],targets,source)
    people = sorted(set(source))
    train_banks = {a:np.empty((len(targets),12)) for a in ARMS}
    for u in people:
        others = [v for v in people if v!=u]
        ix = users==u
        b,p = templates(cells,others,CLASSES)
        scores = matches(basis[ix],power[ix],b,p)
        for a in ARMS:
            train_banks[a][source==u] = scores[a]
    ref, profile = templates(cells,people,CLASSES)
    trained = clock()
    banks = matches(basis[held],power[held],ref,profile)
    inferred = clock()
    cache = CACHE/f"features{h}.npz"
    assert sha(cache)==pin
    with np.load(cache) as old:
        for k, expected in (("test",ids[held]),("train",train_ids),("validation",ids[users==h%6+1])):
            np.testing.assert_equal(old[k],expected)
        tr,te = old["train_x"],old["test_x"]
        state = dict(test=ids[held],train=train_ids,train_people=source,validation=old["validation"],
                     template=ref,profiles=profile,native=old["test_logits"],standalone=banks["ordered"])
        costs = {}
        for a in LEARNED:
            start = clock()
            design = tr if a=="gap" else np.column_stack((tr,train_banks[a]))
            mean,scale,bias,ws = fit_family(design.astype(float),targets,source,[.1])
            midpoint = clock()
            q = te if a=="gap" else np.column_stack((te,banks[a]))
            state[a] = score(q.astype(float),mean,scale,bias,ws[0])
            costs[a] = dict(fit_cpu=float((midpoint-start)[1]),score_cpu=float((clock()-midpoint)[1]))
            for k,v in zip(("mean","scale","bias","coef"),(mean,scale,bias,ws[0])):
                state[a+"_"+k]=v
            if a!="gap":
                state[a+"_train"]=train_banks[a]
                state[a+"_test"]=banks[a]
    assert all(np.isfinite(x).all() for x in state.values())
    dest=OUT/f"held{h}.npz"
    if phase=="production":
        with dest.open("xb") as f: np.savez_compressed(f,**state)
    else:
        with np.load(dest) as f:
            assert set(f.files)==set(state)
            for k,value in state.items(): np.testing.assert_equal(value,f[k])
    return dict(templates_and_train_matching=(trained-begin).tolist(),held_matching=(inferred-trained).tolist(),
                heads=costs,total=(clock()-begin).tolist(),gap_cache_sha=pin)


def main(phase):
    assert phase in ("production","replay")
    resource.setrlimit(resource.RLIMIT_CPU,(720,720))
    assert sha(IDS)==IDS_SHA and sha(RAW)==RAW_SHA
    assert json.loads((OUT/"source.json").read_text())["feasible"] and not (OUT/"freeze.json").exists()
    if phase=="replay": assert (OUT/"production.json").exists()
    (OUT/(phase+".lock")).touch(exist_ok=False)
    pins = json.loads((PROJECT/"results/cloud_20261128_bit_error_dependence/BLIND_AUDIT.json").read_text())
    with np.load(IDS) as f: ids,users=f["ids"],f["users"]
    assert len(set(ids))==6900 and set(users)==set(range(1,7))
    raw=np.load(RAW,mmap_mode="r")
    t=clock()
    b,p=extract(raw,ids)
    end=clock()
    times={}
    for h in range(1,7):
        times[h]=fold(h,ids,users,b,p,pins[h-1]["hashes"]["features"],phase)
        print(phase,h,times[h]["total"],flush=True)
    save(OUT/(phase+".json"),dict(folds=times,extract=(end-t).tolist(),total=(clock()-t).tolist()))


if __name__=="__main__": main(sys.argv[1])
