"""Compare archived semantic-ridge decisions to the registered head on generated data."""
import json
import sys
from pathlib import Path
import numpy as np
import heads

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
import semantic_code as old
from second_order_core import fit_family,score

rng=np.random.default_rng(heads.SEED)
labels=np.tile(np.arange(12),80)
users=np.repeat(np.arange(4),240)
centers=rng.normal(size=(12,8))
shifts=rng.normal(size=(4,8))
x=centers[labels]+shifts[users]+rng.normal(size=(len(labels),8))
test=rng.normal(size=(256,8))
mean,scale,bias,coefs=fit_family(x,labels,users,[0.01])
legacy=old.decode(score(test,mean,scale,bias,coefs[0]),old.codes(20261004)["semantic"])
code=heads.codebook()
blocks,_=heads.blocks_and_weights(labels,users)
oof=np.empty((len(x),11))
for k in range(4):
    train=blocks!=k
    oof[~train]=heads.probabilities(heads.fit(x[train],labels[train],users[train],code),x[~train])
metric=heads.precisions(oof-code[labels],labels,users)["person"]
p=heads.probabilities(heads.fit(x,labels,users,code),test)
different=int(sum(legacy.argmax(1)!=heads.decode(p,code,metric).argmax(1)))
assert different>0
print(json.dumps(dict(generated_rows=len(test),different_from_archived_semantic_ridge=different,
    different_at_fixed_probabilities=heads.generated_check(),seed=heads.SEED)))
