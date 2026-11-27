"""Native GAP64 feature extraction after a fixed slow-time nuisance projection."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT/"research/cloud_20261128_echo_adaptation"), str(PROJECT/"tools")]
import worker as native
from second_order_core import fit_family, score

ROOT = Path("/workspace/uwb-loopback-private")
IDS = native.IDS
CACHE = Path("/workspace/uwb-bit-private/production")
ARMS = ("projected", "matched", "reversed", "clean", "native")
sha = native.sha


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def remove(x, v):
    coefficients = torch.einsum("bvtr,t->bvr", x, v)
    return x - coefficients[:,:,None,:] * v[None,None,:,None]


@torch.inference_mode()
def extract(model, raw, ids, pilot):
    begin, cpu = time.monotonic(), time.process_time()
    v = torch.tensor(0.9 ** np.arange(90), dtype=torch.float32)
    v /= torch.linalg.vector_norm(v)
    feats = {a:[] for a in ARMS[:3]}
    zeros = 0
    for i in range(0,len(ids),64):
        x = torch.from_numpy(np.array(raw[ids[i:i+64]],copy=True))
        projected = remove(x,v)
        orig_norm = torch.linalg.vector_norm(x,dim=-1,keepdim=True)
        target = torch.linalg.vector_norm(projected,dim=-1,keepdim=True)
        matched = torch.where(orig_norm>0,x*(target/orig_norm.clamp_min(torch.finfo(x.dtype).tiny)),projected)
        zeros += int(torch.count_nonzero(orig_norm==0))
        if pilot:
            unit = x / x.square().mean((2,3),keepdim=True).sqrt().clamp_min(1e-8)
            residual = remove(unit,v)
            denom = torch.linalg.vector_norm(unit,dim=(2,3)).clamp_min(1e-8)
            assert (torch.linalg.vector_norm(remove(residual,v)-residual,dim=(2,3))/denom).max() <= 2e-5
            assert (torch.linalg.vector_norm(matched,dim=-1,keepdim=True)-target).abs().max() <= 2e-5*orig_norm.max()
        for arm, z in zip(ARMS[:3],(projected, matched, remove(x,v.flip([0])))):
            z = z / z.square().mean((2,3),keepdim=True).sqrt().clamp_min(1e-8)
            batch = z.permute(0,2,1,3).reshape(len(x),90,567)
            feats[arm].append(model.feature_extractor(batch.transpose(1,2)).mean(-1).numpy())
    return {k:np.concatenate(vs) for k,vs in feats.items()}, dict(wall=time.monotonic()-begin,cpu=time.process_time()-cpu,zero_frames=zeros)


def execute(stage):
    pilot = stage == "pilot"
    folder = ROOT/stage
    folder.mkdir(exist_ok=False)
    native.setup()
    assert sha(native.DATA) == "3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    raw = np.load(native.DATA,mmap_mode="r")
    reference = json.loads((PROJECT/"results/cloud_20261128_echo_adaptation/BLIND_AUDIT.json").read_text())
    binding = json.loads((PROJECT/"results/cloud_20261128_bit_error_dependence/BLIND_AUDIT.json").read_text())
    with np.load(IDS) as z:
        ids,users = z["ids"],z["users"]
        assert len(np.unique(ids))==len(ids)==6900 and set(users)==set(range(1,7))
        for h in ([1] if pilot else range(1,7)):
            base = native.ROOT/"base"/f"h{h}"
            row = next(r for r in reference if r["held"]==h and r["arm"]=="original")
            assert sha(base/"best.pt")==row["model"]
            clean_file = CACHE/f"features{h}.npz"
            assert sha(clean_file)==binding[h-1]["hashes"]["features"]
            model = native.make_model("gap",native.SEED)
            model.load_state_dict(torch.load(base/"best.pt",map_location="cpu",weights_only=False)["model"])
            model.eval()
            use = ~np.isin(users,[h,h%6+1])
            train, val, test = ids[use],ids[users==h%6+1],ids[users==h]
            y, who = z["labels"][use],users[use]
            with np.load(clean_file) as clean:
                for key, arr in (("train",train),("validation",val),("test",test)):
                    np.testing.assert_array_equal(clean[key],arr)
                if pilot:
                    pick = np.random.default_rng(native.SEED).choice(len(train),192,replace=False)
                    _,timing = extract(model,raw,train[pick],True)
                    write(folder/"times1.json",timing)
                    continue
                train_feat, tr_cost = extract(model,raw,train,False)
                test_feat, te_cost = extract(model,raw,test,False)
                saved = {f"{arm}_{role}":data[arm] for arm in ARMS[:3] for role,data in (("train",train_feat),("test",test_feat))}
                np.savez(folder/f"features{h}.npz",**saved)
                train_feat["clean"], test_feat["clean"] = clean["train_x"],clean["test_x"]
                blind = dict(test=test,native=clean["test_logits"])
                times = dict(train_extract=tr_cost,test_extract=te_cost)
                state = dict(train=train,validation=val,test=test)
                for arm in ARMS[:-1]:
                    t=time.process_time()
                    mean,scale,bias,coef=fit_family(train_feat[arm].astype(float),y,who,[.1])
                    fit_cpu=time.process_time()-t
                    t=time.process_time()
                    blind[arm]=score(test_feat[arm].astype(float),mean,scale,bias,coef[0])
                    times[arm]=dict(fit_cpu=fit_cpu,infer_cpu=time.process_time()-t)
                    for k,a in zip(("mean","scale","bias","coef"),(mean,scale,bias,coef[0])):
                        state[arm+"_"+k]=a
                assert all(np.isfinite(a).all() for a in blind.values())
            np.savez_compressed(folder/f"heads{h}.npz",**state)
            np.savez_compressed(folder/f"blind{h}.npz",**blind)
            write(folder/f"times{h}.json",times)


def audit():
    manifest={}
    for h in range(1,7):
        for stem in ("features","heads","blind"):
            name=f"{stem}{h}.npz"
            dest=ROOT/"production"/name
            with np.load(dest) as a,np.load(ROOT/"replay"/name) as b:
                assert a.files==b.files
                for k in a: np.testing.assert_array_equal(a[k],b[k])
            manifest[name]=sha(dest)
        with (np.load(CACHE/f"features{h}.npz") as clean,np.load(ROOT/"production"/f"features{h}.npz") as feat,
              np.load(ROOT/"production"/f"heads{h}.npz") as model,np.load(ROOT/"production"/f"blind{h}.npz") as blind):
            np.testing.assert_array_equal(blind["test"],clean["test"])
            np.testing.assert_array_equal(blind["native"],clean["test_logits"])
            for arm in ARMS[:-1]:
                x=(clean["test_x"] if arm=="clean" else feat[arm+"_test"]).astype(float)
                weight = model[arm+"_coef"]/model[arm+"_scale"][:,None]
                out = x @ weight + (model[arm+"_bias"]-model[arm+"_mean"] @ weight)
                np.testing.assert_allclose(out,blind[arm],rtol=0,atol=1e-8)
                np.testing.assert_array_equal(out.argmax(1),blind[arm].argmax(1))
    write(ROOT/"AUDIT.json",manifest)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["pilot","production","replay","audit"])
    stage=p.parse_args().stage
    if stage=="audit": audit()
    else: execute(stage)
