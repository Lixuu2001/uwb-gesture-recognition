"""Deterministic native feature extraction, with original logits for the blind audit."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "research/cloud_20261128_echo_adaptation"))
import worker as native

ROOT = Path("/workspace/uwb-bit-private")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "production", "replay"])
    args = parser.parse_args()
    native.setup()
    dest = ROOT / args.stage
    dest.mkdir(parents=True, exist_ok=False)
    ref = json.loads((PROJECT / "results/cloud_20261128_echo_adaptation/BLIND_AUDIT.json").read_text())
    raw = np.load(native.DATA, mmap_mode="r")
    assert native.sha(native.DATA) == "3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    with np.load(native.IDS) as z:
        ids, users = z["ids"], z["users"]
    assert sorted(set(users)) == list(range(1, 7)) and len(set(ids)) == 6900
    for h in ([1] if args.stage == "pilot" else range(1, 7)):
        base = native.ROOT / "base" / f"h{h}"
        source = next(r for r in ref if r["held"] == h and r["arm"] == "original")
        assert native.sha(base/"best.pt") == source["model"]
        assert native.sha(base/"predictions_unscored.npz") == source["output"]
        model = native.make_model("gap", native.SEED)
        model.load_state_dict(torch.load(base/"best.pt", weights_only=False, map_location="cpu")["model"])
        model.eval()
        train = ids[~np.isin(users, [h, h % 6 + 1])]
        groups = [("train", train), ("test", ids[users == h])]
        if args.stage == "pilot":
            groups = [("train", np.random.default_rng(native.SEED).choice(train, 192, replace=False))]
        saved = {"validation": ids[users == h % 6 + 1]}
        times = {}
        for role, split in groups:
            t = time.monotonic()
            cpu = time.process_time()
            feats, scores = [], []
            with torch.no_grad():
                for i in range(0, len(split), 64):
                    batch = native.batch(raw, split[i:i+64], "clean")
                    x = model.feature_extractor(batch.transpose(1,2)).mean(-1)
                    feats.append(x.numpy())
                    scores.append(model.head(x).numpy())
            saved[role] = split
            saved[role+"_x"] = np.concatenate(feats)
            saved[role+"_logits"] = np.concatenate(scores)
            times[role] = dict(wall=time.monotonic()-t, cpu=time.process_time()-cpu)
        if "test" in saved:
            with np.load(base/"predictions_unscored.npz") as ref_output:
                np.testing.assert_array_equal(saved["test"], ref_output["ids"])
                a,b = saved["test_logits"], ref_output["logits"]
                np.testing.assert_array_equal(a.argmax(1), b.argmax(1))
                assert abs(a-b).max() <= 1e-4
                times["max_native_logit_error"] = float(abs(a-b).max())
        np.savez(dest/f"features{h}.npz", **saved)
        (dest/f"extract{h}.json").write_text(json.dumps(times))


if __name__ == "__main__":
    main()
