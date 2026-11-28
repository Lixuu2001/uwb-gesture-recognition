"""Measure the deployed on/off adapter on single, source-only UWB clips."""
import time

import numpy as np
import torch

from experiment import (DistanceGate, Inspector, KNOWN, MultiViewOSRNet, RAW,
                        ROOT, clock, config, seed, split, write)
from inspector_gate import InspectorWithDistance


def main():
    start = clock()
    seed()
    cfg = config()
    weights = torch.load(ROOT / 'host1.pt', map_location='cpu', weights_only=True)
    model = MultiViewOSRNet(cfg, len(KNOWN))
    model.load_state_dict(weights['model'])
    heads = {}
    for key, (state, phi, sigma) in weights['bank'].items():
        head = Inspector(cfg.dim * 2, cfg.inspector_hidden, cfg.inspector_latent)
        head.load_state_dict(state)
        heads[key] = (head.eval(), phi, sigma)
    gate = DistanceGate.load(ROOT / 'gate1.npz')
    adapter = InspectorWithDistance(model.eval(), heads, cfg, KNOWN, gate, 'cpu')
    ids, source, _, _, _ = split(1)
    raw = np.load(RAW, mmap_mode='r')
    chosen = ids[source[np.linspace(0, len(source) - 1, 33, dtype=int)]]
    for enabled in (False, True):
        adapter.predict(raw[chosen[:1]], enabled=enabled)
    milliseconds = {False: [], True: []}
    for i, index in enumerate(chosen[1:]):
        clip = np.ascontiguousarray(raw[index:index+1])
        for enabled in ((True, False) if i % 2 else (False, True)):
            before = time.perf_counter_ns()
            adapter.predict(clip, enabled=enabled)
            milliseconds[enabled].append((time.perf_counter_ns() - before) / 1e6)
    write(ROOT / 'latency.json', dict(
        units='ms per single clip, two Torch CPU threads; excludes acquisition and model loading',
        train_ids=chosen[1:].tolist(), fold=1, bank_size=len(gate.reference),
        off_ms=milliseconds[False], on_ms=milliseconds[True],
        median_off_ms=float(np.median(milliseconds[False])),
        median_on_ms=float(np.median(milliseconds[True])),
        paired_median_delta_ms=float(np.median(np.subtract(milliseconds[True], milliseconds[False]))),
        measured_wall_cpu_seconds=(clock()-start).tolist()))


if __name__ == '__main__':
    main()
