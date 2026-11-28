"""Compare two feasible allocations of a single fixed-range target in noiseless PCP."""
import json
import math
import numpy as np


def evaluate():
    time, bins = 90, 189
    spacing = 1.2 / bins
    offset = (np.arange(bins) - bins // 2) * spacing
    penalty = 1 / math.sqrt(max(time, bins))
    rows = []
    for bandwidth in (1.5e9, 2e9):
        width = 299792458 / (2 * bandwidth)
        pulse = np.exp(-4 * math.log(2) * (offset / width) ** 2)
        effective_bins = (np.abs(pulse).sum() / np.linalg.norm(pulse)) ** 2
        for dwell in (1, 5, 10, 30, 90):
            target = np.zeros((time, bins))
            target[:dwell] = pulse
            sparse_cost = penalty * np.abs(target).sum()
            low_rank_cost = np.linalg.svd(target, compute_uv=False).sum()
            ratio = sparse_cost / low_rank_cost
            np.testing.assert_allclose(ratio, math.sqrt(dwell * effective_bins / bins))
            rows.append(dict(fwhm_mm=1000 * width, dwell_frames=dwell,
                             effective_bins=effective_bins, sparse_to_low_rank=ratio,
                             all_sparse_strictly_suboptimal=bool(ratio > 1)))
    return rows


if __name__ == '__main__':
    print(json.dumps(evaluate(), indent=2))
