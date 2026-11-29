import hashlib
import sys
import tarfile
from pathlib import Path

import numpy as np

from receiver import ORDERS, descriptors, port_order, restore

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'cloud_20261129_command_code'))
from run import Host, IDS, RAW, TRAINED, clock, inputs, jedan, read, sha, write

ROOT = Path('/workspace/uwb-radar-order')
ARCHIVE = ROOT / 'uwb_radar_order_freeze_v1.tgz'


def ranked(ids, person):
    def key(i):
        return hashlib.sha256(f'radar-order-v1/{person}/{i}'.encode()).digest()
    return np.array(sorted(ids, key=key))


def means(raw, ids):
    blocks = [descriptors(raw[block]) for block in np.array_split(ids, len(ids) // 16)]
    return [np.concatenate(part).mean(axis=0) for part in zip(*blocks)]


def execute(h, raw, manifest):
    start = clock()
    by_person = {p: ranked(manifest['ids'][manifest['users'] == p], p) for p in range(1, 7)}
    source = sorted(set(by_person) - {h, h % 6 + 1})
    source_ids = np.stack([by_person[p][:64] for p in source])
    template = [np.mean(values, axis=0) for values in zip(*(means(raw, ids) for ids in source_ids))]
    startup = by_person[h][:64].reshape(4, 16)
    query = by_person[h][64:320]
    assert len(query) == 256 and len(set(np.r_[startup.ravel(), query, source_ids.ravel()])) == 576
    # Axes: startup block, simulated installation, score type, physical order reaching host.
    effective = np.empty((4, 6, 2), int)
    assigned = np.empty((4, 6, 2, 3), int)
    for b, ids in enumerate(startup):
        clips = raw[ids]
        observed = means(raw, ids)
        for w, wiring in enumerate(ORDERS):
            for method, (sample, reference) in enumerate(zip(observed, template)):
                ports = port_order(sample[list(wiring)], reference)
                final = tuple(wiring[k] for k in ports)
                np.testing.assert_array_equal(restore(restore(clips[:1], wiring), ports), restore(clips[:1], final))
                effective[b, w, method] = ORDERS.index(final)
                assigned[b, w, method] = ports
    calibrated = clock()
    host = Host(h)
    host_ready = clock()
    commands = []
    for wiring in ORDERS:
        decisions = []
        for ids in np.array_split(query, 8):
            z, m = host.checkpoint(restore(raw[ids], wiring))
            k = host.base[z.argmax(axis=1)]
            decisions.extend(np.where((k != 11) & (m >= 0), k, -1))
        commands.append(decisions)
    with np.load(TRAINED / f'case2_held{h}' / 'routing.npz') as f:
        assert set(f['test']) == set(by_person[h]) and set(f['validation']) <= set(by_person[h % 6 + 1])
        idx = dict(zip(f['test'], f['decisions'][0, :, 0]))
        original = np.array([idx[i] for i in query])
        np.testing.assert_array_equal(commands[0], np.where(original == 11, -1, original))
    np.savez_compressed(ROOT / f'held{h}.npz', source=source, source_ids=source_ids, startup=startup,
                        query=query, assigned=assigned, effective=effective, commands=commands,
                        active=host.base[host.base != 11], profile=template[0], energy=template[1],
                        seconds=np.stack([calibrated-start, host_ready-calibrated, clock()-host_ready]))
    print('Frozen held person', h, flush=True)


if __name__ == '__main__':
    ROOT.mkdir(exist_ok=True)
    if ARCHIVE.exists():
        raise FileExistsError(ARCHIVE)
    jedan.init()
    pins = inputs()
    with np.load(IDS) as manifest:
        assert set(manifest['users']) == set(range(1,7))
        raw = np.load(RAW, mmap_mode='r')
        for person in range(1, 7):
            path = ROOT / f'held{person}.npz'
            if path.exists():
                raise FileExistsError(path)
            execute(person, raw, manifest)
    data = sorted(ROOT.glob('held*.npz'))
    write(ROOT/'FREEZE.json', dict(inputs=pins, members={p.name:sha(p) for p in data},
          code={n:sha(HERE/n) for n in ('receiver.py','campaign.py','PROTOCOL.md')}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for f in data + [ROOT/'FREEZE.json']:
            tar.add(f,arcname=f.name)
