"""Extract only the two fixed-tail score files per fold from verified Drive parts."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT=Path('/workspace/uwb-attached-distance')
RESULTS=Path(__file__).resolve().parents[2]/'results'
def digest(data):
    return hashlib.sha256(data).hexdigest()


def restore(h):
    canonical=RESULTS/'cloud_20261108_swad_loso6_canonical_private/full_backup/MEMBERS.json'
    full=json.loads(canonical.read_text())['members']
    expected={r['sha256']:Path(r['path']).name for r in full if f'/held{h}/run/train/tail_' in r['path']
              and r['path'].endswith('_unscored.npz')}
    assert len(expected)==2
    pattern='held1_production64_private' if h==1 else f'held{h}_completed_private'
    index=next((RESULTS/f'cloud_20261108_swad_loso6_{pattern}').glob('*backup/CLOUD_DOWNLOAD_INDEX.json'))
    spec=json.loads(index.read_text())
    members={r['path']:r['sha256'] for r in json.loads((index.parent/'MEMBERS.json').read_text())['members']}
    packed=io.BytesIO()
    for c in spec['chunks']:
        data=(ROOT/c['name']).read_bytes()
        assert digest(data)==c['sha256']
        packed.write(data)
    assert digest(packed.getbuffer())==spec['archive_sha256']
    packed.seek(0)
    dest=ROOT/f'h{h}'
    dest.mkdir(exist_ok=True)
    with tarfile.open(fileobj=packed,mode='r|gz') as tar:
        for entry in tar:
            sha=members.get(entry.name)
            if sha in expected:
                data=tar.extractfile(entry).read()
                assert digest(data)==sha
                (dest/expected.pop(sha)).write_bytes(data)
    assert not expected

if __name__=='__main__':
    import sys
    for h in map(int,sys.argv[1:]): restore(h)
