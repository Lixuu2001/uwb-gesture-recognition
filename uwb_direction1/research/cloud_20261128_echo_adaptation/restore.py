"""Recover only exact best-model and frozen-logit members from checked private chunks."""
import hashlib
import json
import io
import tarfile
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / 'results'
PRIVATE = Path('/workspace/uwb-echo-private')


def read(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def recover():
    gap = RESULTS/'cloud_20261106_mmd_loso6_preparation'
    manifests = read(gap/'BASELINE_RECOVERY_INDEX.json')['manifests']
    manifests['1'] = read(RESULTS/'cloud_20261030_timemil_final/FINAL_DRIVE_BACKUP_RECEIPT.json')['manifest']
    records = {r['held']:r for r in read(gap/'BASELINE_NATIVE_AUDIT.json')['folds']}
    records[1] = read(RESULTS/'cloud_20261030_timemil_final/gap_ARM_COMPLETE.json')
    for h in range(1,7):
        m = manifests[str(h)]
        data = io.BytesIO()
        for c in m['chunks']:
            part = (PRIVATE/'chunks'/c['name']).read_bytes()
            assert len(part)==c['bytes'] and digest(part)==c['sha256']
            data.write(part)
        assert data.tell()==m['archive_bytes'] and digest(data.getbuffer())==m['archive_sha256']
        data.seek(0)
        with tarfile.open(fileobj=data,mode='r:gz') as tar:
            out = PRIVATE/'base'/f'h{h}'
            out.mkdir(parents=True,exist_ok=True)
            for file,tag in [('best.pt','checkpoint_sha256'),('predictions_unscored.npz','prediction_sha256')]:
                suffix = ('gap' if h==1 else f'held{h}')+'/'+file
                matches = [n for n in tar.getmembers() if n.isfile() and n.name.endswith(suffix)]
                assert len(matches)==1, (h,suffix,len(matches))
                raw = tar.extractfile(matches[0]).read()
                assert digest(raw)==records[h][tag]
                p=out/file
                if p.exists():assert digest(p.read_bytes())==records[h][tag]
                else:p.write_bytes(raw)
        print(h,m['archive_sha256'])


if __name__=='__main__':
    recover()
