import hashlib
import json
import tarfile
from pathlib import Path
from frozen_hosts import ROOT, sha

def main():
    dest=ROOT/'archive'
    dest.mkdir(exist_ok=False)
    audit=json.loads((ROOT/'audit.json').read_text())
    source=[ROOT/'audit.json',ROOT/'members.json',ROOT/'parts.json',Path(__file__).with_name('PROTOCOL.md')]
    source+=list(ROOT.glob('timing_*.json'))+list(ROOT.glob('inspector_h*.pt'))+list(ROOT.glob('*_gate_h*.npz'))
    source+=list(ROOT.glob('h*/tail_*unscored.npz'))
    source+=list((ROOT/'production').glob('*.npz'))
    assert len(list(ROOT.glob('inspector_h*.pt')))==6 and len(audit['hashes'])==42
    path=dest/'uwb_attached_distance_v1.tgz'
    members={}
    with tarfile.open(path,'w:gz',compresslevel=3) as tar:
        for f in sorted(source):
            n=str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else f.name
            tar.add(f,arcname=n)
            members[n]=sha(f)
    chunks=[]
    with path.open('rb') as stream:
        while buf:=stream.read(12*1024*1024):
            part=dest/(path.name+f'.part{len(chunks):02d}')
            part.write_bytes(buf)
            chunks.append(dict(name=part.name,bytes=len(buf),sha256=hashlib.sha256(buf).hexdigest()))
    (dest/'index.json').write_text(json.dumps(dict(name=path.name,bytes=path.stat().st_size,sha256=sha(path),
         members=members,chunks=chunks,audit_sha256=sha(ROOT/'audit.json'),replay=audit['hashes']),indent=2))

if __name__=='__main__': main()
