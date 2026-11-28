"""Retain the fitted hosts, distance gates, exact split bindings and all sealed scores."""
from pathlib import Path
import json
import tarfile

from experiment import ROOT, sha, write


def main():
    result=ROOT/'archive'
    result.mkdir(exist_ok=False)
    files=[ROOT/'audit.json',ROOT/'PILOT.json',ROOT/'latency.json']
    for src in ['PROTOCOL.md','COMPARATORS.md','experiment.py','comparators.py','verify.py','latency.py','archive.py']:
        files.append(Path(__file__).with_name(src))
    for h in range(1,7):
        files += [ROOT/f'host{h}.pt',ROOT/f'gate{h}.npz',ROOT/f'train{h}.json',
                  ROOT/f'production_time{h}.json',ROOT/f'replay_time{h}.json',ROOT/f'control_time{h}.json',
                  ROOT/'production'/f'held{h}.npz',ROOT/'comparators'/f'held{h}.npz']
    archive=result/'uwb_full_source_inspector_v1.tgz'
    members={}
    with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
        for path in files:
            name=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else 'source/'+path.name
            members[name]=sha(path)
            tar.add(path,arcname=name)
    chunks=[]
    with archive.open('rb') as stream:
        while data:=stream.read(12*1024*1024):
            part=result/(archive.name+f'.part{len(chunks):02d}')
            part.write_bytes(data)
            chunks.append(dict(name=part.name,bytes=len(data),sha256=sha(part)))
    write(result/'index.json',dict(name=archive.name,bytes=archive.stat().st_size,sha256=sha(archive),
          members=members,chunks=chunks,audit_sha256=sha(ROOT/'audit.json'),
          replay={p.name:sha(p) for p in sorted((ROOT/'replay').glob('*.npz'))}))


if __name__=='__main__': main()
