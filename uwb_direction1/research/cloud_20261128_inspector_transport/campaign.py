"""Run at most two distinct folds at a time, accounting from durable campaign start."""
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from worker import ROOT, HERE, INPUT_HASHES, sha

def work(job):
    case,held=job
    d=ROOT/f'case{case}_held{held}'
    d.mkdir(exist_ok=True)
    if (d/'done.json').exists():
        return
    with (d/'console.log').open('a') as log:
        subprocess.run([sys.executable,str(HERE/'worker.py'),str(case),str(held)],
                       stdout=log,stderr=log,check=True,timeout=max(1,deadline-time.time()))


if __name__=='__main__':
    os.umask(0o077)
    ROOT.mkdir(exist_ok=True)
    lock=(ROOT/'campaign.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    origin=ROOT/'origin.txt'
    if not origin.exists():
        origin.write_text(str(time.time()))
    deadline=float(origin.read_text())+9000
    assert time.time()<deadline
    for path,expected in INPUT_HASHES.items():
        assert sha(path)==expected,path.name
    jobs=[(case,h) for h in range(1,7) for case in range(2,6)]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        futures=[pool.submit(work,j) for j in jobs]
        try:
            for f in concurrent.futures.as_completed(futures):
                f.result()
        except BaseException:
            for f in futures: f.cancel()
            raise
