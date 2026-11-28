"""One bounded campaign; every cell has its own CPU ceiling and private log."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time
import json

ROOT=Path('/workspace/uwb-registration-transport')
HERE=Path(__file__).resolve().parent


def run(cell):
    case,h=cell
    with (ROOT/f'log_{case}_{h}.txt').open('x') as log:
        subprocess.run([sys.executable,str(HERE/'cell.py'),str(case),str(h)],stdout=log,
                       stderr=subprocess.STDOUT,timeout=900,check=True)


if __name__=='__main__':
    start=time.monotonic()
    (ROOT/'campaign.lock').touch(exist_ok=False)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(run,[(c,h) for c in range(2,6) for h in range(1,7)]):
            pass
    (ROOT/'campaign.json').write_text(json.dumps({'wall_seconds':time.monotonic()-start}))
