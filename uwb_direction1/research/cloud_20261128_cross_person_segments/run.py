"""Single-threaded cost admission and production/replay lifecycle; no scoring."""
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

from study import ROOT, write


def cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def main():
    os.umask(0o077)
    ROOT.mkdir(exist_ok=False)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    start = time.monotonic()
    stats = {}
    for stage in ("pilot","production","replay","audit"):
        begin, before = time.monotonic(), cpu()
        with (ROOT/f"{stage}.log").open("x") as log:
            subprocess.run([sys.executable,Path(__file__).with_name("study.py"),stage],env=env,
                           stdout=log, stderr=log, check=True, timeout=600-(begin-start))
        stats[stage] = dict(wall=time.monotonic()-begin, cpu=cpu()-before)
        write(ROOT/f"{stage}.cost.json", stats[stage])
        if stage == "pilot":
            projection = {key:3*6900/96*v+60 for key,v in stats[stage].items()}
            admitted = max(projection.values()) < 600
            write(ROOT/"ADMISSION.json",dict(pilot=stats[stage],projected=projection,cap=600,admitted=admitted))
            if not admitted:
                break
        assert cpu() < 600 and time.monotonic()-start < 600
    write(ROOT/"COST.json",stats)


if __name__ == "__main__":
    main()
