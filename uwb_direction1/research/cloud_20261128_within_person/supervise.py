"""Run the registered stages under the shared CPU and wall-clock budget."""
import argparse
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from worker import write


def cpu():
    usage=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+usage.ru_utime+usage.ru_stime


def run(root):
    (root/"run.lock").touch(exist_ok=False)
    clock=time.monotonic()
    for stage,mode in [("pilot","pilot"),("production","run"),("replay","run"),("audit","audit")]:
        t,c=time.monotonic(),cpu()
        remaining=120-max(t-clock,c)
        if remaining<=0: raise TimeoutError("Compute cap exhausted")
        limit=math.ceil(remaining)
        with (root/f"{stage}.worker.log").open("x") as log:
            subprocess.run([sys.executable,str(Path(__file__).with_name("worker.py")),mode,str(root if mode=="audit" else root/stage)],check=True,timeout=remaining,
                           env={**os.environ,**dict.fromkeys(["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"],"1")},stdout=log,stderr=subprocess.STDOUT,
                           preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CPU,(limit,limit)))
        write(root/f"{stage}.cost.json",dict(wall=time.monotonic()-t,cpu=cpu()-c))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
