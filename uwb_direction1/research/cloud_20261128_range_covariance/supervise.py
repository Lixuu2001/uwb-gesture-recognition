"""Enforce the registered pilot and joint wall/CPU bound."""
import json, math, os, resource, subprocess, sys, time
import numpy as np
from recognition import ROOT, write


def cpu():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+r.ru_utime+r.ru_stime


def main():
    ROOT.mkdir(exist_ok=False)
    start=time.monotonic()
    for stage in ("pilot","production","replay","audit"):
        t,c=time.monotonic(),cpu()
        left=1800-max(t-start,c)
        if left<=0: raise TimeoutError("aggregate cap")
        limit=math.ceil(left)
        with (ROOT/f"{stage}.log").open("x") as stream:
            subprocess.run([sys.executable,"recognition.py",stage],check=True,timeout=left,
                           env={**os.environ,**dict.fromkeys(["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"],"1")},
                           stdout=stream,stderr=subprocess.STDOUT,preexec_fn=lambda:resource.setrlimit(resource.RLIMIT_CPU,(limit,limit)))
        write(ROOT/f"{stage}.cost.json",dict(wall=time.monotonic()-t,cpu=cpu()-c))
        if stage=="pilot":
            timing=json.loads((ROOT/"pilot/times1.json").read_text())
            projected=240*np.sum(list(timing.values()),axis=0)+120
            write(ROOT/"admission.json",dict(wall=projected[0],cpu=projected[1],cap=1800,admitted=bool(max(projected)<1800)))
            if max(projected)>=1800:raise RuntimeError("registered cost gate")


if __name__=="__main__":main()
