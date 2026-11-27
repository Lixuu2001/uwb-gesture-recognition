"""Budgeted single-thread study from pilot to blind audit."""
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from study import ROOT, write

def cpu():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+r.ru_utime+r.ru_stime

def main():
    ROOT.mkdir(mode=0o700,exist_ok=False)
    began=time.monotonic()
    costs={}
    for stage in ("pilot","production","replay","audit"):
        t,c=time.monotonic(),cpu()
        left=min(600-(t-began),600-c)
        if left<1:raise TimeoutError("study budget")
        with (ROOT/(stage+".log")).open("x") as log:
            subprocess.run([sys.executable,Path(__file__).with_name("study.py"),stage],
                env={**os.environ,**dict.fromkeys(("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"),"1")},
                check=True,timeout=left,stdout=log,stderr=subprocess.STDOUT,
                preexec_fn=lambda:resource.setrlimit(resource.RLIMIT_CPU,(math.ceil(left),math.ceil(left))))
        costs[stage]=dict(wall=time.monotonic()-t,cpu=cpu()-c)
        (ROOT/"COST.json").write_text(json.dumps(costs,indent=2))
        if stage=="pilot":
            n=json.loads((ROOT/"pilot/time1.json").read_text())["train"]
            prediction={k:4*27600/n*v+40 for k,v in costs[stage].items()}
            passed=max(prediction.values())<600
            write(ROOT/"ADMISSION.json",dict(records=n,projected_seconds=prediction,cap=600,admitted=passed))
            if not passed: raise RuntimeError("pilot admission failed")

if __name__=="__main__":main()
