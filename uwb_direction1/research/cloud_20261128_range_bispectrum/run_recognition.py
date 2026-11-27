"""Enforce the fixed cumulative pilot, production, replay and audit budget."""
import os
import json
import resource
import subprocess
import sys
import time
import math
from recognition import ROOT,save

if __name__=="__main__":
    ROOT.mkdir(mode=0o700,exist_ok=False)
    clock=time.monotonic()
    costs={}
    def cpu():
        r=resource.getrusage(resource.RUSAGE_CHILDREN)
        return r.ru_utime+r.ru_stime+time.process_time()
    for stage in ("pilot","production","replay","audit"):
        t,c=time.monotonic(),cpu()
        left=min(1800-(t-clock),1800-c)
        if left<1: raise TimeoutError("stage budget")
        with (ROOT/(stage+".log")).open("x") as f:
            subprocess.run([sys.executable,"recognition.py",stage],check=True,timeout=left,
                env={**os.environ,**dict.fromkeys(("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"),"1")},
                stdout=f,stderr=subprocess.STDOUT,preexec_fn=lambda:resource.setrlimit(resource.RLIMIT_CPU,(math.ceil(left),math.ceil(left))))
        costs[stage]=dict(wall=time.monotonic()-t,cpu=cpu()-c)
        (ROOT/"COST.json").write_text(json.dumps(costs,indent=2))
        if stage=="pilot":
            timing=json.loads((ROOT/"pilot/times.json").read_text())
            estimate={k:4*6900/96*timing["descriptor_"+k]+300 for k in ("wall","cpu")}
            save(ROOT/"ADMISSION.json",dict(projection=estimate,cap=1800,admitted=max(estimate.values())<1800))
            if max(estimate.values())>=1800:raise RuntimeError("registered timing gate failed")
