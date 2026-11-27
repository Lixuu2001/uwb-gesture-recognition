"""Execute the single-thread CPU pilot, extraction, fitting and independent blind replay."""
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

from heads import ROOT

SRC=Path(__file__).resolve().parent
TORCH=Path("/workspace/uwb-echo-private/venv/bin/python")
CAP=1800
ENV={**os.environ,**dict.fromkeys(("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"),"1")}


def used():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_stime+r.ru_utime+time.process_time()


def run():
    ROOT.mkdir(mode=0o700,exist_ok=False)
    began=time.monotonic()
    costs={}
    def execute(key, argv):
        t,c=time.monotonic(),used()
        allowance=min(CAP-(t-began),CAP-c)
        if allowance<1: raise TimeoutError("study budget exhausted")
        with (ROOT/(key+".log")).open("x") as log:
            subprocess.run(argv,cwd=SRC,env=ENV,stdout=log,stderr=subprocess.STDOUT,
                check=True,timeout=allowance,preexec_fn=lambda:resource.setrlimit(resource.RLIMIT_CPU,(math.ceil(allowance),math.ceil(allowance))))
        costs[key]=dict(wall=time.monotonic()-t,cpu=used()-c)
        (ROOT/"COST.json").write_text(json.dumps(costs,indent=2))
    execute("pilot_extract",[TORCH,"extract.py","pilot"])
    execute("pilot_head",[sys.executable,"heads.py","pilot"])
    costs_pilot=json.loads((ROOT/"pilot/extract1.json").read_text())["train"]
    # 6 outer folds: each clip is used four times for training and once for test.
    estimate={k:2*2*34500*v/192+180 for k,v in costs_pilot.items()}
    admission=dict(cap_seconds=CAP,projected_seconds=estimate,passed=max(estimate.values())<CAP)
    (ROOT/"ADMISSION.json").write_text(json.dumps(admission,indent=2))
    if not admission["passed"]: raise RuntimeError("timing admission failed")
    for stage in ("production","replay"):
        execute(stage+"_extract",[TORCH,"extract.py",stage])
        execute(stage+"_heads",[sys.executable,"heads.py",stage])
    execute("blind_audit",[sys.executable,"release.py","audit"])


if __name__=="__main__":
    run()
