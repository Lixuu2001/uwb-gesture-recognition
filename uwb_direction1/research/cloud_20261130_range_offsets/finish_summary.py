"""Complete the three unwritten JSON fields using only the already released pair table."""
import json
from offsets import OUT, sha

path=OUT/"SUMMARY.json"
assert (OUT/"source_release.lock").is_file()
assert sha(path)=="8670ebef6ebda17c0c01f8dad8e6e927821dc1b6ec3ed0383e8182f8888f7961"
prefix=path.read_text()
assert prefix.endswith('"wins": ')
s=json.loads(prefix+"null}")
assert len(s["pairs"])==6
wins=sum(r["recovery"]>0 for r in s["pairs"])
lags=[d for r in s["pairs"] for triplet in r["offsets"] for d in triplet]
assert len(lags)==72
s.update(wins=wins,boundary_of_72=sum(abs(d)==12 for d in lags),
         passed=s["mean"]["recovery"]>=.10 and wins>=4 and s["mean"]["sign_gain"]>=.05)
tmp=OUT/"summary_completed.tmp"
tmp.write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")
tmp.replace(path)
