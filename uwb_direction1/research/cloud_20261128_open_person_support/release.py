"""Joint release after independent replay and private byte-level readback."""
import json
import numpy as np
from experiment import ARMS, IDS, OSR_TEST_CASES, ROOT, sha, write


def rank_credit(known, unknown):
    ordered = np.sort(unknown)
    lo = np.searchsorted(ordered, known, side='left')
    hi = np.searchsorted(ordered, known, side='right')
    return (lo + hi) / (2 * len(unknown))


def aggregate(rows):
    keys = list(rows[0]['metrics']['osnn'])
    return {arm:{k:float(np.mean([r['metrics'][arm][k] for r in rows])) for k in keys} for arm in ARMS}


def main():
    np.testing.assert_array_equal(rank_credit([0, 1, 2], [1, 1]), [0, .5, 1])
    proof = json.loads((ROOT/'PRIVATE_READBACK.json').read_text())
    audit = json.loads((ROOT/'audit.json').read_text())
    assert all(proof[k] for k in ['owner_only','raw_readback_verified','verified'])
    assert proof['audit_sha256'] == sha(ROOT/'audit.json') and len(audit['hashes']) == 30
    for n,h in audit['hashes'].items():
        assert sha(ROOT/'production'/n) == h
    (ROOT/'score_once.lock').touch(exist_ok=False)
    rows = []
    with np.load(IDS) as source:
        ids, users, labels = (source[k] for k in ['ids','users','labels'])
        for case, split in enumerate(OSR_TEST_CASES, 1):
            for h in range(1,7):
                take = users == h
                y = labels[take]
                known = np.isin(y, split['known'])
                with np.load(ROOT/'production'/f'case{case}_held{h}.npz') as f:
                    np.testing.assert_array_equal(f['test'], ids[take])
                    correct = f['pred'][known] == y[known]
                    metrics = {}
                    for j, arm in enumerate(ARMS):
                        conf = f['confidence'][:, j]
                        cred = rank_credit(conf[known], conf[~known])
                        accept = conf >= f['threshold'][j]
                        metrics[arm] = dict(oscr=float((cred*correct).mean()), auroc=float(cred.mean()),
                                            far=float(accept[~known].mean()), ccr=float((accept[known]*correct).mean()),
                                            known_accepted=float(accept[known].mean()), known_top1=float(correct.mean()))
                    rows.append(dict(case=case, held=h, known_classes=split['known'], unknown_classes=split['unknown'],
                                     class_support=np.bincount(y,minlength=12).tolist(), known_n=int(known.sum()),
                                     unknown_n=int((~known).sum()), metrics=metrics))
    overall = aggregate(rows)
    people = [aggregate([r for r in rows if r['held']==h]) for h in range(1,7)]
    cases = [aggregate([r for r in rows if r['case']==c]) for c in range(1,6)]
    delta = {arm:[100*(a['person']['oscr']-a[arm]['oscr']) for a in people] for arm in ARMS if arm!='person'}
    gain = overall['person']['oscr']-overall['osnn']['oscr']
    passed = (gain>=.01 and all(overall['person']['oscr']>overall[a]['oscr'] for a in ['shuffle','second_sample'])
              and sum(v>0 for v in delta['osnn'])>=4 and overall['person']['ccr']>=overall['osnn']['ccr']-.01)
    write(ROOT/'SUMMARY.json',dict(rows=rows,overall=overall,by_user=people,by_case=cases,
                                   oscr_paired_pp=delta,mechanism_gate=passed))


if __name__=='__main__':
    main()
