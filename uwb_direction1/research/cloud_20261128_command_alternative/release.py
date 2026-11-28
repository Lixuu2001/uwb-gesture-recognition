"""Verify archived routes before a single label join and paired release."""
import hashlib
import tarfile
import numpy as np
from prepare import ARCHIVE, HERE, IDS, OLD, ROOT, TRAINED, read, review, sha, write, clock

ARMS = ('native','defer','confirm_host','confirm_runner','confirm_centroid','perfect_centroid',
        'automatic_centroid','blanket_centroid')


def verify():
    receipt = read(ROOT/'PRIVATE_READBACK.json')
    frozen = read(ROOT/'freeze.json')
    assert receipt['owner_only'] and receipt['raw_readback_verified'] and sha(ARCHIVE)==receipt['sha256']
    for key, file in [('protocol','PROTOCOL.md'),('adapter','alternative.py'),('worker','prepare.py')]:
        assert sha(HERE/file)==frozen[key]
    with tarfile.open(ARCHIVE) as archive:
        members = dict(frozen['files'], **{'freeze.json':sha(ROOT/'freeze.json')})
        assert set(archive.getnames()) == set(members)
        for name, digest in members.items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest() == digest == sha(ROOT/name)
    assert sha(IDS) == frozen['inputs']['ids']
    old = read(OLD/'FREEZE.json')
    for case in range(2,6):
        for h in range(1,7):
            file = f'case{case}_held{h}.npz'
            oldfile = review.ROOT/file
            assert sha(oldfile) == old['files'][file]
            with np.load(ROOT/file) as f, np.load(oldfile) as q, np.load(TRAINED/file[:-4]/'detector.npz') as de:
                base = f['classes']
                n = len(f['calibration'])
                ci = base[f['cal_logits'].argmax(1)]
                ca = (ci!=11) & (de['scores'][:n] >= de['cut'])
                np.testing.assert_array_equal(ca,f['cal_active'])
                margins = []
                for p,d in zip(ci[ca],de['d'][:n][ca].astype(float)):
                    competitors = d[base!=p]
                    margins.append(float(d[base==p].item())-min(competitors))
                limit = max(0., sorted(margins,reverse=True)[len(margins)//10]) if margins else np.inf
                assert limit==float(f['threshold'])
                assert sum(s>limit for s in margins)<=len(margins)//10
                closest = [base[min(range(len(base)),key=lambda j:d[j])] for d in q['dist']]
                alt = [k if k!=11 and score>limit else -1 for k,score in zip(closest,q['score'][2])]
                runner = [max((k for k in base if k!=p and k!=11),key=lambda k:z[base==k].item())
                          for p,z in zip(q['pred'],q['logits'])]
                for key,val in [('closest',closest),('proposal',alt),('runner',runner)]:
                    np.testing.assert_array_equal(f[key],val)
                np.testing.assert_array_equal(f['ids'][f['active']],q['ids'])


def evaluate(f,y):
    base, native, active = f['classes'],f['native'],f['active']
    ask = np.zeros(len(y),bool)
    ask[active] = f['proposal']>=0
    known = np.isin(y,base) & (y!=11)
    unknown = (~np.isin(y,base)) & (y!=11)
    idle = y==11
    output = {}
    proposed = {}
    for arm in ARMS:
        decision = np.where(active,native,-1)
        prob = np.ones(len(y))
        if arm=='blanket_centroid':
            decision[active] = np.where(f['closest']==11,-1,f['closest'])
        elif arm=='defer':
            decision[ask] = -1
        elif arm in ('confirm_host','confirm_runner','confirm_centroid','perfect_centroid','automatic_centroid'):
            key = 'runner' if arm=='confirm_runner' else 'proposal'
            if arm!='confirm_host':
                decision[ask] = f[key][f['proposal']>=0]
            hit = decision[ask]==y[ask]
            if arm.startswith('confirm'):
                prob[ask] = np.where(hit,.9,.1)
            elif arm=='perfect_centroid':
                prob[ask] = hit
            proposed[arm] = int(hit.sum())
        counts = dict(correct_known=float(prob[known & (decision==y)].sum()),
                      wrong_known=float(prob[known & (decision>=0) & (decision!=y)].sum()),
                      unknown_false=float(prob[unknown & (decision>=0)].sum()),
                      idle_false=float(prob[idle & (decision>=0)].sum()))
        denom = dict(correct_known=known.sum(),wrong_known=known.sum(),unknown_false=unknown.sum(),idle_false=idle.sum())
        output[arm] = dict(counts=counts,rates={k:counts[k]/v if v else None for k,v in denom.items()})
    return dict(n=len(y),known=int(known.sum()),unknown=int(unknown.sum()),idle=int(idle.sum()),issued=int(active.sum()),
                prompts=int(ask.sum()),prompt_known=int((ask&known).sum()),prompt_unknown=int((ask&unknown).sum()),
                prompt_idle=int((ask&idle).sum()),hits=proposed,threshold=float(f['threshold']),
                calibration_active=int(f['cal_active'].sum()),class_support=np.bincount(y,minlength=12).tolist(),arms=output)


def summarize(rows):
    def people(fn):
        return [float(np.mean(values)) if values else None for h in range(1,7)
                for values in [[v for r in rows if r['h']==h for v in [fn(r)] if v is not None]]]
    def mean(seq):
        present = [v for v in seq if v is not None]
        return float(np.mean(present)) if present else None
    hit = {arm:people(lambda r:r['hits'][arm]/max(1,r['prompts'])) for arm in ('confirm_centroid','confirm_host','confirm_runner')}
    workload = people(lambda r:r['prompts']/r['issued'])
    rates = {arm:{k:people(lambda r:r['arms'][arm]['rates'][k])
                  for k in ('correct_known','wrong_known','unknown_false','idle_false')} for arm in ARMS}
    def paired(a,b):
        ds = [x-y for x,y in zip(a,b)]
        return dict(paired=ds,mean=mean(ds),wins=sum(d>1e-12 for d in ds),worst=min(ds))
    quality = paired(hit['confirm_centroid'], hit['confirm_runner'])
    recovered = paired(rates['confirm_centroid']['correct_known'],rates['defer']['correct_known'])
    added_false = paired(rates['confirm_centroid']['unknown_false'],rates['defer']['unknown_false'])
    return dict(hit={a:mean(v) for a,v in hit.items()},workload=workload,quality=quality,
                recovered=recovered,added_false=added_false,rates={a:{k:mean(v) for k,v in row.items()} for a,row in rates.items()},
                direct_pass=quality['mean']>=.1 and quality['wins']>=4 and mean(workload)<=.15,
                scenario_pass=recovered['mean']>=.02 and recovered['wins']>=4 and added_false['mean']<=.01)


def main():
    start = clock()
    verify()
    (ROOT/'score_once.lock').touch(exist_ok=False)
    with np.load(IDS) as f:
        truth = dict(zip(f['ids'],f['labels']))
    rows = []
    for c in range(2,6):
        for h in range(1,7):
            with np.load(ROOT/f'case{c}_held{h}.npz') as f:
                y = np.array([truth[i] for i in f['ids']])
                rows.append(dict(case=c,h=h,**evaluate(f,y)))
    write(ROOT/'SUMMARY.json',dict(rows=rows,primary=summarize(rows[:6]),transport=summarize(rows[6:]),
                                   verify_and_release_wall_cpu=(clock()-start).tolist()))


if __name__=='__main__':
    main()
