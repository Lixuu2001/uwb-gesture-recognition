"""Audit all predictions before releasing held gesture identities once."""
import hashlib
import json
import tarfile
import numpy as np
from scipy.special import softmax
from campaign import ARCHIVE, HERE, IDS, ROOT, clock, read, sha, write

ARMS = ('host', 'centroid', 'mixed', 'swipe')


def reference(cls, logits, distance, temp):
    p, d = softmax(logits.astype(float), axis=1), softmax(-distance.astype(float)/temp, axis=1)
    members = [np.flatnonzero(cls < 8), np.flatnonzero(np.isin(cls, [8, 9]))]
    # Sum in original leaf order for bit-level stability of equal scores.
    families = [np.stack([a.T[m].sum(axis=0) for m in members], axis=1) for a in (p, d, (p+d)*0.5)]
    return np.array([f.argmax(1) for f in families]), np.array([f.max(1) for f in families])


def audit():
    start = clock()
    pin = read(ROOT/'FREEZE.json')
    receipt = read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['owner_only'] and receipt['raw_readback_verified'] and receipt['sha256'] == sha(ARCHIVE)
    assert pin['ids'] == sha(IDS)
    assert set(pin['files']) == {f'case{c}_held{h}.npz' for c in range(2,6) for h in range(1,7)} | {'pilot.json'}
    for k,v in pin['code'].items():
        assert sha(HERE/k) == v
    with tarfile.open(ARCHIVE) as tar, np.load(IDS) as manifest:
        assert json.load(tar.extractfile('FREEZE.json')) == pin
        assert set(tar.getnames()) == set(pin['files']) | {'FREEZE.json'}
        for name,digest in pin['files'].items():
            assert sha(ROOT/name) == digest == hashlib.sha256(tar.extractfile(name).read()).hexdigest()
            if name == 'pilot.json':
                continue
            with np.load(ROOT/name) as f:
                h = int(name.split('held')[1][0])
                ids, users = manifest['ids'], manifest['users']
                np.testing.assert_equal(f['ids'], ids[users==h])
                assert set(f['validation']) <= set(ids[users==h%6+1])
                assert set(f['train']) <= set(ids[~np.isin(users,[h,h%6+1])])
                vd = f['vd'].astype(float)
                gaps = np.sort(vd,axis=1)[:,1]-vd.min(1)
                temp = np.median(gaps[gaps>0]) if np.any(gaps>0) else 1.
                assert temp == f['scale']
                _, vscore = reference(f['base'], f['vz'], vd, temp)
                names, scores = reference(f['base'], f['logits'], f['distances'], temp)
                quiet = f['native'] < 0
                rows = np.flatnonzero(quiet)
                sample = f['ids']
                for a in range(3):
                    ordered = sorted(vscore[a,f['vs']],reverse=True)
                    cut = ordered[len(ordered)//5] if ordered else np.inf
                    np.testing.assert_allclose(cut, f['cuts'][a], rtol=1e-13)
                    np.testing.assert_equal(f['online'][a],np.where(quiet & (scores[a]>cut), names[a],-1))
                    take = sorted(rows,key=lambda i:(-scores[a,i],sample[i]))[:len(rows)//5]
                    matched = np.full(len(sample),-1)
                    matched[take] = names[a,take]
                    np.testing.assert_equal(matched,f['matched'][a])
                np.testing.assert_equal(np.where(f['matched'][2]>=0,0,-1),f['matched'][3])
    return (clock()-start).tolist()


def frac(n,d):
    return float(n/d) if d else None


def avg(values):
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def outcomes(f,y):
    eligible = np.isin(y,[8,9]) & np.any(np.isin(f['base'],[8,9]))
    target = np.where(y<8,0,np.where(eligible,1,-1))
    idle = y == 11
    unsupported = (target < 0) & ~idle
    known = np.isin(y, f['base']) & ~idle
    novel = ~np.isin(y, f['base']) & ~idle
    native = f['native']
    assert np.isin(native,[-1,*f['base']]).all()
    stats={}
    for mode in ('online','matched'):
        for arm,pred in zip(ARMS,f[mode]):
            hint = pred >= 0
            correct = hint & (pred == target)
            assert not np.any(hint & (native>=0))
            count = dict(total=len(y),quiet=int((native<0).sum()),hints=int(hint.sum()),correct=int(correct.sum()),
                wrong=int((hint & ~correct).sum()),wrong_family=int((hint & ~correct & (target>=0)).sum()))
            count['by_true_and_output'] = [[int(((y==label) & (pred==output)).sum()) for output in (-1,0,1)]
                                         for label in range(12)]
            rate = dict(load=hint.mean().item(),yield_correct=correct.mean().item(),
                        precision=frac(correct.sum(),hint.sum()),wrong_per_clip=float((hint & ~correct).mean()))
            for name,mask in dict(known=known, novel=novel, supported_withheld=novel & (target>=0),
                                  unsupported=unsupported,idle=idle).items():
                count[name]=int(mask.sum())
                count[name+'_hints']=int(hint[mask].sum())
                count[name+'_correct']=int(correct[mask].sum())
                rate[name+'_hint_rate']=frac(hint[mask].sum(),mask.sum())
                rate[name+'_correct_rate']=frac(correct[mask].sum(),mask.sum())
            stats[mode+'_'+arm]=dict(count=count,rate=rate)
    return dict(support=np.bincount(y,minlength=12).tolist(), native_issued=int((native>=0).sum()),
                known_correct_release=frac((native[known]==y[known]).sum(),known.sum()),
                novel_false_release=frac((native[novel]>=0).sum(),novel.sum()),
                overhead=f['overhead'].tolist(),total=f['total'].tolist(),stats=stats)


def aggregate(cells,cases):
    persons=[]
    for h in range(1,7):
        rows=[cells[f'case{c}_held{h}']['stats'] for c in cases]
        persons.append({a:{k:avg([r[a]['rate'][k] for r in rows]) for k in detail['rate']}
                        for a,detail in rows[0].items()})
    means={a:{k:avg([r[a][k] for r in persons]) for k in detail} for a,detail in persons[0].items()}
    paired={}
    for arm in ('host','centroid','swipe'):
        diff=[p['matched_mixed']['precision']-p['matched_'+arm]['precision'] for p in persons]
        paired[arm]=dict(mean=avg(diff),wins=sum(d>0 for d in diff),minimum=min(diff),persons=diff)
    m=means['online_mixed']
    practical=(m['yield_correct']>=.03 and m['precision']>=.85 and m['unsupported_hint_rate']<=.05
               and m['idle_hint_rate']<=.05 and all(p['online_mixed']['load']>0 for p in persons))
    return dict(persons=persons,means=means,paired=paired,practical=practical,
                incremental=all(d['mean']>=.02 and d['wins']>=4 for d in paired.values()))


if __name__ == '__main__':
    elapsed=audit()
    (ROOT/'score_once.lock').touch(exist_ok=False)
    t=clock()
    with np.load(IDS) as m:
        labels=dict(zip(m['ids'],m['labels']))
    cells={}
    for path in sorted(ROOT.glob('case*.npz')):
        with np.load(path) as f:
            cells[path.stem]=outcomes(f,np.array([labels[i] for i in f['ids']]))
    write(ROOT/'SUMMARY.json',dict(cells=cells,all_cases=aggregate(cells,range(2,6)),
        by_case={c:aggregate(cells,[c]) for c in range(2,6)},audit_wall_cpu=elapsed,score_wall_cpu=(clock()-t).tolist()))
