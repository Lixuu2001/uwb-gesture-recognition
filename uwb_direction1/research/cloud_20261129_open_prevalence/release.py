"""Single release of all controlled batches after readback of the frozen observations."""
import numpy as np
from campaign import ROOT, HERE, IDS, ARCHIVE, read, write, sha, clock
from mixture import ARMS, estimate


def score():
    tick = clock()
    archive = read(ROOT/'PRIVATE_READBACK.json')
    assert archive['raw_readback_verified'] and archive['sha256']==sha(ARCHIVE)
    frozen = read(ROOT/'FREEZE.json')
    assert sha(IDS)==frozen['pins']['ids']
    for n,v in frozen['files'].items(): assert sha(ROOT/n)==v
    for n,v in frozen['code'].items(): assert sha(HERE/n)==v
    (ROOT/'score_once.lock').touch(exist_ok=False)
    with np.load(IDS) as f:
        label = dict(zip(f['ids'],f['labels']))
    fractions = np.array([0,.1,.3,.6,.9])
    estimates = np.full((6,4,2,5,2,8,len(ARMS)), np.nan)
    skips = []
    for person in range(1,7):
        for case in range(2,6):
            with np.load(ROOT/f'case{case}_held{person}.npz') as f:
                ids, obs = f['ids'], f['obs']
                y = np.array([label[i] for i in ids])
                base, novel = f['base'], f['novel']
                known = np.flatnonzero(np.isin(y,base)&(y!=11))
                idle = np.flatnonzero(y==11)
                for role in range(2):
                    unknown = np.flatnonzero(np.isin(y,novel[1-role])&(y!=11))
                    params = [f[k][role] for k in ('cuts','components','rates')]
                    for j,fraction in enumerate(fractions):
                        count = int(round(80*fraction))
                        for d,idle_share in enumerate([0,.25]):
                            n_idle = int(round((80-count)*idle_share))
                            groups = [known,unknown,idle]
                            sizes = [80-count-n_idle,count,n_idle]
                            if any(len(g)<s for g,s in zip(groups,sizes)):
                                skips.append([person,case,role,j,d,sizes,list(map(len,groups))])
                                continue
                            for rep in range(8):
                                rng = np.random.default_rng(np.random.SeedSequence([20261129,case,person,role,count,n_idle,rep]))
                                batch = np.concatenate([rng.choice(g,s,replace=False) for g,s in zip(groups,sizes)])
                                estimates[person-1,case-2,role,j,d,rep] = estimate(obs[batch],*params)
    errors = estimates-fractions[None,None,None,:,None,None,None]
    supported = np.isfinite(estimates[...,0])
    assert supported.any(axis=4).all() and np.isfinite(estimates).all(axis=-1).sum()==supported.sum()
    def reduce_metric(v):
        totals = np.nansum(v,axis=(4,5))
        return totals/supported.sum(axis=(4,5))[...,None]
    mae = reduce_metric(abs(errors))
    bias = reduce_metric(errors)
    mse = reduce_metric(errors**2)
    person_mae = mae.mean(axis=(1,2,3))
    pure = abs(errors[:,:,:,0,0]).mean(axis=(1,2,3))
    gains = person_mae-person_mae[:,[0]]
    wins = (gains>0).sum(axis=0)
    delta = gains.mean(axis=0)
    with (ROOT/'batch_estimates.npz').open('xb') as fp:
        np.savez_compressed(fp,estimates=estimates,fractions=fractions, arms=ARMS)
    summary = dict(arms=ARMS,batches=int(supported.sum()), possible=supported.size, skips=skips,
        person_mae=person_mae.tolist(), mae=person_mae.mean(0).tolist(), worst=person_mae.max(axis=0).tolist(),
        bias=bias.mean(axis=(0,1,2,3)).tolist(), rmse=np.sqrt(mse.mean(axis=(0,1,2,3))).tolist(),
        pure_known_mae=pure.mean(0).tolist(), fraction_mae=mae.mean(axis=(0,1,2)).tolist(),
        fraction_mean_estimate=(bias.mean(axis=(0,1,2))+fractions[:,None]).tolist(),
        gain_over_comparator=delta.tolist(), wins=wins.tolist(),
        practical=bool(delta[4]>=.05 and wins[4]>=4 and pure[:,0].mean()<=.1),
        incremental=bool(all(delta[i]>=.02 and wins[i]>=4 for i in (1,2,3))),
        wall_cpu=(clock()-tick).tolist(), scored_file_sha256=sha(ROOT/'batch_estimates.npz'))
    write(ROOT/'SUMMARY.json',summary)


if __name__=='__main__':score()
