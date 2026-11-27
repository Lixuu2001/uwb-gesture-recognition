"""Train-users-only perturbation checks, resource gate on full-backbone batch updates."""
import json
import numpy as np
import torch
from worker import ARMS,ROOT,IDS,DATA,SEED,setup,perturb,dump,sha


def main():
    setup()
    assert sha(DATA)=='3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519'
    with np.load(IDS) as z:ids,u=z['ids'],z['users']
    train=ids[(u!=1)&(u!=2)]
    selected=train[torch.randperm(len(train),generator=torch.Generator().manual_seed(SEED+65)).numpy()[:192]]
    raw=np.load(DATA,mmap_mode='r')
    x=torch.from_numpy(np.array(raw[selected],copy=True))
    a,b=[perturb(x,selected,k) for k in ('coherent','incoherent')]
    assert torch.equal(a[:,:,:,:8],x[:,:,:,:8]) and torch.equal(b[:,:,:,:8],x[:,:,:,:8])
    expected=.2*x[:,:,:,:-8].abs()
    for result in (a,b):
        torch.testing.assert_close((result-x)[:,:,:,8:].abs(),expected,rtol=3e-6,atol=2e-6*float(x.abs().max()))
    torch.testing.assert_close(perturb(x[:1],selected[:1],'coherent'),a[:1],rtol=0,atol=0)
    def energy(z):return z.double().square().sum(dim=(2,3))
    energies=energy(a-x)/energy(x)
    mismatch=float((energy(a-x)-energy(b-x)).abs().div(energy(x)).max())
    assert mismatch<1e-6
    costs={arm:np.load(ROOT/'pilot'/arm/'h1'/'steps.npy')[1:,2:].max(0).tolist() for arm in ARMS}
    batches=sum((len(ids[~np.isin(u,[h,h%6+1])])+63)//64 for h in range(1,7))
    # Serial-equivalent wall and CPU. +50% for inference, clean audits, startup and archive handling.
    projected=1.5*2*batches*np.sum(list(costs.values()),axis=0)
    dump(ROOT/'pilot_admission.json',dict(admitted=bool(max(projected)<7200),n=192,
         train_users=sorted(set(u[np.isin(ids,selected)].tolist())),delay_bins=8,
         median_residual_input_energy_ratio=float(energies.median()),
         max_energy_discrepancy_relative_input=mismatch,seconds_per_step_wall_cpu=costs,
         total_sixfold_batches_per_arm=batches,projected_wall_cpu_seconds=projected.tolist(),cap=7200))


if __name__=='__main__':main()
