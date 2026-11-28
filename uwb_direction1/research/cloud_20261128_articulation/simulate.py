"""Prespecified ensemble of single-view range-profile articulation fixtures."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import solve
from scipy.optimize import brentq
from scipy.special import ndtr

from check_geometry import fixture

ROOT = Path('/workspace/uwb-articulation-screen')
GRID = (np.arange(189)+.5)*1.2/189
PHASE = np.linspace(0,1,9)
SINC_FWHM = 2*brentq(lambda x: np.sinc(x)**2-.5, .1,.9)
SETTINGS = [(pulse,299792458/(2*b*1e9),db) for pulse in ('gauss','sinc')
            for b in (1.5,2.) for db in (20,30)] + [('gauss',.01,30)]


def clock():
    return np.array([time.monotonic(), time.process_time()])


def write(path, data):
    with path.open('x') as out:
        json.dump(data,out,indent=2,allow_nan=False)


def geometry(n, held, rng, links):
    if held:
        scale = np.where(rng.integers(2,size=(n,2)),rng.uniform(.85,.94,(n,2)),rng.uniform(1.06,1.15,(n,2)))
        angle = rng.uniform(41,65,n)
    else:
        scale = rng.uniform(.95,1.05,(n,2))
        angle = rng.uniform(10,40,n)
    phi = np.deg2rad(angle*rng.choice([-1,1],n))
    weights = np.exp(rng.uniform(-.4,.4,(n,3)))
    weights /= weights.sum(1,keepdims=True)
    return dict(links=scale*links,phi=phi,weights=weights,offset=rng.uniform(-.02,.02,n),
                travel=rng.uniform(-.05,.05,n), gain=np.exp(rng.uniform(-.3,.3,n)))


def positions(g):
    a,b=g['links'].T
    phi=g['phi'][:,None]
    mid=a[:,None]*np.cos(phi)*np.ones_like(PHASE)
    flex=np.deg2rad(45)*np.sin(np.pi*PHASE)**2
    raw=np.stack([np.zeros_like(mid),mid,mid+b[:,None]*np.cos(phi+flex)],axis=2)
    w=g['weights'][:,None,:]
    centered=raw-(raw*w).sum(2,keepdims=True)
    rigid=np.broadcast_to(centered[:,:1,:],centered.shape)
    variance=(centered**2*w).sum(2,keepdims=True)
    matched=rigid*np.sqrt(variance/variance[:,:1,:])
    np.testing.assert_allclose((matched**2*w).sum(2,keepdims=True),variance,atol=1e-16)
    trajectory=.60+g['offset'][:,None]+g['travel'][:,None]*(PHASE-.5)
    out={}
    for name,x in [('flex',centered),('rigid',rigid),('matched',matched)]:
        np.testing.assert_allclose((x*w).sum(2),0.,atol=1e-14)
        out[name]=x+trajectory[:,:,None]
    return out


def render(pos,g,pulse,width):
    distance=(GRID-pos[:,:,:,None])/width
    kernel=np.exp(-4*np.log(2)*distance**2) if pulse=='gauss' else np.sinc(SINC_FWHM*distance)**2
    return (kernel*g['weights'][:,None,:,None]).sum(axis=2)*g['gain'][:,None,None]


def features(x):
    pos=np.maximum(x,0.)
    total=pos.sum(2)
    center=(pos*GRID).sum(2)/total
    width=np.sqrt((pos*(GRID-center[:,:,None])**2).sum(2)/total)
    return {'profile':x.reshape(len(x),9,27,7).mean(3).reshape(len(x),-1),
            'summary':np.stack([total,center,width],axis=2).reshape(len(x),-1)}


def fit(train,test,target):
    m=train.mean(0)
    sd=train.std(0)
    sd=np.where(sd>1e-12,sd,1.)
    x=(train-m)/sd
    w=solve((x.T@x)/len(x)+.1*np.eye(x.shape[1]),(x.T@target)/len(x),assume_a='pos')
    return (test-m)/sd@w, (m,sd,w)


def run(phase,xml):
    dest=ROOT/phase
    dest.mkdir(exist_ok=False,parents=True)
    start=clock()
    links=np.array(fixture(xml)['index_links_m'])
    n=16 if phase=='pilot' else 256
    groups=[geometry(n,held,np.random.default_rng([20261128,held]),links) for held in (0,1)]
    pos=[positions(g) for g in groups]
    arrays={f'{group}_{key}':v for group,g in enumerate(groups) for key,v in g.items()}
    y=np.repeat([-1.,1.],n)
    for setting,(pulse,width,db) in enumerate(SETTINGS):
        blocks=[]
        for domain,g in enumerate(groups):
            means={k:render(p,g,pulse,width) for k,p in pos[domain].items()}
            sigma=means['rigid'][:,0].max(1)*10**(-db/20)
            rng=np.random.default_rng([20261128,2,setting,domain])
            # Common random numbers across controls isolate the change in their means.
            noise=[rng.normal(size=means['flex'].shape)*sigma[:,None,None] for _ in (0,1)]
            block={}
            for control in ('rigid','matched'):
                block[control]=features(np.concatenate([means[control]+noise[0],means['flex']+noise[1]]))
                if domain:
                    d=np.linalg.norm((means['flex']-means[control]).reshape(n,-1),axis=1)/sigma
                    arrays[f'{setting}_{control}_distance']=d
            blocks.append(block)
        for control in ('rigid','matched'):
            for arm in ('profile','summary'):
                tag=f'{setting}_{control}_{arm}'
                pred,params=fit(blocks[0][control][arm],blocks[1][control][arm],y)
                arrays[tag+'_scores']=pred
                for k,v in zip(('mean','scale','coef'),params):
                    arrays[tag+'_'+k]=v
    if phase!='pilot':
        np.savez_compressed(dest/'frozen.npz',**arrays)
    elapsed=clock()-start
    write(dest/'cost.json',dict(wall_cpu=elapsed.tolist(),geometries_per_split=n))
    if phase=='pilot':
        projected=40*elapsed+20
        write(ROOT/'admission.json',dict(projected=projected.tolist(),limit=600))
        assert max(projected)<=600


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('pilot','production','replay'))
    parser.add_argument('xml',type=Path)
    args=parser.parse_args()
    run(args.phase,args.xml)
