"""Independent scalar geometry, known-template discrimination and one joint release."""
import argparse
import hashlib
import json
import math
import numpy as np
from scipy.special import ndtr
from simulate import ROOT, SETTINGS, write


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def independent(z,setting):
    pulse,width,db=SETTINGS[setting]
    a,b=z['1_links'][0]
    phi=z['1_phi'][0]
    w=z['1_weights'][0]
    diff={'rigid':0.,'matched':0.}
    for t in range(9):
        bend=math.pi/4*math.sin(math.pi*t/8)**2
        points=np.array([[0,0],[0,a],[-b*math.sin(bend),a+b*math.cos(bend)]])
        proj=points @ [math.sin(phi),math.cos(phi)]
        flex=proj-w@proj
        rigid=math.cos(phi)*np.array([0,a,a+b])
        rigid-=w@rigid
        control=rigid*math.sqrt((w@(flex*flex))/(w@(rigid*rigid)))
        mid=.60+z['1_offset'][0]+z['1_travel'][0]*(t/8-.5)
        curves={}
        for key,offsets in [('flex',flex),('rigid',rigid),('matched',control)]:
            curve=[]
            for j in range(189):
                h=0.
                for r,v in zip(mid+offsets,w):
                    u=((j+.5)*1.2/189-r)/width
                    if pulse=='gauss':
                        val=2**(-4*u*u)
                    else:
                        x=math.pi*.8858929413789047*u
                        val=(math.sin(x)/x)**2 if x else 1.
                    h+=v*val
                curve.append(h*z['1_gain'][0])
            curves[key]=np.array(curve)
        if t==0:
            sigma=max(curves['rigid'])*10**(-db/20)
        for key in diff:
            diff[key]+=sum((curves[key]-curves['flex'])**2)
    return {k:math.sqrt(v)/sigma for k,v in diff.items()}


def audit():
    path=ROOT/'production/frozen.npz'
    checksum=digest(path)
    assert digest(ROOT/'replay/frozen.npz')==checksum
    with np.load(path) as z:
        for setting in range(len(SETTINGS)):
            for k,d in independent(z,setting).items():
                np.testing.assert_allclose(d,z[f'{setting}_{k}_distance'][0],rtol=1e-8,atol=1e-10)
        for k in z.files:
            assert np.isfinite(z[k]).all()
        draws=np.random.default_rng(61029).normal(size=200000)
        error=max(abs(np.mean(draws<=d/2)-ndtr(d/2)) for d in (0.,.5,1.,2.,4.))
        assert error<.005
    write(ROOT/'audit.json',dict(frozen_sha256=checksum,checked_scalar_distances=18,
                                 oracle_mc_max_error=float(error),replay_exact=True))


def release():
    proof=json.loads((ROOT/'PRIVATE_READBACK.json').read_text())
    assert all(proof[k] for k in ('owner_only','verified','raw_readback_verified'))
    assert proof['audit_sha256']==digest(ROOT/'audit.json')
    path=ROOT/'production/frozen.npz'
    assert json.loads((ROOT/'audit.json').read_text())['frozen_sha256']==digest(path)
    (ROOT/'release.lock').touch(exist_ok=False)
    rows=[]
    with np.load(path) as z:
        for i,(pulse,width,db) in enumerate(SETTINGS):
            for c in ('rigid','matched'):
                distances=z[f'{i}_{c}_distance']
                row=dict(pulse=pulse,width_mm=1000*width,db=db,control=c,oracle=float(ndtr(distances/2).mean()))
                for arm in ('profile','summary'):
                    pred=z[f'{i}_{c}_{arm}_scores']
                    y=np.repeat([-1,1],len(distances))
                    row[arm]=float(np.mean((pred>0)==(y>0)))
                rows.append(row)
    gate=[r for r in rows if r['control']=='matched' and r['db']==20]
    assert len(gate)==4
    passed=all(r['oracle']>=.75 and r['profile']>=.60 and r['profile']-r['summary']>=.05 for r in gate)
    write(ROOT/'SUMMARY.json',dict(rows=rows,passed=passed))
    print(gate,passed)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('audit','release'))
    (audit if parser.parse_args().phase=='audit' else release)()
