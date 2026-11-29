from pathlib import Path
import resource
import sys
import tarfile
import numpy as np
from selector import configure

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_command_alternative'))
from prepare import host_logits, IDS, RAW, previous, jedan, clock, read, sha, write
RESULTS=previous.PROJECT/'results'
FAMILY=Path('/workspace/uwb-family-feedback')
PREVAL=Path('/workspace/uwb-open-prevalence')
ROOT=Path('/workspace/uwb-menu-design')


def cell(case,h,raw,meta,rows,family_pin,preval_pin):
    key=f'case{case}_held{h}.npz'
    fp,sp=FAMILY/key,PREVAL/key
    assert sha(fp)==family_pin[key] and sha(sp)==preval_pin[key]
    with np.load(sp) as s,np.load(fp) as f:
        ids,people=meta['ids'],meta['users']
        base,novel=s['base'],s['novel']
        cal,held,src=f['validation'],f['ids'],s['src_ids']
        np.testing.assert_array_equal(base,f['base'])
        np.testing.assert_array_equal(held,s['ids'])
        np.testing.assert_array_equal(held,ids[people==h])
        assert set(cal)<=set(ids[people==h%6+1])
        source=ids[~np.isin(people,[h,h%6+1])]
        assert set(src)<=set(source) and set(f['train'])<=set(source)
        source_rows=[rows[i] for i in src]
        cy=meta['labels'][[rows[i] for i in cal]]
        sy,su=meta['labels'][source_rows],people[source_rows]
        np.testing.assert_array_equal(sy,s['src_labels'])
        z=host_logits(case,h,raw,src,base)
        prob=1/np.exp(z.astype(float)-z.max(axis=1,keepdims=True)).sum(axis=1)
        np.testing.assert_allclose(prob,s['src_obs'][:,1],atol=1e-5,rtol=1e-5)
        src_native=np.where(s['src_obs'][:,0]>=0,base[z.argmax(1)],-1)
        val_native=np.where(f['vs'],-1,base[f['vz'].argmax(1)])
        held_native=f['native']
        naming=base[f['logits'].argmax(1)]
        np.testing.assert_array_equal(held_native,np.where((s['obs'][:,0]>=0)&(naming!=11),naming,-1))
    assert novel.shape==(2,3) and len(set(np.r_[base,novel.ravel()]))==12
    all_rates,all_chosen=[],[]
    for group in novel:
        active=group[group!=11]
        subset=np.isin(sy,active)
        assert set(sy[subset])==set(active)
        menus,rates,chosen=configure(base,cy,val_native,sy[subset],su[subset],src_native[subset])
        all_rates.append(rates)
        all_chosen.append(chosen)
    return dict(base=base,novel=novel,cal=cal,cal_labels=cy,cal_native=val_native,src=src,
                source_labels=sy,source_people=su,source_native=src_native,held=held,held_native=held_native,
                menus=menus,rates=np.stack(all_rates),chosen=np.stack(all_chosen))


def run(mode):
    ROOT.mkdir(exist_ok=True,mode=0o700)
    resource.setrlimit(resource.RLIMIT_CPU,(300,300))
    tick=clock()
    jedan.init()
    family_pin=read(RESULTS/'cloud_20261129_family_feedback/FREEZE.json')
    preval_pin=read(RESULTS/'cloud_20261129_open_prevalence/FREEZE.json')
    assert sha(IDS)==family_pin['ids']==preval_pin['pins']['ids'] and sha(RAW)==preval_pin['pins']['raw']
    raw=np.load(RAW,mmap_mode='r')
    files=[]
    with np.load(IDS) as meta:
        ids=meta['ids']
        assert len(set(ids))==len(ids)==6900 and set(meta['users'])==set(range(1,7))
        rows={v:i for i,v in enumerate(ids)}
        for case in range(2,6):
            for h in range(1,7):
                start=clock()
                values=cell(case,h,raw,meta,rows,family_pin['files'],preval_pin['files'])
                if mode=='pilot':
                    write(ROOT/'pilot.json',dict(source=len(values['src']),validation=len(values['cal']),
                          candidate_menus=len(values['menus']),cell_wall_cpu=(clock()-start).tolist()))
                    return
                dest=ROOT/f'case{case}_held{h}.npz'
                if mode=='prepare':
                    with dest.open('xb') as stream:np.savez_compressed(stream,**values)
                else:
                    assert mode=='replay'
                    with np.load(dest) as f:
                        for k,v in values.items():np.testing.assert_array_equal(f[k],v)
                files.append(dest)
    write(ROOT/(mode+'.json'),dict(wall_cpu=(clock()-tick).tolist(),cells=len(files)))
    if mode=='replay':
        files.extend(ROOT/k for k in ['pilot.json','prepare.json','replay.json'])
        write(ROOT/'FREEZE.json',dict(files={f.name:sha(f) for f in files},pins=preval_pin['pins'],
              code={k:sha(HERE/k) for k in ('PROTOCOL.md','campaign_menu.py','selector.py','release.py')}))
        with tarfile.open(ROOT/'menu_design_v1.tgz','x:gz') as tar:
            for f in files+[ROOT/'FREEZE.json']:tar.add(f,arcname=f.name)


if __name__=='__main__':run(sys.argv[1])
