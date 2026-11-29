"""Independent SVD reconstruction and native replay before the held-label release."""
import resource
import subprocess
import time

from campaign import np, old, HERE, OUT, ARMS, prior
from repair import repair_recording


def reference(view, arm, levels):
    if arm == "retain":
        return view.copy()
    # Use an explicit SVD in original amplitude units and roll each column separately.
    shifts = [37*c % 90 if arm=="shifted" else 0 for c in range(view.shape[1])]
    original = np.column_stack([np.roll(v,k) for v,k in zip(view.T,shifts)]).astype(float)
    peak = abs(original).max()
    pos, neg = original==peak, original==-peak
    x = original.copy()
    if arm == "scalar":
        x[pos], x[neg] = peak*levels[1], -peak*levels[0]
    else:
        for _ in range(6):
            u, s, vt = np.linalg.svd(x, full_matrices=False)
            approx = (u[:,:8]*s[:8])@vt[:8]
            x[pos] = np.clip(approx[pos],peak,4*peak)
            x[neg] = np.clip(approx[neg],-4*peak,-peak)
    return np.column_stack([np.roll(v,-k) for v,k in zip(x.T,shifts)]).astype(view.dtype)


def source_cost(raw):
    """Single-event CPU cost of detection and optional repair, without disk or model I/O."""
    with np.load(OUT/"pilot.npz") as f:
        x, rails, views, levels = raw[f["ids"]].copy(), f["rails"], f["affected"], f["levels"]
    for row, v in enumerate(views):
        x[row,v] = np.clip(x[row,v],-rails[v],rails[v])
    times = {}
    for arm in ARMS:
        start = time.process_time_ns()
        for event in x:
            repair_recording(event,arm,levels)
        times[arm] = (time.process_time_ns()-start)/len(x)/1e6
    return times


def main():
    resource.setrlimit(resource.RLIMIT_CPU,(300,300))
    assert (OUT/"production.json").exists() and not (OUT/"FREEZE.json").exists()
    t,c = time.monotonic(),time.process_time()
    old.jedan.init()
    raw = np.load(old.RAW,mmap_mode="r")
    folds = {}
    for h in range(1,7):
        host = old.Host(h)
        with np.load(OUT/f"held{h}.npz") as f, prior(h) as src:
            ids = f["ids"]
            subset = np.arange(len(ids))[::max(1,len(ids)//8)][:8]
            inputs, errors = [], []
            for j in subset:
                x = raw[ids[j]].copy()
                v = int(src["affected"][j])
                rail = src["rails"][v]
                x[v] = np.minimum(rail,np.maximum(-rail,x[v]))
                fractions = [np.count_nonzero(abs(vw)==abs(vw).max())/vw.size if np.any(vw) else 0 for vw in x]
                flag = int(np.argmax(fractions)) if max(fractions)>=.005 else -1
                assert flag==f["flags"][j]
                for arm in ARMS:
                    fixed = x.copy()
                    if flag>=0:
                        fixed[flag] = reference(x[flag],arm,f["levels"][flag])
                    observed, detected = repair_recording(x,arm,f["levels"])
                    assert detected == flag
                    np.testing.assert_allclose(observed, fixed, rtol=1e-5, atol=1e-12)
                    inputs.append(fixed)
                    errors.append(np.sum((fixed.astype(float)-raw[ids[j]])**2))
            errors = np.array(errors).reshape(-1,4)
            np.testing.assert_allclose(errors,f["errors"][subset],rtol=3e-5,atol=1e-20)
            pairs = [host.checkpoint(np.stack(inputs[j:j+16])) for j in range(0,len(inputs),16)]
            z = np.concatenate([p[0] for p in pairs]).reshape(len(subset),4,-1)
            m = np.concatenate([p[1] for p in pairs]).reshape(len(subset),4)
            actions = np.where(m>=0,host.base[z.argmax(-1)],-1)
            actions[actions==11] = -1
            np.testing.assert_array_equal(actions, f["action"][subset])
            np.testing.assert_allclose(z[:,1:],f["logits"][subset],rtol=1e-4,atol=1e-4)
            np.testing.assert_allclose(m[:,1:],f["margin"][subset],rtol=1e-4,atol=1e-4)
            folds[h] = dict(ids=ids[subset].tolist(), decisions=int(actions.size),
                            max_abs_margin_error=float(abs(m[:,1:]-f["margin"][subset]).max()))
    old.write(OUT/"replay.json",dict(folds=folds,source_ms_per_clip=source_cost(raw),wall_s=time.monotonic()-t,cpu_s=time.process_time()-c))
    members = ["pilot.npz","pilot.json","production.json","replay.json"]+[f"held{h}.npz" for h in range(1,7)]
    code = ["PROTOCOL.md","campaign.py","repair.py","audit.py","score.py"]
    old.write(OUT/"FREEZE.json",dict(files={n:old.sha(OUT/n) for n in members}, code={n:old.sha(HERE/n) for n in code},
              parent_freeze=old.sha(old.RESULTS/"cloud_20261129_clipped_view/FREEZE.json"),
              implementation=subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip()))


if __name__=="__main__":
    main()
