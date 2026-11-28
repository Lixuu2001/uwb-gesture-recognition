"""Replay the deployment entry point with no held intent or human response data."""
import numpy as np
from controller import on_recognition
from prepare import ROOT, clock, review, write


def main():
    tick = clock()
    clips = commands = prompts = 0
    for case in range(2,6):
        for h in range(1,7):
            name = f'case{case}_held{h}.npz'
            with np.load(ROOT/name) as f, np.load(review.ROOT/name) as q:
                distances = iter(q['dist'])
                alternatives = iter(f['proposal'])
                classes, threshold = f['classes'], float(f['threshold'])
                for native in f['native']:
                    clips += 1
                    if native in (-1,11):
                        response = on_recognition(native,None,classes,threshold)
                        assert response.issue_id is None and response.confirm_id is None
                        continue
                    commands += 1
                    response = on_recognition(native,next(distances),classes,threshold)
                    alt = next(alternatives)
                    if alt >= 0:
                        prompts += 1
                        assert response.issue_id is None and response.confirm_id == alt
                        assert response.after_confirmation(True) == alt
                        assert response.after_confirmation(False) is None
                        assert response.after_confirmation(None) is None
                    else:
                        assert response.issue_id == native and response.confirm_id is None
                assert next(alternatives,None) is None and next(distances,None) is None
    write(ROOT/'CONTROLLER_REPLAY.json',dict(clips=clips,issued=commands,prompts=prompts,
          exact=True,wall_cpu=(clock()-tick).tolist()))


if __name__=='__main__':
    main()
