"""Configure the three allowed outputs of an existing gesture receiver."""
from itertools import combinations
import numpy as np

ARMS=('uniform','recall','known_background','proxy_only','combined')


def configure(base, calibration_y, calibration_pred, proxy_y, proxy_people, proxy_pred):
    eligible=sorted(set(calibration_y).intersection(base)-{11})
    menus=np.array(list(combinations(eligible,3)),dtype=int)
    if len(menus)==0 or len(proxy_y)==0:
        raise ValueError('Insufficient reference data to configure a menu')
    source_groups=[(proxy_y==k, np.unique(proxy_people[proxy_y==k])) for k in np.unique(proxy_y)]
    rates=[]
    for menu in menus:
        hit=np.mean([(calibration_pred[calibration_y==k]==k).mean() for k in menu])
        disabled=set(calibration_y)-set(menu)
        active=np.isin(calibration_pred,menu)
        known_false=np.mean([active[calibration_y==k].mean() for k in sorted(disabled)]) if disabled else 0.
        proxy_active=np.isin(proxy_pred,menu)
        proxy_false=np.mean([np.mean([proxy_active[rows & (proxy_people==p)].mean() for p in people])
                             for rows,people in source_groups])
        rates.append([hit,known_false,proxy_false])
    rates=np.array(rates)
    hit,known,proxy=rates.T
    objectives=np.stack((hit,(hit+1-known)/2,1-proxy,(hit+1-proxy)/2))
    chosen=np.argmax(np.round(objectives,12),axis=1)
    return menus,rates,chosen


def dispatch(native, menu):
    return np.where(np.isin(native,menu),native,-1)
