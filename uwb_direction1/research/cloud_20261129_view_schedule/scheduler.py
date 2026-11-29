"""Frame-by-frame receiver access to one locally preprocessed radar profile."""
import numpy as np


def reconstruct(batch_size, read, schedule=None):
    """read(step, views) returns exactly one 189-bin row per event at this step."""
    if batch_size<1:
        raise ValueError('Expected a nonempty batch')
    if schedule is not None:
        schedule=np.asarray(schedule)
        if schedule.shape!=(batch_size,90) or not np.issubdtype(schedule.dtype,np.integer) or not np.isin(schedule,[0,1,2]).all():
            raise ValueError('Expected a valid fixed 90-step schedule per event')
    history=np.zeros((batch_size,3,189),np.float32)
    output=np.empty((batch_size,3,90,189),np.float32)
    times=np.full((batch_size,3),-1,int)
    counts=np.zeros((batch_size,3),int)
    rates=np.zeros((batch_size,3),float)
    trace=np.empty((batch_size,90),np.int8)
    rows=np.arange(batch_size)
    for t in range(90):
        age=t-times
        if schedule is not None:
            views=schedule[:,t]
        elif t<6:
            views=np.full(batch_size,t%3)
        else:
            score=age*(.5+1.5*rates/(rates.mean(axis=1,keepdims=True)+1e-12))
            views=np.where(age.max(axis=1)>=6,age.argmax(axis=1),score.argmax(axis=1))
        value=np.asarray(read(t,views.copy()),dtype='f4')
        if value.shape!=(batch_size,189) or not np.isfinite(value).all():
            raise ValueError('Expected one finite range profile for each requested view')
        if schedule is None:
            delta=value.astype(float)-history[rows,views]
            change=np.sqrt(np.mean(delta**2,axis=1))/age[rows,views]
            seen=counts[rows,views]
            rates[rows,views]=np.where(seen==0,0,np.where(seen==1,change,(rates[rows,views]+change)*.5))
        history[rows,views]=value
        times[rows,views]=t
        counts[rows,views]+=1
        trace[:,t]=views
        output[:,:,t]=history
    return output,trace
