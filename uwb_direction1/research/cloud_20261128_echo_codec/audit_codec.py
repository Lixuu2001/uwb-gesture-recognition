"""Independent byte reader and prefix check for the registered wire format."""
import struct
import numpy as np


def unpack_batch(packets):
    headers=[struct.unpack_from('<2sBBHH',p) for p in packets]
    assert all(h==headers[0] for h in headers)
    magic,kind,r,t,k=headers[0]
    assert magic==b'R1' and 0<=kind<4
    width=4+(k+1)//2
    records=np.array([np.frombuffer(p,'u1',offset=8) for p in packets]).reshape(len(packets),t,r,width)
    signs=records[...,3]>=128
    scales=np.abs(records[...,:4].copy().view('<f4')[...,0])
    idx=np.arange(k)
    byte=records[...,4+idx//2]
    code=np.where(idx%2,byte%16,byte//16)
    assert (code<15).all()
    if k%2:assert (records[...,-1]%16==15).all()
    level=(code.astype('d')-7)/7
    if kind==1:level=np.sign(level)*np.expm1(abs(level)*np.log(16))/15
    out=level.astype('f4')*scales[...,None]
    for step in range(1,t):
        mask=signs[:,step]
        out[:,step][mask]+=out[:,step-1][mask]
    return out.transpose(0,2,1,3),signs
