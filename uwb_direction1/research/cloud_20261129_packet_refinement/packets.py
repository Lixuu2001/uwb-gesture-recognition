"""Nested three-/four-bit echo packets with event-bound refinement."""
import struct
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cloud_20261128_echo_codec'))
from codec import TABLES, quantize

HEADER=struct.Struct('<2sBBHHI')
REQUEST=struct.Struct('<4sI')
def request(event):
    return REQUEST.pack(b'LOW1',event)


def encode(x,ids):
    x=np.asarray(x,dtype='f4')
    if x.ndim!=4 or not np.isfinite(x).all() or len(x)!=len(ids):
        raise ValueError('Expected finite radar clips and one event ID per clip.')
    n,r,t,k=x.shape
    scale,code,_=quantize(x.transpose(0,2,1,3),True)
    q=code.astype('i1')-7
    mag=abs(q)
    high=np.stack((q<0,(mag&4)!=0,(mag&2)!=0),axis=-1).reshape(n,t,r,-1)
    high=np.packbits(high,axis=-1)
    low=np.packbits((mag&1)!=0,axis=-1)
    record=np.concatenate((scale.astype('<f4').copy(order='C').view('u1').reshape(n,t,r,4),high),axis=-1)
    base=[]; refinement=[]; mixed=[]
    for i,event in enumerate(ids):
        head=lambda mode: HEADER.pack(b'P1',mode,r,t,k,int(event))
        body=record[i].tobytes()
        base.append(head(0)+body)
        refinement.append(head(1)+low[i].tobytes())
        mixed.append(head(2)+body+low[i,4::5].tobytes())
    return base,refinement,mixed


def send_refinement(query,packet):
    tag,key=REQUEST.unpack(query)
    header=HEADER.unpack_from(packet)
    if tag!=b'LOW1' or header[:2]!=(b'P1',1) or key!=header[-1]:
        raise ValueError('The request and refinement must name the same event.')
    return packet


def decode(packets,extra=None):
    headers=[HEADER.unpack_from(p) for p in packets]
    magic,mode,r,t,k,_=headers[0]
    if magic!=b'P1' or mode not in (0,2) or any(h[:-1]!=headers[0][:-1] for h in headers):
        raise ValueError('Incompatible base packet headers.')
    n=len(packets)
    high_width=(3*k+7)//8
    low_width=(k+7)//8
    size=t*r*(4+high_width)
    offset=HEADER.size+size
    if any(len(p)!=offset+(t//5*r*low_width if mode==2 else 0) for p in packets):
        raise ValueError('Invalid base packet size.')
    frames=np.stack([np.frombuffer(p,'u1',size,HEADER.size) for p in packets]).reshape(n,t,r,-1)
    scale=frames[...,:4].copy().view('<f4')[...,0]
    if not np.isfinite(scale).all() or np.signbit(scale).any():raise ValueError('Invalid frame scale.')
    bits=np.unpackbits(frames[...,4:],axis=-1,count=3*k).reshape(n,t,r,k,3)
    sign=np.where(bits[...,0]!=0,np.float32(-1),np.float32(1))
    m=4*bits[...,1]+2*bits[...,2]
    table=TABLES[1][7:]
    amplitude=np.where(m==0,np.float32(0),(table[m]+table[m+1])*np.float32(.5))
    if extra is not None or mode==2:
        if extra is not None:
            if mode!=0 or len(extra)!=n or any(HEADER.unpack_from(p)!=(b'P1',1,*h[2:]) or len(p)!=HEADER.size+t*r*low_width for h,p in zip(headers,extra)):
                raise ValueError('Refinement does not match base event or shape.')
            selection=slice(None)
            residual=np.stack([np.frombuffer(p,'u1',offset=HEADER.size) for p in extra])
        else:
            selection=slice(4,None,5)
            residual=np.stack([np.frombuffer(p,'u1',offset=offset) for p in packets])
        low=np.unpackbits(residual.reshape(n,len(range(t)[selection]),r,low_width),axis=-1,count=k)
        amplitude[:,selection]=table[m[:,selection]+low]
    return np.ascontiguousarray((sign*amplitude*scale[...,None]).transpose(0,2,1,3))
