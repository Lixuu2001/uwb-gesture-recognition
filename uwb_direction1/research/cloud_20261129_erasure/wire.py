"""Fixed-size radar packets with frame-local quantization and six-frame parity."""
from pathlib import Path
import struct
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cloud_20261129_packet_refinement'))
import packets
from codec import TABLES

HEADER=struct.Struct('<IBBB')
MODES=('sequential','interleaved','coarse')
REGIMES=('clean','single','sparse','severe')
LAYOUT=((0,1,2,3,4,5),(0,3,1,4,2,5),(0,3,1,4,2,5))


def encode(clip,event,mode):
    if clip.shape!=(3,90,189) or mode not in range(3):
        raise ValueError('Invalid radar clip or wire mode')
    base,low,_=packets.encode(clip[None],[event])
    frames=np.frombuffer(base[0],np.uint8,offset=packets.HEADER.size).reshape(15,6,225)
    fine=np.frombuffer(low[0],np.uint8,offset=packets.HEADER.size).reshape(15,432)
    words=np.zeros((15,5,450),np.uint8)
    words[:,:3]=frames[:,LAYOUT[mode]].reshape(15,3,450)
    words[:,3,:432]=fine
    words[:,4]=np.bitwise_xor.reduce(words[:,:3 if mode==2 else 4],axis=1)
    return [[HEADER.pack(event,b,s,mode)+word.tobytes() for s,word in enumerate(block)]
            for b,block in enumerate(words)]


def receive(delivered,event,block,mode):
    """Recover a block using its received packets alone. Unknown shards stay absent."""
    data=[None]*5
    for word in delivered:
        if len(word)!=457:
            raise ValueError('Incorrect packet size')
        e,b,s,m=HEADER.unpack_from(word)
        if (e,b,m)!=(event,block,mode) or s>=5 or data[s] is not None:
            raise ValueError('Mismatched or duplicate packet')
        data[s]=np.frombuffer(word,np.uint8,offset=HEADER.size)
    protected=3 if mode==2 else 4
    absent=[i for i in range(protected) if data[i] is None]
    if len(absent)==1 and data[4] is not None:
        data[absent[0]]=np.bitwise_xor.reduce([x for x in data[:protected]+[data[4]] if x is not None],axis=0)
    return data[:4]


def decode(blocks,event,mode):
    if len(blocks)!=15 or mode not in range(3):
        raise ValueError('Expected fifteen complete block deadlines')
    high=np.zeros((15,6,3,75),np.uint8)
    low=np.zeros((15,6,3,24),np.uint8)
    refined=np.zeros(15,bool)
    copy_from=np.zeros((15,6),int)
    for b,delivered in enumerate(blocks):
        shards=receive(delivered,event,b,mode)
        good=[]
        for s,word in enumerate(shards[:3]):
            if word is not None:
                frames=list(LAYOUT[mode][2*s:2*s+2])
                high[b,frames]=word.reshape(2,3,75)
                good.extend(frames)
        if shards[3] is not None:
            low[b]=shards[3][:432].reshape(6,3,24)
            refined[b]=True
        if good:
            copy_from[b]=[min(good,key=lambda f:(abs(f-t),f)) for t in range(6)]
    scale=high[...,:4].copy().view('<f4')[...,0]
    bits=np.unpackbits(high[...,4:],axis=-1,count=567).reshape(15,6,3,189,3)
    sign=np.where(bits[...,0],np.float32(-1),np.float32(1))
    m=4*bits[...,1]+2*bits[...,2]
    table=TABLES[1][7:]
    amp=np.where(m==0,np.float32(0),(table[m]+table[m+1])*np.float32(.5))
    amp[refined]=table[m[refined]+np.unpackbits(low[refined],axis=-1,count=189)]
    out=(sign*amp*scale[...,None])[np.arange(15)[:,None],copy_from]
    return np.ascontiguousarray(out.reshape(90,3,189).transpose(1,0,2))


def recipes(event):
    rng=np.random.Generator(np.random.PCG64([20261129,int(event)]))
    single=rng.integers(0,5,15)
    burst=rng.integers(0,4,15)
    sparse=int(rng.integers(0,15))
    keep=np.ones((4,15,5),bool)
    keep[1,np.arange(15),single]=False
    keep[3,np.arange(15),burst]=False
    keep[3,np.arange(15),burst+1]=False
    keep[2,sparse]=keep[3,sparse]
    return keep


def apply_link(blocks,mask):
    return [[w for w,keep in zip(block,flags,strict=True) if keep] for block,flags in zip(blocks,mask,strict=True)]
