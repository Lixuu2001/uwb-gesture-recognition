"""Fixed-rate independent radar channels with a causal frame predictor."""
import struct
import numpy as np

MODES = ('linear','mulaw','dpcm','adaptive')
HEADER = struct.Struct('<2sBBHH')
LEVELS = np.arange(-7,8,dtype=float) / 7
TABLES = (LEVELS.astype('f4'), (np.sign(LEVELS)*np.expm1(np.abs(LEVELS)*np.log(16))/15).astype('f4'))


def quantize(value, nonlinear):
    peak = np.max(np.abs(value),axis=-1)
    unit = value / np.where(peak==0,1,peak)[...,None]
    if nonlinear:
        unit = np.sign(unit)*np.log1p(15*np.abs(unit))/np.log(16)
    code = (np.rint(7*unit).astype(np.int8)+7).astype(np.uint8)
    return peak, code, peak[...,None]*TABLES[int(nonlinear)][code]


def encode_batch(clips,mode):
    """Serialize one separate packet per clip, each shaped [radar,time,range]."""
    x = np.asarray(clips,dtype='f4')
    if x.ndim!=4 or not np.isfinite(x).all() or not all(x.shape):
        raise ValueError('Expected finite nonempty radar clips.')
    batch,radars,frames,bins = x.shape
    header = HEADER.pack(b'R1',MODES.index(mode),radars,frames,bins)
    size = (bins+1)//2
    payload = np.empty((batch,frames,radars,4+size),dtype=np.uint8)
    last = np.zeros((batch,radars,bins),'f4')
    for t in range(frames):
        frame = x[:,:,t]
        if mode!='dpcm':
            peak,code,recon = quantize(frame,mode=='mulaw')
        if mode in ('dpcm','adaptive'):
            scale,delta,residual = quantize(frame-last,False)
            predicted = last+residual
            if mode=='dpcm':
                peak,code,recon = -scale,delta,predicted
            else:
                use = np.sum(np.square(predicted-frame,dtype='d'),axis=-1)<np.sum(np.square(recon-frame,dtype='d'),axis=-1)
                peak=np.where(use,-scale,peak)
                code=np.where(use[...,None],delta,code)
                recon=np.where(use[...,None],predicted,recon)
        last=recon
        payload[:,t,:,:4]=peak.astype('<f4').view('u1').reshape(batch,radars,4)
        if bins%2:
            code=np.pad(code,((0,0),(0,0),(0,1)),constant_values=15)
        payload[:,t,:,4:]=(code[...,::2]<<4)|code[...,1::2]
    return [header+p.tobytes() for p in payload]


def decode_batch(packets):
    if not packets:raise ValueError('Empty packet batch.')
    header=packets[0][:HEADER.size]
    magic,mode,radars,frames,bins=HEADER.unpack(header)
    width=4+(bins+1)//2
    if magic!=b'R1' or mode>=len(MODES) or not all((radars,frames,bins)):
        raise ValueError('Invalid packet header.')
    if any(p[:HEADER.size]!=header or len(p)!=HEADER.size+radars*frames*width for p in packets):
        raise ValueError('Incompatible headers or lengths.')
    body=np.stack([np.frombuffer(p,dtype='u1',offset=HEADER.size).reshape(frames,radars,width) for p in packets])
    scale=body[...,:4].copy().view('<f4')[...,0]
    pred=np.signbit(scale)
    if not np.isfinite(scale).all() or (mode<2 and pred.any()) or (mode==2 and not pred.all()):
        raise ValueError('Invalid scale or predictor.')
    packed=body[...,4:]
    codes=np.stack((packed>>4,packed&15),axis=-1).reshape(*scale.shape,-1)
    if (codes[...,:bins]>14).any() or (bins%2 and (codes[...,-1]!=15).any()):
        raise ValueError('Invalid quantized code or padding.')
    values=abs(scale)[...,None]*TABLES[int(mode==1)][codes[...,:bins]]
    if mode in (2,3):
        for t in range(1,frames):
            values[:,t]+=np.where(pred[:,t,:,None],values[:,t-1],0.)
    return np.ascontiguousarray(values.transpose(0,2,1,3))


def encode(clip,mode='adaptive'):
    return encode_batch(np.asarray(clip)[None],mode)[0]


def decode(packet):
    return decode_batch([packet])[0]
