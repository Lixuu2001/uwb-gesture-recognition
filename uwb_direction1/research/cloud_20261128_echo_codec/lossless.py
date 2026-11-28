"""Reversible DEFLATE size references for frozen development samples."""
import struct
import zlib
import numpy as np
from worker_import import producer
from review import RAW,IDS,clock,write
ROOT=producer.ROOT

def main():
    producer.inputs()
    raw=np.load(RAW,mmap_mode='r')
    with np.load(IDS) as f:ids,users=f['ids'],f['users']
    assert len(set(ids))==len(ids)==6900 and set(users)==set(range(1,7))
    total=np.zeros((6,4),dtype=int)
    elapsed=np.zeros((2,2,2))
    for index,person in zip(ids,users):
        x=raw[index].astype('<f4',copy=False)
        ref=x.tobytes()
        total[person-1,0]+=len(ref)
        total[person-1,3]+=int(np.array_equal(x.astype('f2').astype('f4'),x))
        for j in range(2):
            tick=clock()
            body=x.view('u1').reshape(-1,4).T.copy().tobytes() if j else ref
            packet=struct.pack('<2sBBHH',b'Z1',j,*x.shape)+zlib.compress(body,6)
            elapsed[j,0]+=clock()-tick
            tick=clock()
            magic,mode,r,t,k=struct.unpack_from('<2sBBHH',packet)
            assert (magic,mode,r,t,k)==(b'Z1',j,*x.shape)
            back=zlib.decompress(packet[8:])
            if mode:back=np.frombuffer(back,'u1').reshape(4,-1).T.copy().tobytes()
            assert back==ref
            elapsed[j,1]+=clock()-tick
            total[person-1,j+1]+=len(packet)
    write(ROOT/'LOSSLESS.json',dict(n=len(ids),by_user=total.tolist(),fields=['float32_bytes','deflate_bytes',
          'shuffle_deflate_bytes','exact_float16_clips'],modes=['deflate','shuffle_deflate'],
          stages=['encode','decode_verify'],wall_cpu=elapsed.tolist(),all_byte_exact=True))

if __name__=='__main__':main()
