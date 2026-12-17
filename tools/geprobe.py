"""Translate local pspautotests GPU/exact jobs into guest memory snapshots.

Derived from the published job layout (tests/gpu/exact/jobs.cpp). No job
data or checksums are embedded in this tool or distributed in the VPK.
"""
from pathlib import Path
import argparse
import struct
import re

BASE = 0x08000000


def read_jobs(header):
    words = [int(x,16) for x in re.findall(r'0x[0-9a-fA-F]+',header.read_text().split('jobData[] = {')[1].split('};')[0])]
    pos = 0

    def take(n):
        nonlocal pos
        if n>len(words)-pos:
            raise ValueError('truncated job')
        pos+=n
        return words[pos-n:pos]

    def block(n,r,base):
        data=take(n)
        for i in take(r):
            kind = data[i]>>16 & 255
            width = data[i]&65535
            addr = base + data[i+1]
            lo,hi = addr & 0xffffff,addr>>8 & 0xff0000
            if kind in (1,3):
                pair = 0x10000000|hi, (0x01000000 if kind==1 else 0x02000000)|lo
            elif kind==5:
                pair = 0xb1000000|hi,0xb0000000|lo
            elif kind==4:
                pair = 0xb2000000|lo,0xb3000000|hi|width
            elif kind==2 or 32<=kind<=39:
                level = 0 if kind==2 else kind-32
                pair = (160+level)<<24|lo,(168+level)<<24|hi|width
            else:
                raise ValueError(f'unknown relocation {kind}')
            data[i:i+2]=pair
        return data

    name=header.stem.removesuffix('_jobs')
    expected=(header.parent/(name+'.expected')).read_text().splitlines()
    count,=take(1)
    if count!=len(expected):
        raise ValueError('expected data/job mismatch')
    for j in range(count):
        rows,n,offset,r=take(4)
        main=block(n,r,BASE+0x1000)
        n,r=take(2)
        pre=block(n,r,BASE+0x200000)
        writes=[]
        for _ in range(take(1)[0]):
            dest,size=take(2)
            writes.append((dest,take((size+3)//4)))
        yield name,j,rows,offset,int(expected[j].rsplit(': ',1)[1],16),main,pre,writes
    if pos!=len(words):
        raise ValueError('unexpected trailing data')


def snapshot(job):
    _,_,rows,offset,crc,main,pre,writes=job
    if pre or writes or rows>272 or not rows or offset or len(main)>0x7f000:
        raise ValueError('requires pre-list, VRAM write or nonstandard readback')
    # GU defaults and zero clear in shared.cpp / jobs.cpp. Call the list,
    # preserving all its data addresses and its RET, then FINISH+END.
    init=[0x10080000,0x01000800,0x1280011c,0x16043ddf,0x9d000200,0xd2000003,
          0xd5043ddf,0xd3000701,0x04060002,0xd3000000,0x50000001,0x4c007100,
          0x4d007780,0x42437000,0x43c30800,0x44470000,0x45450000,0x46450000,
          0x4746ffff,0xd6000000,0xd700ffff,0x0a001000,0x0f000000,0x0c000000]
    data=bytearray(4096+4*len(main)+256)
    struct.pack_into('<%dI'%len(init),data,0,*init)
    struct.pack_into('<I',data,0x810,272<<16|480)
    struct.pack_into('<%dI'%len(main),data,4096,*main)
    return struct.pack('<4sIII',b'GEP1',len(data),rows,crc)+data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--export',type=Path)
    p.add_argument('--inspect',nargs='*',help='show draw states of named jobs, e.g. texture-12')
    args=p.parse_args()
    if args.export:
        args.export.mkdir(exist_ok=True,parents=True)
    for path in sorted(args.root.glob('*_jobs.h')):
        jobs=list(read_jobs(path))
        compatible=[]
        for job in jobs:
            if args.inspect is not None:
                ident=f'{job[0]}-{job[1]}'
                if ident in args.inspect:
                    print(ident,'rows',job[2],'offset',hex(job[3]))
                    draws=0
                    for i,word in enumerate(job[5]):
                        if word>>24 in (4,5,6):
                            draws+=1
                        if word>>24==11 or draws>=3: break
                        if i>=60 and word>>24 not in (0x3b,0x3d,0x3f,0x2b): print(f'{word:08x}',end=' ')
                    print()
                continue
            try:
                payload=snapshot(job)
            except ValueError:
                continue
            compatible.append(job[1])
            if args.export:
                (args.export/f'{job[0]}-{job[1]}.gep').write_bytes(payload)
        if args.inspect is None:
            print(path.name,len(jobs),'jobs;',len(compatible),'standard color readbacks;',compatible[:15])
