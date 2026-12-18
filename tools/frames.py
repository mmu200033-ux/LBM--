"""Build, unpack and verify the portable H1 display archive (not solver state)."""
import argparse
import base64
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from concurrent.futures import ThreadPoolExecutor
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'build'
PACK = BUILD / 'data.zip'
N = 10_037_877
KEY = 12
HASHES = json.loads((ROOT/'docs/textures.sha256.json').read_text())
with (ROOT/'docs/frames.csv').open(encoding='utf-8-sig', newline='') as f:
    INDEX = list(csv.DictReader(f))
STEPS = [int(row['step']) for row in INDEX]
if (len(STEPS) != 244 or STEPS != sorted(set(STEPS)) or STEPS[0] != 0
        or STEPS[-1] != 7651000 or STEPS[176] != 4300000
        or STEPS[235:237] != [7250000, 7350000]):
    raise ValueError('Invalid H1 timeline')
KEYS = [i for i in range(len(STEPS)) if i % KEY == 0 or i in (110,176,236,243)]

def name(k, i):
    return f'{k}{STEPS[i]}.gz'

def check(b, k, i):
    if len(b) != N or hashlib.sha256(b).hexdigest() != HASHES[name(k, i)]:
        raise ValueError(f'Texture mismatch: {name(k, i)}')

def verify_info(meta):
    rows = meta['rows']
    if [r['step'] for r in rows] != STEPS or meta['steadyStep'] is not None:
        raise ValueError('Wrong simulation')
    for a, b in zip(rows, INDEX):
        if (a['source'] != b['source'] or a['sha'] != b['raw_SHA256']
                or a['E'] != float(b['E_V'])
                or [f['res'] for f in a['fields']] != [float(b[k+'_L1']) for k in 'OHe']):
            raise ValueError(f'Index mismatch: {a["step"]}')

def encode_group(args):
    """Each key is followed by sparse byte differences modulo 256, in order."""
    import numpy as np
    folder, k, start, end = args
    output = []
    for i in range(start, end):
        n = name(k, i)
        js = (folder / (n + '.js')).read_bytes()
        prefix = ('window.loadH1Volume("'+n+'","').encode()
        if not js.startswith(prefix) or not js.endswith(b'");\n'):
            raise ValueError(n)
        buf = gzip.decompress(base64.b64decode(js[len(prefix):-4], validate=True))
        check(buf, k, i)
        cur = np.frombuffer(buf, np.uint8)
        if i == start:
            raw = buf
        else:
            delta = cur - prev
            changed = delta != 0
            raw = np.packbits(changed, bitorder='little').tobytes() + delta[changed].tobytes()
        output.append((n, gzip.compress(raw, compresslevel=6, mtime=0)))
        prev = cur
    return output

def build(html):
    blobs = {n:base64.b64decode(b,validate=True) for n,b in re.findall(
        rb'id="blob-([a-z]+\.gz)">([^<]+)</script>',html.read_bytes())}
    verify_info(json.loads(gzip.decompress(blobs[b'info.gz'])))
    if set(blobs) != {b'phase.gz',b'light.gz',b'info.gz'}:
        raise ValueError('Unexpected display data')
    BUILD.mkdir(exist_ok=True)
    tmp = BUILD/'packing.tmp'
    jobs = [(html.parent/'体数据', k, start, end) for k in 'vd'
            for start,end in zip(KEYS, KEYS[1:]+[len(STEPS)])]
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED) as z:
        def put(path, contents):
            info = zipfile.ZipInfo(path, (2026,12,18,0,0,0))
            z.writestr(info, contents)
        put('format.json',json.dumps({'format':1,'stride':N,'keys':KEYS}).encode())
        for n, buf in sorted(blobs.items()):
            put(n.decode(),buf)
        with ThreadPoolExecutor(max_workers=min(8,os.cpu_count() or 2)) as pool:
            done = 0
            for group in pool.map(encode_group, jobs):
                for n, buf in group:
                    put(n, buf)
                    done += 1
                print('Packed',done,'/ 488',flush=True)
    tmp.replace(PACK)

def expected():
    return {'format.json','info.gz','phase.gz','light.gz'} | set(HASHES)

def verify(pack):
    import numpy as np
    with zipfile.ZipFile(pack) as z:
        if len(z.namelist()) != len(expected()) or set(z.namelist()) != expected():
            raise ValueError('Unexpected archive members')
        if json.loads(z.read('format.json')) != {'format':1,'stride':N,'keys':KEYS}:
            raise ValueError('Unknown format')
        verify_info(json.loads(gzip.decompress(z.read('info.gz'))))
        for n,length in [('phase.gz',8000000),('light.gz',32000000)]:
            if len(gzip.decompress(z.read(n))) != length:
                raise ValueError(n)
        for k in 'vd':
            for i in range(len(STEPS)):
                raw = gzip.decompress(z.read(name(k,i)))
                if i in KEYS:
                    buf = np.frombuffer(raw,'u1').copy()
                else:
                    offset = (N+7)//8
                    mask = np.unpackbits(np.frombuffer(raw,'u1',count=offset),
                                         bitorder='little',count=N).view(np.bool_)
                    buf[mask] += np.frombuffer(raw,'u1',offset=offset)
                check(buf,k,i)
            print('Verified 244',k,'textures',flush=True)

def extract(exe):
    """Read the embedded ZIP as data. The executable is never launched."""
    import mmap
    BUILD.mkdir(exist_ok=True)
    tmp = BUILD/'extract.tmp'
    with exe.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        at = m.find(b'format.json{"format": 1, "stride": 10037877, "keys": [')
        start = at - 30
        if at < 30 or m[start:start+4]!=b'PK\x03\x04':
            raise ValueError('Not an H1 v4 data resource')
        end = m.find(b'PK\x05\x06\x00\x00\x00\x00'+len(expected()).to_bytes(2,'little')*2,at)
        if not 0 < end-start < 1_500_000_000:
            raise ValueError('Invalid data length')
        with tmp.open('wb') as out:
            for off in range(start,end+22,1<<20):
                out.write(m[off:min(off+(1<<20),end+22)])
    with zipfile.ZipFile(tmp) as z:
        if len(z.namelist()) != len(expected()) or set(z.namelist()) != expected() or z.testzip():
            raise ValueError('Invalid embedded data')
    tmp.replace(PACK)

def unpack():
    with zipfile.ZipFile(PACK) as z:
        if set(z.namelist())!=expected() or len(z.namelist())!=len(expected()):
            raise ValueError('Invalid file list')
        (ROOT/'data').mkdir(exist_ok=True)
        for n in expected():
            (ROOT/'data'/n).write_bytes(z.read(n))

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    src=args.add_mutually_exclusive_group()
    src.add_argument('--html',type=Path,help='Original 244-frame offline HTML with 体数据 directory')
    src.add_argument('--exe',type=Path,help='Recover data.zip from an H1 Windows release')
    args.add_argument('--verify',action='store_true',help='Compare all 488 decoded volumes (requires numpy)')
    args.add_argument('--unpack',action='store_true',help='Prepare data/ for the web viewer')
    opts=args.parse_args()
    if opts.html:build(opts.html)
    if opts.exe:extract(opts.exe)
    if opts.verify:verify(PACK)
    if opts.unpack:unpack()
    print(PACK.name,PACK.stat().st_size,'bytes, SHA256',hashlib.file_digest(PACK.open('rb'),'sha256').hexdigest())
