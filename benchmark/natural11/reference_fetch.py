"""Stage exact preregistered external data by bounded ranges; no upload."""
import hashlib,io,json,struct,subprocess,urllib.request,zipfile,zlib
from types import SimpleNamespace
from pathlib import Path
URL='https://datashare.ed.ac.uk/server/api/core/bitstreams/535f4286-e54c-4038-838c-a02285e32cb2/content'
SIZE=11747302977
def ensure(x,msg):
    if not x:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
class RangeArchive(io.RawIOBase):
    def __init__(self):self.pos=0;self.used=0
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,o,w=0):
        self.pos={0:0,1:self.pos,2:SIZE}[w]+o
        ensure(0<=self.pos<=SIZE,'seek outside archive');return self.pos
    def span(self,a,n):
        b=a+n-1
        ensure(0<n<=40_000_000 and 0<=a<=b<SIZE,'archive range invalid')
        self.used+=n;ensure(self.used<=63_000_000,'archive read cap')
        req=urllib.request.Request(URL+f'?start={a}&end={b}',headers={'Range':f'bytes={a}-{b}','Accept-Encoding':'identity'})
        with urllib.request.urlopen(req,timeout=45) as r:
            ensure(r.status==206 and r.headers.get('Content-Range')==f'bytes {a}-{b}/{SIZE}','official range not served')
            x=r.read(n+1)
        ensure(len(x)==n,'short range');return x
    def read(self,n=-1):
        n=SIZE-self.pos if n<0 else min(n,SIZE-self.pos)
        if not n:return b''
        x=self.span(self.pos,n);self.pos+=n;return x
def member(a,m):
    ensure(m.file_size<4_000_000 and m.compress_size<4_000_000,'member too large')
    off=m.header_offset
    local=a.span(off,min(30+len(m.filename.encode())+65535+m.compress_size,SIZE-off))
    magic,_,flag,codec,_,_,_,_,_,count,extra=struct.unpack_from('<4s5H3L2H',local)
    ensure(magic==b'PK\x03\x04' and not flag&1 and codec==m.compress_type,'bad local header')
    ensure(local[30:30+count].decode()==m.filename,'member label mismatch')
    start=30+count+extra;d=local[start:start+m.compress_size]
    if codec==zipfile.ZIP_DEFLATED:
        de=zlib.decompressobj(-15);d=de.decompress(d,m.file_size+1);ensure(de.eof,'bad member compression')
    else:ensure(codec==zipfile.ZIP_STORED,'unexpected compression')
    ensure(len(d)==m.file_size and zlib.crc32(d)==m.CRC,'bad member checksum')
    return d
def stage(registrations,root,*,pinned_members=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    reg={k:dict(v) for k,v in registrations.items()}
    extra=[r for r in reg.values() if r['route']=='official_auxiliary']
    if not extra:return reg
    archive=RangeArchive()
    if pinned_members is None:
        with zipfile.ZipFile(archive) as z: metas={i.filename:i for i in z.infolist()}
    else:
        needed={row[k] for row in extra for k in ('member','text_member')}
        ensure(set(pinned_members)==needed,'pinned range member set mismatch')
        keys={'header_offset','file_size','compress_size','compress_type','CRC'}
        metas={}
        for name, meta in pinned_members.items():
            ensure(set(meta)==keys and all(type(x) is int and x>=0 for x in meta.values()),
                   'invalid pinned archive member')
            metas[name]=SimpleNamespace(filename=name,**meta)
    results={}
    for r in extra:
        mid=r['member']
        if mid not in results:
            audio,txt=member(archive,metas[mid]),member(archive,metas[r['text_member']])
            ensure(sha(audio)==r['raw_sha256'] and sha(txt)==r['text_sha256'],'official file changed')
            ensure(txt.decode('utf-8-sig').strip()==r['transcript'],'official text changed')
            raw=root/Path(mid).name;raw.write_bytes(audio)
            wav=raw.with_suffix('.wav')
            subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(raw),'-map','0:a:0','-ac','1','-ar','24000','-c:a','pcm_s16le',str(wav)],check=True,timeout=40)
            import wave
            with wave.open(str(wav),'rb') as f: d=f.readframes(f.getnframes())
            ensure(sha(d)==r['pcm_sha256'],'official reference PCM differs from CPU preflight')
            results[mid]={'raw':str(raw),'wav':str(wav)}
        r.update(results[mid])
    return reg
