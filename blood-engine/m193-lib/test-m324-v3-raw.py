import ctypes as C, struct, sys
from pathlib import Path
d=C.CDLL(str(Path(sys.argv[1]).resolve()));assert d.blood_thread_enter()==0
assert d.m324_merges_parse_plan_v3_abi()==3
f=d.m324_merges_parse_plan_v3;f.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t];f.restype=C.c_uint64
vocab=b"abab";entries=[(0,0,1,1),(1,1,1,1),(2,2,2,1)]
def run(text,es=entries,version=3,short_in=0,short_out=0):
 i=struct.pack("<4Q",len(es),len(text),len(vocab),version)+b"".join(struct.pack("<4Q",*e) for e in es)+vocab+text
 n=text.count(b"\n")+bool(text);rb=48+324*8+1024*32;size=rb+n*24+4096
 inp=C.create_string_buffer(i);out=C.create_string_buffer(size);err=C.create_string_buffer(128)
 rc=f(inp,len(i)-short_in,out,size-short_out,err,len(err))
 return rc,struct.unpack_from("<6Q",out.raw),struct.unpack_from("<3Q",out.raw,rb)
for s in [b"a b\n",b"a b",b"a b\r\n"]:
 rc,h,r=run(s);assert rc==0 and h[2]==1 and h[3]==2**64-1 and h[4:]==(32403,3) and r==(0,1,2),(s,rc,h,r)
for s in [b"a b\nnot_a_pair\n",b"a b\na z\n",b"not_a_pair\n",b"a"*2000+b" b\n",b"\xc3 z\n",b"a b\n\n"]:
 rc,h,r=run(s);assert rc!=0,(s,rc,h)
for kw in [dict(version=2),dict(short_in=1),dict(short_out=1),dict(es=[(0,2**64-1,3,1),(1,1,1,1),(2,2,2,1)]),dict(es=[(0,0,1,2),(1,1,1,1),(2,2,2,1)]),dict(es=[(0,0,1,1),(0,1,1,1),(2,2,2,1)])]:
 assert run(b"a b\n",**kw)[0]!=0,kw
print("M324 v3 actual raw ABI 15/15")
d.blood_thread_leave()
