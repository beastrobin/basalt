import ctypes as C,struct,sys
from pathlib import Path
d=C.CDLL(str(Path(sys.argv[1]).resolve()))
assert d.blood_thread_enter()==0 and d.m325_staged_batch_step_v2_abi()==2
f=d.m325_staged_batch_step_v2
f.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t];f.restype=C.c_uint64
DEP=96;N=296;O=200
def state(ev=0,avail=96,next=0,flight=0,comp=0,n=120):
    a=[2,ev,n,96,avail,next,flight,comp]+[0]*(N-8)
    for j in range(avail):a[8+j]=j
    for j in range(avail,96):a[8+96+j]=j-avail;a[8+192+j]=1
    return a
def run(a,ni=2368,no=1600,ok=True):
    inp=C.create_string_buffer(struct.pack("<296Q",*a))
    out=C.create_string_buffer(b"\xff"*1600+ b"guard")
    err=C.create_string_buffer(512)
    rc=f(inp,ni,out,no,err,512)
    assert out.raw[1600:1605]==b"guard"
    arr=struct.unpack("<200Q",out.raw[:1600])
    assert (rc==0)==ok,(rc,a[:8],arr[:8])
    if ok:assert arr[7]==32503
    elif ni==2368 and no==1600:assert arr[7]==0
    return arr
x=run(state());assert x[:8]==(0,2,0,96,96,96,0,32503) and x[8:12]==(0,95,1,94)
x=run(state(1,95,1,1,95));assert x[:8]==(0,2,96,1,0,1,0,32503) and x[8:10]==(0,95)
x=run(state(2,94,2,2));assert x[:8]==(0,2,96,120,0,2,2,32503) and x[8:12]==(0,94,1,95)
for ni,no in [(0,0),(2367,1600),(2369,1600),(2368,1599),(2368,1601)]:run(state(),ni,no,False)
for idx,val in [(0,1),(1,3),(2,2**64-1),(3,97),(4,97),(5,121),(6,97),(7,1),(8,96),(9,0),(8+96,1),(8+192,2)]:
    a=state();a[idx]=val;run(a,ok=False)
a=state(1,95,1,1,0);run(a,ok=False)
a=state(1,96,0,0,95);run(a,ok=False)
a=state(2,94,2,2);a[8+96+95]=0;run(a,ok=False)
d.blood_thread_leave()
print("PASS raw fixed ABI, legal refill/completion/waitfail and 20 malformed extents/state")
