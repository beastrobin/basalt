import ctypes as c,struct,sys
d=c.CDLL(sys.argv[1])
d.glm_forward_state_v1_abi.restype=c.c_uint32
assert d.glm_forward_state_v1_abi()==1
d.blood_thread_enter.restype=c.c_int32
assert d.blood_thread_enter()==0
f=d.glm_forward_state_v1;f.argtypes=[c.c_void_p,c.c_size_t,c.c_void_p,c.c_size_t,c.c_void_p,c.c_size_t];f.restype=c.c_uint64
nil=(1<<64)-1;imax=(1<<31)-1;lmax=(1<<63)-1
def run(phase,*values,short=0,outlen=80,version=1):
    x=(version,phase,*values,*([0]*(10-len(values))))
    b=struct.pack("<12Q",*x); out=(c.c_ubyte*outlen)(*([0xA5]*outlen));err=c.create_string_buffer(512)
    rc=f(b,len(b)-short,out,outlen,err,len(err))
    if rc:assert bytes(out)==b"\xA5"*outlen
    return rc,struct.unpack("<10Q",bytes(out)) if outlen==80 and not rc else None
def good(phase,values,output):
    rc,y=run(phase,*values);assert rc==0 and y==(1,73201,*output,*([0]*(8-len(output)))),(rc,y)
good(0,(4,8,4,1),(1,4,nil))
good(0,(3,8,4,1),(2,8,4))
good(1,(4,2,8,4,1,8,256),(1,6,5))
good(1,(0,9,nil,nil,1,8,256),(0,9,nil))
good(2,(5,1,1,2,5,2,4,8,4),(4,2,0,0,32,16))
good(2,(6,1,1,2,5,2,4,8,4),(4,4,8,4,32,16))
good(2,(7,1,1,2,5,2,4,8,4),(2,))
good(3,(6,1,1,1,4,4),(5,6,nil,1,5,4,0))
good(3,(0,1,1,1,0,4),(5,0,nil,0,nil,0,0))
good(3,(1,1,1,1,0,4),(2,))
bad=[(0,(nil,8,4,1)),(0,(3,8,4,2)),(0,(3,8,4,1,1)),(1,(imax,2,8,4,1,8,lmax)),
     (1,(9,2,8,4,1,8,10)),(1,(0,0,8,4,1,8,10)),(1,(0,1,8,4,1,0,10)),(2,(6,1,1,3,5,2,4,8,4)),
     (2,(6,1,1,2,5,2,5,8,4)),(2,(6,1,1,2,5,2,4,0,4)),(2,(6,1,1,2,5,2,4,8,0)),(3,(nil,1,1,1,4,4)),(4,())]
for u,v in bad:assert run(u,*v)[0]!=0
assert run(0,3,8,4,1,short=1)[0]!=0
assert run(0,3,8,4,1,outlen=79)[0]!=0
assert run(0,3,8,4,1,version=2)[0]!=0
d.blood_thread_leave()
print("Actual raw ABI state plans 10/10 + malformed/short/version 16/16, no output on refusal")
