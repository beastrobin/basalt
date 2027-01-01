import ctypes as C,struct,sys
from pathlib import Path
d=C.CDLL(str(Path(sys.argv[1]).resolve()));assert d.blood_thread_enter()==0
assert d.m321_loader_staging_plan_v2_abi()==2
fn=d.m321_loader_staging_plan_v2;fn.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t];fn.restype=C.c_uint64
cases=[("pin shrink",(1,4096,0,1,0,0,65536,32768,8),(0,1,0,2,4096,0,1,12288,32103)),
("raw grow",(1,131072,0,0,0,0,65536,32768,8),(0,0,0,2,131072,0,1,139264,32103)),
("conversion",(1,4096,65536,0,0,0,65536,32768,8),(0,0,0,1,65536,65536,8,73728,32103)),
("early fit",(1,4096,0,0,0,0,65536,32768,8),(0,0,1,0,65536,32768,8,73728,32103))]
for name,vals,expected in cases:
 inp=C.create_string_buffer(struct.pack("<9Q",*vals));out=C.create_string_buffer(72);err=C.create_string_buffer(512);rc=fn(inp,72,out,72,err,512);assert rc==0 and struct.unpack("<9Q",out.raw)==expected,(name,rc,struct.unpack("<9Q",out.raw))
for vals,ni,no in [((0,1,0,0,0,0,0,0,0),72,72),((1,1,0,2,0,0,0,0,0),72,72),((1,2**64-1,0,0,0,0,0,0,0),72,72),((1,1,0,0,0,0,0,0,0),71,72),((1,1,0,0,0,0,0,0,0),72,71)]:
 inp=C.create_string_buffer(struct.pack("<9Q",*vals));out=C.create_string_buffer(72);err=C.create_string_buffer(512);assert fn(inp,ni,out,no,err,512)!=0
print("M321_v2 actual raw ABI 9/9");d.blood_thread_leave()
