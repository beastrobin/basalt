import ctypes as c, struct, sys
d=c.CDLL(sys.argv[1]);d.blood_thread_enter.restype=c.c_int32
assert d.blood_thread_enter()==0
def run(f, words, expect_rc, expect_out=None, cap=8):
 fn=getattr(d,f);fn.argtypes=[c.c_void_p,c.c_size_t,c.c_void_p,c.c_size_t,c.c_void_p,c.c_size_t];fn.restype=c.c_uint64
 inp=struct.pack('<'+'Q'*len(words),*words);out=c.create_string_buffer(b'\xa5'*8,8);err=c.create_string_buffer(512)
 r=fn(inp,len(inp),out,cap,err,len(err)); assert r==expect_rc,(f,words,r)
 if expect_out is None: assert out.raw==b'\xa5'*8,(f,words,out.raw)
 else: assert struct.unpack('<Q',out.raw)[0]==expect_out,(f,words,out.raw)
 assert d.blood_last_trap_code()==0 and d.blood_cdylib_last_trap()==0
maxu=(1<<64)-1
f='mf57_glm5next_pack_host';g='mf59_glm5next_prompt_moe_host'
try:
 run(f,[2,2,1,maxu,2,16],0,2);run(f,[2,2,1,12,4,16],0,1);run(f,[2,0,1,maxu,2,16],0,0)
 for words in ([0,0,5],[0,16,maxu],[2,1,maxu-511,0,1,0],[3,1<<63,2,1],[3,1<<62,2,4]):
  run(g,words,1)
 run(g,[3,10,4,512],0,20480);run(g,[0,16,17],0,32)
 run(g,[6,5],1,cap=7);run(f,[2,2,1,0,1,16],1,cap=7)
 print('RAW_BLOOD_MF57_59 12/12')
finally:d.blood_thread_leave()
