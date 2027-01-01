import ctypes as c,struct,sys,json,pathlib
p=pathlib.Path(sys.argv[1]);d=c.CDLL(str(p));d.blood_thread_enter.restype=c.c_int32;assert d.blood_thread_enter()==0
M=(1<<64)-1;cases=[]
def run(which,words,rc,val=None,cap=8,tail=b''):
 f=getattr(d,f'mf{which}_ernie55_'+('session_host' if which==60 else 'dspark_host'));f.argtypes=[c.c_void_p,c.c_size_t,c.c_void_p,c.c_size_t,c.c_void_p,c.c_size_t];f.restype=c.c_uint64
 inp=struct.pack('<'+'Q'*len(words),*words)+tail;out=c.create_string_buffer(b'\xa5'*16,16);err=c.create_string_buffer(512)
 got=f(inp,len(inp),out,cap,err,len(err));expected=(struct.pack('<Q',val)+b'\xa5'*8) if rc==0 else b'\xa5'*16
 ok=got==rc and out.raw==expected and d.blood_last_trap_code()==0 and d.blood_cdylib_last_trap()==0
 cases.append({'mode':which,'input':words,'rc':int(got),'expected_rc':rc,'ok':ok});assert ok,(which,words,got,out.raw.hex(),rc,val)
try:
 assert d.mf60_ernie55_session_host_abi()==1 and d.mf61_ernie55_dspark_host_abi()==2
 for w,v in [([0,2],2),([1,2],1),([2,4,8],4),([3,0,4,1,8],3),([4,150,100],200),([5,1,0,10,5,3],3),([6,10,2,512],40960)]:run(60,w,0,v)
 for w in [[4,M,100],[4,M,M//2+1],[6,M//2+1,3,1],[6,3,M//2+1,1],[6,1,1,M//2+1],[2,M,8],[3,0,4,M,8],[5,1,0,M,1,4]]:run(60,w,1)
 run(60,[6,1<<40,2,1],0,1<<43)
 run(60,[0,2,77],1);run(60,[0,2],1,cap=7);run(60,[0,2],1,cap=16);run(60,[0,2],1,tail=b'x')
 for w,v in [([0,1000,2,4,256,268435456],268438504),([1,3,512],1536),([2,100,1000],1200),([3,1,2],1),([4,40,3,40,41,42],0),([4,41,3,40,41,42],1),([4,42,3,40,41,42],2),([4,0,3,40,41,42],M),([4,7,3,9,7,7],1),([4,7,0],M),([5,0,10,20],0),([5,15,10,20],15),([6,100,0,50],50)]:run(61,w,0,v)
 for w in [[0,0,M//2+1,3,1,0],[0,0,3,M//2+1,1,0],[0,10,1,1,M,0],[0,M,1,1,1,1],[1,1<<31,1],[1,3,M//2+1],[2,M//2+1,0],[2,M//2,3],[3,M,2],[4,40,3],[4,40,3,40,41,42,43],[4,40,3,40,M,42],[4,M,3,40,41,42],[5,M,10,20],[5,3,20,10],[6,3,10,5],[6,100,1,0]]:run(61,w,1)
 run(61,[0,0,1<<40,2,2,0],0,1<<42);run(61,[2,1<<40,1],0,(1<<41)+1)
 run(61,[4,40,3,40,41,42],1,cap=7);run(61,[4,40,3,40,41,42],1,cap=16)
finally:d.blood_thread_leave()
(p.parent/'raw-report.json').write_text(json.dumps(cases,indent=2)); print('RAW_MF60_61',len(cases),'/',len(cases))
