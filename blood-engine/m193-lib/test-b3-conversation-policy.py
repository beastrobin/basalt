import ctypes as C, struct, sys
from pathlib import Path
d=C.CDLL(str(Path(sys.argv[1]).resolve()));assert d.blood_thread_enter()==0
assert d.b3_conversation_policy_v2_abi()==2
fn=d.b3_conversation_policy_v2;fn.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t];fn.restype=C.c_uint64
M=2**64-1
def run(mode,args,items=(),want=(),ni=1120,no=40):
 vals=[0]*140;vals[:2]=[2,mode];vals[2:2+len(args)]=args
 vals[12:12+len(items)]=items;vals[76:76+len(want)]=want
 i=C.create_string_buffer(struct.pack("<140Q",*vals));o=C.create_string_buffer(40);e=C.create_string_buffer(32)
 return fn(i,ni,o,no,e,32),struct.unpack("<5Q",o.raw)
cases=[(0,[1,100,10,20,1,2,30,40],(),(),(1,0)),
(0,[1,100,10,20,2,2,30,40],(),(),(0,0)),
(0,[1,100,M,0,0,2,0,0],(),(),(0,0)),
(1,[1,100,10,20,30,5],(),(),(1,35)),
(1,[0,100,10,20,30,5],(),(),(0,35)),
(1,[1,M,M-1,1,100,0],(),(),(0,M)),
(1,[1,100,10,20,30,40],(),(),(1,10)),
(2,[101,100,2,2],(),(),(1,0)),(2,[100,100,2,2],(),(),(2,0)),(2,[100,100,1,2],(),(),(0,0)),
(3,[0,1,100,40,60],(),(),(1,0)),(3,[1,0,100,40,60],(),(),(2,0)),
(3,[1,1,100,40,60],(),(),(0,0)),(3,[1,1,M,M,1],(),(),(3,0)),
(4,[1,1,0,2,2],[0,1],[1,1],(1,0)),(4,[1,1,0,2,2],[0,1],[1,0],(0,0)),
(4,[1,1,0,2,1],[0,0],[1],(0,0)),(5,[1,3],[4,4,2],[0,1,1],(0,0)),
(5,[1,3],[4,4,2],[1,0,0],(1,0)),(5,[1,1],[0],[1],(0,0))]
for mode,args,it,wa,expected in cases:
 rc,out=run(mode,args,it,wa);assert rc==0 and out==(0,2,*expected,36503),(mode,args,out,rc)
for mode,args,it,wa,ni,no in [(9,[],(),(),1120,40),(1,[2,0,0,0,0,0],(),(),1120,40),(4,[1,1,1,65,0],(),(),1120,40),(4,[1,1,1,1,0],[2],(),1120,40),(5,[1,1],[1],[0],1119,40),(5,[1,1],[1],[0],1120,39)]:
 assert run(mode,args,it,wa,ni,no)[0]!=0
print("B3 conversation policy raw 26/26")
d.blood_thread_leave()
