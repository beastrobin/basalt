#!/usr/bin/env python3
"""Fresh CPU media closure acceptance: tiny numeric buffers and synthetic
PNG/metadata-only GGUF. No real weights or model, GPU, network or service.
"""
import argparse,ctypes as C,hashlib,json,math,os,pathlib,struct,subprocess,zlib
p=argparse.ArgumentParser();p.add_argument('--build',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True);rt=a.build/'runtime'
manifest=json.loads((a.build/'media-closure.json').read_text(encoding='utf-8-sig'));assert manifest['status']=='built' and len(manifest['modules'])==17
for name,rec in manifest['artifacts'].items():assert (rt/name).stat().st_size==rec['bytes'] and hashlib.sha256((rt/name).read_bytes()).hexdigest().upper()==rec['sha256']
dll_dir=os.add_dll_directory(str(rt.resolve()))
for k in list(os.environ):
 if k.startswith(('BLOOD_','CUDA_','NVIDIA_')):os.environ.pop(k,None)
os.environ['CUDA_VISIBLE_DEVICES']='-1'
mods={}; checks=[]
def ck(name,ok,detail=None):
 checks.append({'name':name,'ok':bool(ok),'detail':detail});print(('OK ' if ok else 'FAIL ')+name,flush=True)
def api(dll,name,args,ret=C.c_int):
 if dll not in mods:mods[dll]=C.CDLL(str((rt/dll).resolve()),winmode=0x100|0x1000)
 fn=getattr(mods[dll],name);fn.argtypes=args;fn.restype=ret;return fn
f=C.c_float;i=C.c_int;u=C.c_uint64;s=C.c_int64;fp=C.POINTER(f)
def arr(values):return (f*len(values))(*values)
def near(x,y,tol=2e-5):return len(x)==len(y) and all(math.isfinite(a) and abs(a-b)<=tol for a,b in zip(x,y))
# Twelve actual host-op exports, legal tiny exact/close values.
x=arr([1,2,3,4]);w=arr([1,2,1,2]);b=arr([.1,.2,.3,.4]);out=arr([0]*4);eps=1e-5
rc=api('m202_ln.dll','m202_ln',[fp,fp,fp,fp,i,i,f])(x,w,b,out,1,4,eps);mean=2.5;scale=1/math.sqrt(1.25+eps);ck('LN actual CPU numeric',rc==0 and near(out,[(v-mean)*scale*ww+bb for v,ww,bb in zip(x,w,b)]))
x=arr([-2,-.5,.5,2]);b=arr([.2,-.1,.3,.4]);out=arr([0]*4);rc=api('m202_gelu.dll','m202_gelu',[fp,fp,fp,i,i])(x,b,out,1,4);vals=[v+z for v,z in zip(x,b)];ck('GELU actual CPU numeric',rc==0 and near(out,[.5*t*(1+math.tanh(math.sqrt(2/math.pi)*t*(1+.044715*t*t))) for t in vals]))
x=arr([1,2,3,-1,0,1]);before=list(x);rc=api('m217_sm.dll','m217_softmax',[fp,i,i,f])(x,2,3,.5);expected=[]
for j in range(0,6,3):
 e=[math.exp(.5*v) for v in before[j:j+3]];expected.extend(v/sum(e) for v in e)
ck('softmax actual CPU numeric',rc==0 and near(x,expected))
co=arr([0]*144);si=arr([0]*144);rc=api('m212_table.dll','m212_table',[i,i,f,fp,fp])(4,2,.5,co,si);ang=[(t//2 if k<18 else t%2)*(.5**(k%18)) for t in range(4) for k in range(36)];ck('RoPE table actual CPU numeric',rc==0 and near(co,[math.cos(q) for q in ang]) and near(si,[math.sin(q) for q in ang]))
vals=[(j%31-15)*.04 for j in range(4*3*72)];x=arr(vals);out=arr([0]*len(vals));rc=api('m212_rotation.dll','m212_rot',[fp,fp,fp,fp,i,i,i,i])(x,co,si,out,4,72,1,72);want=list(x)
for t in range(4):
 for q in range(2):
  off=t*216+q*72
  for j in range(36):
   c,ss=co[t*36+j],si[t*36+j];va,vb=x[off+j],x[off+j+36]
   want[off+j]=va*c-vb*ss;want[off+j+36]=va*ss+vb*c
ck('RoPE rotation actual CPU numeric',rc==0 and near(out,want))
x=arr([1]*12);pos=arr([j*.1 for j in range(12)]);b=arr([.1,.2,.3]);rc=api('m212_pos.dll','m212_pos',[fp,fp,fp,i,i,i,i,i])(x,pos,b,4,3,2,2,2);ck('position grid actual CPU numeric',rc==0 and near(x,[1+p+b[j%3] for j,p in enumerate(pos)]))
x=arr([1,2,3,4,5,6]);before=list(x);tmp=arr([2,3,4,5,6,7]);b=arr([-.2,.3,1]);rc=api('m223_residual.dll','m223_residual',[fp,fp,fp,i,i])(x,tmp,b,2,3);ck('residual actual CPU numeric',rc==0 and near(x,[v+t+b[j%3] for j,(v,t) in enumerate(zip(before,tmp))]))
x=arr([1,2,3,4]);before=list(x);b=arr([-.1,.9]);rc=api('m223_merge.dll','m223_merge',[fp,fp,i,i])(x,b,2,2);ck('merge actual CPU numeric',rc==0 and near(x,[v+b[j%2] for j,v in enumerate(before)]))
x=arr(range(24));kh=arr([0]*8);vt=arr([0]*8);rc=api('m227_layout.dll','m227_layout',[fp,fp,fp,i,i,i,i])(x,kh,vt,2,4,2,2);wantk=[x[t*12+4+h*2+j] for h in range(2) for t in range(2) for j in range(2)];wantv=[x[t*12+8+h*2+j] for h in range(2) for j in range(2) for t in range(2)];ck('tensor layout actual CPU numeric',rc==0 and near(kh,wantk) and near(vt,wantv))
oc=arr([1,2,3,4]);att=arr([-1]*12);rc=api('m229_hs.dll','m229_head_scatter',[fp,fp,i,i,i,i,i])(oc,att,1,1,2,2,4);want=[-1]*12;want[6:8]=[1,2];want[10:12]=[3,4];ck('head scatter actual CPU exact',rc==0 and list(att)==want)
qkv=arr(range(36));qc=arr([0]*4);rc=api('m235_qg.dll','m235_q_gather',[fp,fp,i,i,i,i,i])(qkv,qc,1,1,2,2,4);ck('Q gather actual CPU exact',rc==0 and list(qc)==[14,15,26,27])
qkv=arr(range(24));before=list(qkv);bias=arr([j*.1 for j in range(12)]);rc=api('m239_qb.dll','m239_qkv_bias',[fp,fp,i,i])(qkv,bias,2,4);ck('QKV bias actual CPU numeric',rc==0 and near(qkv,[v+bias[j%12] for j,v in enumerate(before)]))
# Host marshal and shapes from actual fresh DLL only, not modeled vision.
emb=arr([1.,2.,3.,4.]);obuf=C.create_string_buffer(36)
setgeni=api('m263_host.dll','m263_set_geni',[u]*8,None);marshal=api('m263_host.dll','m263_geni_marshal',[],s)
setgeni(C.addressof(emb),4,2,2,1,2,C.addressof(obuf),36);rc=marshal();ck('host GENI header and floats exact',rc==36 and obuf.raw==struct.pack('<5I4f',0x31455653,2,2,1,2,1,2,3,4))
sentinel=C.create_string_buffer(b'x'*36,36);setgeni(C.addressof(emb),4,2,2,1,2,C.addressof(sentinel),35);ck('host short cap refuses unchanged',marshal()==-1 and sentinel.raw==b'x'*36)
ctx=C.create_string_buffer(48);api('m263_host.dll','m263_set_ctx',[u]*6,None)(68,4,1,32,16,C.addressof(ctx));rc=api('m263_host.dll','m263_ctx_dims',[],s)();m,P,qb,nqb,kq,ts,S=struct.unpack('<4Q2fQ',ctx.raw);ck('host derived context dimensions',rc==0 and (m,P,qb,nqb,S)==(17,16,64,2,32) and near([kq,ts],[.5,10000**(-2/36)]))
# Metadata-only synthetic GGUF, with one 4-byte dummy scalar to exercise
# directory/extent parser. It is NOT a runnable mmproj or any model weight.
def st(x):b=x.encode();return struct.pack('<Q',len(b))+b
def kvstr(k,v):return st(k)+struct.pack('<I',8)+st(v)
def kvint(k,v):return st(k)+struct.pack('<II',4,v)
def kvec(k,v):return st(k)+struct.pack('<IIQ',9,6,len(v))+struct.pack('<'+'f'*len(v),*v)
kv=[kvstr('general.architecture','clip'),kvstr('clip.projector_type','qwen3vl'),kvint('clip.vision.image_size',32),kvint('clip.vision.patch_size',16),kvint('clip.vision.embedding_length',72),kvint('clip.vision.feed_forward_length',144),kvint('clip.vision.block_count',1),kvint('clip.vision.attention.head_count',1),kvint('clip.vision.spatial_merge_size',2),kvint('clip.vision.projection_dim',4),kvec('clip.vision.image_mean',[.1,.2,.3]),kvec('clip.vision.image_std',[.4,.5,.6])]
gg=b'GGUF'+struct.pack('<IQQ',3,1,len(kv))+b''.join(kv)+st('fixture.scalar')+struct.pack('<IQIQ',1,1,0,0);dataoff=(len(gg)+31)//32*32;gg=gg.ljust(dataoff,b'\0')+struct.pack('<f',7.)
setin=api('m287_mmproj.dll','m287_set_input',[u,u],None);parse=api('m287_mmproj.dll','m287_mmproj_parse',[],s);gethp=api('m287_mmproj.dll','m287_get_hp',[u],u);gett=api('m287_mmproj.dll','m287_get_tensor',[u,u],u);gn=api('m287_mmproj.dll','m287_get_n_tensors',[],u)
buf=C.create_string_buffer(gg);setin(C.addressof(buf),len(gg));rc=parse();ck('mmproj metadata and tiny dummy scalar directory parse',rc==0 and [gethp(k) for k in (0,1,2,3,4,5,6,8,22)]==[32,16,72,144,1,1,2,4,dataoff] and gn()==1 and gett(0,6)==1 and gett(0,7)==4 and gett(0,8)==C.addressof(buf)+dataoff,{'bytes':len(gg),'rc':rc})
bad=C.create_string_buffer(b'BAD!');setin(C.addressof(bad),4);ck('mmproj malformed magic refuses',parse()==1)
setin(C.addressof(buf),len(gg)-1);ck('mmproj truncated dummy tensor refuses',parse()==14)
# Load actual fresh pipeline and both telemetry exports. No mmproj model.
dll='m161_pipeline.dll'
stats=api(dll,'m263_vision_stats',[s]+[C.POINTER(i)]*14);legacy=api(dll,'m195_vision_stats',[s,C.POINTER(i),C.POINTER(i)])
v=[i(-9) for _ in range(14)];c=i(-8);e=i(-8);r1=stats(0,*[C.byref(x) for x in v]);r2=legacy(0,C.byref(c),C.byref(e));ck('legacy telemetry forwards actual complete pipeline counts',r1==r2==0 and c.value==v[0].value and e.value==v[-1].value and c.value==0 and e.value==0)
# Existing repository routing consumers on new tiny synthetic PNGs.
def png(w,h,color):
 def chunk(tag,b):return struct.pack('>I',len(b))+tag+b+struct.pack('>I',zlib.crc32(tag+b)&0xffffffff)
 return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>2I5B',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress((b'\0'+bytes(color)*w)*h))+chunk(b'IEND',b'')
imgs=a.out/'images';imgs.mkdir(exist_ok=True)
for w,h,c in [(64,48,(255,0,0)),(96,64,(0,255,0)),(32,32,(0,0,255)),(128,96,(128,64,32))]:
 (imgs/f'fix{w}x{h}.png').write_bytes(png(w,h,c))
for exe,args,needle in [('m294_routing_concurrency_test.exe',[str(imgs)],'PASS'),('m299_video_routing_test.exe',[],'PASS'),('m328_lifecycle_test.exe',[str(imgs)],'PASS')]:
 r=subprocess.run([str(rt/exe),*args],cwd=rt,capture_output=True,text=True,timeout=60,creationflags=subprocess.CREATE_NO_WINDOW);(a.out/(exe+'.txt')).write_text(r.stdout+r.stderr,encoding='utf8');ck(exe+' actual fresh consumer',r.returncode==0 and needle in r.stdout,{'rc':r.returncode})
report={'checks':checks,'passed':sum(x['ok'] for x in checks),'total':len(checks),'manifest_sha256':hashlib.sha256((a.build/'media-closure.json').read_bytes()).hexdigest(),'scope':'synthetic numeric/image/metadata tests; no full encoder/real model/GPU'}
(a.out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8');print('TOTAL',report['passed'],report['total']);raise SystemExit(0 if report['passed']==report['total'] else 1)
