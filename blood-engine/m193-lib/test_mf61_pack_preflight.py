"""Generate real BASALTMF v2 metadata-only files; run actual native open_pack."""
from pathlib import Path
import argparse, copy, json, struct, subprocess

p=argparse.ArgumentParser()
p.add_argument("--exe",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
p.add_argument("--stock",type=Path)
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
kv={
"block_count":3,"first_k_dense_replace":3,"embedding_length":16,"feed_forward_length":32,
"context_length":128,"attention.layer_norm_rms_epsilon":1e-5,"attention.sliding_window":128,
"attention.compress_ratios":[0,0,0],"attention.head_count":8,"attention.head_count_kv":1,
"attention.key_length":512,"attention.value_length":512,"attention.q_lora_rank":16,
"attention.kv_lora_rank":512,"attention.output_group_count":1,"attention.output_lora_rank":16,
"rope.dimension_count":64,"rope.freq_base":10000,"attention.compress_rope_freq_base":10000,
"rope.scaling.factor":1,"rope.scaling.original_context_length":128,"rope.scaling.beta_fast":1,
"rope.scaling.beta_slow":1,"mla.head_count":1,"mla.q_lora_rank":16,"mla.kv_lora_rank":512,
"mla.qk_nope_head_dim":192,"mla.qk_rope_head_dim":64,"mla.v_head_dim":256,
"attention.indexer.head_count":1,"attention.indexer.key_length":128,"attention.indexer.top_k":1,
"expert_count":512,"expert_used_count":1,"expert_shared_count":0,"expert_feed_forward_length":16,
"expert_latent_length":16,"expert_weights_norm":True,"expert_gate_softcap":0,"expert_up_softcap":0,
"hyper_connection.count":4,"hyper_connection.sinkhorn_iterations":1,"hyper_connection.epsilon":1e-5,
"has_flashindexer":False,"vocab_size":8}
base={"arch":"ernie55","gguf_kv":{"ernie55."+k:v for k,v in kv.items()},"tensors":{},
"dspark":{"layers":1,"block_size":7,"noise_token_id":1,"markov_rank":2,"window":128,
"rope_theta":8000000,"target_layers":[2,0,1],
"tensors":{"markov_w1.weight":{"type_id":30,"shape":[2,8],"offset":0,"bytes":32}},
"experts":{"offset":64,"bytes":512,"n_expert":512,"blob_bytes":1,"stage_stride":512,"gu_type":39,"d_type":39}}}
align=2*1024*1024
def write_pack(path,meta):
    sections=[("meta",json.dumps(meta,separators=(",",":")).encode()),("gguf",b"0"),
              ("experts",b"0"),("experts.layout",b"# experts v6\n")]
    if "dspark" in meta:sections.append(("dspark",bytes(576)))
    offsets=[align*(i+1) for i in range(len(sections))]
    size=offsets[-1]+len(sections[-1][1])
    head=b"BASALTMF"+struct.pack("<IIQ",2,len(sections),size)+bytes(40)
    for (name,data),off in zip(sections,offsets):
        head+=name.encode().ljust(64,b"\0")+struct.pack("<QQ",off,len(data))+bytes(48)
    with path.open("wb") as f:
        f.write(head)
        for (_,data),off in zip(sections,offsets):f.seek(off);f.write(data)
    assert path.stat().st_size==size
def execute(exe,arg):
    r=subprocess.run([str(exe.resolve()),str(arg)],capture_output=True,text=True,encoding="utf8",errors="replace",timeout=15)
    return r.returncode,r.stdout.strip()
checks=[]
def ck(name,ok,result):
    checks.append({"name":name,"ok":bool(ok),"result":result})
    print(("PASS " if ok else "FAIL ")+name+" "+str(result))
    assert ok,name
def fixture(name,mutate,expected,stock_accept=None):
    m=copy.deepcopy(base);mutate(m)
    f=a.out/"metadata-only.basalt"
    write_pack(f,m)
    rc,s=execute(a.exe,f)
    ck(name,rc==(0 if expected.startswith("OK") else 1) and expected in s,(rc,s))
    if a.stock and stock_accept is not None:
        rc0,s0=execute(a.stock,f)
        ck(name+"_baseline",rc0==0 and (s0==s if expected.startswith("OK") else s0.startswith("OK")),(rc0,s0))
d=lambda m:m["dspark"]
t=lambda m:d(m)["tensors"]["markov_w1.weight"]
fixture("legal_order",lambda m:None,"OK present=1 markov_bytes=32 layers=2,0,1, slots=1,2,0,",True)
fixture("legal_subset",lambda m:d(m).update(target_layers=[1]),"OK present=1 markov_bytes=32 layers=1, slots=-1,0,-1,",True)
fixture("no_dspark",lambda m:m.pop("dspark"),"OK present=0",True)
fixture("duplicate",lambda m:d(m).update(target_layers=[2,0,2]),"duplicate target_layer",True)
fixture("negative_layer",lambda m:d(m).update(target_layers=[-1]),"target_layer out of range")
fixture("large_layer",lambda m:d(m).update(target_layers=[3]),"target_layer out of range")
fixture("empty_layers",lambda m:d(m).update(target_layers=[]),"malformed meta.dspark")
fixture("short_even",lambda m:t(m).update(bytes=2),"shape/type/extent",True)
fixture("oversize_even",lambda m:t(m).update(bytes=34),"shape/type/extent",True)
fixture("odd",lambda m:t(m).update(bytes=31),"shape/type/extent",True)
fixture("missing_markov",lambda m:d(m)["tensors"].clear(),"missing dspark markov_w1.weight",True)
fixture("wrong_type",lambda m:t(m).update(type_id=1),"shape/type/extent")
fixture("wrong_shape",lambda m:t(m).update(shape=[8,2]),"shape/type/extent")
fixture("wrong_rank",lambda m:t(m).update(shape=[2,8,1]),"shape/type/extent")
fixture("zero_bytes",lambda m:t(m).update(bytes=0),"malformed dspark tensor")
fixture("truncated_range",lambda m:t(m).update(offset=575),"malformed dspark tensor")
fixture("huge_rank_vocab",lambda m:(d(m).update(markov_rank=2147483647),m["gguf_kv"].update({"ernie55.vocab_size":2147483647}),t(m).update(shape=[2147483647,2147483647])),"shape/type/extent")
rc,s=execute(a.exe,"--extent");ck("checked_extent",rc==0 and s=="extent OK",(rc,s))
(a.out/"report.json").write_text(json.dumps(checks,indent=2),encoding="utf8")
print("PASS",len(checks),"actual native pack and extent checks")
