"""Extract actual preflight/extent writes and bounce + bias/mask methods for CPU-only owner fixture."""
from pathlib import Path
import sys
root,out=Path(sys.argv[1]),Path(sys.argv[2])
s=(root/"src/models/ernie55/session.cpp").read_text(encoding="utf8")
def cut(a,b,start=0):
    i=s.index(a,start);return s[i:s.index(b,i)]
def method(a):
    i=s.index(a);j=s.index("{",i)+1;depth=1
    while depth:
        depth+=(s[j]=="{")-(s[j]=="}");j+=1
    return s[i:j]
global_preflight=cut("bool ErnieSession::init(std::string& err)","    // MF59")+"    return true;\n}\n"
prefix=cut("bool ErnieSession::init_card(","    if (!ck(cudaStreamCreate")
base=s.index("    // Allocate KV & compressor state caches")
hca=cut("            auto& s = hca_","            if (!ck(cudaMalloc",base)
dsa=cut("            auto& s = dsa_","            s.kv_ea =",base)
dec=cut("    const int dec_entries = int(decode_plan.first);","    const size_t exp_scratch",base)
head="size_t(head_plan.first)"
assert f'dalloc(d_logits_, {head}, "d_logits", err)' in s
probe=prefix+"""    for(int l=0;l<g_.n_layers;++l){
        if(m_.card_of(l)!=card)continue;
        if(!g_.is_dsa(l)){
"""+hca+"""        }else{
"""+dsa+"""        }
    }
"""+dec+"""
    actual_decode=dec_entries;
    if(card==m_.head_card()){core::mf65::consume(head_plan);actual_logits="""+head+""";}
    return true;
}
"""
start=s.index("bool ErnieSession::hand_off(")
bounce=cut("    if (!cut_host_)","    after_join();",start)
# first after_join occurrence after cut_host is the actual bounce terminal.
bounce='bool ErnieSession::bounce(size_t bytes,const float* from,float* to,std::string& err){\n'+bounce+'    after_join();\n    return true;\n}\n'
out.write_text(global_preflight+"\n"+probe+"\n"+bounce+"\n"+method("bool ErnieSession::device_bias(")+"\n"+method("bool ErnieSession::device_mask(")+"\n",encoding="utf8",newline="\n")
