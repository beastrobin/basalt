"""Extract exact original and current real owner methods for the CPU-only stub transport."""
from pathlib import Path
import subprocess,sys
r,out=Path(sys.argv[1]),Path(sys.argv[2])
file="src/core/expert_tier_direct.cpp"
stock=subprocess.check_output(["git","-C",str(r),"show","5b005d7cda4848e631c0a2973950eb33305c3625:"+file]).decode("utf8")
new=(r/file).read_text(encoding="utf8")
def method(s,key):
    i=s.index(key);j=s.index("{",i)+1;depth=1
    while depth:
        depth+=(s[j]=="{")-(s[j]=="}");j+=1
    return s[i:j]
def emit(s,cls):
    d=method(s,"void ExpertTier::direct_dispatch(")
    f=method(s,"int ExpertTier::fetch_direct_ssd(")
    if cls=="Stock":
        # Original's dormant branch intentionally not compiled: exact macro-OFF body.
        a=f.index("#if defined(BLOOD_M315_DIRECT_LOAD)");b=f.index("#endif",a)+len("#endif")
        f=f[:a]+f[b:]
    return (d+"\n"+f).replace("ExpertTier::",cls+"::")
finish=method(stock,"void ExpertTier::finish_dispatch(").replace("ExpertTier::","Common::")
out.write_text(finish+"\n"+emit(stock,"Stock")+"\n"+emit(new,"Candidate")+"\n",encoding="utf8",newline="\n")
