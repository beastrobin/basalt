"""Extract exact actual host method bodies; no device method or public test seam."""
from pathlib import Path
import sys
root,out=Path(sys.argv[1]),Path(sys.argv[2])
s=(root/"src/core/expert_cache.cpp").read_text(encoding="utf8")
names=["void ExpertCache::layer_slot_range(", "bool ExpertCache::restore(",
       "int32_t ExpertCache::slot_of(", "int32_t ExpertCache::admit(", "void ExpertCache::retire_to("]
blocks=[]
for name in names:
    start=s.index(name); a=s.index("{",start); depth=1; j=a+1
    while depth:
        depth+=(s[j]=="{")-(s[j]=="}");j+=1
    blocks.append(s[start:j])
out.write_text('namespace basalt::core {\n'+'\n\n'.join(blocks)+'\n}\n',encoding="utf8",newline="\n")
