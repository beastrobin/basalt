from pathlib import Path
import sys
root=Path(sys.argv[1])
out=Path(sys.argv[2])
def extract(path,begin,end=None,prefix=False):
 s=(root/path).read_text()
 i=s.index(begin);j=s.index('{',i);depth=1;k=j+1
 if end:
  return s[i:s.index(end,j)]+'\nreturn {};\n}\n' if prefix else s[i:s.index(end,j)]
 while depth:
  if s[k]=='{':depth+=1
  elif s[k]=='}':depth-=1
  k+=1
 return s[i:k]+'\n'
parts=[]
for name in ('key_u','layer_kinds','drafter_layers','validate_meta'):
 s=(root/'src/models/glm5next/meta.hpp').read_text()
 begin=next(line for line in s.splitlines() if line.startswith('inline ') and (' '+name+'(') in line)
 parts.append(extract('src/models/glm5next/meta.hpp',begin))
parts.append(extract('src/models/glm5next/forward_proj.cpp','bool GlmForward::proj('))
# Only the pre-dispatch owner prefix is exercised here; the actual native TU is separately compiled.
p=extract('src/models/glm5next/forward_attn.cpp','bool GlmForward::dsa_cells(')
parts.append(p[:p.index('    Scratch* s = s_;')]+'    dispatched++; n_sel=n_new+n_pool+n_top;return true;\n}\n')
parts.append(extract('src/models/glm5next/session.cpp','model::Result GlmSession::set_logit_bias('))
parts.append(extract('src/models/glm5next/session.cpp','model::Result GlmSession::resample_row('))
parts.append(extract('src/models/glm5next/session.cpp','model::Result GlmSession::prefill_chunk('))
for name in ('save_cells','restore_cells'):
 p=extract('src/models/glm5next/session.cpp','model::Result GlmSession::'+name+'(')
 parts.append(p[:p.index('    if (cudaStreamSynchronize')]+ '    ++cache_ops;return {};\n}\n')
out.write_text('\n'.join(parts))
