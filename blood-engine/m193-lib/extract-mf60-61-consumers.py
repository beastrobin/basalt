"""Extract exact host-only consumer bodies, with explicitly controlled CUDA-free dependencies."""
from pathlib import Path
import sys
root,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
def text(name):return (root/'src/models/ernie55'/name).read_text(encoding='utf-8-sig')
def extract(s,signature):
 start=s.index(signature);brace=s.index('{',start);depth=0
 for i in range(brace,len(s)):
  if s[i]=='{':depth+=1
  elif s[i]=='}':
   depth-=1
   if depth==0:return s[start:i+1]
 raise ValueError(signature)
d=text('dspark.cpp');s=text('session.cpp')
parts=[extract(d,x) for x in ['bool ErnieDsparkDrafter::device_weight_bytes(','int ErnieDsparkDrafter::open_window(','int ErnieDsparkDrafter::feature_slot(','int ErnieDsparkDrafter::feature_floats(','uint64_t ErnieDsparkDrafter::host_bytes(','void ErnieDsparkDrafter::forget_from(','void ErnieDsparkDrafter::reset(']]
parts += [extract(s,x) for x in ['int ErnieSession::max_window(','int ErnieSession::window_limit(','bool ErnieSession::ensure_hist(','bool ErnieSession::flush_features(']]
# Prefix of actual hand-off method contains all checked host math, before its
# first device/stream operation. Explicitly terminate at that boundary.
a=s.index('bool ErnieSession::hand_off(');b=s.index('    CardState& o',a);parts.append(s[a:b]+'    handoff_observed=bytes;return true;\n}')
# Actual pre-device injection checks and post-success host update are verbatim.
# Insert a controlled device-success sentinel at the removed GPU-only body.
a=d.index('bool ErnieDsparkDrafter::inject_device(');b=d.index('    core::OnDevice here(p_->device);',a);c=d.index('    if (win.ctx_end == 0 && pos0 > 0)',b);end=d.index('\n}',c)+2
parts.append(d[a:b]+'    ++controlled_device_calls;\n'+d[c:end]);(out/'mf60_61_consumer.inc').write_text('\n\n'.join(parts)+'\n',encoding='utf-8')
