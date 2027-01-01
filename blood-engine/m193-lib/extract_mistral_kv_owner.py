from pathlib import Path
import sys
root=Path(sys.argv[1])
s=(root/"src/models/mistral5/session_state.cpp").read_text()
a=s.index("namespace kv_owner =")
b=s.index("\n}\n\nbool Session::ensure(",a)
e=s.index("bool Session::ensure(")
f=s.index("model::Result Session::ensured(",e)
t=s.index("void Session::kv_trim(")
u=s.index("bool Session::evict_graphs(",t)
Path(sys.argv[2]).write_text(s[a:b]+"\n"+s[e:f]+s[t:u])
