from pathlib import Path
import sys
root=Path(sys.argv[1]);out=Path(sys.argv[2])
s=(root/"src/models/glm5next/forward.cpp").read_text(encoding="utf-8")
def body(n):
    a=s.index("bool GlmForward::"+n+"(");b=s.index("\n}\n",a)+3;return s[a:b]
out.write_text("".join(body(n) for n in ("first_row_back","settle_at","running_state","restored","begin_recurrent_window")),encoding="utf-8")
