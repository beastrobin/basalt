from pathlib import Path
import sys
root,out=Path(sys.argv[1]),Path(sys.argv[2])
def method(path,start):
 s=(root/path).read_text()
 i=s.index(start);j=s.index('{',i)+1;depth=1
 while depth:
  depth+=(s[j]=='{')-(s[j]=='}');j+=1
 return s[i:j]+'\n'
parts=[method('src/core/model_file.cpp','const Json* Json::get('),method('src/core/model_file.cpp','double Json::num(')]
parts[0]='namespace basalt::core {\n'+parts[0];parts[1]+='}\n'
parts+=['namespace basalt::models::glm5next {\nusing core::Json;\n']
for name in ['const Json* member(','bool clamp_array(','bool read_geometry(']:
 parts.append(method('src/models/glm5next/pack.cpp',name))
parts.append(method('src/models/glm5next/forward.cpp','int draft_selection_stride('))
parts.append(method('src/models/glm5next/forward.cpp','size_t kda_first_floats('))
parts.append(method('src/models/glm5next/forward.cpp','size_t GlmForward::checkpoint_bytes('))
s=(root/'src/models/glm5next/forward.cpp').read_text()
start=s.index('    host_bounds::Plan bounds{};',s.index('GlmForward::GlmForward('))
end=s.index('    // MF25:',start)
parts.append('void GlmForward::ctor_preflight(std::string& err){\n'+s[start:end]+'    ++owner_allocs; observed_D=D;\n}\n')
i=s.index('bool GlmForward::grow(');j=s.index('    free_scratch();',i)
parts.append(s[i:j]+'''    free_scratch();
    observed_D=D;observed_sh=sh;observed_wider=wider;observed_pools=n_pool_max;
    observed_top=n_top_max;observed_sel=n_sel_max;return true;
}
''')
parts.append('}\n')
out.write_text('\n'.join(parts))
