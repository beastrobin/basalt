from pathlib import Path
import sys
root=Path(sys.argv[1]);out=Path(sys.argv[2])
def read(p):return (root/p).read_text()
pack=read('src/models/glm5next/pack.cpp')
# extract verbatim production parser declarations and bodies, excluding file-open wrappers/open_pack
p0=pack[:pack.index('bool read_expert_layout(')]
p1=pack[pack.index('bool parse_pool_index('):pack.index('bool read_pool_index(')]
(out/'mf57_pack_consumer.inc').write_text(p0+p1+'} }\n')
prompt=read('src/models/glm5next/prompt_moe.cpp')
(out/'mf59_prompt_consumer.cpp').write_text(prompt[:prompt.index('PromptMoe::~PromptMoe()')]+'} // namespace\n')
# Tiny exact pure metadata methods, no filesystem/device linkage
mf=read('src/core/model_file.cpp')
defs=mf[mf.index('const Json* Json::get'):mf.index('int64_t Json::i64()')]
gg=read('src/artifact/gguf_file.cpp')
start=gg.index('const char* ggml_type_name(uint32_t t)')
end=gg.index('\n}',start)+2
(out/'exact_metadata.cpp').write_text('#include "basalt/core/model_file.hpp"\n#include "basalt/artifact/gguf_reader.hpp"\nnamespace basalt::core {\n'+defs+'}\nnamespace basalt {\n'+gg[start:end]+'\n}\n')
