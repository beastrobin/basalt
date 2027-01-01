// m152 stubs: the vision-only exe never consults the LLM model registry or the model shapes -
// the mmproj GGUF is opened by the stock Mmproj, not by the model adapters. These two definitions
// stand in for src/model/registry.cpp (check_architecture, which drags the cmake-generated
// BASALT_KNOWN_MODELS macros) and src/program/model_registry.cpp (register_model_shapes).
#include "basalt/artifact/gguf_reader.hpp"

#include <string>

namespace basalt::model {
std::string check_architecture(const GgufFile&) { return "qwen4"; }
}

namespace basalt::program {
struct ModelShape;
void register_model_shapes(const ModelShape*, unsigned long long) {}
}