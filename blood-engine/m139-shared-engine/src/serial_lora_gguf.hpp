#pragma once
#include <basalt/artifact/gguf_reader.hpp>
#include <windows.h>

namespace basalt::bridge::serial_lora {
// A single user-configured fixed-drive GGUF file, never a request URL,
// UNC, device/ADS, directory, or a reparse path. Metadata identifies LoRA
// before the stock bank's own shape/tensor/size validation and load.
inline bool local_gguf(const std::string& path) {
    const int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,path.data(),(int)path.size(),nullptr,0);
    if(n<=0||n>2047)return false;
    std::wstring wide((size_t)n,L'\0');
    if(MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,path.data(),(int)path.size(),wide.data(),n)!=n)return false;
    if(GetDriveTypeW(wide.substr(0,3).c_str())!=DRIVE_FIXED)return false;
    for(size_t i=3;i<=wide.size();++i)if(i==wide.size()||wide[i]==L'\\'){
        const DWORD attr=GetFileAttributesW(wide.substr(0,i).c_str());
        if(attr==INVALID_FILE_ATTRIBUTES||(attr&FILE_ATTRIBUTE_REPARSE_POINT))return false;
        if(i==wide.size()){if(attr&FILE_ATTRIBUTE_DIRECTORY)return false;}
        else if(!(attr&FILE_ATTRIBUTE_DIRECTORY))return false;
    }
    try {
        const basalt::GgufFile g(path);
        const auto text_is = [&](const char* key, const char* expected) {
            const auto* value = g.get(key);
            return value && value->type == basalt::MetaType::STRING && value->s == expected;
        };
        return text_is("general.type", "adapter") && text_is("adapter.type", "lora") &&
               text_is("general.architecture", "qwen4exp") && !g.tensors().empty();
    } catch (...) {
        return false;
    }
}
} // namespace basalt::bridge::serial_lora
