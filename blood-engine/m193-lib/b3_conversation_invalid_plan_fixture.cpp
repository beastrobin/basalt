#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#define API extern "C" __declspec(dllexport)
API int32_t blood_thread_enter(){return 0;}
API void blood_thread_leave(){}
API int32_t blood_last_trap_code(){return 0;}
API uint32_t b3_conversation_policy_v2_abi(){
    const char* mode=getenv("B3_CONV_TEST_MODE");return mode&&!strcmp(mode,"version")?1:2;
}
API uint64_t b3_conversation_policy_v2(const uint8_t*,size_t,uint8_t* out,size_t no,uint8_t*,size_t){
    if(no!=40)return 1;
    // An invalid marker cannot be mistaken for a valid decision.
    uint64_t words[5]={0,2,1,0,36502};memcpy(out,words,sizeof words);return 0;
}
