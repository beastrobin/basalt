// Actual frontend M171 ABI, test-only native owner, no model/GPU.
// Missing/partial first-use failure is retryable; exact owner and lengths matter.
#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <array>
#include <atomic>
#include <vector>
extern "C" {
int64_t bb_m171_open(const uint8_t*,uint64_t,uint64_t);
int bb_m171_info(int64_t,uint64_t*,uint64_t);
int bb_m171_close(int64_t);
int bb_m171_encode_patches(int64_t,const float*,uint64_t,int64_t,int64_t,int64_t,uint8_t*,uint64_t,uint64_t,uint64_t*,uint64_t);
}
int checks=0;
void ck(bool b){++checks;if(!b){printf("FAIL %d\n",checks);abort();}}
int wmain(int argc,wchar_t**argv){
    ck(argc==3);
    const uint8_t pack[]="synthetic-owner-fixture";
    ck(bb_m171_open(pack,sizeof(pack)-1,1)==0&&!GetModuleHandleW(L"m161_pipeline.dll"));
    ck(CopyFileW(argv[1],L"m161_pipeline.dll",FALSE));
    ck(bb_m171_open(pack,sizeof(pack)-1,1)==0&&!GetModuleHandleW(L"m161_pipeline.dll"));
    ck(CopyFileW(argv[2],L"m161_pipeline.dll",FALSE));
    std::array<std::thread,8> ts;
    std::atomic<int> bad=0;
    for(auto& t:ts)t=std::thread([&]{
        int64_t h=bb_m171_open(pack,sizeof(pack)-1,1);uint64_t e=0;
        if(h<=0||bb_m171_info(h,&e,1)||e!=4||bb_m171_close(h))++bad;
    });
    for(auto& t:ts)t.join();ck(bad==0);
    auto mod=GetModuleHandleW(L"m161_pipeline.dll");ck(mod!=nullptr);
    auto count=reinterpret_cast<int64_t(*)()>(GetProcAddress(mod,"m263_handle_count"));
    auto releases=reinterpret_cast<int(*)()>(GetProcAddress(mod,"m329_fixture_releases"));
    ck(count&&releases&&count()==0&&releases()==8);
    auto h=bb_m171_open(pack,sizeof(pack)-1,1);ck(h>0&&count()==1);
    std::vector<float> p(3072,0.5f);uint8_t out[64]{};uint64_t got=99,e=99;
    ck(bb_m171_info(h,&e,0)==-1&&e==99);
    ck(bb_m171_info(h,&e,1)==0&&e==4);
    ck(bb_m171_encode_patches(h,p.data(),p.size()-1,p.size(),32,32,out,sizeof(out),sizeof(out),&got,1)==-1&&got==99);
    ck(bb_m171_encode_patches(h,p.data(),p.size(),p.size(),32,32,out,sizeof(out),sizeof(out)+1,&got,1)==-1&&got==99);
    ck(bb_m171_encode_patches(h,p.data(),p.size(),p.size(),32,32,out,sizeof(out),sizeof(out),&got,0)==-1&&got==99);
    ck(bb_m171_encode_patches(h,p.data(),p.size(),p.size(),33,32,out,sizeof(out),sizeof(out),&got,1)!=0&&got==0);
    ck(bb_m171_encode_patches(h,p.data(),p.size(),p.size(),32,32,out,sizeof(out),35,&got,1)!=0&&got==0);
    ck(bb_m171_encode_patches(h,p.data(),p.size(),p.size(),32,32,out,sizeof(out),36,&got,1)==0&&got==36);
    ck(bb_m171_close(h)==0&&count()==0&&releases()==9);
    ck(bb_m171_info(h,&e,1)!=0&&e==0);
    printf("M171 actual shim first-use/extent/owner PASS %d checks\n",checks);
}
