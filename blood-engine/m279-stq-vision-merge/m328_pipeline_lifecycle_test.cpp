// Real M263 owner API and frontend C shim, linked to controlled model stubs
// and real M294 CPU routing. Not a real model/encoder/inference test.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <windows.h>
#include "media_fixture.hpp"
extern "C" {
int64_t m294_open(int64_t,int64_t);int m294_close(int64_t);int64_t m294_image_count(int64_t);
int m294_set_budget(int64_t,int64_t,int64_t);
int64_t m161_vision_open(const char*,int);void m161_vision_close(int64_t);
int m161_vision_info(int64_t,int*,int*);int64_t m161_vision_image_count(int64_t);
unsigned m328_fixture_hook_mask();
int64_t m263_handle_count();int m328_fixture_releases();int m328_fixture_env(const char*,const char*);
int64_t bb_m161_align(int64_t,int64_t*,uint64_t,uint64_t);
int64_t bb_m161_open(const uint8_t*,uint64_t,uint64_t);
int bb_m161_encode(int64_t,const uint8_t*,uint64_t,uint64_t,uint8_t*,uint64_t,uint64_t,uint64_t*,uint64_t);
int bb_m161_info(int64_t,uint64_t*,uint64_t);
int bb_m161_set_budget(int64_t,uint64_t,uint64_t);
}
static int checks=0;
void ck(bool ok){++checks;if(!ok){std::printf("FAIL %d\n",checks);std::abort();}}
int main(int argc,char**){
    std::setvbuf(stdout,nullptr,_IONBF,0);
    if(argc==2){
        // Real first-sidecar symbol exists; the next export is missing.
        // The entire first attempt must leave callbacks and DLL refs dark.
        ck(m328_fixture_env("BLOOD_M263_LAYERNORM","1")==0);
        ck(m328_fixture_env("BLOOD_M263_GELU","1")==0);
        for(int i=0;i<3;++i){
            ck(m161_vision_open("synthetic-owner-fixture",1)==0);
            ck(m263_handle_count()==0&&m328_fixture_hook_mask()==0);
            ck(!GetModuleHandleW(L"m202_ln.dll")&&!GetModuleHandleW(L"m202_gelu.dll"));
        }
        ck(m328_fixture_env("BLOOD_M263_GELU","")==0);
        ck(m328_fixture_env("BLOOD_M244_GRAPH","1")==0);
        ck(m161_vision_open("synthetic-owner-fixture",1)==0);
        ck(m328_fixture_hook_mask()==0&&!GetModuleHandleW(L"m202_ln.dll"));
        ck(m328_fixture_env("BLOOD_M244_GRAPH","")==0);
        const auto h=m161_vision_open("synthetic-owner-fixture",1);
        ck(h>0&&m328_fixture_hook_mask()==1&&GetModuleHandleW(L"m202_ln.dll"));
        ck(m328_fixture_env("BLOOD_M263_LAYERNORM","")==0);
        ck(m161_vision_open("synthetic-owner-fixture",1)==0&&m263_handle_count()==1);
        ck(m328_fixture_hook_mask()==1&&m161_vision_image_count(h)==0);
        m161_vision_close(h);
        ck(m161_vision_open("synthetic-owner-fixture",1)==0&&m263_handle_count()==0);
        ck(m328_fixture_env("BLOOD_M263_LAYERNORM","1")==0);
        const auto h2=m161_vision_open("synthetic-owner-fixture",1);
        ck(h2>0&&h2!=h&&m328_fixture_hook_mask()==1);
        m161_vision_close(h2);
        ck(m263_handle_count()==0&&GetModuleHandleW(L"m202_ln.dll")&&m328_fixture_hook_mask()==1);
        std::printf("M328 optional hook rollback/frozen configuration PASS %d checks\n",checks);
        return 0;
    }
    // Each failed actual open must have acquired an M294 bridge and then
    // freed it. Next sentinel ID verifies acquisition occurred, not a
    // short circuit before ownership, and stale operations prove removal.
    int64_t last=m294_open(2,1024);ck(last>0&&m294_close(last)==0);
    for(const char* opt:{"BLOOD_M263_LAYERNORM","BLOOD_M244_GRAPH"}){
        ck(m328_fixture_env(opt,"1")==0);
        const int before=m328_fixture_releases();
        for(int i=0;i<3;i++){
            ck(m161_vision_open("synthetic-owner-fixture",1)==0);
            ck(m263_handle_count()==0&&m328_fixture_releases()==before+i+1);
            const int64_t failed=last+1;
            ck(m294_image_count(failed)==-1&&m294_set_budget(failed,8,1024)==1);
            last=m294_open(2,1024);ck(last==failed+1&&m294_close(last)==0);
        }
        ck(m328_fixture_env(opt,"")==0);
    }
    const uint8_t name[]="synthetic-owner-fixture";
    const int before=m328_fixture_releases();
    const auto h=bb_m161_open(name,sizeof(name)-1,1);ck(h>0&&m263_handle_count()==1);
    const auto bridge=last+1;
    ck(m294_image_count(bridge)==0);
    int embd=0;ck(m161_vision_info(h,nullptr,&embd)==0&&embd==4);
    uint64_t e=999;ck(bb_m161_info(h,&e,0)==-1&&e==999);
    ck(bb_m161_info(h,&e,1)==0&&e==4);
    ck(bb_m161_set_budget(h,2,1024)==0&&bb_m161_set_budget(h,UINT64_MAX,1024)==-1);
    auto img=media_fixture(8,8);uint8_t out[32]{};uint64_t got=999;
    ck(bb_m161_encode(h,img.data(),img.size(),img.size()+1,out,sizeof(out),sizeof(out),&got,1)==-1&&got==999);
    ck(bb_m161_encode(h,img.data(),img.size(),img.size(),out,sizeof(out),sizeof(out)+1,&got,1)==-1&&got==999);
    ck(bb_m161_encode(h,img.data(),img.size(),img.size(),out,sizeof(out),sizeof(out),&got,0)==-1);
    // Actual CPU route processes image geometry/patches, controlled encoder
    // refuses; the already submitted slot is owned until the request closes.
    ck(bb_m161_encode(h,img.data(),img.size(),img.size(),out,sizeof(out),sizeof(out),&got,1)==5&&got==0);
    ck(m161_vision_image_count(h)==1);
    int64_t seq[2]={123,456};
    ck(bb_m161_align(h,seq,1,2)==-1&&seq[0]==123&&seq[1]==456);
    ck(bb_m161_align(h,seq,2,UINT64_MAX)==-1&&seq[0]==123&&seq[1]==456);
    ck(bb_m161_align(h,seq,1,1)==1&&seq[0]==-1&&seq[1]==456);
    m161_vision_close(h);ck(m263_handle_count()==0&&m294_image_count(bridge)==-1&&m328_fixture_releases()==before+1);
    const auto h2=m161_vision_open("synthetic-owner-fixture",1);ck(h2>0&&h2!=h&&m263_handle_count()==1);
    m161_vision_close(h);ck(m263_handle_count()==1&&m161_vision_image_count(h2)==0);
    ck(bb_m161_align(h,seq,2,1)==-1&&m161_vision_image_count(h)==-1);
    m161_vision_close(h2);ck(m263_handle_count()==0&&m328_fixture_releases()==before+2);
    std::printf("M328 actual pipeline owner (controlled model stubs) PASS %d checks\n",checks);
}
