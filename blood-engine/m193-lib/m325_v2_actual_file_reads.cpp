// Actual FileReads owner against a real temporary file and real DirectFile.
// Test binary links a private DirectFile source with narrow partial/wait
// fault seams; normal path is unchanged. No GPU or model weights.
#include "basalt/core/file_reads.hpp"
#include "basalt/core/m325_blood_staged_batch.hpp"
#include "basalt/platform/file.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using basalt::core::FileReads;
namespace p=basalt::platform;
namespace m=basalt::core::m325;
extern std::atomic<int> m325_partial_hits,m325_wait_hits;
int main(int argc,char**argv){
    if(argc!=3)return 2;
    const char* mode=argv[1];const bool on=std::strcmp(argv[2],"on")==0;
    _putenv_s("BLOOD_M325_STAGED_BATCH",on?"1":"0");
    _putenv_s("SOL_M325_IO_FAULT",mode);
    _putenv_s("BLOOD_M318_DIRECT_READ","1");
    _putenv_s("BLOOD_M322_FILEREADS_CONSUMER","1");
    const bool partial=!std::strcmp(mode,"partial"),waitfail=!std::strcmp(mode,"waitfail"),
               bad=!std::strcmp(mode,"badblob");
    const char* path="m325-fixture.bin";
    std::vector<uint8_t> data(28u<<20);
    for(size_t j=0;j<data.size();++j)data[j]=uint8_t(j*17+(j>>8));
    int fd=p::open_write_utf8(path);
    if(fd<0||!p::pwrite_all(fd,data.data(),data.size(),0))return 3;
    p::close_fd(fd);fd=p::open_fd_utf8(path);
    if(fd<0)return 4;
    int checks=0,fail=0;
    const auto ck=[&](bool x,const char* msg){++checks;if(!x){++fail;std::printf("FAIL %s\n",msg);}};
    {
        FileReads reader;std::string err;
        ck(reader.open(path,fd,err,p::FileCache::Bypass),"open real DirectFile");
        ck(reader.unbuffered(),"unbuffered actual DirectFile");
        if(fail)return 5;
        // >96 pieces (actual queue depth), unaligned destination and offset,
        // a short independent blob, zero-length blob and an EOF failure.
        std::vector<uint8_t> a(25u<<20,0),b(65536,0),c(4096,0);
        FileReads::ReadState st[4]{};
        std::vector<FileReads::Blob> blobs{
            {123,a.size(),a.data(),&st[0]},
            {26u<<20,b.size(),b.data(),&st[1]},
            {0,0,c.data(),&st[2]}};
        if(bad)blobs.push_back({data.size()-17,c.size(),c.data(),&st[3]});
        reader.start(blobs);
        ck(reader.wait(err)==!bad,"real batch terminal");
        for(int j=0;j<3;++j)ck(st[j].load()==FileReads::State::Ready,"ready exactly landed");
        if(bad)ck(st[3].load()==FileReads::State::Failed,"EOF fails");
        ck(std::memcmp(a.data(),data.data()+123,a.size())==0,"large bytes match");
        ck(std::memcmp(b.data(),data.data()+(26u<<20),b.size())==0,"small bytes match");
        bool reading[3]{true,true,true},landed[3]{false,false,false};int ix[3]{0,1,2};
        ck(reader.next_landed(st,ix,reading,landed,3,3)==3,"all successful marks consumed");
        ck(reader.next_landed(st,ix,reading,landed,3,3)==0,"no duplicate consumption");
        // After a wait failure DirectFile closes; FileReads uses real buffered
        // fallback, ensuring no stale ownership upon a second batch.
        std::fill(b.begin(),b.end(),0);
        reader.start({{4097,b.size(),b.data(),&st[1]}});
        ck(reader.wait(err)&&st[1].load()==FileReads::State::Ready,"reuse next batch");
        ck(std::memcmp(b.data(),data.data()+4097,b.size())==0,"reuse bytes");
    }
    p::close_fd(fd);
    ck(m325_partial_hits.load()==(partial?1:0),"injected partial consumed");
    ck(m325_wait_hits.load()==(waitfail?1:0),"injected wait failure consumed");
    const bool fake=std::getenv("SOL_M325_FAULT")!=nullptr;
    ck(on&&!fake?m::calls()>0:m::calls()==0,"actual accepted call counter");
    std::printf("M325 %s %s checks=%d fail=%d calls=%llu partial=%d wait=%d\n",
      mode,argv[2],checks,fail,(unsigned long long)m::calls(),m325_partial_hits.load(),m325_wait_hits.load());
    return fail?1:0;
}
