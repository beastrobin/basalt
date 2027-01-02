#include "bb88_video_prepare.hpp"
#include "basalt/vision/video.hpp"
#include "basalt/vision/ffmpeg_api.hpp"
#include "basalt/platform/file.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>
#if defined(_WIN32)
#include <windows.h>
#include <bcrypt.h>
#endif

namespace bb88_video_prepare {
bool request_ok(const Request& r) {
    return r.magic==req_magic&&r.ver==version&&!r.reserved&&r.bytes>=16&&r.bytes<=max_input&&
        r.frames>=2&&r.frames<=max_frames&&r.rows>=1&&r.rows<=max_rows&&std::isfinite(r.fps)&&r.fps>=0.25&&r.fps<=8;
}
bool valid(const Request& r,const Prepared& p) {
    const auto& h=p.header;
    if(!request_ok(r)||h.magic!=rep_magic||h.ver!=version||h.status!=Ok||h.reserved||
       h.samples<2||h.samples>r.frames||h.groups!=(h.samples+1)/2||
       !h.total||h.total>720||h.samples>h.total||!h.width||!h.height||
       h.width>2048||h.height>2048||h.width%32||h.height%32||
       h.rows_per_group!=uint64_t(h.width/32)*(h.height/32)||
       uint64_t(h.rows_per_group)*h.groups>r.rows||
       h.patch_count!=uint64_t(h.groups)*h.rows_per_group*4*1536||
       h.patch_count!=p.patches.size()||p.indices.size()!=h.samples||p.times.size()!=h.groups||
       !std::isfinite(h.fps)||h.fps<0.001||h.fps>1000)return false;
    int64_t prev=-1;for(auto x:p.indices){if(x<=prev||x>=h.total)return false;prev=x;}
    const auto expected=basalt::vision::sample_indices(h.total,h.fps,[&]{
        basalt::vision::VideoOptions o;o.fps=r.fps;o.min_frames=std::min<int>(4,r.frames);o.max_frames=r.frames;return o;
    }());
    // Stock read_video truncates only the unshown tail on uneven timelines.
    if(p.indices.size()>expected.size()||!std::equal(p.indices.begin(),p.indices.end(),expected.begin()))return false;
    if(p.times!=basalt::vision::group_times(p.indices,h.fps))return false;
    return std::all_of(p.patches.begin(),p.patches.end(),[](float x){return std::isfinite(x)&&x>=-1.f&&x<=1.f;});
}
#if defined(_WIN32)
namespace {
struct Handle {
    HANDLE h=nullptr;
    explicit Handle(HANDLE v=nullptr):h(v){}
    Handle(const Handle&)=delete;Handle& operator=(const Handle&)=delete;
    ~Handle(){close();}
    bool ok()const{return h&&h!=INVALID_HANDLE_VALUE;}
    void close(){if(ok())CloseHandle(h);h=nullptr;}
    HANDLE release(){auto v=h;h=nullptr;return v;}
};
bool append_path(std::wstring& dir,const wchar_t* name) {
    if(dir.empty()||dir.size()>30000)return false;
    if(dir.back()!=L'\\'&&dir.back()!=L'/')dir+=L'\\';
    dir+=name;return true;
}
bool ordinary_dir(const std::wstring& p){
    const auto a=GetFileAttributesW(p.c_str());
    return a!=INVALID_FILE_ATTRIBUTES&&(a&FILE_ATTRIBUTE_DIRECTORY)&&!(a&FILE_ATTRIBUTE_REPARSE_POINT);
}
bool private_scratch(const std::wstring& p) {
    const auto i=p.find_last_of(L"\\/");
    const auto name=i==std::wstring::npos?p:p.substr(i+1);
    constexpr wchar_t prefix[]=L"blood-video-prep-";
    const size_t k=sizeof(prefix)/sizeof(wchar_t)-1;
    return name.size()==k+32&&name.compare(0,k,prefix)==0&&
        std::all_of(name.begin()+k,name.end(),[](wchar_t c){return (c>=L'0'&&c<=L'9')||(c>=L'a'&&c<=L'f');})&&ordinary_dir(p);
}
bool absolute_local(const std::wstring& p){return p.size()>=4&&p[1]==L':'&&(p[2]==L'\\'||p[2]==L'/')&&p.find(L';')==std::wstring::npos&&p.find(L'"')==std::wstring::npos;}
bool ordinary_exe(const std::wstring& p) {
    // Deployment-owned local absolute executable; never search PATH or shares.
    if(!absolute_local(p))return false;
    const auto a=GetFileAttributesW(p.c_str());
    return a!=INVALID_FILE_ATTRIBUTES&&!(a&(FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT));
}
struct Scratch {
    std::wstring root,clip;
    ~Scratch(){clean();}
    bool clean(){
        // Never traverse a substituted directory. No recursive deletion.
        if(root.empty())return true;
        if(!ordinary_dir(root))return false;
        if(!clip.empty()&&!DeleteFileW(clip.c_str())&&GetLastError()!=ERROR_FILE_NOT_FOUND)return false;
        if(!RemoveDirectoryW(root.c_str()))return false;
        root.clear();clip.clear();return true;
    }
    bool make() {
        wchar_t tmp[32768];DWORD got=GetTempPathW(32768,tmp);if(!got||got>=32768)return false;
        std::wstring parent(tmp,got);if(!absolute_local(parent)||!ordinary_dir(parent))return false;
        uint8_t random[16];if(BCryptGenRandom(nullptr,random,sizeof random,BCRYPT_USE_SYSTEM_PREFERRED_RNG)!=0)return false;
        const wchar_t hex[]=L"0123456789abcdef";std::wstring name=L"blood-video-prep-";
        for(auto b:random){name+=hex[b>>4];name+=hex[b&15];}
        // No inherited broad ACL from a configured TEMP directory. Only the
        // current token user may read or create the child's one scratch file.
        Handle token; if(!OpenProcessToken(GetCurrentProcess(),TOKEN_QUERY,&token.h))return false;
        DWORD needed=0;GetTokenInformation(token.h,TokenUser,nullptr,0,&needed);
        if(!needed)return false;
        std::vector<uint8_t> user(needed);
        if(!GetTokenInformation(token.h,TokenUser,user.data(),needed,&needed))return false;
        PSID sid=reinterpret_cast<TOKEN_USER*>(user.data())->User.Sid;
        if(!IsValidSid(sid))return false;
        DWORD acl_size=sizeof(ACL)+sizeof(ACCESS_ALLOWED_ACE)-sizeof(DWORD)+GetLengthSid(sid);
        std::vector<uint8_t> acl_bytes(acl_size);auto acl=reinterpret_cast<PACL>(acl_bytes.data());
        SECURITY_DESCRIPTOR sd{};
        if(!InitializeAcl(acl,acl_size,ACL_REVISION)||
           !AddAccessAllowedAceEx(acl,ACL_REVISION,CONTAINER_INHERIT_ACE|OBJECT_INHERIT_ACE,FILE_ALL_ACCESS,sid)||
           !InitializeSecurityDescriptor(&sd,SECURITY_DESCRIPTOR_REVISION)||
           !SetSecurityDescriptorDacl(&sd,TRUE,acl,FALSE)||
           !SetSecurityDescriptorControl(&sd,SE_DACL_PROTECTED,SE_DACL_PROTECTED))return false;
        SECURITY_ATTRIBUTES sa{sizeof sa,&sd,FALSE};
        auto p=parent;if(!append_path(p,name.c_str())||!CreateDirectoryW(p.c_str(),&sa))return false;
        root=std::move(p);if(!ordinary_dir(root))return false;
        clip=root;return append_path(clip,L"clip.mp4");
    }
};
bool read_exact(HANDLE h,void* p,size_t n){
    auto* d=(uint8_t*)p;
    while(n){DWORD got=0,want=(DWORD)std::min<size_t>(n,65536);if(!ReadFile(h,d,want,&got,nullptr)||!got)return false;d+=got;n-=got;}
    return true;
}
bool write_exact(HANDLE h,const void* p,size_t n){
    auto* d=(const uint8_t*)p;
    while(n){DWORD got=0,want=(DWORD)std::min<size_t>(n,65536);if(!WriteFile(h,d,want,&got,nullptr)||!got)return false;d+=got;n-=got;}
    return true;
}
bool eof(HANDLE h){uint8_t x=0;DWORD n=0;return !ReadFile(h,&x,1,&n,nullptr)&&GetLastError()==ERROR_BROKEN_PIPE;}
bool mp4(const std::vector<uint8_t>& x) {
    // Narrow ISO-BMFF presentation; never pass arbitrary URL/container/script.
    if(x.size()<16||std::memcmp(x.data()+4,"ftyp",4)!=0)return false;
    const uint32_t n=uint32_t(x[0])<<24|uint32_t(x[1])<<16|uint32_t(x[2])<<8|x[3];
    return n>=16&&n<=x.size()&&n%4==0;
}

std::wstring canonical(const std::wstring& input) {
    wchar_t p[32768];DWORD got=GetFullPathNameW(input.c_str(),32768,p,nullptr);
    if(!got||got>=32768)return {};
    std::wstring out(p,got);while(out.size()>3&&(out.back()==L'\\'||out.back()==L'/'))out.pop_back();
    return out;
}
bool same_path(const std::wstring& a,const std::wstring& b) {
    const auto x=canonical(a),y=canonical(b);
    return !x.empty()&&!y.empty()&&CompareStringOrdinal(x.c_str(),-1,y.c_str(),-1,TRUE)==CSTR_EQUAL;
}
template<class F> bool module_in(F f,const std::wstring& dir) {
    HMODULE m=nullptr;
    if(!f||!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                             reinterpret_cast<LPCWSTR>(f),&m))return false;
    wchar_t p[32768];DWORD n=GetModuleFileNameW(m,p,32768);
    if(!n||n>=32768)return false;
    std::wstring path(p,n);const auto i=path.find_last_of(L"\\/");
    return i!=std::wstring::npos&&same_path(path.substr(0,i),dir);
}
bool exact_codec_root(){
    wchar_t root[32768];DWORD n=GetEnvironmentVariableW(L"BLOOD_VIDEO_FFMPEG_ROOT",root,32768);
    if(!n||n>=32768||!absolute_local(root)||!ordinary_dir(root))return false;
    std::string why;const auto* f=basalt::vision::ffmpeg(why);
    return f&&module_in(f->avformat_version,root)&&module_in(f->avcodec_version,root)&&
        module_in(f->avutil_version,root)&&module_in(f->swscale_version,root);
}
// Child inherits only the decoder directory and Windows system path, not the
// engine's model options, API keys, tokens or unrelated user environment.
bool decoder_environment(const std::wstring& codec,const std::wstring& scratch,std::vector<wchar_t>& env){
    if(!absolute_local(codec)||!ordinary_dir(codec))return false;
    wchar_t windows[32768],system[32768];DWORD wn=GetWindowsDirectoryW(windows,32768),sn=GetSystemDirectoryW(system,32768);
    if(!wn||wn>=32768||!sn||sn>=32768)return false;
    auto add=[&](std::wstring s){env.insert(env.end(),s.begin(),s.end());env.push_back(0);};
    add(L"BLOOD_VIDEO_FFMPEG_ROOT="+codec);
    add(L"CUDA_VISIBLE_DEVICES=-1");
    add(L"PATH="+codec+L";"+std::wstring(system,sn));
    add(L"SystemRoot="+std::wstring(windows,wn));
    add(L"TEMP="+scratch);add(L"TMP="+scratch);
    add(L"WINDIR="+std::wstring(windows,wn));env.push_back(0);
    return true;
}
bool prepare(const Request& req,const std::vector<uint8_t>& bytes,const std::wstring& scratch,Prepared& out) {
    if(!mp4(bytes)||!private_scratch(scratch)||!exact_codec_root())return false;
    auto path=scratch;if(!append_path(path,L"clip.mp4"))return false;
    // Never overwrite or follow a user-named file. Parent owns the directory;
    // the open handle denies other writers/deleters throughout decoding.
    Handle file(CreateFileW(path.c_str(),GENERIC_WRITE,FILE_SHARE_READ,nullptr,CREATE_NEW,
                            FILE_ATTRIBUTE_TEMPORARY|FILE_FLAG_OPEN_REPARSE_POINT,nullptr));
    if(!file.ok()||!write_exact(file.h,bytes.data(),bytes.size())||!FlushFileBuffers(file.h))return false;
    struct Delete {std::wstring p;Handle& f;~Delete(){f.close();DeleteFileW(p.c_str());}} cleanup{path,file};
    basalt::vision::VideoOptions o;
    o.gpu=-1;o.strict_inline_mp4=true;o.fps=req.fps;o.min_frames=std::min<int>(4,req.frames);o.max_frames=req.frames;
    o.max_seconds=30;o.max_source_frames=720;o.max_frame_pixels=1048576;o.max_held_pixels=8388608;
    o.max_tokens=req.rows;o.group_tokens=req.rows;
    basalt::vision::Video v;std::string err;
    if(!basalt::vision::read_video(basalt::platform::to_utf8(path.c_str()),o,v,err)||v.decoder!="cpu")return false;
    if(v.indices.size()<2||v.indices.size()>req.frames||v.total<=0||v.total>720||v.canvas.w<=0||v.canvas.h<=0||
       v.canvas.w%32||v.canvas.h%32||v.canvas.w>2048||v.canvas.h>2048)return false;
    const uint64_t rows=uint64_t(v.canvas.w/32)*(v.canvas.h/32),groups=v.groups();
    if(!groups||rows*groups>req.rows)return false;
    // Actual stock encoder input, two temporal frames per patch row.
    basalt::vision::patchify_video(v.frames,(int)v.indices.size(),v.canvas,basalt::vision::Geometry{},out.patches);
    out.indices=std::move(v.indices);out.times=basalt::vision::group_times(out.indices,v.fps);
    out.header={rep_magic,version,Ok,(uint32_t)out.indices.size(),(uint32_t)groups,
                (uint32_t)v.canvas.w,(uint32_t)v.canvas.h,(uint32_t)rows,(uint32_t)v.total,0,(uint64_t)out.patches.size(),v.fps};
    return valid(req,out);
}
bool send_reply(HANDLE h,const Prepared& p) {
    if(!write_exact(h,&p.header,sizeof p.header))return false;
    if(p.header.status!=Ok)return true;
    return write_exact(h,p.indices.data(),p.indices.size()*sizeof(int64_t))&&
           write_exact(h,p.times.data(),p.times.size()*sizeof(double))&&
           write_exact(h,p.patches.data(),p.patches.size()*sizeof(float));
}
bool parse(const Request& req,const std::vector<uint8_t>& raw,Prepared& p) {
    if(raw.size()<sizeof(Reply))return false;
    std::memcpy(&p.header,raw.data(),sizeof p.header);auto& h=p.header;
    if(h.magic!=rep_magic||h.ver!=version)return false;
    if(h.status!=Ok){
        return h.status>=Invalid&&h.status<=Worker&&raw.size()==sizeof(Reply)&&!h.samples&&!h.groups&&!h.width&&!h.height&&
            !h.rows_per_group&&!h.total&&!h.reserved&&!h.patch_count&&h.fps==0;
    }
    if(h.samples>req.frames||h.groups>req.frames||h.patch_count>uint64_t(req.rows)*4*1536)return false;
    const uint64_t a=sizeof(Reply)+uint64_t(h.samples)*8,b=a+uint64_t(h.groups)*8,c=b+h.patch_count*4;
    if(c!=raw.size())return false;
    p.indices.resize(h.samples);p.times.resize(h.groups);p.patches.resize((size_t)h.patch_count);
    std::memcpy(p.indices.data(),raw.data()+sizeof(Reply),p.indices.size()*8);
    std::memcpy(p.times.data(),raw.data()+a,p.times.size()*8);
    std::memcpy(p.patches.data(),raw.data()+b,p.patches.size()*4);
    return valid(req,p);
}
bool pipe(Handle& a,Handle& b, bool parent_reads){
    SECURITY_ATTRIBUTES sa{sizeof sa,nullptr,TRUE};
    if(!CreatePipe(&a.h,&b.h,&sa,0))return false;
    return SetHandleInformation(parent_reads?a.h:b.h,HANDLE_FLAG_INHERIT,0)!=0;
}
struct Attributes {
    std::vector<uint8_t> data;LPPROC_THREAD_ATTRIBUTE_LIST list=nullptr;
    ~Attributes(){if(list)DeleteProcThreadAttributeList(list);}
    bool init(HANDLE* hs,size_t count) {
        SIZE_T needed=0;InitializeProcThreadAttributeList(nullptr,1,0,&needed);if(!needed)return false;
        data.resize(needed);auto p=(LPPROC_THREAD_ATTRIBUTE_LIST)data.data();
        if(!InitializeProcThreadAttributeList(p,1,0,&needed))return false;
        list=p;return UpdateProcThreadAttribute(list,0,PROC_THREAD_ATTRIBUTE_HANDLE_LIST,hs,count*sizeof(HANDLE),nullptr,nullptr)!=0;
    }
};
}
int child_stdio(const std::wstring& scratch) {
    Prepared p;Request r;const auto in=GetStdHandle(STD_INPUT_HANDLE),out=GetStdHandle(STD_OUTPUT_HANDLE);
    try {
        if(!read_exact(in,&r,sizeof r)||!request_ok(r)){p.header.status=Invalid;return send_reply(out,p)?0:1;}
        std::vector<uint8_t> bytes(r.bytes);
        if(!read_exact(in,bytes.data(),bytes.size())||!eof(in)){p.header.status=Invalid;return send_reply(out,p)?0:1;}
        if(!prepare(r,bytes,scratch,p)){p=Prepared{};p.header.status=Decoder;}
    }catch(...){p=Prepared{};p.header.status=Decoder;}
    return send_reply(out,p)?0:1;
}
static Status run_impl(const std::wstring& exe,const std::wstring& codec,const Request& req,const uint8_t* bytes,Prepared& out,const std::atomic<bool>& cancel,uint32_t timeout_ms,const std::function<bool()>& disconnected) {
    const auto stopped=[&]{return cancel.load()||(disconnected&&disconnected());};
    out=Prepared{};
    if(!request_ok(req)||!bytes||!ordinary_exe(exe)||timeout_ms==0||timeout_ms>20000)return Invalid;
    if(stopped())return Cancelled;
    // A new job for each call. Fail closed on nesting/policy incompatibility,
    // and never resume a child if assignment or limit setup failed.
    Scratch scratch;Handle job(CreateJobObjectW(nullptr,nullptr));
    if(!scratch.make()||!job.ok())return Worker;
    std::vector<wchar_t> env;if(!decoder_environment(codec,scratch.root,env))return Invalid;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION lim{};
    lim.BasicLimitInformation.LimitFlags=JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE|JOB_OBJECT_LIMIT_ACTIVE_PROCESS|
        JOB_OBJECT_LIMIT_PROCESS_MEMORY|JOB_OBJECT_LIMIT_JOB_MEMORY|JOB_OBJECT_LIMIT_PROCESS_TIME;
    lim.BasicLimitInformation.ActiveProcessLimit=1;lim.BasicLimitInformation.PerProcessUserTimeLimit.QuadPart=150000000ll;
    lim.ProcessMemoryLimit=512ull<<20;lim.JobMemoryLimit=512ull<<20;
    if(!SetInformationJobObject(job.h,JobObjectExtendedLimitInformation,&lim,sizeof lim))return Worker;
    Handle cr,cw,pr,pw;
    if(!pipe(cr,pw,false)||!pipe(pr,cw,true))return Worker;
    SECURITY_ATTRIBUTES sa{sizeof sa,nullptr,TRUE};
    Handle nul(CreateFileW(L"NUL",GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,0,nullptr));
    HANDLE hs[]={cr.h,cw.h,nul.h};Attributes attrs;if(!nul.ok()||!attrs.init(hs,3))return Worker;
    STARTUPINFOEXW si{};si.StartupInfo.cb=sizeof si;si.StartupInfo.dwFlags=STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput=cr.h;si.StartupInfo.hStdOutput=cw.h;si.StartupInfo.hStdError=nul.h;si.lpAttributeList=attrs.list;
    // Absolute exe and freshly generated own directory, no shell or request filename.
    if(exe.find(L'"')!=std::wstring::npos||scratch.root.find(L'"')!=std::wstring::npos)return Worker;
    std::wstring line=L"\""+exe+L"\" --video-prep-child \""+scratch.root+L"\"";
    PROCESS_INFORMATION pi{};
    if(!CreateProcessW(exe.c_str(),line.data(),nullptr,nullptr,TRUE,CREATE_SUSPENDED|CREATE_NO_WINDOW|EXTENDED_STARTUPINFO_PRESENT|CREATE_UNICODE_ENVIRONMENT,
                       env.data(),scratch.root.c_str(),&si.StartupInfo,&pi))return Worker;
    Handle proc(pi.hProcess),thread(pi.hThread);
    BOOL member=FALSE; if(!AssignProcessToJobObject(job.h,proc.h)||!IsProcessInJob(proc.h,job.h,&member)||!member){TerminateProcess(proc.h,1);WaitForSingleObject(proc.h,INFINITE);return Worker;}
    cr.close();cw.close();nul.close();
    if(stopped()){TerminateJobObject(job.h,1);WaitForSingleObject(proc.h,INFINITE);return Cancelled;}
    if(ResumeThread(thread.h)==DWORD(-1)){TerminateJobObject(job.h,1);WaitForSingleObject(proc.h,INFINITE);return Worker;}
    thread.close();
    std::atomic<bool> bad{false};std::vector<uint8_t> response;
    const size_t cap=sizeof(Reply)+req.frames*16ull+uint64_t(req.rows)*4*1536*4;
    std::thread writer,reader;
    Status status=Worker;
    try {
        writer=std::thread([&]{if(!write_exact(pw.h,&req,sizeof req)||!write_exact(pw.h,bytes,req.bytes))bad=true;pw.close();});
        reader=std::thread([&]{
            uint8_t block[65536];DWORD got=0;
            while(ReadFile(pr.h,block,sizeof block,&got,nullptr)&&got){
                if(got>cap-response.size()){bad=true;break;}
                try{response.insert(response.end(),block,block+got);}catch(...){bad=true;break;}
            }
            pr.close();
        });
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(timeout_ms);
        for(;;){
            if(stopped()){status=Cancelled;break;}
            if(bad.load())break;
            if(std::chrono::steady_clock::now()>=deadline){status=Timeout;break;}
            const auto w=WaitForSingleObject(proc.h,20);
            if(w==WAIT_OBJECT_0){
                DWORD rc=1;if(GetExitCodeProcess(proc.h,&rc)&&rc==0)status=Ok;
                break;
            }
            if(w!=WAIT_TIMEOUT)break;
        }
    } catch(...){status=Worker;}
    if(status!=Ok)TerminateJobObject(job.h,1);
    WaitForSingleObject(proc.h,INFINITE);
    if(writer.joinable())writer.join();else pw.close();
    if(reader.joinable())reader.join();else pr.close();
    if(!scratch.clean())return Worker;
    if(status!=Ok)return status;
    if(stopped())return Cancelled;
    try{
        Prepared p;if(bad.load()||!parse(req,response,p))return Worker;
        if(p.header.status!=Ok)return (Status)p.header.status;
        out=std::move(p);return Ok;
    }catch(...){return Worker;}
}
Status run(const std::wstring& exe,const std::wstring& codec,const Request& req,const uint8_t* bytes,Prepared& out,const std::atomic<bool>& cancel,uint32_t timeout_ms,const std::function<bool()>& disconnected) {
    try{return run_impl(exe,codec,req,bytes,out,cancel,timeout_ms,disconnected);}
    catch(...){out=Prepared{};return Worker;}
}
#endif
}
