#pragma once
#include "basalt/model/adapter.hpp"
#include "bb88_video_prepare.hpp"
#include "basalt/vision/preprocess.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

// One bounded image owned by the existing device worker. No user paths,
// new CUDA operations, or caller-owned pointers cross the mailbox.
namespace bb88_dynamic_image {
constexpr uint64_t version=1, max_input=337500, max_rows=4096, width=2048;
constexpr uint64_t max_blob=20+max_rows*width*4;
enum class Phase { Idle, Queued, Running, Ready, Abandoned };
// Private numeric proof only. The HTTP transport independently checks the
// configured API key before dispatch. No key value, prompt, token, image or
// output bytes are logged. At most the first 16 tickets per bridge may trace.
inline bool proof_enabled(uint64_t ticket) noexcept {
    const auto one=[](const char* name){const char* v=std::getenv(name);return v&&std::strcmp(v,"1")==0;};
    if(!ticket||ticket>16||!one("BLOOD_Q4_RESPONSES_IMAGE_PROOF")||
       !one("BLOOD_Q4_RESPONSES_IMAGE_ACTIVE_PEERS")||!one("BLOOD_BB88_REAL_AUTH"))return false;
    const char* key=std::getenv("BLOOD_M89_API_KEY");
    return key&&key[0]&&std::strlen(key)<=1024;
}
// A stage is 0=not reached, 1=entered, 2=success, 3=returned failure.
// Exceptions leave the stage entered, never a false-success receipt.
struct ActiveProof {
    unsigned boundary=0, encoded=0, cleanup=0;
    uint64_t ticket=0, active=0, mask=0, produced=0;
};
// Numeric a/b/c fields by event: submit=active/slots/0,
// begin=actual active holds/slot mask/produced total; consume=rc/bytes/phase;
// abandon=before/after/reserved; queued_quit=0/0/0. Phase follows enum above.
// done bytes are validated encoder bytes, not necessarily delivered (abandon).
inline void proof_event(const char* event,uint64_t ticket,uint64_t a,uint64_t b,uint64_t c) noexcept {
    if(!proof_enabled(ticket))return;
    std::fprintf(stderr,"bb88 active-image proof event=%s ticket=%llu a=%llu b=%llu c=%llu\n",
        event,(unsigned long long)ticket,(unsigned long long)a,(unsigned long long)b,(unsigned long long)c);
    std::fflush(stderr);
}
inline void proof_done(const ActiveProof& p,int rc,bool fatal,uint64_t bytes,Phase before,Phase after) noexcept {
    if(!proof_enabled(p.ticket))return;
    std::fprintf(stderr,"bb88 active-image proof event=done ticket=%llu active=%llu boundary=%u encode=%u checked_cleanup=%u rc=%d fatal=%d bytes=%llu before=%d after=%d\n",
        (unsigned long long)p.ticket,(unsigned long long)p.active,p.boundary,p.encoded,p.cleanup,rc,(int)fatal,
        (unsigned long long)bytes,(int)before,(int)after);
    std::fflush(stderr);
}
struct Box {
    Phase phase=Phase::Idle;
    std::vector<uint8_t> input, output;
    bb88_video_prepare::Request video_request{};
    bb88_video_prepare::Prepared video;
    std::vector<double> times;
    uint64_t cap=0;
    int rc=1;
    bool reserved() const { return phase!=Phase::Idle; }
    void clear() { phase=Phase::Idle;input.clear();output.clear();video={};times.clear();cap=0;rc=1; }
    bool submit(const uint8_t* p,uint64_t n,uint64_t limit) {
        if(reserved())return false;
        input.assign(p,p+n);cap=limit;rc=1;phase=Phase::Queued;return true;
    }
    bool submit_video(const bb88_video_prepare::Request& req,bb88_video_prepare::Prepared&& prepared,uint64_t limit) {
        if(reserved())return false;
        video_request=req;video=std::move(prepared);cap=limit;rc=1;phase=Phase::Queued;return true;
    }
    std::vector<uint8_t> take() {phase=Phase::Running;return std::move(input);}
    void abandon() {if(phase==Phase::Running)phase=Phase::Abandoned;else if(phase==Phase::Queued||phase==Phase::Ready)clear();}
    void complete(std::vector<uint8_t>&& bytes,int code,bool quit) {
        if(phase==Phase::Abandoned||quit){clear();return;}
        if(phase!=Phase::Running){clear();return;}
        output=std::move(bytes);rc=code;phase=Phase::Ready;
    }
    int consume(uint8_t* out,uint64_t limit,uint64_t& got,bool failed) {
        got=0;if(phase!=Phase::Ready)return 1;
        int code=rc;
        if(code==0&&!failed&&output.size()>=20&&output.size()<=limit){std::memcpy(out,output.data(),output.size());got=output.size();}
        else if(code==0)code=1;
        clear();return code;
    }
};
template<class Slots>
bool idle_slots(const Slots& slots) {
    for(const auto& sl:slots)if(sl->state==1||sl->ring_count!=0||sl->stock_text_read.open||sl->vision_read.open)return false;
    return true;
}
inline bool bounded_input(const uint8_t* p,uint64_t n,uint64_t cap) {
    if(!p||n<8||n>max_input||cap<20+64*width*4||cap>max_blob||(cap-20)%(width*4))return false;
    const uint8_t png[]={137,80,78,71,13,10,26,10};
    if(std::memcmp(p,png,8)!=0&&!(p[0]==255&&p[1]==216&&p[2]==255))return false;
    basalt::vision::Size sz;std::string err;
    if(!basalt::vision::image_dimensions(p,(size_t)n,sz,err,1048576))return false;
    // This conservative stock processor fit (without dynamic cache shrink) is
    // an upper bound on the actual native canvas. Reject before GPU encoding
    // rather than allocating a larger image than the admitted context can fit.
    basalt::vision::Geometry geometry;geometry.max_tokens=16384;
    const auto fit=basalt::vision::fit_size(sz.w,sz.h,geometry);
    const uint64_t rows=uint64_t(fit.w/32)*uint64_t(fit.h/32);
    return rows>=1 && rows<=max_rows && rows<=(cap-20)/(width*4);
}
struct Result { int rc=1; bool fatal=false; std::vector<uint8_t> blob; };
// Actual stock session method dispatch, with its stock loan ownership bracket.
// A failure of images_done is fatal: never publish bytes or admit another request.
template<class Session,class Finish>
Result encode_with_cleanup(Session& session,const std::vector<basalt::model::ModelSession::ImageKvHold>& holds,
              const std::vector<uint8_t>& input,uint64_t cap,Finish finish,ActiveProof* proof=nullptr) {
    Result out;
    if(!bounded_input(input.data(),input.size(),cap)) {out.rc=5;return out;}
    struct Cleanup {
        Finish& cleanup; bool done=false;
        ~Cleanup() noexcept { if(!done)try{cleanup();}catch(...){} }
        bool finish() noexcept {done=true;try{return cleanup();}catch(...){return false;}}
    } cleanup{finish};
    std::vector<float> rows; int n=0; basalt::model::ImageGrid grid{};
    try {
        session.images_begin(holds);
        if(proof)proof->encoded=1;
        auto er=session.encode_image(input.data(),input.size(),rows,n,grid);
        if(proof)proof->encoded=er.ok()?2:3;
        if(!cleanup.finish()){out.fatal=true;return out;}
        if(!er.ok()){out.rc=5;return out;}
        if(n<=0||(uint64_t)n>max_rows||grid.nx<=0||grid.ny<=0||
           uint64_t(grid.nx)*uint64_t(grid.ny)!=(uint64_t)n||
           rows.size()!=uint64_t(n)*width||rows.size()>(cap-20)/4||
           !std::all_of(rows.begin(),rows.end(),[](float v){return std::isfinite(v);})) {out.rc=5;return out;}
        const int32_t hdr[]={0x31455653,n,grid.nx,grid.ny,(int32_t)width};
        out.blob.resize(20+rows.size()*4);
        std::memcpy(out.blob.data(),hdr,20);std::memcpy(out.blob.data()+20,rows.data(),rows.size()*4);
        out.rc=0;return out;
    } catch(...) {out.fatal=true;if(!cleanup.done)cleanup.finish();return out;}
}
template<class Session>
Result encode(Session& session,const std::vector<basalt::model::ModelSession::ImageKvHold>& holds,
              const std::vector<uint8_t>& input,uint64_t cap) {
    return encode_with_cleanup(session,holds,input,cap,[&]{session.images_done();return true;});
}
template<class Session>
Result encode_active(Session& session,const std::vector<basalt::model::ModelSession::ImageKvHold>& holds,
                     const std::vector<uint8_t>& input,uint64_t cap,ActiveProof* proof=nullptr) {
    if(proof)proof->boundary=1;
    const auto ready=session.image_peer_boundary();
    if(proof)proof->boundary=ready.ok()?2:3;
    if(!ready.ok())return {ready.status==basalt::model::Status::Refused?5:1,ready.status!=basalt::model::Status::Refused,{}};
    return encode_with_cleanup(session,holds,input,cap,[&]{
        if(proof)proof->cleanup=1;
        const bool ok=session.images_done_checked().ok();
        if(proof)proof->cleanup=ok?2:3;
        return ok;
    },proof);
}
template<class Slots>
bool decode_boundary(const Slots& slots) {
    for(const auto& sl:slots)if(sl->state==1&&(sl->in_prefill||sl->stock_text_read.open||sl->vision_read.open))return false;
    return true;
}
}
