#pragma once
#include "bb88_video_prepare.hpp"
#include "bb88_dynamic_image.hpp"

// Actual stock temporal-patch owner. Prepared bytes come only from the
// validated CPU child, never from an untrusted public tensor endpoint.
namespace bb88_video_device {
using bb88_video_prepare::Prepared;
using bb88_video_prepare::Request;
constexpr uint64_t width=2048, max_blob=8*20+bb88_video_prepare::max_rows*width*4;
struct Result { int rc=1; bool fatal=false;std::vector<uint8_t> blob;std::vector<double> times; };
template<class Session>
Result encode(Session& session,const std::vector<basalt::model::ModelSession::ImageKvHold>& holds,
              const Request& request,const Prepared& video,uint64_t cap) {
    Result result;
    if(!session.reads_patches()||!bb88_video_prepare::valid(request,video)){result.rc=5;return result;}
    const auto& h=video.header;
    const uint64_t bytes=uint64_t(h.groups)*(20+uint64_t(h.rows_per_group)*width*4);
    if(bytes>cap||bytes>max_blob){result.rc=5;return result;}
    struct Cleanup {
        Session& session; bool done=false;
        ~Cleanup() noexcept {if(!done)try{(void)session.images_done_checked();}catch(...){}}
        bool finish() noexcept {done=true;try{return session.images_done_checked().ok();}catch(...){return false;}}
    } cleanup{session};
    try {
        // No partial GENI publication, even if a later group or cleanup fails.
        std::vector<uint8_t> blob;blob.reserve((size_t)bytes);
        session.images_begin(holds);
        const size_t per=video.patches.size()/h.groups;
        bool ok=true;
        for(uint32_t g=0;g<h.groups;++g){
            const std::vector<float> part(video.patches.begin()+g*per,video.patches.begin()+(g+1)*per);
            std::vector<float> rows;
            if(!session.encode_patches(part,(int)h.width,(int)h.height,rows).ok()||
               rows.size()!=uint64_t(h.rows_per_group)*width||
               !std::all_of(rows.begin(),rows.end(),[](float v){return std::isfinite(v);})){ok=false;break;}
            const int32_t hdr[]={0x31455653,(int32_t)h.rows_per_group,(int32_t)(h.width/32),(int32_t)(h.height/32),(int32_t)width};
            const auto start=blob.size();blob.resize(start+20+rows.size()*4);
            std::memcpy(blob.data()+start,hdr,20);std::memcpy(blob.data()+start+20,rows.data(),rows.size()*4);
        }
        if(!cleanup.finish()){result.fatal=true;return result;}
        if(!ok||blob.size()!=bytes){result.rc=5;return result;}
        result.times=video.times;result.blob=std::move(blob);result.rc=0;return result;
    } catch(...) {result.fatal=true;if(!cleanup.done)cleanup.finish();return result;}
}
}
