#include "bb88_dynamic_image.hpp"
#include <cassert>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <thread>
#include <mutex>
#include <condition_variable>
using namespace bb88_dynamic_image;
using Hold=basalt::model::ModelSession::ImageKvHold;
struct Session {
    int mode=0;std::vector<int> calls;std::vector<Hold> actual;
    void images_begin(const std::vector<Hold>& h){calls.push_back(1);actual=h;if(mode==1)throw 1;}
    basalt::model::Result encode_image(const uint8_t*,size_t,std::vector<float>& rows,int& n,basalt::model::ImageGrid& grid){
        calls.push_back(2);if(mode==2)throw 2;if(mode==3)return {basalt::model::Status::Refused,"controlled"};
        n=64;grid={8,8,256,256};rows.resize(64*width,1.25f);
        if(mode==5)rows[7]=std::numeric_limits<float>::quiet_NaN();
        if(mode==6)grid.nx=9;if(mode==7)rows.pop_back();if(mode==8)n=-1;
        return {};
    }
    void images_done(){calls.push_back(3);if(mode==4)throw 4;}
};
struct Slot{int state=0,ring_count=0;struct {bool open=false;} stock_text_read,vision_read;};
int main(int argc,char** argv){
    if(argc!=2)return 2;std::ifstream f(argv[1],std::ios::binary);std::vector<uint8_t> img((std::istreambuf_iterator<char>(f)),{});
    int checks=0;auto ck=[&](bool x){++checks;if(!x){std::cerr<<"FAIL "<<checks<<"\n";std::exit(1);}};
    const uint64_t cap=20+64*width*4;ck(bounded_input(img.data(),img.size(),cap));
    ck(!bounded_input(img.data(),img.size(),cap-1));ck(!bounded_input(img.data(),img.size(),cap-8192));ck(!bounded_input(img.data(),img.size(),max_blob+1));ck(!bounded_input(img.data(),5,cap));ck(!bounded_input(nullptr,img.size(),cap));
    auto bad=img;bad[0]=0;ck(!bounded_input(bad.data(),bad.size(),cap));
    std::vector<Hold> holds{{84,false},{300,false},{0,false},{0,false}};
    Session good;auto result=encode(good,holds,img,cap);ck(result.rc==0&&!result.fatal);ck(good.calls==std::vector<int>({1,2,3}));ck(good.actual.size()==4&&good.actual[1].positions==300);ck(result.blob.size()==cap);
    int32_t hdr[5];std::memcpy(hdr,result.blob.data(),20);ck(hdr[0]==0x31455653&&hdr[1]==64&&hdr[2]==8&&hdr[3]==8&&hdr[4]==2048);
    float fv;std::memcpy(&fv,result.blob.data()+20,4);ck(fv==1.25f);
    for(int mode=1;mode<=8;++mode){Session s;s.mode=mode;auto fail=encode(s,holds,img,cap);ck(fail.rc!=0&&fail.blob.empty());ck(s.calls== (mode==1?std::vector<int>({1,3}):std::vector<int>({1,2,3})));ck(fail.fatal==(mode==1||mode==2||mode==4));}
    Session no;ck(encode(no,holds,bad,cap).rc==5&&no.calls.empty());
    std::vector<std::unique_ptr<Slot>> slots;for(int i=0;i<4;i++)slots.push_back(std::make_unique<Slot>());ck(idle_slots(slots));
    for(int i=0;i<4;i++){slots[i]->state=1;ck(!idle_slots(slots));slots[i]->state=2;slots[i]->ring_count=1;ck(!idle_slots(slots));slots[i]->ring_count=0;slots[i]->stock_text_read.open=true;ck(!idle_slots(slots));slots[i]->stock_text_read.open=false;slots[i]->vision_read.open=true;ck(!idle_slots(slots));slots[i]->vision_read.open=false;ck(idle_slots(slots));}
    Box b;ck(!b.reserved());ck(b.submit(img.data(),img.size(),cap));ck(!b.submit(img.data(),img.size(),cap));auto original=img;img[0]=0;auto data=b.take();ck(data==original&&b.phase==Phase::Running);b.abandon();ck(b.reserved()&&b.phase==Phase::Abandoned);ck(!b.submit(data.data(),data.size(),cap));b.complete(std::move(result.blob),0,false);ck(!b.reserved());
    ck(b.submit(data.data(),data.size(),cap));b.abandon();ck(!b.reserved());
    ck(b.submit(data.data(),data.size(),cap));auto copied=b.take();ck(copied==data);Session s;auto e=encode(s,holds,copied,cap);b.complete(std::move(e.blob),e.rc,false);ck(b.phase==Phase::Ready&&b.reserved());std::vector<uint8_t> out(cap+4,0xAB);uint64_t got=9;ck(b.consume(out.data(),cap,got,false)==0&&got==cap&&!b.reserved());ck(out[cap]==0xAB&&out[cap+3]==0xAB);
    for(int mode=0;mode<3;++mode){ck(b.submit(data.data(),data.size(),cap));b.take();b.complete(std::vector<uint8_t>(cap,1),mode==1?5:0,mode==2);std::fill(out.begin(),out.end(),0xCD);got=9;ck(b.consume(out.data(),cap-1,got,mode==0)!=0&&got==0&&out[0]==0xCD);ck(!b.reserved());}
    // Real host/worker condition scheduling around the SAME Box operations.
    for(int i=0;i<20;++i){std::mutex m;std::condition_variable cv;Box q;bool entered=false,release=false;std::thread worker([&]{std::unique_lock<std::mutex> lock(m);cv.wait(lock,[&]{return q.phase==Phase::Queued;});auto owned=q.take();entered=true;cv.notify_all();cv.wait(lock,[&]{return release;});lock.unlock();Session ws;auto x=encode(ws,holds,owned,cap);lock.lock();q.complete(std::move(x.blob),x.rc,false);cv.notify_all();});{std::unique_lock<std::mutex> lock(m);ck(q.submit(data.data(),data.size(),cap));cv.notify_all();cv.wait(lock,[&]{return entered;});ck(q.reserved()&&q.phase==Phase::Running);q.abandon();ck(!q.submit(data.data(),data.size(),cap));release=true;cv.notify_all();cv.wait(lock,[&]{return !q.reserved();});}worker.join();ck(q.phase==Phase::Idle);}
    std::cout<<"dynamic image owner controlled CPU "<<checks<<"/"<<checks<<" PASS\n";
}
