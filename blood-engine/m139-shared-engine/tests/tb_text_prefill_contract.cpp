#include "../src/tb_text_prefill.hpp"
#include "models/qwen4exp/cli/options.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include <cstdio>
#include <numeric>
#include <atomic>
#include <thread>
using namespace bb88_tb_text;
namespace qwen = basalt::models::qwen4exp;
static int checks=0;
static void check(bool ok) { ++checks; if(!ok) { std::fprintf(stderr,"FAIL %d\n",checks); std::abort(); } }
struct MockSession {
    const std::vector<int32_t>* ids{};
    std::vector<int32_t> read;
    int from=0, ends=0, calls=0;
    bool fault=false, refused=false, cancel_in_read=false, *cancel=nullptr;
    bool expect_others=false;
    void prefill_from(int64_t pos,bool pics) { check(pos==0 && !pics); ++from; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) {
        ++calls;
        const auto rem=(int64_t)ids->size()-1-r.pos;
        check(r.tokens==ids->data()+r.pos && r.pos==(int64_t)read.size());
        check(r.n_tokens>0 && r.n_tokens<=1024 && r.n_tokens<=rem);
        check(r.total_tokens==rem && r.rows_after==rem-r.n_tokens);
        check(r.more==(r.rows_after>0) && r.between==r.more);
        check(!r.beside && r.others==expect_others && !r.images && !r.n_images);
        check(r.tokens[r.total_tokens]==ids->back());
        if(cancel_in_read) { *cancel=true; check(r.stop()); return {}; }
        if(fault) return {basalt::model::Status::Error,"synthetic failure"};
        if(refused) return {basalt::model::Status::Refused,"synthetic room refusal"};
        read.insert(read.end(), r.tokens,r.tokens+r.n_tokens);
        return {};
    }
    void end_prompt() { ++ends; }
};
int main() {
    for(int slots: {1,2,4,8}) for(bool blood: {false,true}) {
        auto p=spec_plan(0,slots,blood,false,false,0,false,false);
        check(p.valid && p.requested==((slots>1&&!blood)?0:5) && p.given==(slots>1&&!blood));
        for(int n:{2,5,8}) {
            auto r=spec_plan(n,slots,blood,false,false,0,false,false);
            check(r.valid && r.requested==n && !r.given);
            auto g=spec_plan(n,slots,blood,true,true,4,true,true);
            check(g.valid && g.requested==n && g.given);
        }
        check(!spec_plan(1,slots,blood,false,false,0,false,false).valid);
    }
    check(!spec_plan(0,4,false,true,false,0,false,false).valid);
    check(!spec_plan(0,4,false,false,true,0,false,false).valid);
    check(!spec_plan(0,4,false,false,false,4,false,false).valid);
    check(!spec_plan(0,4,false,false,false,0,true,false).valid);
    // Actual stock resolver/normalizer compiled from options.cpp, not copied.
    for(bool native:{false,true}) {
        auto p=spec_plan(0,native?4:1,false,false,false,0,false,false);
        qwen::Options o;
        o.spec=p.requested; o.spec_given=p.given; o.serve=true;
        o.dflash2="synthetic"; o.mtp="synthetic"; o.suffix_draft=3;
        check(!qwen::cli::resolve_model_options(o,false));
        check(o.spec==(native?0:8));
        check(qwen::cli::normalize_speculation_options(o)==native);
        check(native ? (o.spec==1 && o.mtp.empty() && o.dflash2.empty() && o.suffix_draft==0) :
                       (o.spec>=2 && !o.dflash2.empty() && o.suffix_draft>0));
    }
    for(int n:{1,2,65,66,195,1025,1026,2049}) {
        std::vector<int32_t> ids(n); std::iota(ids.begin(),ids.end(),100);
        int64_t pos=0,rem=n-1;
        check(start(true,false,1,pos,rem,64)==(n>65));
        check(!start(true,true,1,pos,rem,64));
        check(!start(true,false,4,pos,rem,64));
        check(!start(false,false,1,pos,rem,64));
        if(n<=65) continue;
        ReadState state;
        MockSession sess; sess.ids=&ids;
        for (;;) {
            sess.expect_others=pos>0;
            auto t=step(sess,state,ids,pos,rem,1024,sess.expect_others,[]{return false;});
            if(t.status==Status::Done) break;
            check(t.status==Status::More && state.open && pos>0 && rem>0);
        }
        check(pos==n-1 && rem==0 && sess.read==std::vector<int32_t>(ids.begin(),ids.end()-1));
        check(ids[pos]==ids.back() && sess.from==1 && sess.ends==1 && !state.open);
        check(sess.calls==(n-1+1023)/1024);
        close(sess,state); check(sess.ends==1);
    }
    for(int mode:{0,1,2,3}) {
        std::vector<int32_t> ids(1026); std::iota(ids.begin(),ids.end(),500);
        int64_t pos=0,rem=1025; ReadState state; MockSession sess; sess.ids=&ids; bool cancel=false;
        sess.cancel=&cancel;
        if(mode==0) cancel=true;
        if(mode==1) sess.cancel_in_read=true;
        if(mode==2) sess.fault=true;
        if(mode==3) {
            check(step(sess,state,ids,pos,rem,1024,false,[&]{return cancel;}).status==Status::More);
            check(pos==1024 && rem==1 && state.open);
            cancel=true;
        }
        auto t=step(sess,state,ids,pos,rem,1024,false,[&]{return cancel;});
        check(t.status==(mode==2?Status::Failed:Status::Cancelled) && !state.open);
        check(sess.ends==(mode==0?0:1) && pos==(mode==3?1024:0));
        close(sess,state); check(sess.ends==(mode==0?0:1));
        pos=0; rem=1025; sess.read.clear(); sess.cancel_in_read=sess.fault=cancel=false; sess.from=sess.ends=sess.calls=0;
        check(step(sess,state,ids,pos,rem,1024,false,[&]{return cancel;}).status==Status::More);
        check(step(sess,state,ids,pos,rem,1024,false,[&]{return cancel;}).status==Status::Done);
        check(sess.from==1 && sess.ends==1 && pos==1025 && rem==0);
    }
    // Exact shared actual state consumer: refusal terminalizes only its owner,
    // true fatal error terminalizes every remaining running slot once; prior
    // terminal and undrained owned rings remain byte-identical.
    struct Slot {
        int state=1;
        bool in_prefill=true;
        ReadState stock_text_read, vision_read;
        std::vector<int32_t> ring{7,8};
    };
    std::vector<int32_t> longids(1026); std::iota(longids.begin(),longids.end(),700);
    Slot slots[4]; MockSession sess[4]; std::atomic<int> active{4};
    for(auto& x:sess) x.ids=&longids;
    int64_t pos0=0,rem0=1025,pos1=0,rem1=1025;
    sess[0].refused=true;
    auto declined=step(sess[0],slots[0].stock_text_read,longids,pos0,rem0,1024,false,[]{return false;});
    check(declined.status==Status::Refused && pos0==0 && rem0==1025);
    check(terminalize(sess[0],slots[0],active,4));
    check(slots[0].state==4 && !slots[0].in_prefill && active==3 && sess[0].ends==1);
    check(slots[1].state==1 && slots[2].state==1 && slots[3].state==1);
    // Rebind after the refused terminal is drained (no fatal worker shutdown).
    slots[0].ring.clear(); slots[0].state=1; slots[0].in_prefill=true; ++active;
    sess[0].refused=false;
    check(step(sess[0],slots[0].stock_text_read,longids,pos0,rem0,1024,false,[]{return false;}).status==Status::More);
    check(step(sess[1],slots[1].stock_text_read,longids,pos1,rem1,1024,false,[]{return false;}).status==Status::More);
    // A prior normal terminal remains successful; its ring is still drainable.
    check(terminalize(sess[2],slots[2],active,2));
    sess[0].fault=true;
    check(step(sess[0],slots[0].stock_text_read,longids,pos0,rem0,1024,false,[]{return false;}).status==Status::Failed);
    check(terminalize(sess[0],slots[0],active,5));
    for(int i=0;i<4;++i) terminalize(sess[i],slots[i],active,5);
    check(active==0 && slots[0].state==5 && slots[1].state==5 && slots[2].state==2 && slots[3].state==5);
    check(sess[0].ends==2 && sess[1].ends==1 && sess[2].ends==0 && sess[3].ends==0);
    for(int i=0;i<4;++i) {
        check(!terminalize(sess[i],slots[i],active,3));
        check(!slots[i].stock_text_read.open && !slots[i].in_prefill);
        check(i==0 ? slots[i].ring.empty() : slots[i].ring==std::vector<int32_t>({7,8}));
    }
    check(active==0);
    // Shutdown racing the pass end: repeatedly terminalizing the same read
    // cannot return its loan twice or decrement the active count twice.
    Slot quit_slot; MockSession quit_session; quit_session.ids=&longids; std::atomic<int> quitting{1};
    int64_t qp=0,qr=1025;
    check(step(quit_session,quit_slot.stock_text_read,longids,qp,qr,1024,false,[]{return false;}).status==Status::More);
    check(terminalize(quit_session,quit_slot,quitting,3));
    check(!terminalize(quit_session,quit_slot,quitting,3));
    check(quit_session.ends==1 && quitting==0 && quit_slot.state==3 && !quit_slot.stock_text_read.open);
    // Vision loan uses the same terminal lifecycle, including cancel after
    // GENI was cleared and true errors vs per-slot room refusal.
    for(int terminal:{3,4,5}) {
        Slot image_slot;
        MockSession image_session; std::atomic<int> image_active{1};
        image_slot.vision_read.open=true;
        check(terminalize(image_session,image_slot,image_active,terminal));
        check(image_active==0 && image_slot.state==terminal && !image_slot.vision_read.open &&
              !image_slot.in_prefill && image_session.ends==1);
        check(!terminalize(image_session,image_slot,image_active,terminal) && image_session.ends==1);
        check(image_slot.ring==std::vector<int32_t>({7,8}));
    }
    // Actual producer code, full 4096 ring no byte overwrite even on quit;
    // after a drain it writes exactly one token in the freed wraparound cell.
    struct Ring { int ring_head=13, ring_count=4096; int32_t ring[4096]; } ring;
    std::fill(std::begin(ring.ring),std::end(ring.ring),123);
    const auto original=std::vector<int32_t>(std::begin(ring.ring),std::end(ring.ring));
    check(publish_ring(ring,4096,456,false)==RingAction::Wait && ring.ring_count==4096);
    check(publish_ring(ring,4096,456,true)==RingAction::Quit && ring.ring_count==4096);
    check(std::equal(original.begin(),original.end(),std::begin(ring.ring)));
    ring.ring_head=14; ring.ring_count=4095;
    check(publish_ring(ring,4096,456,false)==RingAction::Published && ring.ring_count==4096 && ring.ring[13]==456);
    auto after=std::vector<int32_t>(std::begin(ring.ring),std::end(ring.ring));
    check(std::count(after.begin(),after.end(),456)==1);
    ring.ring_count=4097;
    check(publish_ring(ring,4096,999,false)==RingAction::Invalid && ring.ring_count==4097);
    check(std::equal(after.begin(),after.end(),std::begin(ring.ring)));
    ring.ring_count=4095;
    check(publish_ring(ring,4096,999,true)==RingAction::Quit && ring.ring_count==4095);
    check(std::equal(after.begin(),after.end(),std::begin(ring.ring)));
    ring.ring_head=-1;
    check(publish_ring(ring,4096,999,false)==RingAction::Invalid && ring.ring_count==4095);
    // Deterministically lose the exact quit notify: the predicate observes
    // false, a concurrent closer stores quit and notifies while the worker
    // still holds its pass lock, then the stale predicate returns false. The
    // same actual bounded wait used by both loop branches must return anyway.
    for(int mode:{0,1}) {
        std::mutex lock;
        std::condition_variable cv;
        std::atomic<int> phase{0};
        std::atomic<bool> quit{false};
        std::atomic<int> active_slots{0};
        ring.ring_head=14; ring.ring_count=4096;
        check(mode==0 || publish_ring(ring,4096,999,false)==RingAction::Wait);
        std::thread closer([&] {
            while(phase.load(std::memory_order_acquire)!=1) std::this_thread::yield();
            quit.store(true,std::memory_order_release);
            cv.notify_all(); // deliberately no acquisition of lock, matching release
            phase.store(2,std::memory_order_release);
        });
        std::unique_lock<std::mutex> g(lock);
        bool first=true;
        int predicates=0;
        auto begin=std::chrono::steady_clock::now();
        bool ready=wait_for_progress(cv,g,[&] {
            ++predicates;
            const bool observed=quit.load(std::memory_order_acquire) ||
                                (mode==0 ? active_slots.load()>0 : ring.ring_count!=4096);
            if(first) {
                first=false;
                check(!observed);
                phase.store(1,std::memory_order_release);
                while(phase.load(std::memory_order_acquire)!=2) std::this_thread::yield();
            }
            return observed; // deliberately stale false on first invocation
        });
        auto elapsed=std::chrono::steady_clock::now()-begin;
        closer.join();
        check(ready && predicates>=2 && quit.load() && g.owns_lock());
        check(elapsed<std::chrono::seconds(2));
        if(mode==1) {
            check(publish_ring(ring,4096,999,quit.load())==RingAction::Quit && ring.ring_count==4096);
            check(std::equal(after.begin(),after.end(),std::begin(ring.ring)));
        }
    }
    // Ordinary readiness already present remains immediate (no forced sleep).
    {
        std::mutex lock; std::condition_variable cv;
        std::unique_lock<std::mutex> g(lock);
        check(wait_for_progress(cv,g,[]{return true;}) && g.owns_lock());
        check(!wait_for_progress(cv,g,[]{return false;}) && g.owns_lock());
    }
    // Actual shared native host-lock/handoff protocol. The owner below runs
    // single-row passes with no artificial sleep: three queued real threads
    // must be admitted before the first short request is exhausted.
    {
        std::mutex m; std::condition_variable cv; HostHandoff h;
        std::atomic<bool> quit{false}, launch{false};
        std::atomic<int> ready{0}, bad{0}, active{1};
        int global=1;
        struct FastSlot {
            int state=0, ring_head=0, ring_count=0, produced=0;
            bool in_prefill=false, cancelled=false;
            ReadState stock_text_read,vision_read;
            int32_t ring[256]{};
        };
        FastSlot slots[4]; MockSession sessions[4];
        slots[0].state=1;
        {
            HostLock unblocked(m,cv,&h);
            check(unblocked.owns_lock() && h.announced.load()==0 && h.completed.load()==0);
            unblocked.unlock();
            check(!unblocked.owns_lock() && h.completed.load()==0);
        }
        // Actual readiness is read under this same mutex before each admission.
        std::thread clients[3];
        for(int i=1;i<4;++i)clients[i-1]=std::thread([&,i]{
            {
                HostLock read(m,cv,&h);
                if(global!=1||!read.owns_lock())++bad;
            }
            ++ready;
            while(!launch.load(std::memory_order_acquire))std::this_thread::yield();
            HostLock enqueue(m,cv,&h);
            if(global!=1||slots[i].state!=0)++bad;
            else{slots[i].state=1;++active;}
        });
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(3);
        while(ready.load()!=3&&std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
        check(ready==3&&bad==0);
        std::unique_lock<std::mutex> g(m);
        const uint64_t base=h.announced.load();
        launch.store(true,std::memory_order_release);
        while(h.announced.load()<base+3&&std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
        check(h.announced.load()==base+3);
        int width_max=0,passes=0; bool publish_ok=true;
        for(;passes<32;++passes){
            h.before_pass(cv,g,[&]{return quit.load();});
            int width=0;
            for(int i=0;i<4;++i)if(slots[i].state==1){
                ++width;
                publish_ok=publish_ok && publish_ring(slots[i],256,1000*i+slots[i].produced,false)==RingAction::Published;
                ++slots[i].produced;
            }
            width_max=std::max(width_max,width);
            if(width_max==4)break;
            g.unlock();g.lock(); // same native pass ownership boundary
        }
        check(publish_ok&&width_max==4&&passes<32&&active==4);
        g.unlock();for(auto& c:clients)c.join();g.lock();
        check(bad==0&&h.announced.load()==h.completed.load());
        // A true contended cancel operation gets ownership between passes.
        auto before=h.announced.load();
        std::thread cancel([&]{
            HostLock op(m,cv,&h);
            slots[1].cancelled=true;
        });
        while(h.announced.load()==before&&std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
        check(h.announced.load()>before);
        h.before_pass(cv,g,[&]{return quit.load();});
        check(slots[1].cancelled&&terminalize(sessions[1],slots[1],active,3)&&active==3);
        g.unlock();cancel.join();g.lock();
        for(int i:{0,2,3}){
            check(publish_ring(slots[i],256,1000*i+slots[i].produced,false)==RingAction::Published);
            ++slots[i].produced;
        }
        // Poll and replacement both take the actual mailbox lock; ring must
        // be drained and previously terminal before the slot can be rebound.
        before=h.announced.load();
        std::thread replacement([&]{
            {
                HostLock poll(m,cv,&h);
                if(slots[1].state!=3||slots[1].ring_count<=0)++bad;
                for(int j=0;j<slots[1].ring_count;++j)if(slots[1].ring[j]!=1000+j)++bad;
                slots[1].ring_count=0;slots[1].ring_head=0;
            }
            {
                HostLock enqueue(m,cv,&h);
                if(global!=1||slots[1].state!=3||slots[1].ring_count!=0)++bad;
                else{slots[1].state=1;slots[1].produced=0;slots[1].cancelled=false;++active;}
            }
        });
        while(h.announced.load()==before&&std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
        check(h.announced.load()>before);
        h.before_pass(cv,g,[&]{return quit.load();});
        g.unlock();replacement.join();g.lock();
        check(bad==0&&active==4&&slots[1].state==1);
        // Fatal state is published under the owner lock before a queued
        // readiness/admission operation gets access. No live slot is stranded.
        before=h.announced.load();
        std::atomic<int> rejected{0};
        std::thread refused([&]{
            HostLock access(m,cv,&h);
            if(global!=1)++rejected;else ++bad;
        });
        while(h.announced.load()==before&&std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
        check(h.announced.load()>before);
        global=5;
        for(int i=0;i<4;++i)terminalize(sessions[i],slots[i],active,5);
        h.before_pass(cv,g,[&]{return quit.load();});
        g.unlock();refused.join();g.lock();
        check(active==0&&rejected==1&&bad==0);
        check(h.announced.load()==h.completed.load());
        for(auto& sl:slots)check(sl.state==5);
        // Shutdown can occur while an actual host operation is queued. The
        // stop predicate allows the owner out even before that host finishes.
        before=h.announced.load();
        std::thread late([&]{
            HostLock access(m,cv,&h);
            if(quit.load()&&global!=1)++rejected;else ++bad;
        });
        while(h.announced.load()==before&&std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
        check(h.announced.load()>before);
        quit.store(true,std::memory_order_release);cv.notify_all();
        check(h.before_pass(cv,g,[&]{return quit.load();})&&g.owns_lock());
        g.unlock();late.join();
        check(rejected==2&&bad==0&&active==0&&h.announced.load()==h.completed.load());
    }
    // A continually replenished set of real host readers must not starve the
    // simulated device owner: one completed operation is sufficient per pass.
    {
        std::mutex m; std::condition_variable cv; HostHandoff h;
        std::atomic<bool> stop{false};std::atomic<int> reads{0};
        std::thread pollers[4];
        for(auto& t:pollers)t=std::thread([&]{
            while(!stop.load(std::memory_order_acquire)){
                HostLock op(m,cv,&h);++reads;
            }
        });
        int passes=0;
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
        while(reads.load()==0&&std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
        for(;passes<64&&std::chrono::steady_clock::now()<deadline;++passes){
            std::unique_lock<std::mutex> g(m);
            h.before_pass(cv,g,[&]{return stop.load();});
        }
        stop.store(true,std::memory_order_release);cv.notify_all();
        for(auto& t:pollers)t.join();
        check(passes==64&&reads>0&&h.announced.load()==h.completed.load());
    }
    std::vector<int32_t> ids={1,2,3};
    for(int mode=0;mode<4;++mode) {
        int64_t pos=mode==0?-1:0,rem=mode==1?3:2,cap=mode==2?0:1024;
        ReadState state; MockSession sess; sess.ids=&ids;
        if(mode==3) {pos=1; rem=1;}
        check(step(sess,state,ids,pos,rem,cap,false,[]{return false;}).status==Status::Failed);
        check(sess.from==0 && sess.ends==0 && sess.calls==0);
    }
    check(token_hash({1,2,3})==0xfd1f0f4381eb0395ULL);
    check(token_hash({3,2,1})!=token_hash({1,2,3}));
    std::printf("PASS %d actual policy/stock options/native PrefillRequest contract checks\n",checks);
}
