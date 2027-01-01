"""Private fault seams in actual DirectFile TU; production source stays intact."""
import sys
from pathlib import Path
source=Path(sys.argv[1]).read_text(encoding='utf8')
head="""#include <atomic>
#include <cstdlib>
#include <cstring>
std::atomic<int> m325_partial_hits{0},m325_wait_hits{0};
"""
s=head+source
fn="size_t DirectFile::submit_batch(const ReadRequest* reqs, size_t count, std::string& err) {"
assert s.count(fn)==1
s=s.replace(fn,fn+"""
    if (const char* fault=std::getenv("SOL_M325_IO_FAULT");
        fault && std::strcmp(fault,"partial")==0 && count>1 && m325_partial_hits.load()==0) {
        ++m325_partial_hits;
        count=1; // real OS queues exactly the first request
    }
""",1)
fn="int DirectFile::wait(Completion* out, int max, int timeout_ms) {"
assert s.count(fn)==1
s=s.replace(fn,fn+"""
    if (const char* fault=std::getenv("SOL_M325_IO_FAULT");
        fault && std::strcmp(fault,"waitfail")==0 && m325_wait_hits.load()==0) {
        ++m325_wait_hits;
        return -1; // actual owner closes/drains and reads cache
    }
""",1)
Path(sys.argv[2]).write_text(s,encoding='utf8')
