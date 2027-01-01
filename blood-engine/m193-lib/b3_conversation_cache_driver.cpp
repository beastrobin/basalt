#include "basalt/core/b3_conversation_policy.hpp"
#include <cstdio>
int run_conversation_cache_test();
int main(){int rc=run_conversation_cache_test();std::printf("B3 calls=%llu\n",(unsigned long long)basalt::core::b3conv::calls());return rc;}
