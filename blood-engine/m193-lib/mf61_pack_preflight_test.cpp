// Actual CPU ERNIE55 pack reader; never initializes a model or device.
#include "models/ernie55/pack.hpp"
#include "models/ernie55/dspark_preflight.hpp"
#include <cstdio>
#include <cstring>
#include <string>
using namespace basalt::models::ernie55;

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    if (std::strcmp(argv[1], "--extent") == 0) {
        uint64_t elements=0, bytes=0;
        if (!dspark_markov_extent(2,8,elements,bytes) || elements!=16 || bytes!=32) return 3;
        if (dspark_markov_extent(0,8,elements,bytes) ||
            dspark_markov_extent(2,-1,elements,bytes)) return 4;
        std::puts("extent OK");
        return 0;
    }
    Pack p;
    std::string err;
    if (!open_pack(argv[1],p,err)) {
        std::printf("REFUSED %s\n",err.c_str());
        return 1;
    }
    std::printf("OK present=%d", int(p.dspark.present));
    if (p.dspark.present) {
        const auto* t = p.dspark.find("markov_w1.weight");
        std::printf(" markov_bytes=%llu layers=", (unsigned long long)(t ? t->bytes : 0));
        for (int layer:p.dspark.target_layers) std::printf("%d,",layer);
        std::printf(" slots=");
        for (int layer=0;layer<p.geo.n_layers;++layer)
            std::printf("%d,",basalt::core::mf6061::feature_slot(p.dspark.target_layers,layer));
    }
    std::puts("");
    return 0;
}
