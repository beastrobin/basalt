#pragma once
// Deterministic public tiny RGB fixture, uncompressed 24-bit BMP. No file,
// model, private image or external codec/generator required by the tests.
#include <cstdint>
#include <vector>
inline std::vector<uint8_t> media_fixture(int w,int h) {
    const uint32_t stride=(uint32_t(w)*3+3)&~3u,size=54+stride*uint32_t(h);
    std::vector<uint8_t> v(size,0);
    auto p16=[&](int at,uint16_t x){v[at]=uint8_t(x);v[at+1]=uint8_t(x>>8);};
    auto p32=[&](int at,uint32_t x){for(int k=0;k<4;k++)v[at+k]=uint8_t(x>>(8*k));};
    v[0]='B';v[1]='M';p32(2,size);p32(10,54);p32(14,40);p32(18,w);p32(22,h);p16(26,1);p16(28,24);p32(34,size-54);
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){const auto at=54+uint32_t(y)*stride+3*uint32_t(x);v[at]=uint8_t(x*7+y);v[at+1]=uint8_t(y*3+x);v[at+2]=uint8_t(127+x+y);}
    return v;
}
