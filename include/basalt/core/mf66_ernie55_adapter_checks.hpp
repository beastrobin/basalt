#pragma once
#include "basalt/core/model_file.hpp"
#include <cmath>
namespace basalt::core::mf66 {
inline bool route_top_k(const Json* used,int& out){
    out=0;if(!used)return true; // preserve stock absent model/metadata behavior
    if(!used->is_number())return false;
    // A present expert count must be integral positive and within ERNIE55's actual pack geometry.
    if(used->type==Json::Type::Int){
        if(used->neg||!used->u||used->u>32)return false;
        out=int(used->u);return true;
    }
    const double value=used->f;
    if(!std::isfinite(value)||value<1||value>32||std::floor(value)!=value)return false;
    out=int(value);return true;
}
}
