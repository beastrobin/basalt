#include "bb88_video_prepare.hpp"
#include <string>
int wmain(int argc,wchar_t** argv) {
    if(argc!=3||std::wstring(argv[1])!=L"--video-prep-child")return 2;
    return bb88_video_prepare::child_stdio(argv[2]);
}
