namespace {
struct Engine;
bool bind_mistral5_mtp(Engine&);
}

#define main renza_ncx_main
#include "src/nemochonk/ncx/ncx_main.cu"
#undef main

#include "renza_mistral5_mtp.inc"
#include "renza_ncx_bridge.inc"
#include "renza_ncx_nll.inc"
