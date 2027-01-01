namespace {
struct Engine;
bool bind_mistral5_mtp(Engine&);
void mask_layer(Engine&, int layer, int tokens);
}

#define main renza_ncx_main
#include "src/nemochonk/ncx/ncx_main.cu"
#undef main

#include "renza_mistral5_mtp.inc"
#include "renza_mistral5_mask.inc"
#include "renza_ncx_bridge.inc"
#include "renza_ncx_nll.inc"
