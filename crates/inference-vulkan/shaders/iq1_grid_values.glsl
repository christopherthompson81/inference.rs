// IQ1_S and IQ1_M's shared grid and its values as int8.
#include "iq1s_grid.glsl"
#include "iq_grid_signs.glsl"

// the grid in shared memory: a constant array indexed per lane serializes on NVIDIA
shared uint IQ1S_GRID_SH[1024];

#define TYPE_SHARED_INIT
void type_shared_init() {
    uint threads = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    for (uint i = gl_LocalInvocationIndex; i < 1024; i += threads) {
        IQ1S_GRID_SH[i] = IQ1S_GRID[i];
    }
    barrier();
}

// eight grid values in {-1, 0, 1}, each 8 v + delta (exact as int8: the block's 1/8 delta scaled out), as two words:
// 8 c + 8 + delta (7 to 25, no carries), less 16 a byte, borrows kept in their bytes
uint iq1_bytes(uint spread, uint delta) {
    uint x = 8u * spread + (8u + delta) * 0x01010101u;
    return ((x & 0x7f7f7f7fu) + 0x70707070u) ^ ((x ^ 0xf0f0f0f0u) & 0x80808080u);
}

void iq1_words(uint index, int delta, out uint a, out uint b) {
    uint e = (IQ1S_GRID_SH[index >> 1] >> (16 * (index & 1u))) & 0xffffu;
    a = iq1_bytes(iq_spread_codes(e & 0xffu), uint(delta));
    b = iq1_bytes(iq_spread_codes(e >> 8), uint(delta));
}
