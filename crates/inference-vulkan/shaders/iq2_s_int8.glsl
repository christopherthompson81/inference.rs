// An IQ2_S block (41 u16s, 256 values; ggml's dequantize_row_iq2_s): f16 d, 32 bytes of grid indices' low bits, 32
// bytes of signs, 8 bytes of their two high bits, 8 bytes of two 4-bit scales. Sub-block i's 8 values at 8l take
// index byte 4i + l (high bits from qh[i] shifted 8 - 2l), negated by sign byte 4i + l; scales as IQ2_XS's.
#include "iq2s_grid.glsl"
#include "iq_grid_signs.glsl"
#include "iq2_grid_levels.glsl"

// the grid in shared memory: a constant array indexed per lane serializes on NVIDIA
shared uint IQ2S_GRID_SH[512];

#define TYPE_SHARED_INIT
void type_shared_init() {
    uint threads = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    for (uint i = gl_LocalInvocationIndex; i < 512; i += threads) {
        IQ2S_GRID_SH[i] = IQ2S_GRID[i];
    }
    barrier();
}

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 1
#define NO_OFFSET
const uint SUPER_U16 = 41;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint qh = iq_byte(base, 66 + sub);
    uint words[8];
    for (uint l = 0; l < 4; l++) {
        uint g = iq_byte(base, 2 + 4 * sub + l) | ((qh << (8 - 2 * l)) & 0x300u);
        uint signs = iq_byte(base, 34 + 4 * sub + l);
        uint a, b;
        IQ2_ENTRY(IQ2S_GRID_SH, g, a, b);
        words[2 * l] = iq_signed(a, signs);
        words[2 * l + 1] = iq_signed(b, signs >> 4);
    }
    lo = uvec4(words[0], words[1], words[2], words[3]);
    hi = uvec4(words[4], words[5], words[6], words[7]);
    uint sc = iq_byte(base, 74 + sub);
    float d = half_at(base) * 0.25;
    return vec4(d * (0.5 + float(sc & 0xfu)), d * (0.5 + float(sc >> 4)), 0.0, 0.0);
}
