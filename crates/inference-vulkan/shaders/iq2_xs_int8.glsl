// An IQ2_XS block (37 u16s, 256 values; ggml's dequantize_row_iq2_xs): f16 d, 32 u16s of a 9-bit grid index and a
// 7-bit sign group each, then a byte of two 4-bit scales per 32-value sub-block. Its 8 values at 8l take u16 4 sub + l;
// the first 16 scale d (1/2 + low nibble) / 4, the last 16 the high nibble's.
#include "iq2xs_grid.glsl"
#include "iq_grid_signs.glsl"
#include "iq2_grid_levels.glsl"

// the grid in shared memory: a constant array indexed per lane serializes on NVIDIA
shared uint IQ2XS_GRID_SH[256];

#define TYPE_SHARED_INIT
void type_shared_init() {
    uint threads = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    for (uint i = gl_LocalInvocationIndex; i < 256; i += threads) {
        IQ2XS_GRID_SH[i] = IQ2XS_GRID[i];
    }
    barrier();
}

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 1
#define NO_OFFSET
const uint SUPER_U16 = 37;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint words[8];
    for (uint l = 0; l < 4; l++) {
        uint q = uint(W16(base + 1 + 4 * sub + l));
        uint g = q & 511u;
        uint signs = iq_ksigns(q >> 9);
        uint a, b;
        IQ2_ENTRY(IQ2XS_GRID_SH, g, a, b);
        words[2 * l] = iq_signed(a, signs);
        words[2 * l + 1] = iq_signed(b, signs >> 4);
    }
    lo = uvec4(words[0], words[1], words[2], words[3]);
    hi = uvec4(words[4], words[5], words[6], words[7]);
    uint sc = iq_byte(base, 66 + sub);
    float d = half_at(base) * 0.25;
    return vec4(d * (0.5 + float(sc & 0xfu)), d * (0.5 + float(sc >> 4)), 0.0, 0.0);
}
