// An IQ3_XXS block (49 u16s, 256 values; ggml's dequantize_row_iq3_xxs): f16 d, 64 bytes of grid indices, then a word
// per 32-value sub-block of four 7-bit sign groups and a 4-bit scale n (the top bits). Sub-block i: scale
// d (1/2 + n) / 2; its 8 values at 8l take entries 8i + 2l and 8i + 2l + 1, negated by sign group l.
#include "iq3xxs_grid.glsl"
#include "iq_grid_signs.glsl"

// the grid in shared memory: a constant array indexed per lane serializes on NVIDIA
shared uint IQ3XXS_GRID_SH[256];

#define TYPE_SHARED_INIT
void type_shared_init() {
    uint threads = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    for (uint i = gl_LocalInvocationIndex; i < 256; i += threads) {
        IQ3XXS_GRID_SH[i] = IQ3XXS_GRID[i];
    }
    barrier();
}

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 49;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint aux = word(base + 33 + 2 * sub);
    uint words[8];
    for (uint l = 0; l < 4; l++) {
        uint signs = iq_ksigns((aux >> (7 * l)) & 127u);
        words[2 * l] = iq_signed(IQ3XXS_GRID_SH[iq_byte(base, 2 + 8 * sub + 2 * l)], signs);
        words[2 * l + 1] = iq_signed(IQ3XXS_GRID_SH[iq_byte(base, 3 + 8 * sub + 2 * l)], signs >> 4);
    }
    lo = uvec4(words[0], words[1], words[2], words[3]);
    hi = uvec4(words[4], words[5], words[6], words[7]);
    float s = half_at(base) * (0.5 + float(aux >> 28)) * 0.5;
    return vec4(s, s, 0.0, 0.0);
}
