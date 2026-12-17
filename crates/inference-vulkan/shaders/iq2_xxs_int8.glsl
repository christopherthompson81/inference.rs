// An IQ2_XXS block (33 u16s, 256 values; ggml's dequantize_row_iq2_xxs): f16 d, then per 32-value sub-block two words:
// four grid indices, then four 7-bit sign groups and a 4-bit scale n (the top bits). Sub-block scale d (1/2 + n) / 4;
// its 8 values at 8l are grid entry l's, negated by sign group l.
#include "iq2xxs_grid.glsl"
#include "iq_grid_signs.glsl"
#include "iq2_grid_levels.glsl"

// the grid in shared memory: a constant array indexed per lane serializes on NVIDIA
shared uint IQ2XXS_GRID_SH[128];

#define TYPE_SHARED_INIT
void type_shared_init() {
    uint threads = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    for (uint i = gl_LocalInvocationIndex; i < 128; i += threads) {
        IQ2XXS_GRID_SH[i] = IQ2XXS_GRID[i];
    }
    barrier();
}

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 33;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint grids = word(base + 1 + 4 * sub);
    uint aux = word(base + 3 + 4 * sub);
    uint words[8];
    for (uint l = 0; l < 4; l++) {
        uint g = (grids >> (8 * l)) & 0xffu;
        uint signs = iq_ksigns((aux >> (7 * l)) & 127u);
        uint a, b;
        IQ2_ENTRY(IQ2XXS_GRID_SH, g, a, b);
        words[2 * l] = iq_signed(a, signs);
        words[2 * l + 1] = iq_signed(b, signs >> 4);
    }
    lo = uvec4(words[0], words[1], words[2], words[3]);
    hi = uvec4(words[4], words[5], words[6], words[7]);
    float s = half_at(base) * (0.5 + float(aux >> 28)) * 0.25;
    return vec4(s, s, 0.0, 0.0);
}
