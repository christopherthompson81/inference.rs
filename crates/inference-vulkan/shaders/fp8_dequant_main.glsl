// An E4M3 W (rows x cols bytes) times its f32 scale grid, written row-major as f32 or (HALF_OUT) a 16-bit float, for a
// prompt pass's matmul: a thread a word of W, four values.
#include "e4m3.glsl"
#ifdef HALF_OUT
#include "half.glsl"
#endif

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer W { uint w[]; };
layout(std430, binding = 1) readonly buffer S { float s[]; };
layout(std430, binding = 2) writeonly buffer Out { uint o[]; };

layout(push_constant) uniform PushConstants {
    uint rows;
    uint cols;
    // W's start in words, the scales' in floats, the output's in elements (even for a 16-bit output)
    uint w_base;
    uint s_base;
    uint o_base;
    uint block_rows;
    uint block_cols;
    uint scale_cols;
} pc;

void main() {
    uint i = (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * 256 + gl_LocalInvocationID.x;
    uint words = pc.cols / 4;
    if (i >= pc.rows * words) {
        return;
    }
    uint row = i / words;
    uint col = (i % words) * 4;
    float scale = s[pc.s_base + (row / pc.block_rows) * pc.scale_cols + col / pc.block_cols];
    vec4 v = e4m3x4(w[pc.w_base + i]) * scale;
    uint at = pc.o_base + row * pc.cols + col;
#ifdef HALF_OUT
    o[at / 2] = f32_to_half(v.x) | (f32_to_half(v.y) << 16);
    o[at / 2 + 1] = f32_to_half(v.z) | (f32_to_half(v.w) << 16);
#else
    o[at] = floatBitsToUint(v.x);
    o[at + 1] = floatBitsToUint(v.y);
    o[at + 2] = floatBitsToUint(v.z);
    o[at + 3] = floatBitsToUint(v.w);
#endif
}
