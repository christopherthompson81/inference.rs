// The RWKV time-mix kernels' shared bindings, push constants and helpers (rwkv7_time_mix.comp, rwkv6_time_mix.comp,
// qrwkv6_time_mix.comp): a workgroup a (sequence, head), the state f32 (batch, heads, head, head) advanced in place.
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_GOOGLE_include_directive : require
#include "bf16.glsl"

// the activations' type: 0 f32, 1 bf16, 2 f16 (the state and the vectors f32 either way)
layout(constant_id = 0) const uint ACT = 0;

// the activations, in the activations' type; each kernel's own order (an absent one bound to another's buffer)
layout(std430, binding = 0) readonly buffer In0 { float in0[]; };
layout(std430, binding = 1) readonly buffer In1 { float in1[]; };
layout(std430, binding = 2) readonly buffer In2 { float in2[]; };
layout(std430, binding = 3) readonly buffer In3 { float in3[]; };
layout(std430, binding = 4) readonly buffer In4 { float in4[]; };
layout(std430, binding = 5) readonly buffer In5 { float in5[]; };
layout(std430, binding = 6) readonly buffer In6 { float in6[]; };
layout(std430, binding = 7) readonly buffer In7 { float in7[]; };
layout(std430, binding = 0) readonly buffer In0h { uint16_t in0h[]; };
layout(std430, binding = 1) readonly buffer In1h { uint16_t in1h[]; };
layout(std430, binding = 2) readonly buffer In2h { uint16_t in2h[]; };
layout(std430, binding = 3) readonly buffer In3h { uint16_t in3h[]; };
layout(std430, binding = 4) readonly buffer In4h { uint16_t in4h[]; };
layout(std430, binding = 5) readonly buffer In5h { uint16_t in5h[]; };
layout(std430, binding = 6) readonly buffer In6h { uint16_t in6h[]; };
layout(std430, binding = 7) readonly buffer In7h { uint16_t in7h[]; };
// the f32 vectors, read from their buffers' start
layout(std430, binding = 8) readonly buffer Vector0 { float vector0[]; };
layout(std430, binding = 9) readonly buffer Vector1 { float vector1[]; };
layout(std430, binding = 10) readonly buffer Vector2 { float vector2[]; };
layout(std430, binding = 11) readonly buffer Vector3 { float vector3[]; };
layout(std430, binding = 12) readonly buffer Vector4 { float vector4[]; };
layout(std430, binding = 13) buffer State { float state[]; };
layout(std430, binding = 14) writeonly buffer Out { float o[]; };
layout(std430, binding = 14) writeonly buffer Out16 { uint16_t o16[]; };

layout(push_constant) uniform PushConstants {
    uint seq;
    uint heads;
    // QRWKV6's key/value heads (each serving heads / kv_heads heads), else heads
    uint kv_heads;
    uint head;
    // where each activation starts in its buffer
    uint off[8];
    uint state_off;
    // RWKV-7's HAS_* bits
    uint flags;
    float norm_eps;
} pc;

// enough for the smallest subgroups a workgroup splits into
const uint MAX_SUBGROUPS = 32;
shared float red[MAX_SUBGROUPS];

float widen(uint h) {
    return ACT == 1 ? bf16_bits_to_f32(h) : unpackHalf2x16(h).x;
}

#define LD(n, i) (ACT == 0 ? in##n[pc.off[n] + (i)] : widen(uint(in##n##h[pc.off[n] + (i)])))

void store(uint at, float r) {
    if (ACT == 1) {
        o16[at] = uint16_t(f32_to_bf16_bits(r));
    } else if (ACT == 2) {
        o16[at] = uint16_t(f32_to_f16_bits(r));
    } else {
        o[at] = r;
    }
}

float sigmoid(float x) {
    return 1.0 / (1.0 + exp(-x));
}

// the workgroup's sum of `v`, on every thread
float head_sum(float v) {
    float part = subgroupAdd(v);
    barrier();
    if (subgroupElect()) {
        red[gl_SubgroupID] = part;
    }
    barrier();
    float sum = 0.0;
    for (uint w = 0; w < gl_NumSubgroups; w++) {
        sum += red[w];
    }
    return sum;
}
