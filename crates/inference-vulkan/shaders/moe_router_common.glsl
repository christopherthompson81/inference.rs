// moe_router.comp's bindings, constants and workgroup reductions; a build defines MAX_EXPERTS first
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_GOOGLE_include_directive : require
#include "bf16.glsl"

layout(local_size_x = 32) in;

// the logits bf16
layout(constant_id = 0) const bool LOGITS_BF16 = false;

layout(std430, binding = 0) readonly buffer L { float logits[]; };
layout(std430, binding = 0) readonly buffer L16 { uint16_t logits16[]; };
layout(std430, binding = 1) readonly buffer Bias { float bias[]; };
layout(std430, binding = 2) writeonly buffer V { float values[]; };
layout(std430, binding = 3) writeonly buffer I { uint indices[]; };

layout(push_constant) uniform PushConstants {
    uint tokens;
    uint experts;
    uint top_k;
    uint score_fn;
    uint weight_fn;
    uint renormalize;
    uint has_bias;
    uint has_clip;
    float clip_min;
    float clip_max;
    float norm_min;
    float output_scale;
    uint logits_off;
} pc;

float logit_at(uint i) {
    return LOGITS_BF16 ? bf16_bits_to_f32(uint(logits16[i])) : logits[i];
}

const uint THREADS = 32;
// the experts a thread owns, at most: their selection values sit in registers through the picks
const uint PER = MAX_EXPERTS / THREADS;
const uint MAX_TOP_K = 32;
const uint NONE = 0xffffffffu;
// score and weight functions, as `RouterFn` numbers them
const uint SOFTMAX = 1;
const uint SIGMOID = 2;

// a subgroup's result where the workgroup spans several (subgroups narrower than THREADS)
shared float sg_v[THREADS];
shared uint sg_i[THREADS];

// the workgroup's largest `v` and its index, the lower index among equals; NONE indices lose
void best(float v, uint i, out float bv, out uint bi) {
    bool valid = i != NONE;
    float top = subgroupMax(valid ? v : -1.0 / 0.0);
    uint top_i = subgroupMin(valid && v == top ? i : NONE);
    if (gl_NumSubgroups == 1) {
        bv = top;
        bi = top_i;
        return;
    }
    if (subgroupElect()) {
        sg_v[gl_SubgroupID] = top;
        sg_i[gl_SubgroupID] = top_i;
    }
    barrier();
    bv = 0.0;
    bi = NONE;
    for (uint g = 0; g < gl_NumSubgroups; g++) {
        uint oi = sg_i[g];
        if (oi != NONE && (bi == NONE || sg_v[g] > bv || (sg_v[g] == bv && oi < bi))) {
            bv = sg_v[g];
            bi = oi;
        }
    }
    barrier();
}

float total_of(float v) {
    float sum = subgroupAdd(v);
    if (gl_NumSubgroups == 1) {
        return sum;
    }
    if (subgroupElect()) {
        sg_v[gl_SubgroupID] = sum;
    }
    barrier();
    float total = 0.0;
    for (uint g = 0; g < gl_NumSubgroups; g++) {
        total += sg_v[g];
    }
    barrier();
    return total;
}

