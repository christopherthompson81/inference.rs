// Shared by the moe_mat_vecs_* shaders: y[slot] = W[ids[slot]] x[slot / x_div] for a stack of experts W (each
// `rows x cols`), the activation rows as quantize_q8_1's int8 blocks: grid z is a slot, and the slot leading a run of
// up to MAX_M of its expert's slots computes them all (each weight block packed to int8 once for every member) while
// the rest leave. A workgroup takes ROWS weight rows. The including shader includes its `*_int8.glsl` between this
// and moe_mat_vec_main.glsl. With SPLIT, a route at or past `host_base` reads a second stack (`w2`, an offloaded layer's
// host experts) at that id less `host_base`, so one pass takes the cached and the host experts both, copying a route's
// expert into the cache's slot `dst` (an admission) as it reads it.
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_clustered : require

layout(local_size_x = 64) in;

layout(std430, binding = 0) readonly buffer W { uint16_t w[]; };
layout(std430, binding = 1) readonly buffer Q { uvec4 xq[]; };
layout(std430, binding = 2) writeonly buffer Y { float y[]; };
layout(std430, binding = 3) readonly buffer Ids { uint ids[]; };
layout(std430, binding = 4) readonly buffer S { vec2 xs[]; };
#ifdef SPLIT
layout(std430, binding = 5) readonly buffer W2 { uint16_t w2[]; };
// a route's slot to copy its host expert's rows into as it reads them, or SKIP_ROUTE; `wc` is `w`'s buffer, written
layout(std430, binding = 6) readonly buffer Dst { uint dst[]; };
layout(std430, binding = 7) writeonly buffer Wc { uint16_t wc[]; };
// which stack the type's reads take, uniform across a workgroup (its route's)
uint wsel = 0;
#define W16(at) (wsel == 0u ? w[at] : w2[at])
#define W2_WIDE
#endif

layout(push_constant) uniform PushConstants {
    uint rows;
    uint cols;
    // element offsets into the bound buffers: `w` in u16s, `y` in floats
    uint w_base;
    uint y_base;
    // workgroups per grid row, the grid's second dimension carrying what one dimension's limit cannot
    uint groups_x;
    // slots an activation row serves (a projection of the token's input: its routes), or 1 (of each route's own)
    uint x_div;
    uint ids_off;
    // u16s from one expert's matrix to the next
    uint expert_u16;
    uint slots;
    // where the blocks' (d, d * sum q) start, in vec2s
    uint s_off;
#ifdef SPLIT
    // the first route id of `w2`, and where its stack starts in u16s
    uint host_base;
    uint w2_base;
#endif
} pc;

// 64 threads, two warps: 32-thread workgroups cap an Ampere SM at a third of its warps (16 workgroups an SM)
const uint THREADS = 64;
const uint QK = 32;
const uint ROWS = 8;
// the lanes a row takes: THREADS / ROWS
const uint ROW_LANES = THREADS / ROWS;
const uint MAX_M = 8;
// a route id the matvec gives zero for (MOE_SKIP_ROUTE)
const uint SKIP_ROUTE = 0xffffffffu;

#include "int8_dot.glsl"
