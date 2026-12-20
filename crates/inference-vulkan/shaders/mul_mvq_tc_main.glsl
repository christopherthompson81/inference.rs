// A few activation rows (a verify step's, up to 8) against a quantized W on NVIDIA's int8 matrix cores, staged per
// subgroup into conflict-free shared memory for 16x8x32 coopMatLoad + coopMatMulAdd (avoiding element-by-element
// bitfieldExtract fragment fills and local-memory weight arrays). Each block's int32 product is scaled into f32 sums
// at once; KSPLIT subgroups split K and add their sums through shared memory.
// The including shader declares the push constants and the block type, after mul_mmq_cm_head.glsl.

#include "block_at.glsl"
#include "kit_matrix_layout.glsl"

#ifndef KSPLIT
#define KSPLIT 8
#endif
const uint SUBGROUP = 32;
const uint QK = 32;
const uint TC_ROWS = 16;
const uint TC_TOKENS = 8;
const uint TC_DEPTH = 32;
const uint LIVE_ELEMS = TC_ROWS * TC_TOKENS / SUBGROUP;
// 12 uints (48 bytes) per row: 16-byte aligned for coopMatLoad and bank-conflict-free across lane (g, t) stores
const uint SH_PITCH = 12;
const uint SH_A_SG = TC_ROWS * SH_PITCH;
const uint SH_B_SG = TC_TOKENS * SH_PITCH;
const uint GROUP = LANE_BLOCKS;

// the activations in fragment order (tc_layout.glsl): a lane's B words, and its columns' scales and sums
layout(std430, binding = 1) readonly buffer QF { uvec2 xf[]; };
layout(std430, binding = 1) readonly buffer QS { uvec4 xfs[]; };
#include "tc_layout.glsl"

shared float red[(KSPLIT - 1) * LIVE_ELEMS * SUBGROUP];
shared uint sh_a[KSPLIT * SH_A_SG];
shared uint sh_b[KSPLIT * SH_B_SG];

void tc_mma_block(uint b, uvec2 aw0, uvec2 aw1, vec2 wc0, vec2 wc1, uint a_sg, uint b_sg, uint g, uint t, uint lane,
    bool live_b, inout float sums[LIVE_ELEMS]) {
#ifdef PROBE_NO_X
    uvec2 bw = uvec2((b + lane) * 2654435761u, (b + lane + 1u) * 2654435761u);
    uvec4 sc = uvec4(0x3f800000u, 0x3f800000u, 0x00010001u, 0u);
#else
    uvec2 bw = live_b ? xf[b * TC_BLOCK_WORDS / 2 + lane] : uvec2(0);
    // tokens 2t and 2t + 1, the only live accumulator columns
    uvec4 sc = xfs[(b * TC_BLOCK_WORDS + TC_SCALES_AT) / 4 + t];
#endif
    float d0 = uintBitsToFloat(sc.x);
    float d1 = uintBitsToFloat(sc.y);
#if !defined(NO_OFFSET) && !defined(LANE_SPLIT)
    float s0 = d0 * float(bitfieldExtract(int(sc.z), 0, 16));
    float s1 = d1 * float(bitfieldExtract(int(sc.z), 16, 16));
#endif
    sh_b[b_sg + g * SH_PITCH + t] = bw.x;
    sh_b[b_sg + g * SH_PITCH + 4u + t] = bw.y;
    coopmat<int8_t, gl_ScopeSubgroup, TC_ROWS, TC_DEPTH, gl_MatrixUseA> a;
    coopmat<int8_t, gl_ScopeSubgroup, TC_DEPTH, TC_TOKENS, gl_MatrixUseB> bm;
#ifdef LANE_SPLIT
    // cols 0..3 hold half 0, cols 4..7 are permanent zeros, cols 8..11 hold half 1: offset 0 gives [aw.x | 0] and
    // offset +4 gives [0 | aw.y] in the same 12-uint stride with one barrier and no extra shared memory
    sh_a[a_sg + g * SH_PITCH + t] = aw0.x;
    sh_a[a_sg + (g + 8u) * SH_PITCH + t] = aw1.x;
    sh_a[a_sg + g * SH_PITCH + 8u + t] = aw0.y;
    sh_a[a_sg + (g + 8u) * SH_PITCH + 8u + t] = aw1.y;
    subgroupMemoryBarrierShared();
    coopMatLoad(a, sh_a, a_sg, SH_PITCH, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(bm, sh_b, b_sg, SH_PITCH, gl_CooperativeMatrixLayoutColumnMajor);
    coopmat<int32_t, gl_ScopeSubgroup, TC_ROWS, TC_TOKENS, gl_MatrixUseAccumulator> acc =
        coopmat<int32_t, gl_ScopeSubgroup, TC_ROWS, TC_TOKENS, gl_MatrixUseAccumulator>(0);
    acc = coopMatMulAdd(a, bm, acc);
    coopMatLoad(a, sh_a, a_sg + 4u, SH_PITCH, gl_CooperativeMatrixLayoutRowMajor);
    coopmat<int32_t, gl_ScopeSubgroup, TC_ROWS, TC_TOKENS, gl_MatrixUseAccumulator> acc2 =
        coopmat<int32_t, gl_ScopeSubgroup, TC_ROWS, TC_TOKENS, gl_MatrixUseAccumulator>(0);
    acc2 = coopMatMulAdd(a, bm, acc2);
    sums[0] = fma(fma(float(acc[0]), wc0.x, float(acc2[0]) * wc0.y), d0, sums[0]);
    sums[1] = fma(fma(float(acc[1]), wc0.x, float(acc2[1]) * wc0.y), d1, sums[1]);
    sums[2] = fma(fma(float(acc[2]), wc1.x, float(acc2[2]) * wc1.y), d0, sums[2]);
    sums[3] = fma(fma(float(acc[3]), wc1.x, float(acc2[3]) * wc1.y), d1, sums[3]);
#else
    sh_a[a_sg + g * SH_PITCH + t] = aw0.x;
    sh_a[a_sg + g * SH_PITCH + 4u + t] = aw0.y;
    sh_a[a_sg + (g + 8u) * SH_PITCH + t] = aw1.x;
    sh_a[a_sg + (g + 8u) * SH_PITCH + 4u + t] = aw1.y;
    subgroupMemoryBarrierShared();
    coopMatLoad(a, sh_a, a_sg, SH_PITCH, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(bm, sh_b, b_sg, SH_PITCH, gl_CooperativeMatrixLayoutColumnMajor);
    coopmat<int32_t, gl_ScopeSubgroup, TC_ROWS, TC_TOKENS, gl_MatrixUseAccumulator> acc =
        coopmat<int32_t, gl_ScopeSubgroup, TC_ROWS, TC_TOKENS, gl_MatrixUseAccumulator>(0);
    acc = coopMatMulAdd(a, bm, acc);
#ifdef NO_OFFSET
    sums[0] = fma(float(acc[0]) * wc0.x, d0, sums[0]);
    sums[1] = fma(float(acc[1]) * wc0.x, d1, sums[1]);
    sums[2] = fma(float(acc[2]) * wc1.x, d0, sums[2]);
    sums[3] = fma(float(acc[3]) * wc1.x, d1, sums[3]);
#else
    sums[0] = fma(float(acc[0]) * wc0.x, d0, fma(wc0.y, s0, sums[0]));
    sums[1] = fma(float(acc[1]) * wc0.x, d1, fma(wc0.y, s1, sums[1]));
    sums[2] = fma(float(acc[2]) * wc1.x, d0, fma(wc1.y, s0, sums[2]));
    sums[3] = fma(float(acc[3]) * wc1.x, d1, fma(wc1.y, s1, sums[3]));
#endif
#endif
}

#define TC_MMA(b, aw0, aw1, wc0, wc1) \
    tc_mma_block((b), (aw0), (aw1), (wc0), (wc1), a_sg, b_sg, g, t, lane, live_b, sums)

void main() {
#ifdef TYPE_SHARED_INIT
    type_shared_init();
    barrier();
#endif
    uint lane = gl_SubgroupInvocationID;
    uint sg = gl_SubgroupID;
    uint g = lane / 4;
    uint t = lane % 4;
    uint n0 = gl_WorkGroupID.x * TC_ROWS;
    uint tokens = pc.m & ~Y_FORMAT_BITS;
    uint blocks = pc.cols / QK;
    uint k_splits = gl_NumWorkGroups.y;
    uint split = gl_WorkGroupID.y;
    uint total_sg = KSPLIT * k_splits;
    uint slice_sg = split * KSPLIT + sg;
    uint total_groups = blocks / GROUP;
    uint base_g = total_groups / total_sg;
    uint rem_g = total_groups % total_sg;
    uint g_begin = slice_sg * base_g + min(slice_sg, rem_g);
    uint g_count = base_g + (slice_sg < rem_g ? 1u : 0u);
    uint k_begin = g_begin * GROUP;
    uint k_end = (g_begin + g_count) * GROUP;

    float sums[LIVE_ELEMS];
    [[unroll]] for (uint s = 0; s < LIVE_ELEMS; s++) {
        sums[s] = 0.0;
    }
    // this lane's two weight rows (g and g + 8), clamped so loads are branchless; out-of-range rows are skipped at store
    uint r0 = min(n0 + g, pc.rows - 1u);
    uint r1 = min(n0 + g + 8u, pc.rows - 1u);
    uint a_sg = sg * SH_A_SG;
    uint b_sg = sg * SH_B_SG;
    bool live_b = g < tokens;
#ifdef LANE_SPLIT
    sh_a[a_sg + g * SH_PITCH + 4u + t] = 0u;
    sh_a[a_sg + (g + 8u) * SH_PITCH + 4u + t] = 0u;
#endif

    TC_ACCUM_RANGE

    if (sg > 0) {
        [[unroll]] for (uint s = 0; s < LIVE_ELEMS; s++) {
            red[((sg - 1) * LIVE_ELEMS + s) * SUBGROUP + lane] = sums[s];
        }
    }
    barrier();
    if (sg > 0) {
        return;
    }
    [[unroll]] for (uint s = 0; s < LIVE_ELEMS; s++) {
        float v = sums[s];
        [[unroll]] for (uint k = 0; k < KSPLIT - 1; k++) {
            v += red[(k * LIVE_ELEMS + s) * SUBGROUP + lane];
        }
        uint e = (s & 2u) * 2u + (s & 1u);
        uint row = n0 + kit_nv_acc16_row(lane, e);
        uint x = kit_nv_acc16_col(lane, e);
        if (row >= pc.rows || x >= tokens) {
            continue;
        }
        uint at = pc.y_base + split * (tokens * pc.rows) + x * pc.rows + row;
        if (y_format() != 0u) {
            y16[at] = y_half(v, y_format() == Y_F16_BIT);
        } else {
            y[at] = v;
        }
    }
}
