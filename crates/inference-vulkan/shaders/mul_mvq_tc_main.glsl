// A few activation rows (a verify step's, up to 8) against a quantized W on NVIDIA's int8 matrix cores, register fed
// as mma.m16n8k32 is: a subgroup takes 16 weight rows, and lane (g, t) decodes rows g and g + 8 of each block and puts
// its words t and 4 + t straight into the A fragment (kit_nv_i8_a16_*), the tokens' likewise into B. Each block's
// int32 product is scaled into f32 sums at once; KSPLIT subgroups split K and add their sums through shared memory.
// The including shader declares the push constants and the block type, after mul_mmq_cm_head.glsl.

#include "block_at.glsl"
#include "kit_matrix_layout.glsl"

#ifndef KSPLIT
#define KSPLIT 4
#endif
const uint SUBGROUP = 32;
const uint QK = 32;
const uint TC_ROWS = 16;
const uint TC_TOKENS = 16;
const uint TC_DEPTH = 32;
const uint A_ELEMS = TC_ROWS * TC_DEPTH / SUBGROUP;
// only tokens 0..7 are populated (MATVEC_MAX_ROWS == 8), so only 4 of the 8 16x16 accumulator elements are live:
// s = 0,1 -> e = 0,1 (row g, cols 2t, 2t+1); s = 2,3 -> e = 4,5 (row g+8, cols 2t, 2t+1)
const uint LIVE_ELEMS = 4;
// blocks a subgroup loads before multiplying them: the type's lane_load (LANE_BLOCKS, LANE_WORDS a row), and lane_sub
// for each block's two words and (scale, offset), or with LANE_SPLIT signed words and its halves' two scales
const uint GROUP = LANE_BLOCKS;

// the activations in fragment order (tc_layout.glsl): a lane's B words, and its columns' scales and sums
layout(std430, binding = 1) readonly buffer QF { uvec2 xf[]; };
layout(std430, binding = 1) readonly buffer QS { uvec4 xfs[]; };
#include "tc_layout.glsl"

shared float red[(KSPLIT - 1) * LIVE_ELEMS * SUBGROUP];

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
    // this lane's two weight rows (g and g + 8)
    uint rows2[2] = uint[2](n0 + g, n0 + g + 8);

    for (uint b0 = k_begin; b0 < k_end; b0 += GROUP) {
        // load the entire superblock group into registers once, then decode and multiply one block at a time
        uint lw[2][LANE_WORDS];
        [[unroll]] for (uint r = 0; r < 2; r++) {
            [[unroll]] for (uint i = 0; i < LANE_WORDS; i++) {
                lw[r][i] = 0u;
            }
            if (rows2[r] < pc.rows) {
                lane_load(pc.w_base, rows2[r], b0, blocks, t, lw[r]);
            }
        }
        for (uint j = 0; j < GROUP; j++) {
            uint b = b0 + j;
            uvec2 aw[2];
            vec2 wc[2];
            [[unroll]] for (uint r = 0; r < 2; r++) {
                wc[r] = lane_sub(lw[r], j, t, aw[r]);
            }
            uvec2 bw = g < tokens ? xf[b * TC_BLOCK_WORDS / 2 + lane] : uvec2(0);
            // tokens 2t and 2t + 1, the only live accumulator columns
            uvec4 sc = xfs[(b * TC_BLOCK_WORDS + TC_SCALES_AT) / 4 + t];
            float d0 = uintBitsToFloat(sc.x);
            float d1 = uintBitsToFloat(sc.y);
            vec2 xd0 = vec2(d0, d0 * float(bitfieldExtract(int(sc.z), 0, 16)));
            vec2 xd1 = vec2(d1, d1 * float(bitfieldExtract(int(sc.z), 16, 16)));

            coopmat<int8_t, gl_ScopeSubgroup, TC_ROWS, TC_DEPTH, gl_MatrixUseA> a;
            coopmat<int8_t, gl_ScopeSubgroup, TC_DEPTH, TC_TOKENS, gl_MatrixUseB> bm;
            [[unroll]] for (uint e = 0; e < A_ELEMS; e++) {
                bm[e] = e < 8 ? int8_t(bitfieldExtract(int(bw[(e >> 2) & 1]), int(8 * (e & 3)), 8)) : int8_t(0);
            }
#ifdef LANE_SPLIT
            // a lane's word t is in the block's first 16 values and 4 + t in its second: a product a half, each
            // holding only its half's words
            coopmat<int8_t, gl_ScopeSubgroup, TC_ROWS, TC_DEPTH, gl_MatrixUseA> a2;
            [[unroll]] for (uint e = 0; e < A_ELEMS; e++) {
                int8_t v = int8_t(bitfieldExtract(int(aw[e >> 3][(e >> 2) & 1]), int(8 * (e & 3)), 8));
                a[e] = ((e >> 2) & 1) == 0 ? v : int8_t(0);
                a2[e] = ((e >> 2) & 1) == 1 ? v : int8_t(0);
            }
            coopmat<int32_t, gl_ScopeSubgroup, TC_ROWS, TC_TOKENS, gl_MatrixUseAccumulator> acc =
                coopmat<int32_t, gl_ScopeSubgroup, TC_ROWS, TC_TOKENS, gl_MatrixUseAccumulator>(0);
            coopmat<int32_t, gl_ScopeSubgroup, TC_ROWS, TC_TOKENS, gl_MatrixUseAccumulator> acc2 = acc;
            acc = coopMatMulAdd(a, bm, acc);
            acc2 = coopMatMulAdd(a2, bm, acc2);
            sums[0] = fma(fma(float(acc[0]), wc[0].x, float(acc2[0]) * wc[0].y), xd0.x, sums[0]);
            sums[1] = fma(fma(float(acc[1]), wc[0].x, float(acc2[1]) * wc[0].y), xd1.x, sums[1]);
            sums[2] = fma(fma(float(acc[4]), wc[1].x, float(acc2[4]) * wc[1].y), xd0.x, sums[2]);
            sums[3] = fma(fma(float(acc[5]), wc[1].x, float(acc2[5]) * wc[1].y), xd1.x, sums[3]);
#else
            [[unroll]] for (uint e = 0; e < A_ELEMS; e++) {
                a[e] = int8_t(bitfieldExtract(int(aw[e >> 3][(e >> 2) & 1]), int(8 * (e & 3)), 8));
            }
            coopmat<int32_t, gl_ScopeSubgroup, TC_ROWS, TC_TOKENS, gl_MatrixUseAccumulator> acc =
                coopmat<int32_t, gl_ScopeSubgroup, TC_ROWS, TC_TOKENS, gl_MatrixUseAccumulator>(0);
            acc = coopMatMulAdd(a, bm, acc);
            sums[0] = fma(float(acc[0]) * wc[0].x, xd0.x, fma(wc[0].y, xd0.y, sums[0]));
            sums[1] = fma(float(acc[1]) * wc[0].x, xd1.x, fma(wc[0].y, xd1.y, sums[1]));
            sums[2] = fma(float(acc[4]) * wc[1].x, xd0.x, fma(wc[1].y, xd0.y, sums[2]));
            sums[3] = fma(float(acc[5]) * wc[1].x, xd1.x, fma(wc[1].y, xd1.y, sums[3]));
#endif
        }
    }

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
        for (uint k = 0; k < KSPLIT - 1; k++) {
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
