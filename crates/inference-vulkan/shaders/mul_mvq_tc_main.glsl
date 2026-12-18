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
const uint ACC_ELEMS = TC_ROWS * TC_TOKENS / SUBGROUP;
// blocks a subgroup loads before multiplying them: the type's lane_load (LANE_BLOCKS, LANE_WORDS a row), and lane_sub
// for each block's two words and (scale, offset), or with LANE_SPLIT signed words and its halves' two scales
const uint GROUP = LANE_BLOCKS;

// the activations in fragment order (tc_layout.glsl): a lane's B words, and its columns' scales and sums
layout(std430, binding = 1) readonly buffer QF { uvec2 xf[]; };
layout(std430, binding = 1) readonly buffer QS { uvec4 xfs[]; };
#include "tc_layout.glsl"

shared float red[(KSPLIT - 1) * ACC_ELEMS * SUBGROUP];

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
    uint chunk = (blocks + KSPLIT * GROUP - 1) / (KSPLIT * GROUP) * GROUP;
    uint k_begin = min(blocks, sg * chunk);
    uint k_end = min(blocks, k_begin + chunk);

    // the accumulator places this lane's sums sit at
    uint e_row[ACC_ELEMS];
    uint e_col[ACC_ELEMS];
    [[unroll]] for (uint e = 0; e < ACC_ELEMS; e++) {
        e_row[e] = kit_nv_acc16_row(lane, e);
        e_col[e] = kit_nv_acc16_col(lane, e);
    }
    float sums[ACC_ELEMS];
    [[unroll]] for (uint e = 0; e < ACC_ELEMS; e++) {
        sums[e] = 0.0;
    }
    // this lane's two weight rows and B's two tokens (rows g and g + 8 of each)
    uint rows2[2] = uint[2](n0 + g, n0 + g + 8);

    for (uint b0 = k_begin; b0 < k_end; b0 += GROUP) {
        // every load of the group's blocks first, so they are in flight together
        uvec2 aw[GROUP][2];
        vec2 wc[GROUP][2];
        uvec2 bw[GROUP];
        vec2 xd[GROUP][4];
        uint lw[2][LANE_WORDS];
        [[unroll]] for (uint r = 0; r < 2; r++) {
            [[unroll]] for (uint i = 0; i < LANE_WORDS; i++) {
                lw[r][i] = 0u;
            }
            if (rows2[r] < pc.rows) {
                lane_load(pc.w_base, rows2[r], b0, blocks, t, lw[r]);
            }
        }
        [[unroll]] for (uint j = 0; j < GROUP; j++) {
            uint b = b0 + j;
            [[unroll]] for (uint r = 0; r < 2; r++) {
                wc[j][r] = lane_sub(lw[r], j, t, aw[j][r]);
            }
            bw[j] = g < tokens ? xf[b * TC_BLOCK_WORDS / 2 + lane] : uvec2(0);
            // tokens 2t and 2t + 1, the accumulator's columns this lane holds below 8
            uvec4 sc = xfs[(b * TC_BLOCK_WORDS + TC_SCALES_AT) / 4 + t];
            float d0 = uintBitsToFloat(sc.x);
            float d1 = uintBitsToFloat(sc.y);
            xd[j][0] = vec2(d0, d0 * float(bitfieldExtract(int(sc.z), 0, 16)));
            xd[j][1] = vec2(d1, d1 * float(bitfieldExtract(int(sc.z), 16, 16)));
            xd[j][2] = vec2(0.0);
            xd[j][3] = vec2(0.0);
        }
        [[unroll]] for (uint j = 0; j < GROUP; j++) {
            coopmat<int8_t, gl_ScopeSubgroup, TC_ROWS, TC_DEPTH, gl_MatrixUseA> a;
            coopmat<int8_t, gl_ScopeSubgroup, TC_DEPTH, TC_TOKENS, gl_MatrixUseB> bm;
            [[unroll]] for (uint e = 0; e < A_ELEMS; e++) {
                bm[e] = e < 8 ? int8_t(bitfieldExtract(int(bw[j][(e >> 2) & 1]), int(8 * (e & 3)), 8)) : int8_t(0);
            }
#ifdef LANE_SPLIT
            // a lane's word t is in the block's first 16 values and 4 + t in its second: a product a half, each
            // holding only its half's words
            coopmat<int8_t, gl_ScopeSubgroup, TC_ROWS, TC_DEPTH, gl_MatrixUseA> a2;
            [[unroll]] for (uint e = 0; e < A_ELEMS; e++) {
                int8_t v = int8_t(bitfieldExtract(int(aw[j][e >> 3][(e >> 2) & 1]), int(8 * (e & 3)), 8));
                a[e] = ((e >> 2) & 1) == 0 ? v : int8_t(0);
                a2[e] = ((e >> 2) & 1) == 1 ? v : int8_t(0);
            }
            coopmat<int32_t, gl_ScopeSubgroup, TC_ROWS, TC_TOKENS, gl_MatrixUseAccumulator> acc =
                coopmat<int32_t, gl_ScopeSubgroup, TC_ROWS, TC_TOKENS, gl_MatrixUseAccumulator>(0);
            coopmat<int32_t, gl_ScopeSubgroup, TC_ROWS, TC_TOKENS, gl_MatrixUseAccumulator> acc2 = acc;
            acc = coopMatMulAdd(a, bm, acc);
            acc2 = coopMatMulAdd(a2, bm, acc2);
            [[unroll]] for (uint e = 0; e < ACC_ELEMS; e++) {
                vec2 w2 = wc[j][e >> 2];
                sums[e] = fma(fma(float(acc[e]), w2.x, float(acc2[e]) * w2.y), xd[j][e & 3].x, sums[e]);
            }
#else
            [[unroll]] for (uint e = 0; e < A_ELEMS; e++) {
                a[e] = int8_t(bitfieldExtract(int(aw[j][e >> 3][(e >> 2) & 1]), int(8 * (e & 3)), 8));
            }
            coopmat<int32_t, gl_ScopeSubgroup, TC_ROWS, TC_TOKENS, gl_MatrixUseAccumulator> acc =
                coopmat<int32_t, gl_ScopeSubgroup, TC_ROWS, TC_TOKENS, gl_MatrixUseAccumulator>(0);
            acc = coopMatMulAdd(a, bm, acc);
            [[unroll]] for (uint e = 0; e < ACC_ELEMS; e++) {
                vec2 w2 = wc[j][e >> 2];
                vec2 x2 = xd[j][e & 3];
                sums[e] = fma(float(acc[e]) * w2.x, x2.x, fma(w2.y, x2.y, sums[e]));
            }
#endif
        }
    }

    if (sg > 0) {
        [[unroll]] for (uint e = 0; e < ACC_ELEMS; e++) {
            red[((sg - 1) * ACC_ELEMS + e) * SUBGROUP + lane] = sums[e];
        }
    }
    barrier();
    if (sg > 0) {
        return;
    }
    [[unroll]] for (uint e = 0; e < ACC_ELEMS; e++) {
        float v = sums[e];
        for (uint s = 0; s < KSPLIT - 1; s++) {
            v += red[(s * ACC_ELEMS + e) * SUBGROUP + lane];
        }
        uint row = n0 + e_row[e];
        uint x = e_col[e];
        if (row >= pc.rows || x >= tokens) {
            continue;
        }
        uint at = pc.y_base + x * pc.rows + row;
        if (y_format() != 0u) {
            y16[at] = y_half(v, y_format() == Y_F16_BIT);
        } else {
            y[at] = v;
        }
    }
}
