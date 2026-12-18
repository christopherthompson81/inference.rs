#include "block_at.glsl"

#ifdef Q8_OUT
shared bool last_of_block;
#endif

#ifdef GLU
#define ACCUM2(r, mi) acc2[r * MAX_M + mi] += block_dot(lo2[r], hi2[r], coef2[r], x_lo, x_hi, sx);
#define REDUCE2(r, mi) float sum2 = subgroupAdd(acc2[r * MAX_M + mi]);
#define STORE2(r, mi) partial2[r * MAX_M + mi][gl_SubgroupID] = sum2;
#else
#define ACCUM2(r, mi)
#define REDUCE2(r, mi)
#define STORE2(r, mi)
#endif
// activation block xb (of row mi) dotted with every weight row's
#define ACCUM_BLOCK(mi, xb) { \
        uvec4 x_lo = XQ(2 * (xb)), x_hi = XQ(2 * (xb) + 1); \
        XSCALE sx = pack_xs(XS(pc.s_off + (xb))); \
        [[unroll]] for (uint r = 0; r < ROWS; r++) { \
            acc[r * MAX_M + (mi)] += block_dot(lo[r], hi[r], coef[r], x_lo, x_hi, sx); \
            ACCUM2(r, (mi)) \
        } \
    }
// activation row mi's share of a block, and its residual's (the rows' residual blocks follow the rows')
#define ACCUM_BODY(mi) { \
        uint xb = (mi) * blocks + b; \
        ACCUM_BLOCK(mi, xb) \
        if (RESIDUAL) ACCUM_BLOCK(mi, xb + M * blocks) \
    }
#define REDUCE_BODY(mi) \
    [[unroll]] for (uint r = 0; r < ROWS; r++) { \
        float sum = subgroupAdd(acc[r * MAX_M + (mi)]); \
        REDUCE2(r, (mi)) \
        if (subgroupElect()) { \
            partial[r * MAX_M + (mi)][gl_SubgroupID] = sum; \
            STORE2(r, (mi)) \
        } \
    }
#define ACCUM_ROW(mi) if ((mi) < M) ACCUM_BODY(mi)
#define REDUCE_ROW(mi) if ((mi) < M) { REDUCE_BODY(mi) }
// pc.m's activation rows, and whether its RESIDUAL_ROWS bit is set
#define M_RES uint M = pc.m & 0xffffu; bool RESIDUAL = (pc.m & 0x10000u) != 0u;
#ifdef Q8_OUT
#define STORE_Y(at, v) y[at] = v;
#else
#include "bf16.glsl"
#include "y_half.glsl"
// y as bf16 or f16 where pc.m's Y_BF16_ROWS or Y_F16_ROWS bit is set
#define STORE_Y(at, v) if ((pc.m & 0x60000u) != 0u) { y16[at] = y_half(v, (pc.m & 0x40000u) != 0u); } else { y[at] = v; }
#endif

#ifdef PAIR_BLOCKS
// Q4_0 only: a lane takes two neighbouring blocks, 36 bytes and 4-aligned (an even count a row, the matrix 4-aligned):
// nine 32-bit reads in place of eighteen 16-bit ones, the load latency that bounds the long rows halved in count
layout(std430, binding = 0) readonly buffer W32 { uint w32[]; };
void main() {
    M_RES
    uint row0 = (gl_WorkGroupID.y * pc.groups_x + gl_WorkGroupID.x) * ROWS;
    uint tid = gl_LocalInvocationID.x;
    uint blocks = pc.cols / QK;
    float acc[ROWS * MAX_M];
    [[unroll]] for (uint i = 0; i < ROWS * MAX_M; i++) {
        acc[i] = 0.0;
    }
    for (uint pb = tid; pb < blocks / 2; pb += THREADS) {
        uint b = 2 * pb;
        float d[ROWS * 2];
        uvec4 lo[ROWS * 2];
        uvec4 hi[ROWS * 2];
        [[unroll]] for (uint r = 0; r < ROWS; r++) {
            uint at = (pc.w_base + (min(row0 + r, pc.rows - 1) * blocks + b) * SUPER_U16) / 2;
            uint v[9];
            [[unroll]] for (uint i = 0; i < 9; i++) {
                v[i] = w32[at + i];
            }
            uvec4 q0 = uvec4((v[0] >> 16) | (v[1] << 16), (v[1] >> 16) | (v[2] << 16), (v[2] >> 16) | (v[3] << 16),
                (v[3] >> 16) | (v[4] << 16));
            uvec4 q1 = uvec4(v[5], v[6], v[7], v[8]);
            d[2 * r] = unpackHalf2x16(v[0]).x;
            d[2 * r + 1] = unpackHalf2x16(v[4]).y;
            lo[2 * r] = q0 & 0x0f0f0f0fu;
            hi[2 * r] = (q0 >> 4) & 0x0f0f0f0fu;
            lo[2 * r + 1] = q1 & 0x0f0f0f0fu;
            hi[2 * r + 1] = (q1 >> 4) & 0x0f0f0f0fu;
        }
        [[unroll]] for (uint mi = 0; mi < MAX_M; mi++) {
            if (mi >= M) {
                break;
            }
            [[unroll]] for (uint pass = 0; pass < 2; pass++) {
                if (pass == 1 && !RESIDUAL) {
                    break;
                }
                [[unroll]] for (uint k = 0; k < 2; k++) {
                    uint xb = mi * blocks + b + k + pass * M * blocks;
                    uvec4 x_lo = XQ(2 * xb), x_hi = XQ(2 * xb + 1);
                    vec2 sx = XS(pc.s_off + xb);
                    [[unroll]] for (uint r = 0; r < ROWS; r++) {
                        acc[r * MAX_M + mi] += block_dot(lo[2 * r + k], hi[2 * r + k], d[2 * r + k], x_lo, x_hi, sx);
                    }
                }
            }
        }
    }
    [[unroll]] for (uint mi = 0; mi < MAX_M; mi++) {
        if (mi >= M) {
            break;
        }
        REDUCE_BODY(mi)
    }
    barrier();
    if (tid == 0) {
        for (uint r = 0; r < ROWS; r++) {
            if (row0 + r >= pc.rows) {
                break;
            }
            for (uint mi = 0; mi < M; mi++) {
                float sum = 0.0;
                for (uint g = 0; g < gl_NumSubgroups; g++) {
                    sum += partial[r * MAX_M + mi][g];
                }
                STORE_Y(pc.y_base + mi * pc.rows + row0 + r, sum)
            }
        }
    }
}
#elif defined(SHORT_ROWS)
// Rows of few blocks (MATVEC_SHORT_COLS): SHORT_LANES lanes a row, each over every SHORT_LANES-th block of it, summed
// by a clustered subgroup add, so no lane carries the other rows' sums and no shared memory or barrier is needed.
void main() {
    M_RES
    uint tid = gl_LocalInvocationID.x;
    uint row = (gl_WorkGroupID.y * pc.groups_x + gl_WorkGroupID.x) * ROWS + tid / SHORT_LANES;
    uint lane = tid % SHORT_LANES;
    uint blocks = pc.cols / QK;
    // a row past the matrix decodes the last one, its sums never written
    uint w_row = min(row, pc.rows - 1);
    float acc[MAX_M];
    [[unroll]] for (uint mi = 0; mi < MAX_M; mi++) {
        acc[mi] = 0.0;
    }
    for (uint b = lane; b < blocks; b += SHORT_LANES) {
        uvec4 lo, hi;
        COEF coef = pack_coef(unpack(pc.w_base, w_row, b, blocks, lo, hi));
        [[unroll]] for (uint mi = 0; mi < MAX_M; mi++) {
            if (mi >= M) {
                break;
            }
            uint xb = mi * blocks + b;
            acc[mi] += block_dot(lo, hi, coef, XQ(2 * xb), XQ(2 * xb + 1), pack_xs(XS(pc.s_off + xb)));
            if (RESIDUAL) {
                uint rb = xb + M * blocks;
                acc[mi] += block_dot(lo, hi, coef, XQ(2 * rb), XQ(2 * rb + 1), pack_xs(XS(pc.s_off + rb)));
            }
        }
    }
    [[unroll]] for (uint mi = 0; mi < MAX_M; mi++) {
        if (mi >= M) {
            break;
        }
        float sum = subgroupClusteredAdd(acc[mi], SHORT_LANES);
        if (lane == 0 && row < pc.rows) {
            STORE_Y(pc.y_base + mi * pc.rows + row, sum)
        }
    }
}
#else
void main() {
    M_RES
#ifdef TYPE_SHARED_INIT
    // the block type's lookup tables into shared memory, before any thread can leave
    type_shared_init();
#endif
    uint row0 = (gl_WorkGroupID.y * pc.groups_x + gl_WorkGroupID.x) * ROWS;
    uint tid = gl_LocalInvocationID.x;
    uint blocks = pc.cols / QK;
    float acc[ROWS * MAX_M];
    [[unroll]] for (uint i = 0; i < ROWS * MAX_M; i++) {
        acc[i] = 0.0;
    }
#ifdef GLU
    float acc2[ROWS * MAX_M];
    [[unroll]] for (uint i = 0; i < ROWS * MAX_M; i++) {
        acc2[i] = 0.0;
    }
#endif
    for (uint b = tid; b < blocks; b += THREADS) {
        COEF coef[ROWS];
        uvec4 lo[ROWS];
        uvec4 hi[ROWS];
        [[unroll]] for (uint r = 0; r < ROWS; r++) {
            // a row past the matrix decodes the last one, its sums never written
            coef[r] = pack_coef(unpack(pc.w_base, min(row0 + r, pc.rows - 1), b, blocks, lo[r], hi[r]));
        }
#ifdef GLU
        COEF coef2[ROWS];
        uvec4 lo2[ROWS];
        uvec4 hi2[ROWS];
        wsel = 1u;
        [[unroll]] for (uint r = 0; r < ROWS; r++) {
            coef2[r] = pack_coef(unpack(pc.w2_base, min(row0 + r, pc.rows - 1), b, blocks, lo2[r], hi2[r]));
        }
        wsel = 0u;
#endif
#ifdef UNROLL_M
        // unrolled here: the driver keeps a hinted loop rolled
        ACCUM_ROW(0u) ACCUM_ROW(1u) ACCUM_ROW(2u) ACCUM_ROW(3u)
        ACCUM_ROW(4u) ACCUM_ROW(5u) ACCUM_ROW(6u) ACCUM_ROW(7u)
#else
        // constant bounds, so the accumulators stay in registers
        [[unroll]] for (uint mi = 0; mi < MAX_M; mi++) {
            if (mi >= M) {
                break;
            }
            ACCUM_BODY(mi)
        }
#endif
    }
#ifdef UNROLL_M
    REDUCE_ROW(0u) REDUCE_ROW(1u) REDUCE_ROW(2u) REDUCE_ROW(3u)
    REDUCE_ROW(4u) REDUCE_ROW(5u) REDUCE_ROW(6u) REDUCE_ROW(7u)
#else
    [[unroll]] for (uint mi = 0; mi < MAX_M; mi++) {
        if (mi >= M) {
            break;
        }
        REDUCE_BODY(mi)
    }
#endif
    barrier();
    if (tid == 0) {
        for (uint r = 0; r < ROWS; r++) {
            if (row0 + r >= pc.rows) {
                break;
            }
            for (uint mi = 0; mi < M; mi++) {
                float sum = 0.0;
                for (uint g = 0; g < gl_NumSubgroups; g++) {
                    sum += partial[r * MAX_M + mi][g];
                }
#ifdef GLU
                float sum2 = 0.0;
                for (uint g = 0; g < gl_NumSubgroups; g++) {
                    sum2 += partial2[r * MAX_M + mi][g];
                }
                sum = glu(pc.act, sum * pc.gate_scale, sum2 * pc.up_scale);
#endif
#ifdef PROBE_NO_Y
                // a sum no input makes, so the work stays live
                if (sum != uintBitsToFloat(pc.rows | 0x7f800000u)) {
                    continue;
                }
#endif
                STORE_Y(pc.y_base + mi * pc.rows + row0 + r, sum)
            }
        }
    }
#ifdef Q8_OUT
    if (tid == 0) {
        memoryBarrierBuffer();
        uint arrived = atomicAdd(done[row0 / QK], 1u);
        last_of_block = arrived == QK / ROWS - 1u;
        if (last_of_block) {
            done[row0 / QK] = 0u;
        }
    }
    barrier();
    if (last_of_block) {
        memoryBarrierBuffer();
        // quantize_q8_1's arithmetic, so the blocks match its: a value a lane where the workgroup is one subgroup of
        // a block's width (the max and the sum are order-free), else a block a thread
        if (THREADS == QK && gl_NumSubgroups == 1) {
            for (uint mi = 0; mi < M; mi++) {
                uint i = mi * (pc.rows / QK) + row0 / QK;
                float v = y[pc.y_base + i * QK + tid];
                float d = subgroupMax(abs(v)) / 127.0;
                float inv = d > 0.0 ? 1.0 / d : 0.0;
                int q = int(round(v * inv));
                int qsum = subgroupAdd(q);
                uint packed = subgroupClusteredOr((uint(q) & 0xffu) << (8 * (tid % 4)), 4);
                if (tid % 4 == 0) {
                    uint word = tid / 4;
                    oq[2 * i + word / 4][word % 4] = packed;
                }
                if (tid == 0) {
                    os[pc.out_s_off + i] = vec2(d, d * float(qsum));
                }
            }
            return;
        }
        for (uint mi = tid; mi < M; mi += THREADS) {
            uint i = mi * (pc.rows / QK) + row0 / QK;
            uint xb = pc.y_base + i * QK;
            float amax = 0.0;
            for (uint j = 0; j < QK; j++) {
                amax = max(amax, abs(y[xb + j]));
            }
            float d = amax / 127.0;
            float inv = d > 0.0 ? 1.0 / d : 0.0;
            int qsum = 0;
            uint words[QK / 4];
            for (uint wi = 0; wi < QK / 4; wi++) {
                uint packed = 0;
                for (uint k = 0; k < 4; k++) {
                    int v = int(round(y[xb + 4 * wi + k] * inv));
                    qsum += v;
                    packed |= (uint(v) & 0xffu) << (8 * k);
                }
                words[wi] = packed;
            }
            oq[2 * i] = uvec4(words[0], words[1], words[2], words[3]);
            oq[2 * i + 1] = uvec4(words[4], words[5], words[6], words[7]);
            os[pc.out_s_off + i] = vec2(d, d * float(qsum));
        }
    }
#endif
}
#endif
