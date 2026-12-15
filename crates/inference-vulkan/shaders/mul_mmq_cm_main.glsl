#include "block_at.glsl"
#include "kit_matrix_layout.glsl"

#if SPLIT_HALVES
#error "mul_mmq_cm takes a scale and offset a block"
#endif

const uint THREADS = 256;
const uint SUBGROUP = 32;
const uint QK = 32;
#ifndef BN
#define BN 128
#endif
#ifndef WN
#define WN 64
#endif
const uint BM = 128;
const uint BK = 4;
// the int8 product's depth the device offers: 16 (RDNA3, two products a block) or 32 (NVIDIA's only int8 shapes)
layout(constant_id = 0) const uint CK = 32;
const uint HALVES = QK / CK;
// only NVIDIA lists 32-deep int8 products
const bool NV_LAYOUT = CK == 32;
// 1.5 * 2^23: int32 sums under 2^22 added to its bits are the bits of the float bias + sum (a block's sum is under 2^19)
const int ACC_BIAS_BITS = 0x4B400000;
const float ACC_BIAS = 12582912.0;
// a subgroup's tile: the workgroup's subgroups split BM into BM / WM and BN into the rest
const uint WM = BM / (THREADS / SUBGROUP / (BN / WN));
const uint CM = 16;
const uint CM_ROWS = WM / CM;
const uint CM_COLS = WN / CM;
const uint ELEMS = CM * CM / SUBGROUP;
// a row's packed words in shared memory, BK blocks of 8 and a pad that spreads banks
const uint PITCH = BK * 8 + 4;

shared uint a_q[BM * PITCH];
// a weight block's (scale, offset)
shared vec2 a_c[BK * BM];
shared uint b_q[BN * PITCH];
// a token block's (d, d * sum q)
shared vec2 b_s[BK * BN];
// row * CM + col at each place of an int32 accumulator, loaded once to read which elements a lane holds
shared int lay_probe[CM * CM];

// a thread's share of a step's weight and token blocks, read a step ahead so the reads overlap the products
const uint A_LOADS = (BM * BK + THREADS - 1) / THREADS;
const uint B_LOADS = (BN * BK + THREADS - 1) / THREADS;
#if defined(UNPACK_BLOCK_WORDS) && defined(WORDS_ALIAS)
// a tile row's BK blocks are contiguous whole words (the caller's: an even u16 offset, steps of whole BK blocks in
// rows of an even count): lanes read consecutive words, unpacked from shared
#define RAW_A
const uint ROW_WORDS = BK * SUPER_U16 / 2;
const uint RAW_LOADS = (BM * ROW_WORDS + THREADS - 1) / THREADS;
shared uint a_raw[BM * ROW_WORDS];
uint pa_raw[RAW_LOADS];

vec4 unpack_raw(uint base, out uvec4 lo, out uvec4 hi) {
    UNPACK_BLOCK_WORDS(a_raw, base)
}
#else
uvec4 pa_lo[A_LOADS];
uvec4 pa_hi[A_LOADS];
vec2 pa_c[A_LOADS];
#endif
uvec4 pb_lo[B_LOADS];
uvec4 pb_hi[B_LOADS];
vec2 pb_s[B_LOADS];

void prefetch(uint k0, uint n0, uint tokens, uint w_matrix, uint blocks) {
    uint t = gl_LocalInvocationID.x;
#ifdef RAW_A
    [[unroll]] for (uint l = 0; l < RAW_LOADS; l++) {
        uint i = t + l * THREADS;
        uint lr = i / ROW_WORDS;
        uint wi = i % ROW_WORDS;
        pa_raw[l] = 0u;
        if (i < BM * ROW_WORDS && n0 + lr < pc.rows) {
            pa_raw[l] = w32[(w_matrix + ((n0 + lr) * blocks + k0) * SUPER_U16) / 2 + wi];
        }
    }
#else
    [[unroll]] for (uint l = 0; l < A_LOADS; l++) {
        uint i = t + l * THREADS;
        uint lr = i / BK;
        uint b = k0 + i % BK;
        pa_lo[l] = uvec4(0);
        pa_hi[l] = uvec4(0);
        vec4 c = vec4(0.0);
        if (i < BM * BK && n0 + lr < pc.rows && b < blocks) {
            c = unpack(w_matrix, n0 + lr, b, blocks, pa_lo[l], pa_hi[l]);
        }
        pa_c[l] = c.xz;
    }
#endif
    [[unroll]] for (uint l = 0; l < B_LOADS; l++) {
        uint i = t + l * THREADS;
        uint xr = i / BK;
        uint b = k0 + i % BK;
        pb_lo[l] = uvec4(0);
        pb_hi[l] = uvec4(0);
        pb_s[l] = vec2(0.0);
        if (i < BN * BK && xr < tokens && b < blocks) {
            uint xb = x_row(xr) * blocks + b;
            pb_lo[l] = xq[2 * xb];
            pb_hi[l] = xq[2 * xb + 1];
            pb_s[l] = xs[pc.s_off + xb];
        }
    }
}

void main() {
#ifdef TYPE_SHARED_INIT
    // the block type's lookup tables into shared memory, before any thread can leave
    type_shared_init();
#endif
    uint t = gl_LocalInvocationID.x;
    uint n0 = gl_WorkGroupID.x * BM;
    uint tokens;
    uint w_matrix;
    // uniform across the workgroup, so all leave before any barrier
    if (!begin_tile(tokens, w_matrix)) {
        return;
    }
    uint blocks = pc.cols / QK;
    uint a_row0 = (gl_SubgroupID % (BM / WM)) * WM;
    uint b_col0 = (gl_SubgroupID / (BM / WM)) * WN;
    uint e_row[ELEMS];
    uint e_col[ELEMS];
    // the accumulator's layout is the device's own: each element's row and column, read from a loaded position matrix
    KIT_FILL_POSITIONS(lay_probe, t, THREADS, CM * CM);
    barrier();
    // at NVIDIA's depth its layout (kit_matrix_layout.glsl's, Bench::matrix_layout's on a 3090) is pinned instead, so a
    // lane's scales load once a block; a device laying it out otherwise gets NaNs
    bool layout_held = true;
    {
        coopmat<int32_t, gl_ScopeSubgroup, CM, CM, gl_MatrixUseAccumulator> lay;
        coopMatLoad(lay, lay_probe, 0, CM, gl_CooperativeMatrixLayoutRowMajor);
        [[unroll]] for (uint e = 0; e < ELEMS; e++) {
            if (NV_LAYOUT) {
                e_row[e] = kit_nv_acc16_row(gl_SubgroupInvocationID, e);
                e_col[e] = kit_nv_acc16_col(gl_SubgroupInvocationID, e);
                layout_held = layout_held && kit_layout_at(uint(lay[e]), e_row[e], e_col[e], CM);
            } else {
                e_row[e] = uint(lay[e]) / CM;
                e_col[e] = uint(lay[e]) % CM;
            }
        }
    }

    float sums[CM_ROWS * CM_COLS * ELEMS];
    [[unroll]] for (uint i = 0; i < CM_ROWS * CM_COLS * ELEMS; i++) {
        sums[i] = 0.0;
    }
    prefetch(0, n0, tokens, w_matrix, blocks);
    for (uint k0 = 0; k0 < blocks; k0 += BK) {
#ifdef RAW_A
        [[unroll]] for (uint l = 0; l < RAW_LOADS; l++) {
            uint i = t + l * THREADS;
            if (i < BM * ROW_WORDS) {
                a_raw[i] = pa_raw[l];
            }
        }
        barrier();
        [[unroll]] for (uint l = 0; l < A_LOADS; l++) {
            uint i = t + l * THREADS;
            if (i >= BM * BK) {
                break;
            }
            uvec4 lo;
            uvec4 hi;
            vec4 c = unpack_raw((i / BK) * ROW_WORDS * 2 + (i % BK) * SUPER_U16, lo, hi);
            uint at = (i / BK) * PITCH + (i % BK) * 8;
            [[unroll]] for (uint j = 0; j < 4; j++) {
                a_q[at + j] = lo[j];
                a_q[at + 4 + j] = hi[j];
            }
            a_c[(i % BK) * BM + i / BK] = c.xz;
        }
#else
        [[unroll]] for (uint l = 0; l < A_LOADS; l++) {
            uint i = t + l * THREADS;
            if (i >= BM * BK) {
                break;
            }
            uint at = (i / BK) * PITCH + (i % BK) * 8;
            [[unroll]] for (uint j = 0; j < 4; j++) {
                a_q[at + j] = pa_lo[l][j];
                a_q[at + 4 + j] = pa_hi[l][j];
            }
            a_c[(i % BK) * BM + i / BK] = pa_c[l];
        }
#endif
        [[unroll]] for (uint l = 0; l < B_LOADS; l++) {
            uint i = t + l * THREADS;
            if (i >= BN * BK) {
                break;
            }
            uint at = (i / BK) * PITCH + (i % BK) * 8;
            [[unroll]] for (uint j = 0; j < 4; j++) {
                b_q[at + j] = pb_lo[l][j];
                b_q[at + 4 + j] = pb_hi[l][j];
            }
            b_s[(i % BK) * BN + i / BK] = pb_s[l];
        }
        barrier();
        if (k0 + BK < blocks) {
            prefetch(k0 + BK, n0, tokens, w_matrix, blocks);
        }
        // uniform across the subgroup: its tokens past the tile's are all padding
        if (b_col0 < tokens) {
            [[unroll]] for (uint kb = 0; kb < BK; kb++) {
                coopmat<int8_t, gl_ScopeSubgroup, CM, CK, gl_MatrixUseA> a[CM_ROWS * HALVES];
                coopmat<int8_t, gl_ScopeSubgroup, CK, CM, gl_MatrixUseB> bm[CM_COLS * HALVES];
                [[unroll]] for (uint r = 0; r < CM_ROWS; r++) {
                    [[unroll]] for (uint h = 0; h < HALVES; h++) {
                        coopMatLoad(a[r * HALVES + h], a_q, (a_row0 + r * CM) * PITCH + kb * 8 + h * (CK / 4),
                            PITCH, gl_CooperativeMatrixLayoutRowMajor);
                    }
                }
                [[unroll]] for (uint c = 0; c < CM_COLS; c++) {
                    [[unroll]] for (uint h = 0; h < HALVES; h++) {
                        coopMatLoad(bm[c * HALVES + h], b_q, (b_col0 + c * CM) * PITCH + kb * 8 + h * (CK / 4),
                            PITCH, gl_CooperativeMatrixLayoutColumnMajor);
                    }
                }
                [[unroll]] for (uint r = 0; r < CM_ROWS; r++) {
                    vec2 wc[ELEMS];
                    float nbias[ELEMS];
                    [[unroll]] for (uint e = 0; e < ELEMS; e++) {
                        wc[e] = a_c[kb * BM + a_row0 + r * CM + e_row[e]];
                        nbias[e] = -ACC_BIAS * wc[e].x;
                    }
                    [[unroll]] for (uint c = 0; c < CM_COLS; c++) {
                        // a tile's product scaled as soon as it is done, so one int32 tile is live at a time
                        coopmat<int32_t, gl_ScopeSubgroup, CM, CM, gl_MatrixUseAccumulator> acc =
                            coopmat<int32_t, gl_ScopeSubgroup, CM, CM, gl_MatrixUseAccumulator>(ACC_BIAS_BITS);
                        [[unroll]] for (uint h = 0; h < HALVES; h++) {
                            acc = coopMatMulAdd(a[r * HALVES + h], bm[c * HALVES + h], acc);
                        }
                        uint tile = (r * CM_COLS + c) * ELEMS;
                        [[unroll]] for (uint e = 0; e < ELEMS; e++) {
                            vec2 xd = b_s[kb * BN + b_col0 + c * CM + e_col[e]];
                            // the biased sum's bits are the float bias + q exactly, so one FMA converts and scales
                            float wq = fma(intBitsToFloat(acc[e]), wc[e].x, nbias[e]);
#ifdef NO_OFFSET
                            sums[tile + e] = fma(wq, xd.x, sums[tile + e]);
#else
                            sums[tile + e] = fma(wq, xd.x, fma(wc[e].y, xd.y, sums[tile + e]));
#endif
                        }
                    }
                }
            }
        }
        barrier();
    }
    [[unroll]] for (uint r = 0; r < CM_ROWS; r++) {
        [[unroll]] for (uint c = 0; c < CM_COLS; c++) {
            [[unroll]] for (uint e = 0; e < ELEMS; e++) {
                uint token = b_col0 + c * CM + e_col[e];
                uint row = n0 + a_row0 + r * CM + e_row[e];
                if (token < tokens && row < pc.rows) {
                    uint out_row = y_row(token);
                    float v = layout_held ? sums[(r * CM_COLS + c) * ELEMS + e] : uintBitsToFloat(0x7fc00000u);
                    uint at = pc.y_base + out_row * pc.rows + row;
                    if (y_bf16()) {
                        y16[at] = uint16_t(f32_to_bf16_bits(v));
                    } else {
                        y[at] = v;
                    }
                }
            }
        }
    }
}
