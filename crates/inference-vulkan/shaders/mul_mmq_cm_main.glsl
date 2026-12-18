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

#if defined(WORDS_ALIAS) && (defined(UNPACK_BLOCK_WORDS) || defined(UNPACK_RAW_ROW))
// lanes read a tile row's words for a step consecutively, unpacked from shared: a type's own words a row and their
// places (UNPACK_RAW_ROW), or its BK blocks as contiguous whole words (the caller's: an even u16 offset, steps of whole
// BK blocks in rows of an even count)
#define RAW_A
#ifdef UNPACK_RAW_ROW
const uint ROW_WORDS = RAW_ROW_WORDS;
#else
const uint ROW_WORDS = BK * SUPER_U16 / 2;
#endif
#endif

shared uint a_q[BM * PITCH];
// a weight block's (scale, offset)
shared vec2 a_c[BK * BM];
#if defined(RAW_A) && defined(RAW_SHARES_TOKENS)
// a step's raw weight words go in the token tile's memory, unpacked into a_q before the step's tokens are written
shared uint b_q[BN * PITCH > BM * ROW_WORDS ? BN * PITCH : BM * ROW_WORDS];
#define a_raw b_q
#else
shared uint b_q[BN * PITCH];
#ifdef RAW_A
shared uint a_raw[BM * ROW_WORDS];
#endif
#endif
// a token block's (d, d * sum q)
shared vec2 b_s[BK * BN];
#ifndef NO_OFFSET
// on NVIDIA's layout the min term is a product of its own: the weight blocks' offsets (rows x blocks) times the token
// blocks' d * sum q (blocks x tokens), MIN_K blocks (MIN_K / BK steps) a 16-deep f16 product, as CUDA's half2 x_dm, y ds
const uint MIN_K = 16;
const uint MIN_PITCH = MIN_K + 8;
shared float16_t a_min[BM * MIN_PITCH];
shared float16_t b_min[BN * MIN_PITCH];
#endif
// row * CM + col at each place of an int32 accumulator, loaded once to read which elements a lane holds
shared int lay_probe[CM * CM];

// a thread's share of a step's weight and token blocks, read a step ahead so the reads overlap the products
const uint A_LOADS = (BM * BK + THREADS - 1) / THREADS;
const uint B_LOADS = (BN * BK + THREADS - 1) / THREADS;
#ifdef RAW_A
const uint RAW_LOADS = (BM * ROW_WORDS + THREADS - 1) / THREADS;
uint pa_raw[RAW_LOADS];

uint raw_word_at(uint w_matrix, uint row, uint k0, uint blocks, uint wi) {
#ifdef UNPACK_RAW_ROW
    return RAW_WORD_AT(w_matrix, row, k0, blocks, wi);
#else
    return (w_matrix + (row * blocks + k0) * SUPER_U16) / 2 + wi;
#endif
}

// tile row `row`'s block `kb` of the step at block k0
vec4 unpack_raw(uint row, uint kb, uint k0, out uvec4 lo, out uvec4 hi) {
#ifdef UNPACK_RAW_ROW
    UNPACK_RAW_ROW(a_raw, row * ROW_WORDS, kb, k0)
#else
    uint base = row * ROW_WORDS * 2 + kb * SUPER_U16;
    UNPACK_BLOCK_WORDS(a_raw, base)
#endif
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
            pa_raw[l] = w32[raw_word_at(w_matrix, n0 + lr, k0, blocks, wi)];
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
#ifndef NO_OFFSET
                // the min product's f32 sums are added element by element, so its layout must be the same
                coopmat<float, gl_ScopeSubgroup, CM, CM, gl_MatrixUseAccumulator> flay =
                    coopmat<float, gl_ScopeSubgroup, CM, CM, gl_MatrixUseAccumulator>(lay);
                layout_held = layout_held && kit_layout_at(uint(flay[e]), e_row[e], e_col[e], CM);
#endif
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
            vec4 c = unpack_raw(i / BK, i % BK, k0, lo, hi);
            uint at = (i / BK) * PITCH + (i % BK) * 8;
            [[unroll]] for (uint j = 0; j < 4; j++) {
                a_q[at + j] = lo[j];
                a_q[at + 4 + j] = hi[j];
            }
            a_c[(i % BK) * BM + i / BK] = c.xz;
#ifndef NO_OFFSET
            if (NV_LAYOUT) {
                a_min[(i / BK) * MIN_PITCH + k0 % MIN_K + i % BK] = float16_t(c.z);
            }
#endif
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
#ifndef NO_OFFSET
            if (NV_LAYOUT) {
                a_min[(i / BK) * MIN_PITCH + k0 % MIN_K + i % BK] = float16_t(pa_c[l].y);
            }
#endif
        }
#endif
#ifndef NO_OFFSET
        // a last round short of MIN_K blocks: its slots past the step hold the round before's
        if (NV_LAYOUT && k0 + BK >= blocks && k0 % MIN_K + BK < MIN_K) {
            uint first = k0 % MIN_K + BK;
            uint span = MIN_K - first;
            for (uint i = t; i < (BM + BN) * span; i += THREADS) {
                uint row = i / span;
                uint slot = first + i % span;
                if (row < BM) {
                    a_min[row * MIN_PITCH + slot] = float16_t(0.0);
                } else {
                    b_min[(row - BM) * MIN_PITCH + slot] = float16_t(0.0);
                }
            }
        }
#endif
#if defined(RAW_A) && defined(RAW_SHARES_TOKENS)
        // every thread has unpacked its raw words before the tokens overwrite them
        barrier();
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
#ifndef NO_OFFSET
            if (NV_LAYOUT) {
                b_min[(i / BK) * MIN_PITCH + k0 % MIN_K + i % BK] = float16_t(pb_s[l].y);
            }
#endif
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
#ifndef NO_OFFSET
                            if (!NV_LAYOUT) {
                                sums[tile + e] = fma(wq, xd.x, fma(wc[e].y, xd.y, sums[tile + e]));
                                continue;
                            }
#endif
                            sums[tile + e] = fma(wq, xd.x, sums[tile + e]);
                        }
                    }
                }
            }
#ifndef NO_OFFSET
            if (NV_LAYOUT && ((k0 + BK) % MIN_K == 0 || k0 + BK >= blocks)) {
                coopmat<float16_t, gl_ScopeSubgroup, MIN_K, CM, gl_MatrixUseB> om[CM_COLS];
                [[unroll]] for (uint c = 0; c < CM_COLS; c++) {
                    coopMatLoad(om[c], b_min, (b_col0 + c * CM) * MIN_PITCH, MIN_PITCH,
                        gl_CooperativeMatrixLayoutColumnMajor);
                }
                [[unroll]] for (uint r = 0; r < CM_ROWS; r++) {
                    coopmat<float16_t, gl_ScopeSubgroup, CM, MIN_K, gl_MatrixUseA> oa;
                    coopMatLoad(oa, a_min, (a_row0 + r * CM) * MIN_PITCH, MIN_PITCH,
                        gl_CooperativeMatrixLayoutRowMajor);
                    [[unroll]] for (uint c = 0; c < CM_COLS; c++) {
                        coopmat<float, gl_ScopeSubgroup, CM, CM, gl_MatrixUseAccumulator> mins = coopMatMulAdd(oa,
                            om[c], coopmat<float, gl_ScopeSubgroup, CM, CM, gl_MatrixUseAccumulator>(0.0));
                        uint tile = (r * CM_COLS + c) * ELEMS;
                        [[unroll]] for (uint e = 0; e < ELEMS; e++) {
                            sums[tile + e] += mins[e];
                        }
                    }
                }
            }
#endif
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
                    if (y_format() != 0u) {
                        y16[at] = y_half(v, y_format() == Y_F16_BIT);
                    } else {
                        y[at] = v;
                    }
                }
            }
        }
    }
}
