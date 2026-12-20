// The body of paged_prefill_cm2.comp and paged_prefill_cm2_quant.comp (CACHE_QUANT): paged_prefill_cm_wide's prompt attention (bindings, push constants and partials alike) on NV_cooperative_matrix2,
// for f16 or quantized caches and 256-wide heads: a workgroup takes BR (row, head) pairs of one kv head and walks its split of the
// context in BC-position tiles as flash attention does in workgroup-scope matrices: S = Q K^T, the row max and sum by
// coopMatReduceNV, P = exp(S - M), O rescaled and O += P V in registers. K and V stage through shared memory (the
// cache's paged, eight-dims-interleaved layout, or a quantized cache's HND rows decoded a 32-value group a thread); causal,
// window and QSA's kept bits mask S per element. With QSA_ROWS a workgroup takes one query row's heads of a kv head instead
// (QSA's gathered rows: each row its own kept cells, `cells` positions through its own block-table row), masked past
// the row's kept count.
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_NV_cooperative_matrix2 : require

// 4 subgroups, as the cm2 matmuls (8 got matrices wrong on the 3090's driver); QSA_ROWS's 16-row matrices 2, as fewer
// than 8 rows a subgroup got them wrong too
#ifdef QSA_ROWS
layout(local_size_x = 64) in;
#else
layout(local_size_x = 128) in;
#endif

layout(std430, binding = 0) readonly buffer Q { vec4 q[]; };
#extension GL_GOOGLE_include_directive : require
#include "half4.glsl"
#include "y_half.glsl"
#define SOFTCAP_SPECIALIZED
#include "softcap.glsl"
// Q as bf16 or f16, by q_off's type (half4.glsl)
layout(std430, binding = 0) readonly buffer Q16 { uvec2 q16[]; };
#ifdef CACHE_QUANT
#extension GL_GOOGLE_include_directive : require
#include "kv_quant.glsl"
layout(std430, binding = 1) readonly buffer KC { uint key_cache[]; };
layout(std430, binding = 2) readonly buffer VC { uint value_cache[]; };
#elif defined(CM2_CONTIG_KV)
// contiguous (kv_heads, keys, HS) K and V as f32 (0), bf16 (1) or f16 (2), specialized via constant_id 1 so the
// unrolled staging loop carries zero runtime type branches
layout(constant_id = 1) const uint KV_TYPE = 2u;
layout(std430, binding = 1) readonly buffer KF32 { vec4 k_f32[]; };
layout(std430, binding = 1) readonly buffer K16W { uvec4 k_16w[]; };
layout(std430, binding = 2) readonly buffer VF32 { vec4 v_f32[]; };
layout(std430, binding = 2) readonly buffer V16W { uvec4 v_16w[]; };
#else
layout(std430, binding = 1) readonly buffer KC { f16vec4 key_cache[]; };
layout(std430, binding = 2) readonly buffer VC { f16vec4 value_cache[]; };
#ifdef CM2_WIDE_STAGING
// the same caches 16 bytes a load
layout(std430, binding = 1) readonly buffer KW { uvec4 key_wide[]; };
layout(std430, binding = 2) readonly buffer VW { uvec4 value_wide[]; };
#endif
#endif
layout(std430, binding = 3) readonly buffer BT { uint block_tables[]; };
layout(std430, binding = 4) writeonly buffer P { float part[]; };
#ifndef QSA_ROWS
// with one split (`direct`): the output in its own type, where the partials would go, and a sink score a head
layout(std430, binding = 4) writeonly buffer O16 { uint16_t out16[]; };
layout(std430, binding = 6) readonly buffer S { float sink[]; };
layout(std430, binding = 6) readonly buffer S16 { uint16_t sink16[]; };
#endif
#ifdef QSA_ROWS
// each row's kept positions, `width` a row, and how many of them it keeps
layout(std430, binding = 5) readonly buffer CE { uint cells[]; };
layout(std430, binding = 6) readonly buffer KN { uint kept[]; };

layout(push_constant) uniform PushConstants {
    uint heads;
    uint kv_heads;
    uint head_size;
    uint block_size;
    float scale;
    // in vec4s
    uint q_off;
    // row r's block table at table_off + r * table_width
    uint table_off;
    uint table_width;
    uint rows;
    uint splits;
    // kept positions a split covers, a multiple of BC
    uint span;
    uint k_bits;
    uint v_bits;
    uint cells_off;
    // cells a row
    uint width;
    uint kept_off;
    // a softcap's cap (cap tanh(s / cap) on each scaled score), 0 for none
    float softcap;
} pc;
#else
// a row's kept positions as bits, `keep_words` words a row (QSA's selection); unread where keep_words is 0
layout(std430, binding = 5) readonly buffer KB { uint keep_bits[]; };

layout(push_constant) uniform PushConstants {
    uint heads;
    uint kv_heads;
    uint head_size;
    uint block_size;
    float scale;
    // in vec4s
    uint q_off;
    // the sequence's block-table row
    uint table_off;
    // the sequence's cached positions, the prompt rows' included, and its prompt rows
    uint context;
    uint rows;
    uint splits;
    // positions a split covers, a multiple of BC
    uint span;
    // a quantized cache's K and V bits (unused: f16 caches)
    uint k_bits;
    uint v_bits;
    // a sliding window: a row attends to its last `window` positions (0 for all of them)
    uint window;
    uint keep_words;
    uint keep_off;
    // a softcap's cap (cap tanh(s / cap) on each scaled score), 0 for none
    float softcap;
    // the positions the first prompt row sees, a row more each row after: context - rows + 1 causally, the context
    // bidirectionally (each row's count past it is clamped by the tiles' end)
    uint diag;
    // one split's output written normalized in place of the partials (paged_decode_reduce's arithmetic): its offset and
    // type (f32, bf16, f16), and a sink score a head at `sink_off` (0 for none, else its type plus one)
    uint direct;
    uint o_off;
    uint o_type;
    uint sinks;
    uint sink_off;
    // non-zero: Q and O are head-major (heads, rows, head_size) instead of (rows, heads, head_size)
    uint head_major;
} pc;

// the positions prompt row `pos` sees, past the context bidirectionally
uint seen_len(uint pos) {
    return pc.diag + pos;
}
#endif

#ifdef QSA_ROWS
const uint THREADS = 64;
#else
const uint THREADS = 128;
#endif
// the head width; a 512-wide build takes half the pairs (its O accumulator doubles) and stages V where K was
#ifndef CM2_HS
#define CM2_HS 256
#endif
const uint HS = CM2_HS;
// (row, head) pairs a workgroup, and positions a tile
#ifdef QSA_ROWS
// one row's query heads of a kv head (8 at most), padded to a matrix's 16 rows
const uint BR = 16;
#elif defined(CM2_BR)
const uint BR = CM2_BR;
#else
const uint BR = 64;
#endif
#ifdef CM2_BC
const uint BC = CM2_BC;
#else
const uint BC = 32;
#endif
const uint BC_WORDS = BC / 32;
// tile row strides in halves, padded against bank conflicts: K as (position, dims), V as (dims, position); a kernel
// may set V's pad (a multiple of 8: the matrix loads take 16-byte strides)
const uint K_STRIDE = HS + 8;
#ifndef CM2_V_PAD
#define CM2_V_PAD 8
#endif
const uint V_STRIDE = BC + CM2_V_PAD;
// a masked score: finite, as NVIDIA's exp of -inf came out wrong (see paged_prefill_main.glsl)
const float MASKED = -1e30;
const float MASKED_HALF = -5e29;
const float LOG2E = 1.4426950408889634;
const float LN2 = 0.6931471805599453;

// K's tile then V's (or V over K once the scores are in, CM2_ALIAS_KV: both at 512 wide pass 48 KB); Q stages through
// the same memory before the tiles. Under CM2_CONTIG_KV both K and V stage row-major (BC, K_STRIDE).
#if defined(CM2_CONTIG_KV) && !defined(CM2_CONTIG_V_COLMAJOR)
#ifdef CM2_ALIAS_KV
const uint V_OFF = 0;
const uint TILES = BC * K_STRIDE;
#else
const uint V_OFF = BC * K_STRIDE;
const uint TILES = 2 * BC * K_STRIDE;
#endif
#elif defined(CM2_ALIAS_KV)
const uint V_OFF = 0;
const uint TILES = BC * K_STRIDE > HS * V_STRIDE ? BC * K_STRIDE : HS * V_STRIDE;
#else
const uint V_OFF = BC * K_STRIDE;
const uint TILES = V_OFF + HS * V_STRIDE;
#endif
// as f16vec4s, so a lane's staging stores are whole vectors (the loads' offsets and strides then count vec4s)
shared f16vec4 smem[(BR * K_STRIDE > TILES ? BR * K_STRIDE : TILES) / 4];

// the workgroup's first pair, its tile, and its kv head's query heads (set in main for the element callbacks)
uint pair0;
uint p0;
uint group;

#ifdef QSA_ROWS
// the workgroup's row's kept positions
uint kept_n;

// the workgroup's row for its heads' pairs, past the rows for the padding
uint row_pos(uint r) {
    return r < group ? gl_WorkGroupID.z : pc.rows;
}

// a kept position's place in the cache: its block's row of `kv_heads` blocks and its offset in the block
uint cell_at(uint i) {
    return cells[pc.cells_off + gl_WorkGroupID.z * pc.width + i];
}

uint cell_block(uint cell) {
    return block_tables[pc.table_off + gl_WorkGroupID.z * pc.table_width + cell / pc.block_size];
}

float mask_score(const in uint r, const in uint c, const in float s) {
    return r < group && p0 + c < kept_n ? s : MASKED;
}
#else
uint row_pos(uint r) {
    return (pair0 + r) / group;
}

uint cell_at(uint i) {
    return i;
}

uint cell_block(uint cell) {
    return block_tables[pc.table_off + cell / pc.block_size];
}

// each pair's seen length (0 past pc.rows), precomputed once per workgroup
shared uint row_len[BR];
#ifndef CM2_CONTIG_KV
// the workgroup's rows' kept bits over the tile (BC/32 words a row), and
// whether any row keeps a position in it; read once a tile, not once an element
shared uint keep_tile[BR * BC_WORDS];
shared uint row_rel[BR];
// a batch of the split's tiles some row keeps a position of, in order (all of them without kept bits): the tile loop
// walks this list, so a tile no row keeps costs nothing (a skip inside the loop halved the kernel's rate)
const uint TILE_BATCH = 128;
shared uint tile_flag[TILE_BATCH];
shared uint tile_list[TILE_BATCH];
shared uint tile_count;
#endif

// whether row r (a pair) sees tile column c: its causal length, its window, and the positions it keeps
float mask_score(const in uint r, const in uint c, const in float s) {
    uint len = row_len[r];
    uint p = p0 + c;
    bool seen = p < len && (pc.window == 0 || p + pc.window >= len);
#ifndef CM2_CONTIG_KV
    if (seen && pc.keep_words != 0u) {
        seen = ((keep_tile[row_rel[r] * BC_WORDS + c / 32u] >> (c & 31u)) & 1u) != 0u;
    }
#endif
    return seen ? s : MASKED;
}
#endif

float zero_masked(const in uint r, const in uint c, const in float e, const in float s) {
    return s > MASKED_HALF ? e : 0.0;
}

float max_reduce(const in float a, const in float b) {
    return max(a, b);
}

float smear_reduce(const in float a, const in float b) {
    return a;
}

uint split_i;

// the partials paged_decode_reduce combines: a (row, head, split)'s max, sum, then its unnormalized output
uint part_at(uint r) {
    uint pair = pair0 + r;
    uint head = gl_WorkGroupID.y * group + pair % group;
#ifdef QSA_ROWS
    uint out_row = row_pos(r) * pc.heads + head;
#elif defined(CM2_CONTIG_KV)
    uint out_row = head * pc.rows + row_pos(r);
#else
    uint out_row = pc.head_major != 0u ? (head * pc.rows + row_pos(r)) : (row_pos(r) * pc.heads + head);
#endif
    return (out_row * pc.splits + split_i) * (pc.head_size + 2);
}

float store_m(const in uint r, const in uint c, const in float v) {
    if (c == 0u && row_pos(r) < pc.rows) {
        part[part_at(r)] = v > MASKED_HALF ? v * LN2 : v;
    }
    return v;
}

float store_l(const in uint r, const in uint c, const in float v) {
    if (c == 0u && row_pos(r) < pc.rows) {
        part[part_at(r) + 1u] = v;
    }
    return v;
}

float store_o(const in uint r, const in uint c, const in float v) {
    if (row_pos(r) < pc.rows) {
        part[part_at(r) + 2u + c] = v;
    }
    return v;
}

#ifndef QSA_ROWS
const float SOFTMAX_EPS = 1e-6;
const float NEG_INF = -1.0 / 0.0;
// a pair's max and sum, then the factor its unnormalized output takes
shared float row_m[BR];
shared float row_l[BR];

float keep_m(const in uint r, const in uint c, const in float v) {
    if (c == 0u) {
        row_m[r] = v;
    }
    return v;
}

float keep_l(const in uint r, const in uint c, const in float v) {
    if (c == 0u) {
        row_l[r] = v;
    }
    return v;
}

uint pair_head(uint r) {
    return gl_WorkGroupID.y * group + (pair0 + r) % group;
}

// paged_decode_reduce over one chunk: the sink one more score with a zero value
void scale_rows() {
    for (uint r = gl_LocalInvocationID.x; r < BR; r += THREADS) {
        uint at = pc.sink_off + pair_head(r);
        float s = pc.sinks == 0u ? NEG_INF
            : pc.sinks == 1u ? sink[at] : half_bits_to_f32(uint(sink16[at]), pc.sinks - 1u);
        float s2 = s > NEG_INF ? s * LOG2E : NEG_INF;
        float m = max(row_m[r], s2);
        float w = exp2(row_m[r] - m);
        float l = w * row_l[r] + (s2 > NEG_INF ? exp2(s2 - m) : 0.0);
        row_l[r] = w / (l + SOFTMAX_EPS);
    }
}

float write_o(const in uint r, const in uint c, const in float v) {
    uint pos = row_pos(r);
    if (pos < pc.rows) {
#ifdef CM2_CONTIG_KV
        uint out_row = pair_head(r) * pc.rows + pos;
#else
        uint out_row = pc.head_major != 0u ? (pair_head(r) * pc.rows + pos) : (pos * pc.heads + pair_head(r));
#endif
        uint at = pc.o_off + out_row * pc.head_size + c;
        float y = v * row_l[r];
        if (pc.o_type != 0u) {
            out16[at] = y_half(y, pc.o_type == 2u);
        } else {
            part[at] = y;
        }
    }
    return v;
}
#endif

#ifdef CACHE_QUANT
// NAME(row, g, bits, v): 32-value group g of the quantized row (kv_quant.glsl) at word `row` of BUF, still rotated:
// `bits` wide against an f16 scale, or NVFP4
#define DECODE_GROUP(NAME, BUF)                                                                                      \
    void NAME(uint row, uint g, uint bits, out float v[QGROUP]) {                                                    \
        if (bits == NVFP4_BITS) {                                                                                    \
            uint scales = BUF[row + HS / 8 + g / 2];                                                                 \
            [[unroll]] for (uint k = 0; k < QGROUP; k++) {                                                           \
                uint d = g * QGROUP + k;                                                                             \
                v[k] = nvfp4_value(BUF[row + d / 8], scales, d);                                                     \
            }                                                                                                        \
            return;                                                                                                  \
        }                                                                                                            \
        float mid = float(1u << (bits - 1));                                                                         \
        float s = unpackHalf2x16(BUF[row + HS * bits / 32 + g / 2])[g % 2] / mid;                                    \
        uint mask = (1u << bits) - 1u;                                                                               \
        uint w0 = row + g * bits;                                                                                    \
        [[unroll]] for (uint k = 0; k < QGROUP; k++) {                                                               \
            uint o = k * bits;                                                                                       \
            uint sh = o % 32;                                                                                        \
            uint w = BUF[w0 + o / 32] >> sh;                                                                         \
            if (sh + bits > 32) {                                                                                    \
                w |= BUF[w0 + o / 32 + 1] << (32 - sh);                                                              \
            }                                                                                                        \
            v[k] = (float(w & mask) + 0.5 - mid) * s;                                                                \
        }                                                                                                            \
    }
DECODE_GROUP(decode_key_group, key_cache)
DECODE_GROUP(decode_value_group, value_cache)

// the tile's K rows (kind 0) and V rows (kind 1) from kind `lo` to before `hi` into shared memory: a thread a (position,
// 32-value group) of K or V, positions from `end` zeros; K as (position, dims), V as (dims, position)
void stage_quant_tile(uint end, uint kvh, uint lo, uint hi) {
    uint groups = HS / QGROUP;
    uint bs = pc.block_size;
    for (uint i = gl_LocalInvocationID.x + lo * BC * groups; i < hi * BC * groups; i += THREADS) {
        bool is_value = i >= BC * groups;
        uint e = i % (BC * groups);
        uint p = e / groups;
        uint g = e % groups;
        uint pos = p0 + p;
        uint bits = is_value ? pc.v_bits : pc.k_bits;
        float v[QGROUP];
#if defined(PROBE_NO_K) || defined(PROBE_NO_V)
        // a benchmark's break probe: that kind's tile left zero
        bool probed = false;
#ifdef PROBE_NO_K
        probed = probed || !is_value;
#endif
#ifdef PROBE_NO_V
        probed = probed || is_value;
#endif
        if (pos < end && !probed) {
#else
        if (pos < end) {
#endif
            uint cell = cell_at(pos);
            uint block = cell_block(cell);
            uint row = ((block * pc.kv_heads + kvh) * bs + cell % bs) * quant_row_words(HS, bits);
            if (is_value) {
                decode_value_group(row, g, bits, v);
            } else {
                decode_key_group(row, g, bits, v);
            }
        } else {
            [[unroll]] for (uint k = 0; k < QGROUP; k++) {
                v[k] = 0.0;
            }
        }
        if (is_value) {
            [[unroll]] for (uint k = 0; k < QGROUP; k++) {
                uint at = V_OFF + (g * QGROUP + k) * V_STRIDE + p;
                smem[at / 4][at % 4] = float16_t(v[k]);
            }
        } else {
            [[unroll]] for (uint k = 0; k < QGROUP; k += 4) {
                smem[(p * K_STRIDE + g * QGROUP + k) / 4] = f16vec4(v[k], v[k + 1], v[k + 2], v[k + 3]);
            }
        }
    }
}
#elif defined(CM2_CONTIG_KV)
// contiguous (kv_heads, keys, HS) K (is_value=false) or V (is_value=true) staged row-major (BC, K_STRIDE):
// 8 consecutive dims a thread, d8 fastest for 100% coalesced sequential loads.
// Push fields reused from paged layout: table_off -> k_off, k_bits -> v_off, v_bits -> k_head_stride (vec4s),
// keep_off -> v_head_stride (vec4s), keep_words -> q_head_stride (vec4s).
void load_contig_8(bool is_value, uint at4, out f16vec4 a, out f16vec4 b) {
    if (KV_TYPE == 0u) {
        a = f16vec4(is_value ? v_f32[at4] : k_f32[at4]);
        b = f16vec4(is_value ? v_f32[at4 + 1u] : k_f32[at4 + 1u]);
    } else {
        uvec4 w = is_value ? v_16w[at4 / 2u] : k_16w[at4 / 2u];
        if (KV_TYPE == 2u) {
            a = f16vec4(unpackFloat2x16(w.x), unpackFloat2x16(w.y));
            b = f16vec4(unpackFloat2x16(w.z), unpackFloat2x16(w.w));
        } else {
            a = f16vec4(bf16_bits_to_f32(w.x & 0xffffu), bf16_bits_to_f32(w.x >> 16),
                        bf16_bits_to_f32(w.y & 0xffffu), bf16_bits_to_f32(w.y >> 16));
            b = f16vec4(bf16_bits_to_f32(w.z & 0xffffu), bf16_bits_to_f32(w.z >> 16),
                        bf16_bits_to_f32(w.w & 0xffffu), bf16_bits_to_f32(w.w >> 16));
        }
    }
}

void stage_contig_tile(bool is_value, uint end, uint kvh) {
    uint t = gl_LocalInvocationID.x;
    const uint N_D8 = HS / 8;
    const uint P_STEP = THREADS / N_D8;
    uint d8 = t % N_D8;
    uint p_init = t / N_D8;
    uint off_word = is_value ? pc.k_bits : pc.table_off;
    uint base_v4 = (off_word & OFF_MASK) + kvh * (is_value ? pc.keep_off : pc.v_bits) + d8 * 2u;
#ifdef CM2_CONTIG_V_COLMAJOR
    if (is_value) {
        // Load 4 consecutive positions of the same 8 dims (coalesced across the warp), transpose 4x8 in registers,
        // and store 8 f16vec4s into column-major (HS, V_STRIDE) so coopMatLoad(vb, ColumnMajor) avoids RowMajor B penalty.
        const uint G_STEP = THREADS / N_D8;
        [[unroll]] for (uint g = p_init; g < BC / 4; g += G_STEP) {
            uint p4 = g * 4u;
            f16vec4 a0 = f16vec4(0.0), b0 = f16vec4(0.0);
            f16vec4 a1 = f16vec4(0.0), b1 = f16vec4(0.0);
            f16vec4 a2 = f16vec4(0.0), b2 = f16vec4(0.0);
            f16vec4 a3 = f16vec4(0.0), b3 = f16vec4(0.0);
            if (p0 + p4 + 3u < end) {
                load_contig_8(true, base_v4 + (p0 + p4) * (HS / 4), a0, b0);
                load_contig_8(true, base_v4 + (p0 + p4 + 1u) * (HS / 4), a1, b1);
                load_contig_8(true, base_v4 + (p0 + p4 + 2u) * (HS / 4), a2, b2);
                load_contig_8(true, base_v4 + (p0 + p4 + 3u) * (HS / 4), a3, b3);
            } else {
                if (p0 + p4 < end) { load_contig_8(true, base_v4 + (p0 + p4) * (HS / 4), a0, b0); }
                if (p0 + p4 + 1u < end) { load_contig_8(true, base_v4 + (p0 + p4 + 1u) * (HS / 4), a1, b1); }
                if (p0 + p4 + 2u < end) { load_contig_8(true, base_v4 + (p0 + p4 + 2u) * (HS / 4), a2, b2); }
                if (p0 + p4 + 3u < end) { load_contig_8(true, base_v4 + (p0 + p4 + 3u) * (HS / 4), a3, b3); }
            }
            uint d0 = d8 * 8u;
            smem[(V_OFF + (d0 + 0u) * V_STRIDE + p4) / 4u] = f16vec4(a0.x, a1.x, a2.x, a3.x);
            smem[(V_OFF + (d0 + 1u) * V_STRIDE + p4) / 4u] = f16vec4(a0.y, a1.y, a2.y, a3.y);
            smem[(V_OFF + (d0 + 2u) * V_STRIDE + p4) / 4u] = f16vec4(a0.z, a1.z, a2.z, a3.z);
            smem[(V_OFF + (d0 + 3u) * V_STRIDE + p4) / 4u] = f16vec4(a0.w, a1.w, a2.w, a3.w);
            smem[(V_OFF + (d0 + 4u) * V_STRIDE + p4) / 4u] = f16vec4(b0.x, b1.x, b2.x, b3.x);
            smem[(V_OFF + (d0 + 5u) * V_STRIDE + p4) / 4u] = f16vec4(b0.y, b1.y, b2.y, b3.y);
            smem[(V_OFF + (d0 + 6u) * V_STRIDE + p4) / 4u] = f16vec4(b0.z, b1.z, b2.z, b3.z);
            smem[(V_OFF + (d0 + 7u) * V_STRIDE + p4) / 4u] = f16vec4(b0.w, b1.w, b2.w, b3.w);
        }
        return;
    }
#endif
    uint smem_base = (is_value ? V_OFF : 0u) + d8 * 8u;
    if (p0 + BC <= end) {
        [[unroll]] for (uint p = p_init; p < BC; p += P_STEP) {
            f16vec4 a, b;
            load_contig_8(is_value, base_v4 + (p0 + p) * (HS / 4), a, b);
            uint s_at = (smem_base + p * K_STRIDE) / 4u;
            smem[s_at] = a;
            smem[s_at + 1u] = b;
        }
        return;
    }
    [[unroll]] for (uint p = p_init; p < BC; p += P_STEP) {
        uint pos = p0 + p;
        f16vec4 a = f16vec4(0.0), b = f16vec4(0.0);
        if (pos < end) {
            load_contig_8(is_value, base_v4 + pos * (HS / 4), a, b);
        }
        uint s_at = (smem_base + p * K_STRIDE) / 4u;
        smem[s_at] = a;
        smem[s_at + 1u] = b;
    }
}
#else
// positions fastest, so a subgroup's loads are one dims group's consecutive positions: contiguous in the cache;
// a thread's position is the same each pass (THREADS a multiple of BC), so its block is looked up once and the
// passes' loads unrolled, all in flight together
void stage_key_tile(uint end, uint kvh) {
    uint t = gl_LocalInvocationID.x;
    uint bs = pc.block_size;
    uint p = t % BC;
    uint pos = p0 + p;
#ifdef PROBE_NO_K
    bool live = false;
#else
    bool live = pos < end;
#endif
    // [blocks, kv_heads, head_size / 8, block_size, 8] halves, two f16vec4s a (dims, position)
    uint cell = live ? cell_at(pos) : 0;
    uint row = live ? ((cell_block(cell) * pc.kv_heads + kvh) * (HS / 8)) * bs + cell % bs : 0;
    [[unroll]] for (uint j = 0; j < BC * (HS / 8) / THREADS; j++) {
        uint d8 = t / BC + j * (THREADS / BC);
        f16vec4 a = f16vec4(0.0), b = f16vec4(0.0);
        if (live) {
#ifdef CM2_WIDE_STAGING
            uvec4 w = key_wide[row + d8 * bs];
            a = f16vec4(unpackFloat2x16(w.x), unpackFloat2x16(w.y));
            b = f16vec4(unpackFloat2x16(w.z), unpackFloat2x16(w.w));
#else
            uint at = row + d8 * bs;
            a = key_cache[at * 2];
            b = key_cache[at * 2 + 1];
#endif
        }
        uint k = (p * K_STRIDE + d8 * 8) / 4;
        smem[k] = a;
        smem[k + 1] = b;
    }
}

#ifdef CM2_WIDE_STAGING
// positions pos..pos+7 of a dimension a 16-byte load (one block: bs % 8 == 0)
void stage_value_tile(uint end, uint kvh) {
    uint t = gl_LocalInvocationID.x;
    uint bs = pc.block_size;
    uint p = (t % (BC / 8)) * 8;
    uint pos = p0 + p;
#ifdef PROBE_NO_V
    bool live = false;
#else
    bool live = pos < end;
#endif
    uint row = live ? (cell_block(pos) * pc.kv_heads + kvh) * HS * bs + pos % bs : 0;
    [[unroll]] for (uint j = 0; j < HS * (BC / 8) / THREADS; j++) {
        uint d = t / (BC / 8) + j * (THREADS / (BC / 8));
        f16vec4 a = f16vec4(0.0), b = f16vec4(0.0);
        if (live) {
            uvec4 w = value_wide[(row + d * bs) / 8];
            a = f16vec4(unpackFloat2x16(w.x), unpackFloat2x16(w.y));
            b = f16vec4(unpackFloat2x16(w.z), unpackFloat2x16(w.w));
            for (uint c = 1; c < 8; c++) {
                if (pos + c >= end) {
                    if (c < 4) {
                        a[c] = float16_t(0.0);
                    } else {
                        b[c - 4] = float16_t(0.0);
                    }
                }
            }
        }
        uint at = (V_OFF + d * V_STRIDE + p) / 4;
        smem[at] = a;
        smem[at + 1] = b;
    }
}
#else
void stage_value_tile(uint end, uint kvh) {
    uint t = gl_LocalInvocationID.x;
    uint bs = pc.block_size;
    uint p = (t % (BC / 4)) * 4;
    uint pos = p0 + p;
#ifdef PROBE_NO_V
    bool live = false;
#else
    bool live = pos < end;
#endif
    // [blocks, kv_heads, head_size, block_size]: positions pos..pos+3 of a dimension (one block: bs % 4 == 0;
    // QSA's kept cells run in aligned fours, its blocks and tail a multiple of 4 cells long and aligned)
    uint cell = live ? cell_at(pos) : 0;
    uint row = live ? (cell_block(cell) * pc.kv_heads + kvh) * HS * bs + cell % bs : 0;
    [[unroll]] for (uint j = 0; j < HS * (BC / 4) / THREADS; j++) {
        uint d = t / (BC / 4) + j * (THREADS / (BC / 4));
        f16vec4 v = f16vec4(0.0);
        if (live) {
            v = value_cache[(row + d * bs) / 4];
            for (uint c = 1; c < 4; c++) {
                if (pos + c >= end) {
                    v[c] = float16_t(0.0);
                }
            }
        }
        smem[(V_OFF + d * V_STRIDE + p) / 4] = v;
    }
}
#endif
#endif

#if !defined(QSA_ROWS) && !defined(CM2_CONTIG_KV)
// the batch of tiles from `batch0` some of the workgroup's `rows` rows from `first` keep a position of, into tile_list
// in order; how many
uint list_tiles(uint batch0, uint end, uint first, uint rows) {
    uint t = gl_LocalInvocationID.x;
    uint tiles = min(TILE_BATCH, (end - batch0 + BC - 1) / BC);
    for (uint j = t; j < tiles; j += THREADS) {
        uint kept = 1u;
        if (pc.keep_words != 0u) {
            kept = 0u;
            uint word = (batch0 + j * BC) / 32u;
            for (uint r = 0; r < rows; r++) {
                [[unroll]] for (uint w = 0; w < BC_WORDS; w++) {
                    if (word + w < pc.keep_words) {
                        kept |= keep_bits[pc.keep_off + (first + r) * pc.keep_words + word + w];
                    }
                }
            }
        }
        tile_flag[j] = kept;
    }
    barrier();
    if (t == 0) {
        uint n = 0;
        for (uint j = 0; j < tiles; j++) {
            if (tile_flag[j] != 0u) {
                tile_list[n] = j;
                n++;
            }
        }
        tile_count = n;
    }
    barrier();
    return tile_count;
}
#endif

void main() {
    uint t = gl_LocalInvocationID.x;
    uint split = gl_WorkGroupID.x;
    split_i = split;
    uint kvh = gl_WorkGroupID.y;
    group = pc.heads / pc.kv_heads;
    uint hs4 = HS / 4;
#ifdef QSA_ROWS
    pair0 = 0;
    kept_n = kept[pc.kept_off + gl_WorkGroupID.z];
    uint start = split * pc.span;
    uint end = min(start + pc.span, kept_n);
#else
    // Schedule longest causal rows first (descending z) so the final partial wave runs short rows instead of idling SMs.
    pair0 = (gl_NumWorkGroups.z - 1u - gl_WorkGroupID.z) * BR;

    // the workgroup's last position sees the most
    uint last = min((pair0 + BR - 1) / group + 1, pc.rows);
    uint tile_len = min(seen_len(last - 1u), pc.context);
    uint start = split * pc.span;
    uint end = min(start + pc.span, tile_len);
    uint first_len = seen_len(pair0 / group);
    if (pc.window != 0 && first_len > pc.window) {
        start = max(start, (first_len - pc.window) / BC * BC);
    }
#endif

    // Q's rows, scaled (by LOG2E when uncapped so the inner loop uses exp2 directly), as f16 through `smem`
    float q_scale = CAPPED ? pc.scale : pc.scale * LOG2E;
    for (uint i = t; i < BR * hs4; i += THREADS) {
        uint r = i / hs4;
        uint d = (i % hs4) * 4;
        uint pos = row_pos(r);
        vec4 v = vec4(0.0);
        if (pos < pc.rows) {
            uint head = kvh * group + (pair0 + r) % group;
#ifdef QSA_ROWS
            uint q_at = (pos * pc.heads + head) * hs4 + d / 4;
#elif defined(CM2_CONTIG_KV)
            uint q_at = head * pc.keep_words + pos * hs4 + d / 4;
#else
            uint q_row = pc.head_major != 0u ? (head * pc.rows + pos) : (pos * pc.heads + head);
            uint q_at = q_row * hs4 + d / 4;
#endif
            v = LOAD4(q, q16, (pc.q_off & OFF_MASK) + q_at, pc.q_off >> OFF_TYPE_SHIFT) * q_scale;
        }
        smem[(r * K_STRIDE + d) / 4] = f16vec4(v);
    }
#ifndef QSA_ROWS
    uint first = pair0 / group;
    for (uint r = t; r < BR; r += THREADS) {
        uint pos = row_pos(r);
        row_len[r] = pos < pc.rows ? min(seen_len(pos), pc.context) : 0u;
#ifndef CM2_CONTIG_KV
        row_rel[r] = pos - first;
#endif
    }
#endif
    barrier();
    coopmat<float16_t, gl_ScopeWorkgroup, BR, HS, gl_MatrixUseA> qa;
    coopMatLoad(qa, smem, 0, K_STRIDE / 4, gl_CooperativeMatrixLayoutRowMajor);
    barrier();

    coopmat<float, gl_ScopeWorkgroup, BR, HS, gl_MatrixUseAccumulator> o =
        coopmat<float, gl_ScopeWorkgroup, BR, HS, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeWorkgroup, BR, BC, gl_MatrixUseAccumulator> m =
        coopmat<float, gl_ScopeWorkgroup, BR, BC, gl_MatrixUseAccumulator>(MASKED);
    coopmat<float, gl_ScopeWorkgroup, BR, BC, gl_MatrixUseAccumulator> l =
        coopmat<float, gl_ScopeWorkgroup, BR, BC, gl_MatrixUseAccumulator>(0.0);
    coopmat<float16_t, gl_ScopeWorkgroup, BC, BC, gl_MatrixUseB> ones =
        coopmat<float16_t, gl_ScopeWorkgroup, BC, BC, gl_MatrixUseB>(1.0);

    float inv_cap = CAPPED && pc.softcap > 0.0 ? 1.0 / pc.softcap : 0.0;
    float cap_log2e = CAPPED ? pc.softcap * LOG2E : 0.0;
    uint bs = pc.block_size;
#ifdef QSA_ROWS
    for (p0 = start; p0 < end; p0 += BC) {
#elif defined(CM2_CONTIG_KV)
    uint first_seen = min(first_len, pc.context);
    bool full_rows = pair0 + BR <= pc.rows * group;
    for (p0 = start; p0 < end; p0 += BC) {
#else
    uint wg_rows = min(BR / group, pc.rows - min(first, pc.rows));
    uint first_seen = min(first_len, pc.context);
    bool full_rows = pair0 + BR <= pc.rows * group;
    for (uint batch0 = start; batch0 < end; batch0 += TILE_BATCH * BC) {
    uint batch_count = list_tiles(batch0, end, first, wg_rows);
    for (uint ti = 0; ti < batch_count; ti++) {
        p0 = batch0 + tile_list[ti] * BC;
        if (pc.keep_words != 0u) {
            if (t < wg_rows) {
                uint word = p0 / 32u;
                [[unroll]] for (uint w = 0; w < BC_WORDS; w++) {
                    keep_tile[t * BC_WORDS + w] = word + w < pc.keep_words
                        ? keep_bits[pc.keep_off + (first + t) * pc.keep_words + word + w]
                        : 0u;
                }
            }
            barrier();
        }
#endif
        // stage K (and V too when non-aliased so both global loads fly together; aliased stages V during softmax)
#ifdef CACHE_QUANT
#ifdef CM2_ALIAS_KV
        stage_quant_tile(end, kvh, 0, 1);
#else
        stage_quant_tile(end, kvh, 0, 2);
#endif
#elif defined(CM2_CONTIG_KV)
        stage_contig_tile(false, end, kvh);
#ifndef CM2_ALIAS_KV
        stage_contig_tile(true, end, kvh);
#endif
#else
        stage_key_tile(end, kvh);
#ifndef CM2_ALIAS_KV
        stage_value_tile(end, kvh);
#endif
#endif
        barrier();

        coopmat<float16_t, gl_ScopeWorkgroup, HS, BC, gl_MatrixUseB> kt;
        coopMatLoad(kt, smem, 0, K_STRIDE / 4, gl_CooperativeMatrixLayoutColumnMajor);
        coopmat<float, gl_ScopeWorkgroup, BR, BC, gl_MatrixUseAccumulator> s =
            coopmat<float, gl_ScopeWorkgroup, BR, BC, gl_MatrixUseAccumulator>(0.0);
        s = coopMatMulAdd(qa, kt, s);
#ifdef CM2_ALIAS_KV
        // every subgroup has its keys before the values replace them; stage V before softmax so loads overlap with math
        barrier();
#ifdef CACHE_QUANT
        stage_quant_tile(end, kvh, 1, 2);
#elif defined(CM2_CONTIG_KV)
        stage_contig_tile(true, end, kvh);
#else
        stage_value_tile(end, kvh);
#endif
#endif
        if (CAPPED) {
            [[unroll]] for (uint i = 0; i < s.length(); i++) {
                s[i] = pc.softcap > 0.0
                    ? cap_log2e * tanh(clamp(s[i] * inv_cap, -SOFTCAP_TANH_LIMIT, SOFTCAP_TANH_LIMIT))
                    : s[i] * LOG2E;
            }
        }
#if defined(QSA_ROWS) || defined(CM2_NO_INTERIOR)
        const bool interior = false;
#elif defined(CM2_CONTIG_KV)
        bool interior = full_rows
            && p0 + BC <= first_seen
            && (pc.window == 0u || p0 + pc.window >= tile_len);
#else
        bool interior = full_rows
            && pc.keep_words == 0u
            && p0 + BC <= first_seen
            && (pc.window == 0u || p0 + pc.window >= tile_len);
#endif
        if (!interior) {
            coopMatPerElementNV(s, s, mask_score);
        }

        coopmat<float, gl_ScopeWorkgroup, BR, BC, gl_MatrixUseAccumulator> rowmax, m_new, p, em;
        coopMatReduceNV(rowmax, s, gl_CooperativeMatrixReduceRowNV, max_reduce);
        m_new = coopmat<float, gl_ScopeWorkgroup, BR, BC, gl_MatrixUseAccumulator>(0.0);
        [[unroll]] for (uint i = 0; i < m_new.length(); i++) {
            m_new[i] = max(m[i], rowmax[i]);
        }
        p = s - m_new;
        [[unroll]] for (uint i = 0; i < p.length(); i++) {
            p[i] = exp2(p[i]);
        }
        if (!interior) {
            coopMatPerElementNV(p, p, zero_masked, s);
        }
        em = m - m_new;
        [[unroll]] for (uint i = 0; i < em.length(); i++) {
            em[i] = exp2(em[i]);
        }
        m = m_new;

        coopmat<float16_t, gl_ScopeWorkgroup, BR, BC, gl_MatrixUseA> pa =
            coopmat<float16_t, gl_ScopeWorkgroup, BR, BC, gl_MatrixUseA>(p);
        coopmat<float, gl_ScopeWorkgroup, BR, BC, gl_MatrixUseAccumulator> rowsum =
            coopmat<float, gl_ScopeWorkgroup, BR, BC, gl_MatrixUseAccumulator>(0.0);
        rowsum = coopMatMulAdd(pa, ones, rowsum);
        l = em * l + rowsum;

        coopmat<float, gl_ScopeWorkgroup, BR, HS, gl_MatrixUseAccumulator> em_wide;
        coopMatReduceNV(em_wide, em, gl_CooperativeMatrixReduceRowNV, smear_reduce);
        o = o * em_wide;
#ifdef CM2_ALIAS_KV
        barrier();
#endif
        coopmat<float16_t, gl_ScopeWorkgroup, BC, HS, gl_MatrixUseB> vb;
#if defined(CM2_CONTIG_KV) && !defined(CM2_CONTIG_V_COLMAJOR)
        coopMatLoad(vb, smem, V_OFF / 4, K_STRIDE / 4, gl_CooperativeMatrixLayoutRowMajor);
#else
        coopMatLoad(vb, smem, V_OFF / 4, V_STRIDE / 4, gl_CooperativeMatrixLayoutColumnMajor);
#endif
        o = coopMatMulAdd(pa, vb, o);
        barrier();
    }
#if !defined(QSA_ROWS) && !defined(CM2_CONTIG_KV)
    // every thread read the batch's count before the next batch's list replaces it
    barrier();
    }
#endif

#ifndef QSA_ROWS
    if (pc.direct != 0u) {
        coopMatPerElementNV(m, m, keep_m);
        coopMatPerElementNV(l, l, keep_l);
        barrier();
        scale_rows();
        barrier();
        coopMatPerElementNV(o, o, write_o);
        return;
    }
#endif
    coopMatPerElementNV(m, m, store_m);
    coopMatPerElementNV(l, l, store_l);
    coopMatPerElementNV(o, o, store_o);
}
