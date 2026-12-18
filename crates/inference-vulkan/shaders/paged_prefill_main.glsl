// One sequence's prompt rows against vLLM-layout caches (x = 4; f32, or f16 with CACHE_F16) through its block table,
// row r of `rows` causal over the first `context - rows + r + 1` positions, split over the context: a workgroup a
// (split, kv head, ROWS query rows) holds each (row, query head of the kv head) in LANES threads (a part of the head
// each), stages TILE positions of keys and values in shared memory for every row to read, and keeps a flash-style
// running max, exponential sum and value sum over its split. It writes paged_decode's partials (max, sum, value sum
// a (row, head, split)), which paged_decode_reduce combines.
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_EXT_control_flow_attributes : require

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer Q { vec4 q[]; };
#extension GL_GOOGLE_include_directive : require
#include "half4.glsl"
#define SOFTCAP_SPECIALIZED
#include "softcap.glsl"
// Q as bf16 or f16, by q_off's type (half4.glsl)
layout(std430, binding = 0) readonly buffer Q16 { uvec2 q16[]; };
#ifdef CACHE_F16
#define CACHE_VEC4 f16vec4
#else
#define CACHE_VEC4 vec4
#endif

// where vec4 `r` of a block's keys sits: its position, and its four dimensions' index (in fours). A key row holds
// 16 bytes of dimensions a position (x): 4 f32s, so a vec4 a (dims, position); or 8 f16s, two vec4s a position
uint key_position(uint r, uint bs) {
#ifdef CACHE_F16
    return (r / 2) % bs;
#else
    return r % bs;
#endif
}

uint key_dims(uint r, uint bs) {
#ifdef CACHE_F16
    return (r / (2 * bs)) * 2 + r % 2;
#else
    return r / bs;
#endif
}
#ifdef CACHE_QUANT
layout(std430, binding = 1) readonly buffer KC { uint key_cache[]; };
layout(std430, binding = 2) readonly buffer VC { uint value_cache[]; };
#include "kv_quant.glsl"
QUANT_READER(key_at, key_cache)
QUANT_READER(value_at, value_cache)
#else
layout(std430, binding = 1) readonly buffer KC { CACHE_VEC4 key_cache[]; };
layout(std430, binding = 2) readonly buffer VC { CACHE_VEC4 value_cache[]; };
#endif
layout(std430, binding = 3) readonly buffer BT { uint block_tables[]; };
layout(std430, binding = 4) writeonly buffer P { float part[]; };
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
    // positions a split covers, a multiple of TILE
    uint span;
    // a quantized cache's K and V bits
    uint k_bits;
    uint v_bits;
    // a sliding window: a row attends to its last `window` positions (0 for all of them)
    uint window;
    // words a row of `keep_bits` holds, 0 for no selection, and where the first row's start
    uint keep_words;
    uint keep_off;
    // a softcap's cap (cap tanh(s / cap) on each scaled score), 0 for none
    float softcap;
    // the positions the first prompt row sees, a row more each row after: context - rows + 1 causally, the context
    // bidirectionally (each row's count past it is clamped by the tiles' end)
    uint diag;
} pc;

// the positions prompt row `pos` sees, past the context bidirectionally
uint seen_len(uint pos) {
    return pc.diag + pos;
}
#ifdef CACHE_QUANT
// the first word of an HND row: block `block`'s position `p` of kv head `kvh`
uint quant_row(uint block, uint kvh, uint p, uint words) {
    return ((block * pc.kv_heads + kvh) * pc.block_size + p) * words;
}
#endif

const uint THREADS = 256;
const uint MAX_GROUP = 16;
const uint TILE = 32;
// the wide build (head size 256) holds a (row, head) in four threads and stages the tiles as f16, so its registers
// and shared tiles stay the narrow build's
#ifdef PREFILL_WIDE
const uint MAX_HEAD4 = 64;
const uint LANES = 4;
#define STAGE_VEC4 f16vec4
#define STAGE_FLOAT float16_t
#else
const uint MAX_HEAD4 = 32;
const uint LANES = 2;
#define STAGE_VEC4 vec4
#define STAGE_FLOAT float
#endif
const uint ROWS = THREADS / (LANES * MAX_GROUP);
// a thread's part of a head, in vec4s
const uint HALF4 = MAX_HEAD4 / LANES;
// a masked score: finite, as -inf scores came out wrong through exp on NVIDIA's driver (half the masked positions'
// weight leaked into the sums); a tile of nothing but these leaves the running sums alone
const float MASKED = -1e30;

// whether row `row` keeps position `p`: every position without a selection
bool kept(uint row, uint p) {
    return pc.keep_words == 0u || ((keep_bits[pc.keep_off + row * pc.keep_words + p / 32u] >> (p % 32u)) & 1u) != 0u;
}

// a tile's keys and values, a position a padded row of vec4s
const uint ROW4 = MAX_HEAD4 + 1;
shared STAGE_VEC4 keys[TILE * ROW4];
// values as floats: the transposing loader writes single components, which a vec4 array would turn into racing
// whole-vector stores
shared STAGE_FLOAT vals[TILE * ROW4 * 4];

void main() {
    uint split = gl_WorkGroupID.x;
    uint kvh = gl_WorkGroupID.y;
    uint row0 = gl_WorkGroupID.z * ROWS;
    uint t = gl_LocalInvocationID.x;
    uint group = pc.heads / pc.kv_heads;
    uint hs4 = pc.head_size / 4;
    uint half4 = hs4 / LANES;
    uint bs = pc.block_size;
    uint block_vec4s = hs4 * bs;
    uint kv_slab = kvh * block_vec4s;
#ifdef CACHE_QUANT
    uint k_words = quant_row_words(pc.head_size, pc.k_bits);
    uint v_words = quant_row_words(pc.head_size, pc.v_bits);
#endif

    // LANES threads a (row, head): lane `side` holds vec4s side * half4..
    uint pair = t / LANES;
    uint side = t % LANES;
    uint r = pair / MAX_GROUP;
    uint g = pair % MAX_GROUP;
    uint row = row0 + r;
    bool live = row < pc.rows && g < group;
    uint len = live ? seen_len(row) : 0;
    uint head = kvh * group + g;

    uint table = pc.table_off;
    // the workgroup's last row sees the most positions
    uint tile_len = min(seen_len(min(row0 + ROWS, pc.rows) - 1u), pc.context);
    uint start = split * pc.span;
    uint end = min(start + pc.span, tile_len);
    // the tiles before the workgroup's first row's window hold nothing any of its rows sees
    uint first_len = seen_len(row0);
    if (pc.window != 0 && first_len > pc.window) {
        start = max(start, (first_len - pc.window) / TILE * TILE);
    }

    vec4 qv[HALF4];
    vec4 acc[HALF4];
    [[unroll]] for (uint i = 0; i < HALF4; i++) {
        qv[i] = live && i < half4 ? LOAD4(q, q16, (pc.q_off & OFF_MASK) + (row * pc.heads + head) * hs4 + side * half4 + i,
                                          pc.q_off >> OFF_TYPE_SHIFT)
                                  : vec4(0.0);
        acc[i] = vec4(0.0);
    }
    float m = MASKED;
    float l = 0.0;

    for (uint p0 = start; p0 < end; p0 += TILE) {
        uint first_block = p0 / bs;
        // keys are contiguous a block as (d / 4, position) vec4s, values as (d, position / 4) vec4s; past the
        // workgroup's longest context both are zeros, so a stale NaN there cannot leak
#ifdef CACHE_QUANT
        for (uint i = t; i < TILE * hs4; i += THREADS) {
            uint p = i / hs4;
            uint d = (i % hs4) * 4;
            vec4 v = vec4(0.0);
            if (p0 + p < end) {
                uint row = quant_row(block_tables[table + first_block + p / bs], kvh, p % bs, k_words);
                v = vec4(key_at(row, d, pc.k_bits, pc.head_size), key_at(row, d + 1, pc.k_bits, pc.head_size),
                         key_at(row, d + 2, pc.k_bits, pc.head_size), key_at(row, d + 3, pc.k_bits, pc.head_size));
            }
            keys[p * ROW4 + d / 4] = STAGE_VEC4(v);
        }
        for (uint i = t; i < TILE * hs4; i += THREADS) {
            uint p = i / hs4;
            uint d = (i % hs4) * 4;
            uint row = 0;
            bool in_span = p0 + p < end;
            if (in_span) {
                row = quant_row(block_tables[table + first_block + p / bs], kvh, p % bs, v_words);
            }
            [[unroll]] for (uint c = 0; c < 4; c++) {
                vals[p * ROW4 * 4 + d + c] =
                    STAGE_FLOAT(in_span ? value_at(row, d + c, pc.v_bits, pc.head_size) : 0.0);
            }
        }
#else
        for (uint i = t; i < TILE * hs4; i += THREADS) {
            uint bt = i / block_vec4s;
            uint rr = i % block_vec4s;
            uint p = bt * bs + key_position(rr, bs);
            vec4 v = vec4(0.0);
            if (p0 + p < end) {
                uint block = block_tables[table + first_block + bt];
                v = vec4(key_cache[block * pc.kv_heads * block_vec4s + kv_slab + rr]);
            }
            keys[p * ROW4 + key_dims(rr, bs)] = STAGE_VEC4(v);
        }
        for (uint i = t; i < TILE * hs4; i += THREADS) {
            uint bt = i / block_vec4s;
            uint rr = i % block_vec4s;
            uint d = rr / (bs / 4);
            uint p4 = bt * (bs / 4) + rr % (bs / 4);
            vec4 v = vec4(0.0);
            if (p0 + p4 * 4 < end) {
                uint block = block_tables[table + first_block + bt];
                v = vec4(value_cache[block * pc.kv_heads * block_vec4s + kv_slab + rr]);
                uint valid = end - (p0 + p4 * 4);
                if (valid < 4) {
                    v = vec4(v.x, valid > 1 ? v.y : 0.0, valid > 2 ? v.z : 0.0, 0.0);
                }
            }
            [[unroll]] for (uint c = 0; c < 4; c++) {
                vals[(p4 * 4 + c) * ROW4 * 4 + d] = STAGE_FLOAT(v[c]);
            }
        }
#endif
        barrier();
        float s[TILE];
        float tile_max = MASKED;
        [[unroll]] for (uint p = 0; p < TILE; p++) {
            float dot_half = 0.0;
            [[unroll]] for (uint i = 0; i < HALF4; i++) {
                if (i < half4) {
                    dot_half += dot(qv[i], vec4(keys[p * ROW4 + side * half4 + i]));
                }
            }
            float sc = subgroupClusteredAdd(dot_half, LANES) * pc.scale;
            bool seen = p0 + p < min(len, end) && (pc.window == 0 || p0 + p + pc.window >= len);
            seen = seen && kept(row, p0 + p);
            s[p] = seen ? capped(sc, pc.softcap) : MASKED;
            tile_max = max(tile_max, s[p]);
        }
        if (tile_max > MASKED) {
            float m_new = max(m, tile_max);
            float corr = exp(m - m_new);
            l *= corr;
            [[unroll]] for (uint i = 0; i < HALF4; i++) {
                acc[i] *= corr;
            }
            [[unroll]] for (uint p = 0; p < TILE; p++) {
                float e = exp(s[p] - m_new);
                l += e;
                [[unroll]] for (uint i = 0; i < HALF4; i++) {
                    if (i < half4) {
                        uint at = (p * ROW4 + side * half4 + i) * 4;
                        acc[i] += e * vec4(float(vals[at]), float(vals[at + 1]), float(vals[at + 2]),
                                           float(vals[at + 3]));
                    }
                }
            }
            m = m_new;
        }
        barrier();
    }
    if (live) {
        uint stride = pc.head_size + 2;
        uint at = ((row * pc.heads + head) * pc.splits + split) * stride;
        if (side == 0) {
            part[at] = m;
            part[at + 1] = l;
        }
        [[unroll]] for (uint i = 0; i < HALF4; i++) {
            if (i < half4) {
                uint d = (side * half4 + i) * 4;
                part[at + 2 + d] = acc[i].x;
                part[at + 3 + d] = acc[i].y;
                part[at + 4 + d] = acc[i].z;
                part[at + 5 + d] = acc[i].w;
            }
        }
    }
}
