// paged_decode_main.glsl's decode over a quantized cache of 2..8 bits (kv_quant.glsl's rows, the query already rotated)
// for heads of up to 256 and up to MAX_GROUP query heads a kv head, reading rows whole as CUDA's flash_attn_quant_decode
// does: a workgroup a (CHUNK positions, kv head, sequence). Scores: KEY_PARTS threads a position, each taking its share
// of the position's 32-value groups, a group's words loaded at once and scaled once. Values: a thread four dimensions
// (a word or two) over a share of the positions, the shares added after. Load count bounds it, not bytes: a value a
// thread a position ran 2x slower. Its partials are paged_decode_main.glsl's, for paged_decode_reduce.
#extension GL_GOOGLE_include_directive : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_EXT_control_flow_attributes : require

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer Q { float q[]; };
layout(std430, binding = 1) readonly buffer KC { uint key_cache[]; };
layout(std430, binding = 2) readonly buffer VC { uint value_cache[]; };
layout(std430, binding = 3) readonly buffer BT { uint block_tables[]; };
layout(std430, binding = 4) readonly buffer CL { uint context_lens[]; };
layout(std430, binding = 5) writeonly buffer P { float part[]; };
#include "kv_quant.glsl"
#include "softcap.glsl"

layout(push_constant) uniform PushConstants {
    uint heads;
    uint kv_heads;
    uint head_size;
    uint block_size;
    uint max_blocks;
    float scale;
    // in vec4s
    uint q_off;
    uint tables_off;
    uint lens_off;
    uint chunks;
    uint k_bits;
    uint v_bits;
    // a sliding window's positions (the sequence's last `window`), or 0 for the whole context
    uint window;
    // 1 here: a workgroup takes every query head of its kv head
    uint head_splits;
    // the query is bf16 (0 here: a quantized cache's query is rotated into f32)
    uint q_bf16;
    // a softcap's cap (cap tanh(s / cap) on each scaled score), 0 for none
    float softcap;
} pc;

const uint THREADS = 256;
// positions a workgroup, a build's (64, or 32 where a short context leaves the device underfilled)
const uint CHUNK = QUANT_CHUNK;
const uint KEY_PARTS = THREADS / CHUNK;
const uint MAX_GROUP = 8;
const uint MAX_HEAD = 256;
// a head's lanes in the softmax
const uint LANES = THREADS / MAX_GROUP;
const uint VALUE_UNROLL = 8;
// a score outside the window: finite, as -inf scores came out wrong through exp on NVIDIA's driver
const float WINDOW_MASKED = -1e30;

shared vec4 qs[MAX_GROUP * MAX_HEAD / 4];
shared float probs[MAX_GROUP * CHUNK];
shared float part_scores[THREADS * MAX_GROUP];
shared float stat_m[MAX_GROUP];
shared float stat_l[MAX_GROUP];
// each position's cache block, looked up once for the scores and read again for the values
shared uint pos_block[CHUNK];

// the first word of an HND row: block `block`'s position `p` of kv head `kvh`
uint quant_row(uint block, uint kvh, uint p, uint words) {
    return ((block * pc.kv_heads + kvh) * pc.block_size + p) * words;
}

void main() {
    uint c = gl_WorkGroupID.x;
    uint kvh = gl_WorkGroupID.y;
    uint seq = gl_WorkGroupID.z;
    uint t = gl_LocalInvocationID.x;
    uint group = pc.heads / pc.kv_heads;
    uint head0 = kvh * group;
    uint hs = pc.head_size;
    uint bs = pc.block_size;
    uint len = context_lens[pc.lens_off + seq];
    uint start = c * CHUNK;
    uint n = start < len ? min(CHUNK, len - start) : 0;
    // positions before `lo` are outside the window: a chunk wholly before it scores nothing
    uint lo = pc.window != 0 && len > pc.window ? len - pc.window : 0;
    if (start + n <= lo) {
        n = 0;
    }
    uint table = pc.tables_off + seq * pc.max_blocks;
    uint k_words = quant_row_words(hs, pc.k_bits);
    uint v_words = quant_row_words(hs, pc.v_bits);

    uint hs4 = hs / 4;
    for (uint i = t; i < group * hs4; i += THREADS) {
        uint at = pc.q_off * 4 + (seq * pc.heads + head0) * hs + i * 4;
        qs[i] = vec4(q[at], q[at + 1], q[at + 2], q[at + 3]);
    }
    barrier();

    uint p = t % CHUNK;
    uint key_part = t / CHUNK;
    float s[MAX_GROUP];
    [[unroll]] for (uint g = 0; g < MAX_GROUP; g++) {
        s[g] = 0.0;
    }
    if (p < n) {
        uint pos = start + p;
        uint block = block_tables[table + pos / bs];
        if (key_part == 0) {
            pos_block[p] = block;
        }
        uint row = quant_row(block, kvh, pos % bs, k_words);
        uint bits = pc.k_bits;
        uint mask = (1u << bits) - 1u;
        float mid = float(1u << (bits - 1));
        for (uint gi = key_part; gi < hs / QGROUP; gi += KEY_PARTS) {
            // the group's codes, (code + 0.5 - mid), summed against the query before its scale / mid; its words
            // (at most 8, clamped to the row) all loaded first, then shifted through as the codes use them
            uint at = row + gi * bits;
            uint last = row + k_words - 1;
            uint w[8];
            [[unroll]] for (uint j = 0; j < 8; j++) {
                w[j] = j < bits ? key_cache[min(at + j, last)] : 0;
            }
            float gs = unpackHalf2x16(key_cache[row + hs * bits / 32 + gi / 2])[gi % 2] / mid;
            uint buf = w[0];
            uint have = 32;
            float sg[MAX_GROUP];
            [[unroll]] for (uint g = 0; g < MAX_GROUP; g++) {
                sg[g] = 0.0;
            }
            for (uint k4 = 0; k4 < QGROUP / 4; k4++) {
                vec4 v;
                [[unroll]] for (uint c4 = 0; c4 < 4; c4++) {
                    uint code;
                    if (have >= bits) {
                        code = buf & mask;
                        buf >>= bits;
                        have -= bits;
                    } else {
                        [[unroll]] for (uint j = 0; j < 7; j++) {
                            w[j] = w[j + 1];
                        }
                        code = (buf | (w[0] << have)) & mask;
                        buf = w[0] >> (bits - have);
                        have = 32 - (bits - have);
                    }
                    v[c4] = float(code) + 0.5 - mid;
                }
                uint d4 = gi * QGROUP / 4 + k4;
                [[unroll]] for (uint g = 0; g < MAX_GROUP; g++) {
                    if (g < group) {
                        sg[g] += dot(qs[g * hs4 + d4], v);
                    }
                }
            }
            [[unroll]] for (uint g = 0; g < MAX_GROUP; g++) {
                s[g] += sg[g] * gs;
            }
        }
    }
    [[unroll]] for (uint g = 0; g < MAX_GROUP; g++) {
        if (g < group) {
            part_scores[(key_part * MAX_GROUP + g) * CHUNK + p] = s[g];
        }
    }
    barrier();
    for (uint i = t; i < group * CHUNK; i += THREADS) {
        uint ip = i % CHUNK;
        if (ip < n) {
            float sum = 0.0;
            [[unroll]] for (uint k = 0; k < KEY_PARTS; k++) {
                sum += part_scores[k * MAX_GROUP * CHUNK + i];
            }
            probs[i] = start + ip >= lo ? soft_cap(sum * pc.scale, pc.softcap) : WINDOW_MASKED;
        }
    }
    barrier();
    {
        uint g = t / LANES;
        uint lane = t % LANES;
        // a head's lanes are one cluster, all in or all out
        if (g < group) {
            float m = -1.0 / 0.0;
            for (uint i = lane; i < n; i += LANES) {
                m = max(m, probs[g * CHUNK + i]);
            }
            m = subgroupClusteredMax(m, LANES);
            float l = 0.0;
            for (uint i = lane; i < n; i += LANES) {
                float e = exp(probs[g * CHUNK + i] - m);
                probs[g * CHUNK + i] = e;
                l += e;
            }
            l = subgroupClusteredAdd(l, LANES);
            if (lane == 0) {
                stat_m[g] = m;
                stat_l[g] = l;
            }
        }
    }
    barrier();

    // thread t sums dimensions d0..d0 + 3 over positions t / (hs / 4), + shares, ...: four values a word or two
    uint quads = hs / 4;
    uint d0 = t % quads * 4;
    uint share = t / quads;
    uint shares = THREADS / quads;
    float acc[MAX_GROUP * 4];
    [[unroll]] for (uint k = 0; k < MAX_GROUP * 4; k++) {
        acc[k] = 0.0;
    }
    {
        uint bits = pc.v_bits;
        uint mask = (1u << bits) - 1u;
        float mid = float(1u << (bits - 1));
        uint o = d0 * bits;
        uint sh = o % 32;
        bool straddles = sh + 4 * bits > 32;
        uint gi = d0 / QGROUP;
        uint scale_at = hs * bits / 32 + gi / 2;
        // VALUE_UNROLL positions' loads in flight together, not each waited on in turn
        for (uint i0 = share; i0 < n; i0 += shares * VALUE_UNROLL) {
            vec4 v[VALUE_UNROLL];
            [[unroll]] for (uint u = 0; u < VALUE_UNROLL; u++) {
                // past the chunk, the last position read again and its values dropped: no branch holds a load back
                uint i = min(i0 + u * shares, n - 1);
                uint pos = start + i;
                uint row = quant_row(pos_block[i], kvh, pos % bs, v_words);
                uint lo_word = value_cache[row + o / 32];
                uint hi_word = value_cache[row + o / 32 + 1];
                uint w = lo_word >> sh;
                if (straddles) {
                    w |= hi_word << (32 - sh);
                }
                float scale = i0 + u * shares < n ? unpackHalf2x16(value_cache[row + scale_at])[gi % 2] / mid : 0.0;
                [[unroll]] for (uint j = 0; j < 4; j++) {
                    v[u][j] = (float((w >> (j * bits)) & mask) + 0.5 - mid) * scale;
                }
            }
            [[unroll]] for (uint u = 0; u < VALUE_UNROLL; u++) {
                uint i = min(i0 + u * shares, n - 1);
                [[unroll]] for (uint g = 0; g < MAX_GROUP; g++) {
                    if (g < group) {
                        float pr = probs[g * CHUNK + i];
                        [[unroll]] for (uint j = 0; j < 4; j++) {
                            acc[g * 4 + j] += pr * v[u][j];
                        }
                    }
                }
            }
        }
    }
    // the shares' sums added into share 0's through qs (the query is done with), one share at a time
    for (uint r = 1; r < shares; r++) {
        if (share == r) {
            [[unroll]] for (uint g = 0; g < MAX_GROUP; g++) {
                qs[(g * hs + d0) / 4] = vec4(acc[g * 4], acc[g * 4 + 1], acc[g * 4 + 2], acc[g * 4 + 3]);
            }
        }
        barrier();
        if (share == 0) {
            [[unroll]] for (uint g = 0; g < MAX_GROUP; g++) {
                vec4 other = qs[(g * hs + d0) / 4];
                [[unroll]] for (uint j = 0; j < 4; j++) {
                    acc[g * 4 + j] += other[j];
                }
            }
        }
        barrier();
    }
    uint stride = hs + 2;
    if (share == 0) {
        [[unroll]] for (uint g = 0; g < MAX_GROUP; g++) {
            if (g < group) {
                uint row = (seq * pc.heads + head0 + g) * pc.chunks + c;
                [[unroll]] for (uint j = 0; j < 4; j++) {
                    part[row * stride + 2 + d0 + j] = acc[g * 4 + j];
                }
            }
        }
    }
    if (t < group) {
        uint row = (seq * pc.heads + head0 + t) * pc.chunks + c;
        part[row * stride] = stat_m[t];
        part[row * stride + 1] = stat_l[t];
    }
}
