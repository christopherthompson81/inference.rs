// Attention at one position (decode) split over the keys: a workgroup a (kv head's slice of query heads, chunk of
// `chunk` keys, batch) stages a tile of keys in shared memory, scores every query head of the slice against it, then
// stages the tile's values and adds them to each head's sums, so the slice reads its keys and values once. It writes
// each head's max score, its exponentials' sum and the unnormalized value sum (`head_size + 2` floats a (batch, head,
// chunk)), which paged_decode_reduce combines.
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(local_size_x = 128) in;

#include "softcap.glsl"
#include "mask_value.glsl"

#ifdef BF16
// Q, K and V as bf16 (f16 under HALF_F16), four values a load
#include "half.glsl"
layout(std430, binding = 0) readonly buffer Q { uvec2 q[]; };
layout(std430, binding = 1) readonly buffer K { uvec2 k[]; };
layout(std430, binding = 2) readonly buffer V { uvec2 v[]; };
vec4 load4(uvec2 x) {
    if (HALF_F16) {
        return vec4(unpackHalf2x16(x.x), unpackHalf2x16(x.y));
    }
    return uintBitsToFloat(uvec4(x.x << 16, x.x & 0xffff0000u, x.y << 16, x.y & 0xffff0000u));
}
#else
layout(std430, binding = 0) readonly buffer Q { vec4 q[]; };
layout(std430, binding = 1) readonly buffer K { vec4 k[]; };
layout(std430, binding = 2) readonly buffer V { vec4 v[]; };
#define load4(x) (x)
#endif
layout(std430, binding = 3) readonly buffer M { float mask[]; };
layout(std430, binding = 3) readonly buffer MW { uint mask_words[]; };
layout(std430, binding = 4) writeonly buffer P { float part[]; };

layout(push_constant) uniform PushConstants {
    uint keys;
    uint heads;
    uint kv_heads;
    uint head4;
    float scale;
    // in vec4s, the mask's in its values
    uint q_off;
    uint k_off;
    uint v_off;
    uint m_off;
    // the mask's type, mask_value.glsl's MASK_* (0 for none)
    uint has_mask;
    uint chunks;
    uint chunk;
    // the query heads a workgroup takes (slice * head4 <= MAX_Q4), and the slices a kv head's split into
    uint slice;
    uint slices;
    // a softcap's cap (cap tanh(s / cap) on each scaled score), 0 for none
    float softcap;
    // the rows a kv head's keys and values span, keys or more (a window's last keys read in place from a wider cache)
    uint key_stride;
} pc;

const uint THREADS = 128;
// the slice's queries (and a thread's sums: MAX_Q4 / THREADS), a tile's vec4s, its keys at most, the slice's heads
const uint MAX_Q4 = 512;
const uint ACC = MAX_Q4 / THREADS;
const uint TILE4 = 1024;
const uint MAX_TILE = 32;
const uint MAX_SLICE = 32;
// finite, as flash_attn's: NVIDIA's exp(-inf - m) leaks weight to masked keys; a key past the chunk scores below it
const float MASKED = -1e30;
const float ABSENT = -3e38;

shared vec4 qs[MAX_Q4];
// a key's row padded a vec4: the score pass reads a column of keys, which unpadded share one bank
shared vec4 tile[TILE4 + MAX_TILE];
shared float sc[MAX_SLICE * MAX_TILE];
shared float sm[MAX_SLICE];
shared float sl[MAX_SLICE];
shared float salpha[MAX_SLICE];

void main() {
    uint group = pc.heads / pc.kv_heads;
    uint kvh = gl_WorkGroupID.x / pc.slices;
    uint head0 = kvh * group + (gl_WorkGroupID.x % pc.slices) * pc.slice;
    uint c = gl_WorkGroupID.y;
    uint batch = gl_WorkGroupID.z;
    uint t = gl_LocalInvocationID.x;
    uint h4 = pc.head4;
    uint n_heads = pc.slice;
    uint tile_keys = min(MAX_TILE, TILE4 / h4);
    uint row = h4 + 1;
    uint start = c * pc.chunk;
    uint stop = min(pc.keys, start + pc.chunk);
    uint kv_base = (batch * pc.kv_heads + kvh) * pc.key_stride * h4;

    for (uint i = t; i < n_heads * h4; i += THREADS) {
        qs[i] = load4(q[pc.q_off + (batch * pc.heads + head0) * h4 + i]) * pc.scale;
    }
    if (t < n_heads) {
        sm[t] = MASKED;
        sl[t] = 0.0;
    }
    vec4 acc[ACC];
    [[unroll]] for (uint j = 0; j < ACC; j++) {
        acc[j] = vec4(0.0);
    }
    for (uint p0 = start; p0 < stop; p0 += tile_keys) {
        uint n = min(tile_keys, stop - p0);
        barrier();
        for (uint i = t; i < n * h4; i += THREADS) {
            tile[i / h4 * row + i % h4] = load4(k[pc.k_off + kv_base + p0 * h4 + i]);
        }
        barrier();
        for (uint i = t; i < n_heads * tile_keys; i += THREADS) {
            uint g = i / tile_keys;
            uint p = i % tile_keys;
            float s = ABSENT;
            if (p < n) {
                s = 0.0;
                for (uint d = 0; d < h4; d++) {
                    s += dot(qs[g * h4 + d], tile[p * row + d]);
                }
                s = soft_cap(s, pc.softcap);
                if (pc.has_mask != 0) {
                    s += MASK_AT(mask, mask_words, pc.m_off + p0 + p, pc.has_mask);
                }
                s = max(s, MASKED);
            }
            sc[i] = s;
        }
        barrier();
        // the values replace the keys while each head's thread turns its scores into weights
        for (uint i = t; i < n * h4; i += THREADS) {
            tile[i / h4 * row + i % h4] = load4(v[pc.v_off + kv_base + p0 * h4 + i]);
        }
        // a subgroup a head, its lanes the tile's keys
        for (uint g = gl_SubgroupID; g < n_heads; g += gl_NumSubgroups) {
            float m = sm[g];
            float tile_max = ABSENT;
            for (uint p = gl_SubgroupInvocationID; p < n; p += gl_SubgroupSize) {
                tile_max = max(tile_max, sc[g * tile_keys + p]);
            }
            float m_new = max(m, subgroupMax(tile_max));
            float l = 0.0;
            for (uint p = gl_SubgroupInvocationID; p < tile_keys; p += gl_SubgroupSize) {
                float e = p < n ? exp(sc[g * tile_keys + p] - m_new) : 0.0;
                sc[g * tile_keys + p] = e;
                l += e;
            }
            l = subgroupAdd(l);
            if (subgroupElect()) {
                float alpha = exp(m - m_new);
                sm[g] = m_new;
                sl[g] = sl[g] * alpha + l;
                salpha[g] = alpha;
            }
        }
        barrier();
        [[unroll]] for (uint j = 0; j < ACC; j++) {
            uint i = t + j * THREADS;
            if (i < n_heads * h4) {
                uint g = i / h4;
                uint d = i % h4;
                vec4 sum = acc[j] * salpha[g];
                for (uint p = 0; p < n; p++) {
                    sum += sc[g * tile_keys + p] * tile[p * row + d];
                }
                acc[j] = sum;
            }
        }
    }
    barrier();
    uint stride = 4 * h4 + 2;
    [[unroll]] for (uint j = 0; j < ACC; j++) {
        uint i = t + j * THREADS;
        if (i < n_heads * h4) {
            uint g = i / h4;
            uint d = i % h4;
            uint base = ((batch * pc.heads + head0 + g) * pc.chunks + c) * stride;
            [[unroll]] for (uint e = 0; e < 4; e++) {
                part[base + 2 + 4 * d + e] = acc[j][e];
            }
        }
    }
    if (t < n_heads) {
        uint base = ((batch * pc.heads + head0 + t) * pc.chunks + c) * stride;
        part[base] = sm[t];
        part[base + 1] = sl[t];
    }
}
