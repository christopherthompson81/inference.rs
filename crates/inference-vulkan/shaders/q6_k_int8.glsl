// A Q6_K block (105 u16s, 256 values): 128 bytes of low nibbles, 64 bytes of high bit pairs, 16 int8 scales (one per
// 16 values), then an f16 d. Sub-block s of half n = s / 4, part p = s % 4 takes its low 4 bits from bytes
// 64n + 32 (p % 2)..+31 (high nibbles when p >= 2) and its top 2 from bits 2p of bytes 128 + 32n..+31; a value is
// d sc (q - 32).

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 1
const uint SUPER_U16 = 105;

int scale_at(uint base, uint i) {
    return int(((uint(W16(base + 96 + i / 2)) >> (8 * (i % 2))) & 0xffu) << 24) >> 24;
}

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint n = sub / 4, p = sub % 4;
    uint at = base + 32 * n + 16 * (p % 2);
    uint shift = 4 * (p / 2);
    uint qh_at = base + 64 + 16 * n;
    uvec4 a = uvec4(word(at), word(at + 2), word(at + 4), word(at + 6));
    uvec4 b = uvec4(word(at + 8), word(at + 10), word(at + 12), word(at + 14));
    uvec4 ha = uvec4(word(qh_at), word(qh_at + 2), word(qh_at + 4), word(qh_at + 6));
    uvec4 hb = uvec4(word(qh_at + 8), word(qh_at + 10), word(qh_at + 12), word(qh_at + 14));
    lo = ((a >> shift) & 0x0f0f0f0fu) | (((ha >> (2 * p)) & 0x03030303u) << 4);
    hi = ((b >> shift) & 0x0f0f0f0fu) | (((hb >> (2 * p)) & 0x03030303u) << 4);
    float d = half_at(base + 104);
    uint si = 8 * n + 2 * p;
    float s_lo = d * float(scale_at(base, si)), s_hi = d * float(scale_at(base, si + 1));
    return vec4(s_lo, s_hi, -32.0 * s_lo, -32.0 * s_hi);
}

// the register-fed matvec's superblock loop (mul_mvq_tc_main.glsl): batch whole superblock in scalar uvec4s, signed q - 32
#define LANE_SPLIT
const uint LANE_BLOCKS = 8;
#define Q6K_LOAD_SB(base, qh, sc, qla, qlb) { \
    if (((base) & 1u) == 0u) { \
        uint a = (base) >> 1u; \
        (qla) = uvec4(w32[a + t], w32[a + 4u + t], w32[a + 8u + t], w32[a + 12u + t]); \
        (qlb) = uvec4(w32[a + 16u + t], w32[a + 20u + t], w32[a + 24u + t], w32[a + 28u + t]); \
        (qh) = uvec4(w32[a + 32u + t], w32[a + 36u + t], w32[a + 40u + t], w32[a + 44u + t]); \
        (sc) = uvec4(w32[a + 48u], w32[a + 49u], w32[a + 50u], w32[a + 51u]); \
    } else { \
        (qla) = uvec4(word((base) + 2u * t), word((base) + 8u + 2u * t), \
            word((base) + 16u + 2u * t), word((base) + 24u + 2u * t)); \
        (qlb) = uvec4(word((base) + 32u + 2u * t), word((base) + 40u + 2u * t), \
            word((base) + 48u + 2u * t), word((base) + 56u + 2u * t)); \
        (qh) = uvec4(word((base) + 64u + 2u * t), word((base) + 72u + 2u * t), \
            word((base) + 80u + 2u * t), word((base) + 88u + 2u * t)); \
        (sc) = uvec4(word((base) + 96u), word((base) + 98u), word((base) + 100u), word((base) + 102u)); \
    } \
}
#define TC_ACCUM_RANGE \
    uint sb_stride = (blocks / LANE_BLOCKS) * SUPER_U16; \
    uint row0_b = pc.w_base + r0 * sb_stride; \
    uint row1_b = pc.w_base + r1 * sb_stride; \
    for (uint b0 = k_begin; b0 < k_end; b0 += LANE_BLOCKS) { \
        uint base0 = row0_b + (b0 / LANE_BLOCKS) * SUPER_U16; \
        uint base1 = row1_b + (b0 / LANE_BLOCKS) * SUPER_U16; \
        uvec4 qh0, sc0, ql0a, ql0b; \
        uvec4 qh1, sc1, ql1a, ql1b; \
        Q6K_LOAD_SB(base0, qh0, sc0, ql0a, ql0b) \
        Q6K_LOAD_SB(base1, qh1, sc1, ql1a, ql1b) \
        float d0 = half_at(base0 + 104u); \
        float d1 = half_at(base1 + 104u); \
        for (uint j = 0u; j < LANE_BLOCKS; j++) { \
            uint n = j >> 2u; \
            uint p = j & 3u; \
            uint sh = 4u * (p >> 1u); \
            uvec4 qv0 = n == 0u ? ql0a : ql0b; \
            uvec4 qv1 = n == 0u ? ql1a : ql1b; \
            uvec2 ql0 = (p & 1u) == 0u ? qv0.xy : qv0.zw; \
            uvec2 ql1 = (p & 1u) == 0u ? qv1.xy : qv1.zw; \
            uvec2 qhv0 = n == 0u ? qh0.xy : qh0.zw; \
            uvec2 qhv1 = n == 0u ? qh1.xy : qh1.zw; \
            uvec2 q0 = ((ql0 >> sh) & 0x0f0f0f0fu) | (((qhv0 >> (2u * p)) & 0x03030303u) << 4u); \
            uvec2 q1 = ((ql1 >> sh) & 0x0f0f0f0fu) | (((qhv1 >> (2u * p)) & 0x03030303u) << 4u); \
            q0 ^= 0x20202020u; \
            q1 ^= 0x20202020u; \
            uvec2 sg0 = q0 & 0x20202020u; \
            uvec2 sg1 = q1 & 0x20202020u; \
            uvec2 aw0 = q0 | (sg0 << 1u) | (sg0 << 2u); \
            uvec2 aw1 = q1 | (sg1 << 1u) | (sg1 << 2u); \
            uint si = j >> 1u; \
            uint sw0 = si == 0u ? sc0.x : (si == 1u ? sc0.y : (si == 2u ? sc0.z : sc0.w)); \
            uint sw1 = si == 0u ? sc1.x : (si == 1u ? sc1.y : (si == 2u ? sc1.z : sc1.w)); \
            int bsh = int(16u * (j & 1u)); \
            vec2 wc0 = vec2(d0 * float(bitfieldExtract(int(sw0), bsh, 8)), \
                d0 * float(bitfieldExtract(int(sw0), bsh + 8, 8))); \
            vec2 wc1 = vec2(d1 * float(bitfieldExtract(int(sw1), bsh, 8)), \
                d1 * float(bitfieldExtract(int(sw1), bsh + 8, 8))); \
            TC_MMA(b0 + j, aw0, aw1, wc0, wc1); \
        } \
    }
