// Four 32-bit words of the weights at u16 index `at`, read as wide as its alignment allows: the weights' binding is
// aliased as 16- and 8-byte words. A block type whose sub-block bytes sit aligned in its blocks (IQ4_XS, Q4_K, Q5_K,
// IQ4_KS) then needs one or two loads where it took eight.
layout(std430, binding = 0) readonly buffer W128 { uvec4 w128[]; };
layout(std430, binding = 0) readonly buffer W64 { uvec2 w64[]; };
layout(std430, binding = 0) readonly buffer W32A { uint w32a[]; };
// a kernel over two stacks whose pick is uniform across a workgroup (W2_WIDE) reads the second as wide
#ifdef W2_WIDE
#ifndef W2_BINDING
#define W2_BINDING 5
#endif
layout(std430, binding = W2_BINDING) readonly buffer W2_128 { uvec4 w2_128[]; };
layout(std430, binding = W2_BINDING) readonly buffer W2_64 { uvec2 w2_64[]; };
layout(std430, binding = W2_BINDING) readonly buffer W2_32A { uint w2_32a[]; };
#endif

// four words at a u16 index short of 4-aligned (a block size of an odd u16 count): aligned 32-bit loads, and the odd
// index's last u16 alone, so nothing past the 8 u16s is read; word() would take 8 16-bit loads
uvec4 words4_u32(uint at) {
    uint k = at / 2;
    uvec4 v;
#ifdef W2_WIDE
    if (wsel != 0u) {
        v = uvec4(w2_32a[k], w2_32a[k + 1], w2_32a[k + 2], w2_32a[k + 3]);
    } else {
        v = uvec4(w32a[k], w32a[k + 1], w32a[k + 2], w32a[k + 3]);
    }
#else
    v = uvec4(w32a[k], w32a[k + 1], w32a[k + 2], w32a[k + 3]);
#endif
    if ((at & 1u) == 0u) {
        return v;
    }
    uint e = uint(W16(at + 7));
    return uvec4((v.x >> 16) | (v.y << 16), (v.y >> 16) | (v.z << 16), (v.z >> 16) | (v.w << 16),
        (v.w >> 16) | (e << 16));
}

uvec4 words4(uint at) {
#if defined(PROBE_NO_W) && !defined(GLU)
    return uvec4(word(at), word(at + 2), word(at + 4), word(at + 6));
#endif
#ifdef W2_WIDE
    if (wsel != 0u) {
        if ((at & 7u) == 0u) {
            return w2_128[at / 8];
        }
        if ((at & 3u) == 0u) {
            uvec2 a = w2_64[at / 4], b = w2_64[at / 4 + 1];
            return uvec4(a.x, a.y, b.x, b.y);
        }
        return words4_u32(at);
    }
#endif
    if ((at & 7u) == 0u) {
        return w128[at / 8];
    }
    if ((at & 3u) == 0u) {
        uvec2 a = w64[at / 4], b = w64[at / 4 + 1];
        return uvec4(a.x, a.y, b.x, b.y);
    }
    return words4_u32(at);
}

// as words4, for a block type whose words are 8-byte aligned but alternate in 16-byte alignment between neighbouring
// lanes (IQ4_XS): always the two 8-byte loads, so a warp takes one path
uvec4 words4_8(uint at) {
#if defined(PROBE_NO_W) && !defined(GLU)
    return uvec4(word(at), word(at + 2), word(at + 4), word(at + 6));
#endif
#ifdef W2_WIDE
    if (wsel != 0u) {
        if ((at & 3u) == 0u) {
            uvec2 a = w2_64[at / 4], b = w2_64[at / 4 + 1];
            return uvec4(a.x, a.y, b.x, b.y);
        }
        return words4_u32(at);
    }
#endif
    if ((at & 3u) == 0u) {
        uvec2 a = w64[at / 4], b = w64[at / 4 + 1];
        return uvec4(a.x, a.y, b.x, b.y);
    }
    return words4_u32(at);
}
