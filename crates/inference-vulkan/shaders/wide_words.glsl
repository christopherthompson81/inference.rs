// Four 32-bit words of the weights at u16 index `at`, read as wide as its alignment allows: the weights' binding is
// aliased as 16- and 8-byte words. A block type whose sub-block bytes sit aligned in its blocks (IQ4_XS, Q4_K, Q5_K,
// IQ4_KS) then needs one or two loads where it took eight.
layout(std430, binding = 0) readonly buffer W128 { uvec4 w128[]; };
layout(std430, binding = 0) readonly buffer W64 { uvec2 w64[]; };
// a kernel over two stacks whose pick is uniform across a workgroup (W2_WIDE) reads the second as wide
#ifdef W2_WIDE
#ifndef W2_BINDING
#define W2_BINDING 5
#endif
layout(std430, binding = W2_BINDING) readonly buffer W2_128 { uvec4 w2_128[]; };
layout(std430, binding = W2_BINDING) readonly buffer W2_64 { uvec2 w2_64[]; };
#endif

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
        return uvec4(word(at), word(at + 2), word(at + 4), word(at + 6));
    }
#endif
    if ((at & 7u) == 0u) {
        return w128[at / 8];
    }
    if ((at & 3u) == 0u) {
        uvec2 a = w64[at / 4], b = w64[at / 4 + 1];
        return uvec4(a.x, a.y, b.x, b.y);
    }
    return uvec4(word(at), word(at + 2), word(at + 4), word(at + 6));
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
        return uvec4(word(at), word(at + 2), word(at + 4), word(at + 6));
    }
#endif
    if ((at & 3u) == 0u) {
        uvec2 a = w64[at / 4], b = w64[at / 4 + 1];
        return uvec4(a.x, a.y, b.x, b.y);
    }
    return uvec4(word(at), word(at + 2), word(at + 4), word(at + 6));
}
