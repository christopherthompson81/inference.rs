// A type whose rows carry a scale ahead of their blocks (ik's IQ*_KS, IQ2_KL, IQ*_KT), read as the file stores it:
// ROW_SCALE_U16 u16s of scale (an f16 at 1, an f32 at 2), then the row's blocks; unpack_sub's coefficients times it.
#define TYPE_UNPACK

vec4 unpack(uint matrix, uint row, uint b, uint blocks, out uvec4 lo, out uvec4 hi) {
    const uint SUBS = SUPER_VALUES / 32;
    uint at = matrix + row * (ROW_SCALE_U16 + blocks / SUBS * SUPER_U16);
#if ROW_SCALE_U16 == 1
    float d = half_at(at);
#else
    float d = uintBitsToFloat(word(at));
#endif
    return d * unpack_sub(at + ROW_SCALE_U16 + b / SUBS * SUPER_U16, b % SUBS, lo, hi);
}
