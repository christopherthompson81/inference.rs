// bf16 is an f32's top half, carried in a uint here so no 16-bit locals are needed: widening is exact, narrowing
// rounds to nearest even, and a NaN stays a quiet NaN.
float bf16_bits_to_f32(uint h) {
    return uintBitsToFloat(h << 16);
}

uint f32_to_bf16_bits(float v) {
    uint u = floatBitsToUint(v);
    return isnan(v) ? (u >> 16) | 0x40u : (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

// whether packHalf2x16 rounds to nearest even on this device (the kit's PACK_HALF_RTE_CONSTANT)
layout(constant_id = 100) const bool PACK_HALF_RTE = false;

// f16 rounded to nearest even: packHalf2x16 where the driver rounds so (NVIDIA), by hand elsewhere (RADV truncates)
uint f32_to_f16_bits(float v) {
    if (PACK_HALF_RTE) {
        return packHalf2x16(vec2(v, 0.0)) & 0xffffu;
    }
    uint u = floatBitsToUint(v);
    uint sign = (u >> 16) & 0x8000u;
    uint a = u & 0x7fffffffu;
    if (a > 0x7f800000u) {
        return sign | 0x7e00u;
    }
    if (a >= 0x477ff000u) {
        return sign | 0x7c00u;
    }
    if (a >= 0x38800000u) {
        uint r = a - 0x38000000u;
        return sign | ((r + 0xfffu + ((r >> 13) & 1u)) >> 13);
    }
    // adding 0.5 rounds the value to a multiple of 2^-24 in f32's own rounding, leaving the subnormal in the low bits
    precise float s = uintBitsToFloat(a) + 0.5;
    return sign | (floatBitsToUint(s) - 0x3f000000u);
}
