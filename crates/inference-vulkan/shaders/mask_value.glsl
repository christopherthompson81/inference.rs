// An additive mask's value from its buffer bound as floats (`wide`) and again as u32 words (`words`), by the kernel's
// mask word: MASK_F32, MASK_BF16 or MASK_F16 (0 for none)
const uint MASK_F32 = 1u;
const uint MASK_BF16 = 2u;
const uint MASK_F16 = 3u;

float mask_half(uint bits, uint kind) {
    bits &= 0xffffu;
    return kind == MASK_F16 ? unpackHalf2x16(bits).x : uintBitsToFloat(bits << 16);
}

#define MASK_AT(wide, words, i, kind) \
    ((kind) == MASK_F32 ? wide[i] : mask_half((words)[(i) / 2u] >> (((i) % 2u) * 16u), kind))
