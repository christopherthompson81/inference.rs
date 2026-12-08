// The quantized paged KV cache's rows (inference-paged-attn's kv_quant, CUDA's quant_cache_kernel.cu): a head's values
// rotated by 32-wide Hadamard transforms, every 32-value group scaled by its absmax and quantized to `bits` (2..8) on
// a midpoint grid, its 32 values a little-endian bitstring of `bits` words; after the head_size * bits / 8 data
// bytes, one f16 scale a group. Rows are whole words (head sizes a multiple of 64). Or, at NVFP4_BITS, NVFP4 rows (Qwen4's
// trained format, unrotated): every 16 values E2M1 codes, a nibble each, then after the head_size / 2 code bytes one
// E4M3 scale byte a 16.

const uint QGROUP = 32;
// keeps an all-zero group's scale positive
const float QMIN_SCALE = 1e-10;
// inference_paged_attn::kv_quant::NVFP4_BITS: the `bits` an NVFP4 cache reports
const uint NVFP4_BITS = 16;
const uint NVFP4_GROUP = 16;
// an E4M3 byte's 7 low bits as an f16's exponent and mantissa read 2^-8 of its value; an E2M1 code's 3 as 2^-14
const float E4M3_SCALE = 256.0;
const float E2M1_SCALE = 16384.0;
const uint E4M3_NAN = 0x7Fu;

uint quant_row_words(uint head_size, uint bits) {
    if (bits == NVFP4_BITS) {
        return (head_size / 2 + head_size / NVFP4_GROUP) / 4;
    }
    return (head_size * bits / 8 + head_size / 16) / 4;
}

// an NVFP4 scale byte's value (positive), NaN for E4M3's NaN
float nvfp4_scale(uint byte) {
    if ((byte & E4M3_NAN) == E4M3_NAN) {
        return uintBitsToFloat(0x7fc00000u);
    }
    return unpackHalf2x16((byte & 0x7Fu) << 7).x * E4M3_SCALE;
}

// an E2M1 code's value (sign in bit 3)
float e2m1_value(uint code) {
    return unpackHalf2x16(((code & 8u) << 12) | ((code & 7u) << 9)).x * E2M1_SCALE;
}

// value d of an NVFP4 row starting at word `row` of a buffer: its code word and scale word
float nvfp4_value(uint code_word, uint scale_word, uint d) {
    uint code = (code_word >> (4 * (d % 8))) & 0xFu;
    uint byte = (scale_word >> (8 * ((d / NVFP4_GROUP) % 4))) & 0xFFu;
    return e2m1_value(code) * nvfp4_scale(byte);
}

// value k of a group's bitstring, already loaded as `bits` words
uint quant_value(uint words[8], uint k, uint bits) {
    uint o = k * bits;
    uint i = o / 32;
    uint sh = o % 32;
    uint v = words[i] >> sh;
    if (sh + bits > 32) {
        v |= words[i + 1] << (32 - sh);
    }
    return v & ((1u << bits) - 1u);
}

float quant_dequantize(uint q, uint bits, float scale) {
    float mid = float(1u << (bits - 1));
    return (float(q) + 0.5 - mid) / mid * scale;
}

// the normalized 32-wide Hadamard transform of `v`, its own inverse
void hadamard32(inout float v[32]) {
    [[unroll]] for (uint s = 1; s < 32; s <<= 1) {
        [[unroll]] for (uint i = 0; i < 32; i++) {
            if ((i & s) == 0) {
                float a = v[i];
                float b = v[i | s];
                v[i] = a + b;
                v[i | s] = a - b;
            }
        }
    }
    float norm = inversesqrt(32.0);
    [[unroll]] for (uint i = 0; i < 32; i++) {
        v[i] *= norm;
    }
}

// NAME(row, d, bits, head_size): dimension d of the (still rotated) row at word `row` of BUF
#define QUANT_READER(NAME, BUF)                                                                                      \
    float NAME(uint row, uint d, uint bits, uint head_size) {                                                        \
        if (bits == NVFP4_BITS) {                                                                                    \
            return nvfp4_value(BUF[row + d / 8], BUF[row + head_size / 8 + d / 64], d);                              \
        }                                                                                                            \
        uint o = d * bits;                                                                                           \
        uint sh = o % 32;                                                                                            \
        uint w = BUF[row + o / 32] >> sh;                                                                            \
        if (sh + bits > 32) {                                                                                        \
            w |= BUF[row + o / 32 + 1] << (32 - sh);                                                                 \
        }                                                                                                            \
        uint g = d / QGROUP;                                                                                         \
        float scale = unpackHalf2x16(BUF[row + head_size * bits / 32 + g / 2])[g % 2];                               \
        return quant_dequantize(w & ((1u << bits) - 1u), bits, scale);                                               \
    }
