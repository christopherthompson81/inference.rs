// An output value as a 16-bit float, f16 or bf16 (rounded to nearest even either way), for the kernels whose output
// format is a runtime choice. Needs bf16.glsl.
uint16_t y_half(float v, bool f16) {
    return uint16_t(f16 ? f32_to_f16_bits(v) : f32_to_bf16_bits(v));
}
