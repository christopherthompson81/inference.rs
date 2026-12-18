// A prompt matmul's output store, after the includer's push constants: y_base's offset (floats or halves) and its
// MMC_Y_BF16 bit (mul_mmc_head.glsl), which stores y as bf16.
void store_y(uint at, float v) {
    at += pc.y_base & ~MMC_Y_BF16;
    if ((pc.y_base & MMC_Y_BF16) != 0u) {
        y16[at] = uint16_t(f32_to_bf16_bits(v));
    } else {
        y[at] = v;
    }
}
