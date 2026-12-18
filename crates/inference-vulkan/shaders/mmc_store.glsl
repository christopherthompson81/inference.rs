// A prompt matmul's output store, after the includer's push constants: y_base's offset (floats or halves) and its
// MMC_Y_FORMAT bits (mul_mmc_head.glsl), which store y as bf16 or f16.
void store_y(uint at, float v) {
    at += pc.y_base & ~MMC_Y_FORMAT;
    if ((pc.y_base & MMC_Y_FORMAT) != 0u) {
        y16[at] = y_half(v, (pc.y_base & MMC_Y_F16) != 0u);
    } else {
        y[at] = v;
    }
}
