// ggml_ue4m3_to_fp32: the sign bit ignored, 0x7f (NaN) read as 0, halved for kvalues_fp4's doubling
float ue4m3_half(uint x) {
    if (x == 0u || x == 0x7fu) {
        return 0.0;
    }
    uint e = (x >> 3) & 0xfu, m = x & 7u;
    float raw = e == 0u ? ldexp(float(m), -9) : ldexp(1.0 + float(m) / 8.0, int(e) - 7);
    return 0.5 * raw;
}
