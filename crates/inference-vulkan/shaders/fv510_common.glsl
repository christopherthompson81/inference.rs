// Shared FV510 TB trellis decoding helpers for Vulkan compute shaders.
// Expects `tiles_u32[]` buffer to be declared by the including shader.

const uint FV510_TILE = 576u;
const uint FV510_STEPS = 144u;
const float FV510_INV_CB_SCALE = 1.0 / 36.0;

uint fv510_read_u8(uint byte_off) {
    return (tiles_u32[byte_off >> 2] >> ((byte_off & 3u) << 3)) & 0xFFu;
}

uint fv510_scramble_state(uint state) {
    uint m = state & 0xFFFFu;
    m ^= m >> 8;
    m = (m * 0x88B5u) & 0xFFFFu;
    m ^= m >> 7;
    m = (m * 0xDB2Du) & 0xFFFFu;
    m ^= m >> 9;
    return m & 0xFFFFu;
}

uint fv510_tile_step_state(uint tile_byte_off, uint rate, uint nb, uint nbits, uint step) {
    uint off = step * rate + rate + nbits - 16u;
    if (off >= nbits) {
        off -= nbits;
    }
    uint b = off >> 3;
    uint sh = off & 7u;
    uint b1 = b + 1u;
    if (b1 >= nb) {
        b1 -= nb;
    }
    uint b2 = b1 + 1u;
    if (b2 >= nb) {
        b2 -= nb;
    }
    uint word = (fv510_read_u8(tile_byte_off + b) << 16)
              | (fv510_read_u8(tile_byte_off + b1) << 8)
              | fv510_read_u8(tile_byte_off + b2);
    return (word >> (8u - sh)) & 0xFFFFu;
}

vec4 fv510_decode_step(uint packed_lut, uint sc) {
    uint rot = (sc >> 14) & 3u;
    uint sg = (sc >> 10) & 0xFu;
    int ip = int(packed_lut);
    float v0 = float(bitfieldExtract(ip, int((rot & 3u) << 3), 8));
    float v1 = float(bitfieldExtract(ip, int(((rot + 1u) & 3u) << 3), 8));
    float v2 = float(bitfieldExtract(ip, int(((rot + 2u) & 3u) << 3), 8));
    float v3 = float(bitfieldExtract(ip, int(((rot + 3u) & 3u) << 3), 8));
    if ((sg & 1u) != 0u) v0 = -v0;
    if ((sg & 2u) != 0u) v1 = -v1;
    if ((sg & 4u) != 0u) v2 = -v2;
    if ((sg & 8u) != 0u) v3 = -v3;
    return vec4(v0, v1, v2, v3);
}
