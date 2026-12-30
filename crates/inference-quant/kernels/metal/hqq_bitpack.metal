#include <metal_stdlib>
using namespace metal;

// Pack 4-bit values kernel - packs 2 4-bit values into 1 byte
kernel void pack_4bit(constant uint8_t *input [[buffer(0)]],
                      device uint8_t *output [[buffer(1)]],
                      constant uint64_t &height [[buffer(2)]],
                      constant uint64_t &width [[buffer(3)]],
                      uint2 tid [[thread_position_in_grid]]) {
  uint step = height / 2;
  if (tid.x >= step || tid.y >= width)
    return;

  uint idx_a = tid.x * width + tid.y;
  uint idx_b = (tid.x + step) * width + tid.y;

  uint8_t a = input[idx_a] & 0xF;
  uint8_t b = input[idx_b] & 0xF;

  output[idx_a] = (a << 4) | b;
}
