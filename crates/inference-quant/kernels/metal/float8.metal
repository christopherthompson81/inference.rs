#include <metal_stdlib>

using namespace metal;

// ————————————————————————————————————————————————————————————————
// F8E4M3 (Sign=1, Exponent=4, Mantissa=3; bias=2^(4−1)−1 = 7)
// ————————————————————————————————————————————————————————————————

inline float fp8_e4m3_to_float(uchar v) {
  const uint sign = (v >> 7) & 0x1;
  const uint exp_bits = (v >> 3) & 0xF;
  const uint man_bits = v & 0x7;

  // handle zero / subnormals
  if (exp_bits == 0) {
    if (man_bits == 0) {
      return sign ? -0.0f : 0.0f;
    }
    float m = float(man_bits) / float(1 << 3);
    float val = ldexp(m, 1 - 7);
    return sign ? -val : val;
  }
  // handle NaN: E4M3 has no infinity, only NaN when exp=15 and mantissa=7
  if (exp_bits == 0xF && man_bits == 0x7) {
    return NAN;
  }
  // normalised (including exp_bits == 0xF with mantissa 0-6)
  float mant = 1.0f + float(man_bits) / float(1 << 3);
  int expn = int(exp_bits) - 7;
  float val = ldexp(mant, expn);
  return sign ? -val : val;
}

// Rounds half to even and saturates at 448, NaN aside, as the CPU does. Tests the bits: fast math assumes no NaN.
inline uchar float_to_fp8_e4m3(float f) {
  const uint bits = as_type<uint>(f);
  const uchar sign = uchar((bits >> 24) & 0x80);
  const uint mag = bits & 0x7FFFFFFF;
  if (mag > 0x7F800000) {
    return sign | 0x7F;
  }
  // 448
  if (mag >= 0x43E00000) {
    return sign | 0x7E;
  }
  // under 2^-6, steps of 2^-9; rounding up to 8 of them gives the smallest normal's bits
  if (mag < 0x3C800000) {
    return sign | uchar(rint(as_type<float>(mag) * 512.0f));
  }
  // a mantissa that rounds up to 8 carries into the exponent
  const uint rebiased = mag - ((127 - 7) << 23);
  const uint kept = rebiased >> 20;
  const uint dropped = rebiased & 0xFFFFF;
  const bool up = dropped > 0x80000 || (dropped == 0x80000 && (kept & 1));
  return sign | uchar(kept + uint(up));
}
