#include <metal_stdlib>

using namespace metal;

struct GroupedConv1dParams {
  uint l_in;
  uint k_size;
  // one group's channels
  uint c_in;
  uint c_out;
  uint stride;
  uint padding;
  uint dilation;
  uint l_out;
  uint channels_out;
  // (batch, channel, length) and (out channel, in channel, tap)
  uint src_strides[3];
  uint kernel_strides[3];
};

// thread position: (output step, output channel, batch)
template <typename T>
[[kernel]] void grouped_conv1d(const device T *src [[buffer(0)]],
                               const device T *weight [[buffer(1)]],
                               device T *dst [[buffer(2)]],
                               constant GroupedConv1dParams &p [[buffer(3)]],
                               uint3 pos [[thread_position_in_grid]]) {
  const uint first_in = pos.y / p.c_out * p.c_in;
  // the taps inside the input, counted from the padded start
  const uint start = pos.x * p.stride;
  const uint before = p.padding > start ? p.padding - start : 0;
  const uint first_tap = (before + p.dilation - 1) / p.dilation;
  const uint end = p.l_in + p.padding;
  const uint past_tap =
      end > start ? min(p.k_size, (end - start + p.dilation - 1) / p.dilation)
                  : 0;

  float acc = 0.0f;
  for (uint c = 0; c < p.c_in; c++) {
    const device T *x = src + pos.z * p.src_strides[0] +
                        (first_in + c) * p.src_strides[1];
    const device T *w =
        weight + pos.y * p.kernel_strides[0] + c * p.kernel_strides[1];
    for (uint t = first_tap; t < past_tap; t++) {
      const uint i = start + t * p.dilation - p.padding;
      acc += float(x[i * p.src_strides[2]]) * float(w[t * p.kernel_strides[2]]);
    }
  }
  dst[(pos.z * p.channels_out + pos.y) * p.l_out + pos.x] = T(acc);
}

#define instantiate_grouped_conv1d(name, type)                                 \
  template [[host_name("grouped_conv1d_" #name)]] [[kernel]] void              \
  grouped_conv1d<type>(const device type *, const device type *,               \
                       device type *, constant GroupedConv1dParams &, uint3);

instantiate_grouped_conv1d(f32, float);
instantiate_grouped_conv1d(f16, half);
instantiate_grouped_conv1d(bf16, bfloat);
