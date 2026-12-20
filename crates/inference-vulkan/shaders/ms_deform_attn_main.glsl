// Multi-scale deformable attention (bilinear, zero pad): one thread per (b, q, head, channel), channel fastest so
// value rows are read coalesced; up to 4 levels. With BF16 the inputs and output are bf16 (f16 under HALF_F16),
// coordinates and accumulation computed in f32.
#ifdef BF16
#extension GL_EXT_shader_16bit_storage : require
#include "half.glsl"
#define ELEM uint16_t
#define LOAD(v) half_to_f32(uint(v))
#define STORE(v) uint16_t(f32_to_half(v))
#else
#define ELEM float
#define LOAD(v) (v)
#define STORE(v) (v)
#endif

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer V { ELEM v[]; };
layout(std430, binding = 1) readonly buffer Loc { ELEM loc[]; };
layout(std430, binding = 2) readonly buffer Attn { ELEM attn[]; };
layout(std430, binding = 3) writeonly buffer O { ELEM o[]; };

layout(push_constant) uniform PushConstants {
    uint n;
    uint s;
    uint q;
    uint h;
    uint d;
    uint l;
    uint p;
    uint v_off;
    uint loc_off;
    uint attn_off;
    uint lh0, lh1, lh2, lh3;
    uint lw0, lw1, lw2, lw3;
    uint ls0, ls1, ls2, ls3;
} pc;

void main() {
    uint lh[4] = uint[4](pc.lh0, pc.lh1, pc.lh2, pc.lh3);
    uint lw[4] = uint[4](pc.lw0, pc.lw1, pc.lw2, pc.lw3);
    uint ls[4] = uint[4](pc.ls0, pc.ls1, pc.ls2, pc.ls3);
    uint stride = gl_NumWorkGroups.x * gl_WorkGroupSize.x;
    for (uint i = gl_GlobalInvocationID.x; i < pc.n; i += stride) {
        uint d = i % pc.d;
        uint bqh = i / pc.d;
        uint hh = bqh % pc.h;
        uint bi = (bqh / pc.h) / pc.q;
        float acc = 0.0;
        for (uint lvl = 0; lvl < pc.l; lvl++) {
            int hl = int(lh[lvl]);
            int wl = int(lw[lvl]);
            uint start = ls[lvl];
            for (uint pt = 0; pt < pc.p; pt++) {
                uint sidx = (bqh * pc.l + lvl) * pc.p + pt;
                float a = LOAD(attn[pc.attn_off + sidx]);
                float x = LOAD(loc[pc.loc_off + sidx * 2u]) * float(wl) - 0.5;
                float y = LOAD(loc[pc.loc_off + sidx * 2u + 1u]) * float(hl) - 0.5;
                float x0 = floor(x);
                float y0 = floor(y);
                float fx = x - x0;
                float fy = y - y0;
                int xi = int(x0);
                int yi = int(y0);
                for (int c = 0; c < 4; c++) {
                    int dx = c & 1;
                    int dy = c >> 1;
                    int xc = xi + dx;
                    int yc = yi + dy;
                    if (xc < 0 || yc < 0 || xc >= wl || yc >= hl) {
                        continue;
                    }
                    float w = (dx != 0 ? fx : 1.0 - fx) * (dy != 0 ? fy : 1.0 - fy);
                    uint row = ((bi * pc.s + start + uint(yc * wl + xc)) * pc.h + hh);
                    acc += a * w * LOAD(v[pc.v_off + row * pc.d + d]);
                }
            }
        }
        o[i] = STORE(acc);
    }
}
