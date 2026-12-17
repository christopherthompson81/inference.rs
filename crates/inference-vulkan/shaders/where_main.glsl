// out = cond != 0 ? t : f elementwise over a shape of up to MAX_DIMS dims, every operand strided (a stride of 0
// broadcasts), the output contiguous. cond is bytes (COND_U8 in the push constants) or u32s; t, f and out are 4-byte
// values, or with B16 2-byte ones, copied bit for bit.
#ifdef B16
#extension GL_EXT_shader_16bit_storage : require
#define ELEM uint16_t
#else
#define ELEM uint
#endif

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer C { uint c[]; };
layout(std430, binding = 1) readonly buffer T { ELEM t[]; };
layout(std430, binding = 2) readonly buffer F { ELEM f[]; };
layout(std430, binding = 3) writeonly buffer O { ELEM o[]; };

const uint MAX_DIMS = 6;
const uint COND_U8 = 1;

layout(push_constant) uniform PushConstants {
    uint n;
    uint rank;
    uint flags;
    uint c_off;
    uint t_off;
    uint f_off;
    uint dims[MAX_DIMS];
    uint c_strides[MAX_DIMS];
    uint t_strides[MAX_DIMS];
    uint f_strides[MAX_DIMS];
} pc;

void main() {
    uint total = gl_NumWorkGroups.x * gl_WorkGroupSize.x;
    for (uint i = gl_GlobalInvocationID.x; i < pc.n; i += total) {
        uint rest = i;
        uint ic = pc.c_off;
        uint it = pc.t_off;
        uint jf = pc.f_off;
        for (uint d = pc.rank; d > 0; d--) {
            uint k = rest % pc.dims[d - 1];
            rest /= pc.dims[d - 1];
            ic += k * pc.c_strides[d - 1];
            it += k * pc.t_strides[d - 1];
            jf += k * pc.f_strides[d - 1];
        }
        uint cond = (pc.flags & COND_U8) != 0u ? (c[ic / 4] >> (8 * (ic % 4))) & 0xffu : c[ic];
        o[i] = cond != 0u ? t[it] : f[jf];
    }
}
