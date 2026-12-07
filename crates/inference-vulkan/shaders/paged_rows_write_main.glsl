// Rows written into a head-major paged cache (pages, heads, block_size, row), as 16-bit units: token t's head h goes
// to the cell its i64 slot names (a negative slot skipped; read as u32 word pairs), its row read from src
// (tokens, heads, row). Under FROM_F32, src is f32 rounded to the cache's bf16 (f16 under HALF_F16) as it is written.

layout(local_size_x = 256) in;

#ifdef FROM_F32
layout(std430, binding = 0) readonly buffer S { float src[]; };
#define VALUE(e) uint16_t(f32_to_half(src[pc.src_off + e]))
#else
layout(std430, binding = 0) readonly buffer S { uint16_t src[]; };
#define VALUE(e) src[pc.src_off + e]
#endif
layout(std430, binding = 1) readonly buffer L { uint slots[]; };
layout(std430, binding = 2) writeonly buffer C { uint16_t cache[]; };

layout(push_constant) uniform PushConstants {
    uint tokens;
    uint heads;
    uint block_size;
    uint row;
    uint src_off;
    uint slots_off;
} pc;

void main() {
    uint total = gl_NumWorkGroups.x * gl_WorkGroupSize.x;
    uint count = pc.tokens * pc.heads * pc.row;
    for (uint e = gl_GlobalInvocationID.x; e < count; e += total) {
        uint x = e % pc.row;
        uint h = (e / pc.row) % pc.heads;
        uint t = e / (pc.row * pc.heads);
        // the i64 slot's low and high words, a negative one skipped
        uint slot = slots[pc.slots_off + 2 * t];
        if (int(slots[pc.slots_off + 2 * t + 1]) < 0) {
            continue;
        }
        uint page = slot / pc.block_size;
        uint cell = slot % pc.block_size;
        cache[((page * pc.heads + h) * pc.block_size + cell) * pc.row + x] = VALUE(e);
    }
}
