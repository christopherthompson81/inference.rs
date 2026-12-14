#include "block_at.glsl"

// rows a type's layout interleaves (its `*_int8.glsl` defines it where more than one): a copy takes whole groups
#ifndef ROW_GROUP
#define ROW_GROUP 1u
#endif

void main() {
#ifdef TYPE_SHARED_INIT
    // the block type's lookup tables into shared memory, before any thread can leave
    type_shared_init();
#endif
    uint slot = gl_WorkGroupID.z;
    uint expert = ids[pc.ids_off + slot];
    uint row0 = (gl_WorkGroupID.y * pc.groups_x + gl_WorkGroupID.x) * ROWS;
    uint tid = gl_LocalInvocationID.x;
    // a skipped route gives zero, its expert's rows unread
    if (expert == SKIP_ROUTE) {
        if (tid < ROWS && row0 + tid < pc.rows) {
            y[pc.y_base + slot * pc.rows + row0 + tid] = 0.0;
        }
        return;
    }
    uint before = 0;
    for (uint s = 0; s < slot; s++) {
        before += uint(ids[pc.ids_off + s] == expert);
    }
    // the whole workgroup leaves together, before any barrier
    if (before % MAX_M != 0) {
        return;
    }
    uint members[MAX_M];
    uint m = 0;
    for (uint s = slot; s < pc.slots && m < MAX_M; s++) {
        if (ids[pc.ids_off + s] == expert) {
            members[m] = s;
            m++;
        }
    }
    uint w_expert = pc.w_base + expert * pc.expert_u16;
#ifdef SPLIT
    if (expert >= pc.host_base) {
        wsel = 1u;
        w_expert = pc.w2_base + (expert - pc.host_base) * pc.expert_u16;
        uint into = dst[slot];
        if (into != SKIP_ROUTE) {
            // this workgroup's rows copied raw into the slot, then read back from there: the bus crossed once (the GPU
            // keeps no host memory in its caches); no other route of the step reads the slot, so none of it is cached.
            // Whole layout groups (IQ4_KS interleaves 16 rows): a neighbour copying the same group writes the same bytes
            uint groups = (pc.rows + ROW_GROUP - 1) / ROW_GROUP;
            uint group_u16 = pc.expert_u16 / groups;
            uint first = row0 / ROW_GROUP;
            uint count = (min((row0 + ROWS + ROW_GROUP - 1) / ROW_GROUP, groups) - first) * group_u16;
            uint from = w_expert + first * group_u16;
            uint to = pc.w_base + into * pc.expert_u16 + first * group_u16;
            for (uint i = tid; i < count; i += THREADS) {
                wc[to + i] = w2[from + i];
            }
            memoryBarrierBuffer();
            barrier();
            wsel = 0u;
            w_expert = pc.w_base + into * pc.expert_u16;
        }
    }
#endif
    uint blocks = pc.cols / QK;
    // ROW_LANES lanes a row, each over every ROW_LANES-th block of it, summed by a clustered add: a lane keeps only
    // its row's sums, and no shared memory or barrier is needed
    uint r = tid / ROW_LANES, lane = tid % ROW_LANES;
    uint row = row0 + r;
    float acc[MAX_M];
    [[unroll]] for (uint mi = 0; mi < MAX_M; mi++) {
        acc[mi] = 0.0;
    }
    for (uint b = lane; b < blocks; b += ROW_LANES) {
        uvec4 lo, hi;
        // a row past the matrix decodes the last one, its sums never written
        COEF coef = pack_coef(unpack(w_expert, min(row, pc.rows - 1), b, blocks, lo, hi));
        [[unroll]] for (uint mi = 0; mi < MAX_M; mi++) {
            if (mi >= m) {
                break;
            }
            uint xb = (members[mi] / pc.x_div) * blocks + b;
            acc[mi] += block_dot(lo, hi, coef, xq[2 * xb], xq[2 * xb + 1], pack_xs(xs[pc.s_off + xb]));
        }
    }
    [[unroll]] for (uint mi = 0; mi < MAX_M; mi++) {
        if (mi >= m) {
            break;
        }
        float sum = subgroupClusteredAdd(acc[mi], ROW_LANES);
        if (lane == 0 && row < pc.rows) {
            y[pc.y_base + members[mi] * pc.rows + row] = sum;
        }
    }
}
