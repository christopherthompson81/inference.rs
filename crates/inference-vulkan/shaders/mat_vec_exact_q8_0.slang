// mat_vec_exact_q8_0.comp in Slang: y[m] = W x[m] for up to MAX_M f32 activation rows against Q8_0 W, a block in
// LANES_PER_BLOCK threads; a row within one subgroup sums by shuffles, a longer one through shared memory

struct Push {
    uint rows;
    uint cols;
    uint x_rows;
    uint w_off;
    uint x_off;
    uint y_off;
    uint rows2;
    uint w2_off;
    float second_scale;
    uint group_rows;
};

[[vk::push_constant]] ConstantBuffer<Push> pc;
[[vk::binding(0)]] StructuredBuffer<uint16_t> w;
[[vk::binding(1)]] StructuredBuffer<float4> x;
[[vk::binding(2)]] RWStructuredBuffer<float> y;
[[vk::binding(3)]] StructuredBuffer<uint16_t> w2;
[[vk::binding(4)]] RWStructuredBuffer<float> y2;

static const uint THREADS = 256;
static const uint MAX_M = 8;
static const uint QK = 32;
static const uint BLOCK_U16 = 17;
#ifndef LANES_PER_BLOCK
#define LANES_PER_BLOCK 4
#endif
static const uint LANE_VEC4S = QK / 4 / LANES_PER_BLOCK;
static const uint MAX_SUBGROUPS = THREADS / 8;

groupshared float partial[MAX_M][MAX_SUBGROUPS];

uint w16(bool second, uint at) {
#ifdef PROBE_NO_W
    return (at * 2654435761u) >> 16;
#else
    return second ? uint(w2[at]) : uint(w[at]);
#endif
}

float4 xv(uint at) {
#ifdef PROBE_NO_X
    return float4(float(at & 7u));
#else
    return x[at];
#endif
}

float lo(uint pair) { return float(int(pair << 24) >> 24); }
float hi(uint pair) { return float(int(pair << 16) >> 24); }

void store(bool second, uint m, uint out_rows, uint row, float total) {
#ifdef PROBE_NO_Y
    if (total != asfloat(pc.group_rows | 0x7f800000u)) {
        return;
    }
#endif
    if (second) {
        if (pc.second_scale != 0.0) {
            total = 2.0 * (1.0 / (1.0 + exp(-(total * pc.second_scale))));
        }
        y2[m * out_rows + row] = total;
    } else {
        y[pc.y_off + m * out_rows + row] = total;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group: SV_GroupID, uint t: SV_GroupIndex) {
    uint3 num_groups = WorkgroupCount();
    uint row_threads = THREADS / pc.group_rows;
    uint local = t / row_threads;
    uint lt = t % row_threads;
    uint row = (group.x + group.y * num_groups.x) * pc.group_rows + local;
    bool live = row < pc.rows + pc.rows2;
    bool second = row >= pc.rows;
    uint out_rows = second ? pc.rows2 : pc.rows;
    if (second) {
        row -= pc.rows;
    }
    uint blocks = pc.cols / QK;
    uint sub = lt % LANES_PER_BLOCK;
    float acc[MAX_M];
    [ForceUnroll]
    for (uint m = 0; m < MAX_M; m++) {
        acc[m] = 0.0;
    }
    for (uint b = lt / LANES_PER_BLOCK; live && b < blocks; b += row_threads / LANES_PER_BLOCK) {
        uint at = (second ? pc.w2_off : pc.w_off) + (row * blocks + b) * BLOCK_U16;
        float d = f16tof32(w16(second, at));
        [ForceUnroll]
        for (uint j = 0; j < LANE_VEC4S; j++) {
            uint v = sub * LANE_VEC4S + j;
            uint p0 = w16(second, at + 1 + 2 * v);
            uint p1 = w16(second, at + 2 + 2 * v);
            float4 q = float4(lo(p0), hi(p0), lo(p1), hi(p1)) * d;
            uint xi = b * (QK / 4) + v;
            [ForceUnroll]
            for (uint m = 0; m < MAX_M; m++) {
                if (m >= pc.x_rows) {
                    break;
                }
                acc[m] += dot(q, xv(pc.x_off + m * (pc.cols / 4) + xi));
            }
        }
    }
    uint lanes = WaveGetLaneCount();
    if (row_threads <= lanes) {
        float total = 0.0;
        [ForceUnroll]
        for (uint m = 0; m < MAX_M; m++) {
            if (m >= pc.x_rows) {
                break;
            }
            for (uint off = row_threads / 2; off > 0; off >>= 1) {
                acc[m] += WaveReadLaneAt(acc[m], WaveGetLaneIndex() ^ off);
            }
            total = lt == m ? acc[m] : total;
        }
        if (live && lt < pc.x_rows) {
            store(second, lt, out_rows, row, total);
        }
        return;
    }
    uint subgroup = t / lanes;
    [ForceUnroll]
    for (uint m = 0; m < MAX_M; m++) {
        if (m >= pc.x_rows) {
            break;
        }
        float sum = WaveActiveSum(acc[m]);
        if (WaveIsFirstLane()) {
            partial[m][subgroup] = sum;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint row_subgroups = row_threads / lanes;
    if (live && lt < pc.x_rows) {
        float total = 0.0;
        for (uint g = 0; g < row_subgroups; g++) {
            total += partial[lt][local * row_subgroups + g];
        }
        store(second, lt, out_rows, row, total);
    }
}
