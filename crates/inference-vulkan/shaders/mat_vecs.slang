// The multi-row matvecs, plain and GLU, over any quantized block type: mat_vec_head.glsl and mat_vec_main.glsl's
// arithmetic as one body generic over the type (`IBlock`) and the GLU, without the int8 tail or the short-row build.
// y[m] = W x[m] for up to MAX_M activation rows as quantize_q8_1's int8 blocks; with GLU, y[m] = act(W x[m]) * (W2 x[m]).
// A build picks its entry with BLOCK (a type below), GLU, THREADS and ROWS.

#ifndef THREADS
#define THREADS 32
#endif
#ifndef ROWS
#define ROWS 2
#endif
#ifndef GLU
#define GLU false
#endif
#ifndef BLOCK
#define BLOCK Q8_0
#endif
// unrolled in the SPIR-V under FORCE_UNROLL, else left to the driver by a hint as glslc does
#ifdef FORCE_UNROLL
#define UNROLL [ForceUnroll]
#else
#define UNROLL [unroll]
#endif

struct Push {
    uint rows;
    uint cols;
    uint w_base;
    uint y_base;
    uint groups_x;
    uint m;
    uint s_off;
    uint w2_base;
    uint act;
};

[[vk::push_constant]] ConstantBuffer<Push> pc;
[[vk::binding(0)]] StructuredBuffer<uint16_t> w;
[[vk::binding(1)]] StructuredBuffer<uint4> xq;
[[vk::binding(2)]] RWStructuredBuffer<float> y;
[[vk::binding(3)]] StructuredBuffer<float2> xs;
[[vk::binding(4)]] StructuredBuffer<uint16_t> w2;

static const uint QK = 32;
static const uint MAX_M = 8;
static const uint MAX_SUBGROUPS = THREADS / 8;
groupshared float partial[ROWS * MAX_M][MAX_SUBGROUPS];
groupshared float partial2[ROWS * MAX_M][MAX_SUBGROUPS];

uint w16(bool second, uint at) {
    return second ? uint(w2[at]) : uint(w[at]);
}

uint word(bool second, uint at) {
    return w16(second, at) | (w16(second, at + 1) << 16);
}

float half_at(bool second, uint at) {
    return f16tof32(w16(second, at));
}

int dot8(uint4 a, uint4 e, uint4 p, uint4 o) {
    int q = 0;
    UNROLL
    for (int i = 0; i < 4; i++) {
        q = dot4add_i8packed(a[i], p[i], q);
        q = dot4add_i8packed(e[i], o[i], q);
    }
    return q;
}

// A stored block type: its size, how 32 of its values unpack to int8 halves with coefficients (s_lo, s_hi, o_lo, o_hi)
// such that w = s q + o over each half, and the dot of such a block with an activation block (its (d, d * sum q)).
interface IBlock {
    static const uint SUPER_VALUES;
    static const uint SUPER_U16;
    static float4 unpack_sub(bool second, uint base, uint sub, out uint4 lo, out uint4 hi);
    static float block_dot(uint4 lo, uint4 hi, float4 c, uint4 x_lo, uint4 x_hi, float2 xs);
}

// an f16 scale, then 32 int8 values
struct Q8_0 : IBlock {
    static const uint SUPER_VALUES = 32;
    static const uint SUPER_U16 = 17;
    static float4 unpack_sub(bool second, uint base, uint sub, out uint4 lo, out uint4 hi) {
        lo = uint4(word(second, base + 1), word(second, base + 3), word(second, base + 5), word(second, base + 7));
        hi = uint4(word(second, base + 9), word(second, base + 11), word(second, base + 13), word(second, base + 15));
        float d = half_at(second, base);
        return float4(d, d, 0.0, 0.0);
    }
    static float block_dot(uint4 lo, uint4 hi, float4 c, uint4 x_lo, uint4 x_hi, float2 xs) {
        return c.x * (xs.x * float(dot8(lo, hi, x_lo, x_hi)));
    }
}

// an f16 scale, then 16 bytes, value j in byte j % 16's low (j < 16) or high half, its 4 bits less 8
struct Q4_0 : IBlock {
    static const uint SUPER_VALUES = 32;
    static const uint SUPER_U16 = 9;
    static float4 unpack_sub(bool second, uint base, uint sub, out uint4 lo, out uint4 hi) {
        uint4 q = uint4(word(second, base + 1), word(second, base + 3), word(second, base + 5), word(second, base + 7));
        lo = q & 0x0f0f0f0fu;
        hi = (q >> 4) & 0x0f0f0f0fu;
        float d = half_at(second, base);
        return float4(d, d, -8.0 * d, -8.0 * d);
    }
    static float block_dot(uint4 lo, uint4 hi, float4 c, uint4 x_lo, uint4 x_hi, float2 xs) {
        return c.x * (xs.x * float(dot8(lo, hi, x_lo, x_hi)) - 8.0 * xs.y);
    }
}

float4 unpack<B : IBlock>(bool second, uint matrix, uint row, uint b, uint blocks, out uint4 lo, out uint4 hi) {
    let subs = B.SUPER_VALUES / 32;
    uint base = matrix + (row * (blocks / subs) + b / subs) * B.SUPER_U16;
    return B.unpack_sub(second, base, b % subs, lo, hi);
}

// glu_act.glsl's GLUs under MapOp's numbers
static const uint SILU_MUL = 31;
static const uint GELU_MUL = 32;
static const uint RELU_MUL = 33;
static const uint GELU_ERF_MUL = 34;
static const uint SIGMOID_MUL = 35;

float gelu_erf(float x) {
    float z = abs(x) * 0.7071067811865476;
    float t = 1.0 / (1.0 + 0.3275911 * z);
    float poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    float erfc = poly * exp(-z * z);
    return x >= 0.0 ? x * (1.0 - 0.5 * erfc) : 0.5 * x * erfc;
}

float glu(uint op, float x, float v) {
    switch (op) {
    case SILU_MUL: return x / (1.0 + exp(-x)) * v;
    case GELU_MUL: return 0.5 * x * (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))) * v;
    case RELU_MUL: return max(x, 0.0) * v;
    case GELU_ERF_MUL: return gelu_erf(x) * v;
    case SIGMOID_MUL: return v / (1.0 + exp(-x));
    default: return x * v;
    }
}

void mat_vecs<B : IBlock, let G : bool>(uint3 group, uint tid) {
    uint row0 = (group.y * pc.groups_x + group.x) * ROWS;
    uint blocks = pc.cols / QK;
    float acc[ROWS * MAX_M];
    float acc2[ROWS * MAX_M];
    UNROLL
    for (uint i = 0; i < ROWS * MAX_M; i++) {
        acc[i] = 0.0;
        acc2[i] = 0.0;
    }
    for (uint b = tid; b < blocks; b += THREADS) {
        float4 coef[ROWS], coef2[ROWS];
        uint4 lo[ROWS], hi[ROWS], lo2[ROWS], hi2[ROWS];
        UNROLL
        for (uint r = 0; r < ROWS; r++) {
            // a row past the matrix decodes the last one, its sums never written
            uint row = min(row0 + r, pc.rows - 1);
            coef[r] = unpack<B>(false, pc.w_base, row, b, blocks, lo[r], hi[r]);
            if (G) {
                coef2[r] = unpack<B>(true, pc.w2_base, row, b, blocks, lo2[r], hi2[r]);
            }
        }
        UNROLL
        for (uint mi = 0; mi < MAX_M; mi++) {
            if (mi >= pc.m) {
                break;
            }
            uint xb = mi * blocks + b;
            uint4 x_lo = xq[2 * xb], x_hi = xq[2 * xb + 1];
            float2 sx = xs[pc.s_off + xb];
            UNROLL
            for (uint r = 0; r < ROWS; r++) {
                acc[r * MAX_M + mi] += B.block_dot(lo[r], hi[r], coef[r], x_lo, x_hi, sx);
                if (G) {
                    acc2[r * MAX_M + mi] += B.block_dot(lo2[r], hi2[r], coef2[r], x_lo, x_hi, sx);
                }
            }
        }
    }
    uint lanes = WaveGetLaneCount();
    uint subgroup = tid / lanes;
    UNROLL
    for (uint mi = 0; mi < MAX_M; mi++) {
        if (mi >= pc.m) {
            break;
        }
        UNROLL
        for (uint r = 0; r < ROWS; r++) {
            float sum = WaveActiveSum(acc[r * MAX_M + mi]);
            float sum2 = G ? WaveActiveSum(acc2[r * MAX_M + mi]) : 0.0;
            if (WaveIsFirstLane()) {
                partial[r * MAX_M + mi][subgroup] = sum;
                if (G) {
                    partial2[r * MAX_M + mi][subgroup] = sum2;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0) {
        uint subgroups = (THREADS + lanes - 1) / lanes;
        for (uint r = 0; r < ROWS; r++) {
            if (row0 + r >= pc.rows) {
                break;
            }
            for (uint mi = 0; mi < pc.m; mi++) {
                float sum = 0.0;
                float sum2 = 0.0;
                for (uint g = 0; g < subgroups; g++) {
                    sum += partial[r * MAX_M + mi][g];
                    if (G) {
                        sum2 += partial2[r * MAX_M + mi][g];
                    }
                }
                y[pc.y_base + mi * pc.rows + row0 + r] = G ? glu(pc.act, sum, sum2) : sum;
            }
        }
    }
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void main(uint3 group: SV_GroupID, uint tid: SV_GroupIndex) {
    mat_vecs<BLOCK, GLU>(group, tid);
}
