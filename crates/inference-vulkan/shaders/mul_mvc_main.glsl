// Shared by the mul_mvc_* shaders: y = W x for up to 8 activation rows (a verify step's) on matrix cores. A workgroup
// takes ROWS weight rows (A_TILES 16-row tiles; under GLU the same 16 rows' gate and up); its SUBGROUPS subgroups
// split the row's blocks, each dequantizing its rows' next BLOCKS blocks to f16 in its own shared tile (the scales
// folded in), the step after's already in registers, then multiplying them by the activations (f16, 8 rows from
// x_base, rows past `m` read but their outputs dropped) as 16 x 8 x 16 f16 products into f32, one activation load a
// step for all its tiles. No workgroup barrier until the subgroups' sums are added.
#ifndef BLOCKS
#define BLOCKS 2
#endif


const uint QK = 32;
#ifndef A_TILES
#define A_TILES 2
#endif
#if defined(GLU) && A_TILES != 2
#error a GLU's two tiles are its gate and up
#endif
// 16-row tiles a subgroup multiplies by each activation load
const uint TILE_M = 16;
// a subgroup's tile rows; with GLU its two tiles are the same 16 output rows' gate and up
const uint ROWS = TILE_M * A_TILES;
#ifdef GLU
const uint OUT_ROWS = TILE_M;
#else
const uint OUT_ROWS = ROWS;
#endif
const uint TOKENS = 8;
const uint TILE_K = 16;
const uint BK = BLOCKS * QK;
// a tile row's halves, padded a 16-bit pair against bank conflicts
const uint STRIDE = BK + 8;

shared f16vec4 w_tile[SUBGROUPS * ROWS * STRIDE / 4];
shared float c_tile[SUBGROUPS * ROWS * TOKENS];

void dequantize(uvec4 lo, uvec4 hi, vec4 c, uint at) {
#ifdef PROBE_NO_DEQUANT
    uint word = lo.x ^ lo.y ^ lo.z ^ lo.w ^ hi.x ^ hi.y ^ hi.z ^ hi.w;
    w_tile[at / 4] = f16vec4(c.x * float(int(word)));
    return;
#endif
    [[unroll]] for (uint i = 0; i < 8; i++) {
        uint word = i < 4 ? lo[i] : hi[i - 4];
        float s = i < 4 ? c.x : c.y;
        float o = i < 4 ? c.z : c.w;
        vec4 q = vec4(ivec4(int(word << 24) >> 24, int(word << 16) >> 24, int(word << 8) >> 24, int(word) >> 24));
        w_tile[at / 4 + i] = f16vec4(s * q + o);
    }
}

// tile row `r`'s block `b`, its weight row clamped into the matrix (a past-the-end row's outputs are dropped)
vec4 load_block(uint n0, uint r, uint b, uint blocks, out uvec4 lo, out uvec4 hi) {
#ifdef GLU
    wsel = r / TILE_M;
    uint row = min(n0 + r % TILE_M, pc.rows - 1);
    uint base = wsel == 0u ? pc.w_base : pc.w2_base;
#else
    uint row = min(n0 + r, pc.rows - 1);
    uint base = pc.w_base;
#endif
#ifdef PROBE_NO_W
    lo = uvec4(row * 7u + b, row, b, 3u);
    hi = lo ^ 0x01010101u;
    return vec4(1.0, 1.0, 0.0, 0.0);
#else
    return unpack(base, row, b, blocks, lo, hi);
#endif
}

void products(uint tile, uint k0, inout coopmat<float, gl_ScopeSubgroup, TILE_M, TOKENS, gl_MatrixUseAccumulator> acc[A_TILES]) {
#ifdef PROBE_NO_PRODUCTS
    const uint KK_END = TILE_K;
#else
    const uint KK_END = BK;
#endif
    [[unroll]] for (uint kk = 0; kk < KK_END; kk += TILE_K) {
#ifdef PROBE_NO_X
        coopmat<float16_t, gl_ScopeSubgroup, TILE_K, TOKENS, gl_MatrixUseB> b =
            coopmat<float16_t, gl_ScopeSubgroup, TILE_K, TOKENS, gl_MatrixUseB>(float16_t(k0));
#else
        coopmat<float16_t, gl_ScopeSubgroup, TILE_K, TOKENS, gl_MatrixUseB> b;
        coopMatLoad(b, x, pc.x_base + k0 * QK + kk, pc.cols, gl_CooperativeMatrixLayoutColumnMajor);
#endif
        [[unroll]] for (uint t = 0; t < A_TILES; t++) {
            coopmat<float16_t, gl_ScopeSubgroup, TILE_M, TILE_K, gl_MatrixUseA> a;
            coopMatLoad(a, w_tile, (tile + t * TILE_M * STRIDE + kk) / 4, STRIDE / 4, gl_CooperativeMatrixLayoutRowMajor);
            acc[t] = coopMatMulAdd(a, b, acc[t]);
        }
    }
}

void main() {
#ifdef TYPE_SHARED_INIT
    type_shared_init();
#endif
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint n0 = (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * OUT_ROWS;
    if (n0 >= pc.rows) {
        return;
    }
    uint blocks = pc.cols / QK;
    uint steps = blocks / BLOCKS;
    uint tile = sg * ROWS * STRIDE;
    coopmat<float, gl_ScopeSubgroup, TILE_M, TOKENS, gl_MatrixUseAccumulator> acc[A_TILES];
    [[unroll]] for (uint t = 0; t < A_TILES; t++) {
        acc[t] = coopmat<float, gl_ScopeSubgroup, TILE_M, TOKENS, gl_MatrixUseAccumulator>(0.0);
    }
    // a lane's blocks a step (a 32-wide subgroup), unpacked one step ahead so their loads overlap the products
    const uint PER_LANE = ROWS * BLOCKS / 32;
    uvec4 lo[PER_LANE], hi[PER_LANE];
    vec4 c[PER_LANE];
    if (sg < steps) {
        [[unroll]] for (uint i = 0; i < PER_LANE; i++) {
            uint u = lane + 32 * i;
            c[i] = load_block(n0, u / BLOCKS, sg * BLOCKS + u % BLOCKS, blocks, lo[i], hi[i]);
        }
    }
    for (uint step = sg; step < steps; step += SUBGROUPS) {
        uint k0 = step * BLOCKS;
        [[unroll]] for (uint i = 0; i < PER_LANE; i++) {
            uint u = lane + 32 * i;
            dequantize(lo[i], hi[i], c[i], tile + (u / BLOCKS) * STRIDE + (u % BLOCKS) * QK);
        }
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        uint next = step + SUBGROUPS;
        if (next < steps) {
            [[unroll]] for (uint i = 0; i < PER_LANE; i++) {
                uint u = lane + 32 * i;
                c[i] = load_block(n0, u / BLOCKS, next * BLOCKS + u % BLOCKS, blocks, lo[i], hi[i]);
            }
        }
        products(tile, k0, acc);
        subgroupBarrier();
    }
    [[unroll]] for (uint t = 0; t < A_TILES; t++) {
        coopMatStore(acc[t], c_tile, (sg * ROWS + t * TILE_M) * TOKENS, TOKENS, gl_CooperativeMatrixLayoutRowMajor);
    }
    barrier();
    for (uint t = gl_LocalInvocationID.x; t < OUT_ROWS * TOKENS; t += gl_WorkGroupSize.x) {
        uint r = t / TOKENS;
        uint j = t % TOKENS;
        if (n0 + r < pc.rows && j < (pc.m & ~MVC_Y_FORMAT)) {
            float sum = 0.0;
            [[unroll]] for (uint s = 0; s < SUBGROUPS; s++) {
                sum += c_tile[s * ROWS * TOKENS + t];
            }
#ifdef GLU
            float sum2 = 0.0;
            [[unroll]] for (uint s = 0; s < SUBGROUPS; s++) {
                sum2 += c_tile[s * ROWS * TOKENS + TILE_M * TOKENS + t];
            }
            sum = glu(pc.act, sum * pc.gate_scale, sum2 * pc.up_scale);
#endif
#ifdef PROBE_NO_Y
            if (sum == 1.2345e-30)
#endif
            {
                uint at = pc.y_base + j * pc.rows + n0 + r;
                if ((pc.m & MVC_Y_FORMAT) != 0u) {
                    y16[at] = y_half(sum, (pc.m & MVC_Y_F16) != 0u);
                } else {
                    y[at] = sum;
                }
            }
        }
    }
}
