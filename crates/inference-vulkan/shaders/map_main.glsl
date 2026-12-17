// out = op(a[, b]) elementwise over a shape of up to MAX_DIMS dims, every operand strided (a stride of 0 broadcasts).
// A grid-stride loop over the output's elements, which are unravelled row-major over `dims`. With BF16 every operand
// is bf16 (f16 under HALF_F16), computed in f32. Under Q8 the output is contiguous, a thread a value, and also written
// as quantize_q8_1's int8 blocks for the matvec that reads it (n a multiple of 32, q8_lanes.glsl). Under CMP_U8 the
// op is a compare and the output contiguous bytes, 0 or 1, packed four a word (a thread a word). With U32 the
// operands are u32s, computed as integers (the ops `apply_u32` takes, affine's factors whole u32s in p0 and p1's bits).
#ifdef U32
#define ELEM uint
#define LOAD(v) float(v)
#define STORE(v) uint(v)
#elif defined(BF16)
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

layout(std430, binding = 0) readonly buffer A { ELEM a[]; };
layout(std430, binding = 1) readonly buffer B { ELEM b[]; };
#ifdef CMP_U8
layout(std430, binding = 2) writeonly buffer O { uint o[]; };
#else
layout(std430, binding = 2) buffer O { ELEM o[]; };
#endif
#ifdef Q8
layout(std430, binding = 3) writeonly buffer Q { uint q[]; };
layout(std430, binding = 4) writeonly buffer S { vec2 s[]; };
#endif

const uint MAX_DIMS = 6;

layout(push_constant) uniform PushConstants {
    uint n;
    uint rank;
    uint op;
    float p0;
    float p1;
    uint a_off;
    uint b_off;
    uint o_off;
    uint dims[MAX_DIMS];
    uint a_strides[MAX_DIMS];
    uint b_strides[MAX_DIMS];
#ifdef Q8
    // where (d, d * sum q) start in their buffer, in vec2s
    uint s_off;
    // where each block's residual block goes, in blocks past it; 0 for none
    uint residual;
#else
    uint o_strides[MAX_DIMS];
#endif
} pc;

// op codes, as `MapOp` numbers them
const uint COPY = 0;
const uint ADD = 1;
const uint SUB = 2;
const uint MUL = 3;
const uint DIV = 4;
const uint MAXIMUM = 5;
const uint MINIMUM = 6;
const uint NEG = 7;
const uint EXP = 8;
const uint LOG = 9;
const uint SQR = 10;
const uint SQRT = 11;
const uint RECIP = 12;
const uint SILU = 13;
const uint RELU = 14;
const uint GELU = 15;
const uint TANH = 16;
const uint ABS = 17;
const uint AFFINE = 18;
const uint POWF = 19;
const uint SIN = 20;
const uint COS = 21;
const uint FILL = 22;
const uint FLOOR = 23;
const uint CEIL = 24;
const uint ROUND = 25;
const uint SIGN = 26;
const uint ELU = 27;
const uint SIGMOID = 28;
const uint RELU2 = 29;
const uint GELU_ERF = 30;
// the GLUs (31 to 35) are glu_act.glsl's; this one reads its caps from the push constants
const uint SOFTCAP_SILU_MUL = 36;
const uint MAX_SCALAR = 37;
const uint MIN_SCALAR = 38;
const uint ERF = 39;
// the compares, 1.0 where they hold
const uint EQ = 40;
const uint NE = 41;
const uint LT = 42;
const uint LE = 43;
const uint GT = 44;
const uint GE = 45;
#include "glu_act.glsl"

// Rust's powf: GLSL's pow leaves a negative base (and 0^0) undefined, where an integer exponent's parity sets the sign
float powf(float x, float e) {
    if (e == 0.0) {
        return 1.0;
    }
    float r = pow(abs(x), e);
    if (x >= 0.0) {
        return r;
    }
    if (e != floor(e)) {
        return uintBitsToFloat(0x7fc00000u);
    }
    return mod(e, 2.0) == 1.0 ? -r : r;
}

float apply(float x, float y) {
    switch (pc.op) {
        case COPY: return x;
        case ADD: return x + y;
        case SUB: return x - y;
        case MUL: return x * y;
        case DIV: return x / y;
        case MAXIMUM: return max(x, y);
        case MINIMUM: return min(x, y);
        case NEG: return -x;
        case EXP: return exp(x);
        case LOG: return log(x);
        case SQR: return x * x;
        case SQRT: return sqrt(x);
        case RECIP: return 1.0 / x;
        case SILU: return x / (1.0 + exp(-x));
        case RELU: return max(x, 0.0);
        case GELU: return gelu_tanh(x);
        case TANH: return tanh(x);
        case ABS: return abs(x);
        case AFFINE: return x * pc.p0 + pc.p1;
        case POWF: return powf(x, pc.p0);
        case SIN: return sin(x);
        case COS: return cos(x);
        case FILL: return pc.p0;
        case FLOOR: return floor(x);
        case CEIL: return ceil(x);
        // half away from zero, as Rust's f32::round (GLSL's round may go either way at .5)
        case ROUND: return sign(x) * floor(abs(x) + 0.5);
        case SIGN: return sign(x);
        case ELU: return x >= 0.0 ? x : pc.p0 * (exp(x) - 1.0);
        case SIGMOID: return 1.0 / (1.0 + exp(-x));
        case RELU2: { float r = max(x, 0.0); return r * r; }
        case GELU_ERF: return gelu_erf(x);
        case SILU_MUL:
        case GELU_MUL:
        case RELU_MUL:
        case GELU_ERF_MUL:
        case SIGMOID_MUL: return glu(pc.op, x, y);
        case SOFTCAP_SILU_MUL: return pc.p0 * tanh(x / pc.p0) / (1.0 + exp(-x)) * (pc.p1 * tanh(y / pc.p1));
        case MAX_SCALAR: return max(x, pc.p0);
        case MIN_SCALAR: return min(x, pc.p0);
        case ERF: return x >= 0.0 ? 1.0 - erfc_pos(x) : erfc_pos(-x) - 1.0;
        case EQ: return float(x == y);
        case NE: return float(x != y);
        case LT: return float(x < y);
        case LE: return float(x <= y);
        case GT: return float(x > y);
        case GE: return float(x >= y);
    }
    return x;
}

// where output element i's operands are
uvec2 operands_at(uint i) {
    uint rest = i;
    uint ia = pc.a_off;
    uint ib = pc.b_off;
    for (uint d = pc.rank; d > 0; d--) {
        uint c = rest % pc.dims[d - 1];
        rest /= pc.dims[d - 1];
        ia += c * pc.a_strides[d - 1];
        ib += c * pc.b_strides[d - 1];
    }
    return uvec2(ia, ib);
}

// element i of the output from its operands
float value(uint i) {
    uvec2 at = operands_at(i);
    uint ia = at.x;
    uint ib = at.y;
    float x = pc.op == FILL ? 0.0 : LOAD(a[ia]);
    bool binary = (pc.op >= ADD && pc.op <= MINIMUM) || (pc.op >= SILU_MUL && pc.op <= SOFTCAP_SILU_MUL) || pc.op >= EQ;
    float y = binary ? LOAD(b[ib]) : 0.0;
    return apply(x, y);
}

#ifdef Q8
#include "q8_lanes.glsl"

void main() {
    uint t = gl_GlobalInvocationID.x;
    bool live = t < pc.n;
    float v = live ? value(t) : 0.0;
    if (live) {
        o[pc.o_off + t] = STORE(v);
    }
    store_q8(t, v, live);
}
#elif defined(CMP_U8)
bool holds(uint i) {
#ifdef U32
    uvec2 at = operands_at(i);
    uint x = a[at.x];
    uint y = b[at.y];
    switch (pc.op) {
        case EQ: return x == y;
        case NE: return x != y;
        case LT: return x < y;
        case LE: return x <= y;
        case GT: return x > y;
        case GE: return x >= y;
    }
    return false;
#else
    return value(i) != 0.0;
#endif
}

void main() {
    uint total = gl_NumWorkGroups.x * gl_WorkGroupSize.x;
    for (uint w = gl_GlobalInvocationID.x; w * 4 < pc.n; w += total) {
        uint packed = 0u;
        for (uint k = 0; k < 4 && w * 4 + k < pc.n; k++) {
            packed |= uint(holds(w * 4 + k)) << (8 * k);
        }
        o[pc.o_off / 4 + w] = packed;
    }
}
#else
#ifdef U32
uint apply_u32(uint i) {
    uvec2 at = operands_at(i);
    uint x = pc.op == FILL ? 0u : a[at.x];
    uint y = (pc.op >= ADD && pc.op <= MINIMUM) ? b[at.y] : 0u;
    switch (pc.op) {
        case ADD: return x + y;
        case SUB: return x - y;
        case MUL: return x * y;
        case MAXIMUM: return max(x, y);
        case MINIMUM: return min(x, y);
        case AFFINE: return x * floatBitsToUint(pc.p0) + floatBitsToUint(pc.p1);
        case FILL: return floatBitsToUint(pc.p0);
    }
    return x;
}
#endif

void main() {
    uint total = gl_NumWorkGroups.x * gl_WorkGroupSize.x;
    for (uint i = gl_GlobalInvocationID.x; i < pc.n; i += total) {
        uint rest = i;
        uint io = pc.o_off;
        for (uint d = pc.rank; d > 0; d--) {
            io += rest % pc.dims[d - 1] * pc.o_strides[d - 1];
            rest /= pc.dims[d - 1];
        }
#ifdef U32
        o[io] = apply_u32(i);
#else
        o[io] = STORE(value(i));
#endif
    }
}
#endif
