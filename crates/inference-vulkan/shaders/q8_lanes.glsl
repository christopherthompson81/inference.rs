// A 256-thread workgroup's values as quantize_q8_1's int8 blocks, a thread a value and a block 32 threads, through
// shared memory (any subgroup width). Every thread of the workgroup calls it; `t` is the value's index, past n not live.
// The caller declares `q` (packed words) and `s` (d, d * sum q), pc.s_off, and pc.residual (where each block's
// residual block goes, in blocks past it; 0 for none).

const uint Q8_THREADS = 256;
const uint Q8_BLOCK = 32;
const uint Q8_WORD = 4;

shared float q8_values[Q8_THREADS];
shared int q8_ints[Q8_THREADS];

// One pass: the block written `shift` blocks along; what the int8 value left of `v`
float store_q8_pass(uint t, float v, bool live, uint shift) {
    uint l = gl_LocalInvocationID.x;
    uint first = l & ~(Q8_BLOCK - 1);
    q8_values[l] = abs(v);
    barrier();
    float amax = 0.0;
    for (uint k = 0; k < Q8_BLOCK; k++) {
        amax = max(amax, q8_values[first + k]);
    }
    float d = amax / 127.0;
    float rcp = d > 0.0 ? 1.0 / d : 0.0;
    int qv = int(round(v * rcp));
    q8_ints[l] = qv;
    barrier();
    if (live && l % Q8_WORD == 0) {
        uint word = 0;
        for (uint k = 0; k < Q8_WORD; k++) {
            word |= (uint(q8_ints[l + k]) & 0xffu) << (8 * k);
        }
        q[t / Q8_WORD + shift * (Q8_BLOCK / Q8_WORD)] = word;
    }
    if (live && l % Q8_BLOCK == 0) {
        int sum = 0;
        for (uint k = 0; k < Q8_BLOCK; k++) {
            sum += q8_ints[l + k];
        }
        s[pc.s_off + t / Q8_BLOCK + shift] = vec2(d, d * float(sum));
    }
    return v - float(qv) * d;
}

void store_q8(uint t, float v, bool live) {
    float rest = store_q8_pass(t, v, live, 0);
    if (pc.residual != 0) {
        store_q8_pass(t, rest, live, pc.residual);
    }
}
