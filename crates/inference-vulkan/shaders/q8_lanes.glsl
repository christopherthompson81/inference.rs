// A 256-thread workgroup's values as quantize_q8_1's int8 blocks, a thread a value and a block 32 threads, through
// shared memory (any subgroup width). Every thread of the workgroup calls it; `t` is the value's index, past n not live.
// The caller declares `q` (packed words) and `s` (d, d * sum q), and pc.s_off.

const uint Q8_THREADS = 256;
const uint Q8_BLOCK = 32;
const uint Q8_WORD = 4;

shared float q8_values[Q8_THREADS];
shared int q8_ints[Q8_THREADS];

void store_q8(uint t, float v, bool live) {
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
    q8_ints[l] = int(round(v * rcp));
    barrier();
    if (live && l % Q8_WORD == 0) {
        uint word = 0;
        for (uint k = 0; k < Q8_WORD; k++) {
            word |= (uint(q8_ints[l + k]) & 0xffu) << (8 * k);
        }
        q[t / Q8_WORD] = word;
    }
    if (live && l % Q8_BLOCK == 0) {
        int sum = 0;
        for (uint k = 0; k < Q8_BLOCK; k++) {
            sum += q8_ints[l + k];
        }
        s[pc.s_off + t / Q8_BLOCK] = vec2(d, d * float(sum));
    }
}
